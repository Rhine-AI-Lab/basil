# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import collections
import functools
from typing import Any, Generic, Iterator, TypeVar

import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim import Optimizer

from basil_train.titan.components.muon import decays, MuonWithAdamW, split_muon_params
from basil_train.titan.config import Optimizer as OptimizerConfig
from basil_train.titan.tools.logging import logger

__all__ = [
    "OptimizersContainer",
    "MuonOptimizersContainer",
    "build_optimizers",
]


T = TypeVar("T", bound=Optimizer)


def split_by_decay(
    model: nn.Module, params: list[nn.Parameter], weight_decay_1d: bool
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(decayed, undecayed), in the order `params` lists them."""
    names = {id(p): n for n, p in model.named_parameters()}
    decayed, undecayed = [], []
    for p in params:
        (decayed if decays(names[id(p)], p, weight_decay_1d) else undecayed).append(p)
    return decayed, undecayed


def _params_of(inputs: list[Any]) -> list[Any]:
    """The parameters of an optimizer input: a parameter list, or param groups."""
    if inputs and isinstance(inputs[0], dict):
        return [p for group in inputs for p in group["params"]]
    return list(inputs)


class OptimizersContainer(Optimizer, Stateful, Generic[T]):
    """One optimizer per model part, behind the `torch.optim.Optimizer` API.

    The trainer, the LR scheduler and DCP see one object. `state_dict()` and
    `load_state_dict()` go through `get/set_optimizer_state_dict`, which is
    what reshards optimizer state across a change of world size.

    Args:
        model_parts (List[nn.Module]): List of model parts to be optimized.
        optimizer_cls: The optimizer class built for each part.
        optimizer_kwargs (Dict[str, Any]): Keyword arguments for the optimizers.
        optimizer_inputs: Per part, a parameter list or a list of param groups.
    """

    optimizers: list[T]
    model_parts: list[nn.Module]

    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
        optimizer_inputs: list[list[Any]] | None = None,
    ) -> None:
        self.model_parts = model_parts
        if optimizer_inputs is None:
            optimizer_inputs = [
                [p for p in part.parameters() if p.requires_grad] for part in model_parts
            ]
        if len(optimizer_inputs) != len(model_parts):
            raise ValueError("optimizer_inputs needs one entry per model part")
        self.optimizers = [optimizer_cls(inputs, **optimizer_kwargs) for inputs in optimizer_inputs]
        self._post_init(
            [p for inputs in optimizer_inputs for p in _params_of(inputs)], optimizer_kwargs
        )

    def __iter__(self) -> Iterator[T]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    def step(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.step(*args, **kwargs)

    def zero_grad(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(*args, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        return {
            k: v
            for sd in map(func, self.model_parts, self.optimizers)
            for k, v in sd.items()
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        list(map(func, self.model_parts, self.optimizers))

    def _post_init(
        self, all_params: list[nn.Parameter], optimizer_kwargs: dict[str, Any]
    ) -> None:
        # We need to call Optimizer.__init__() to initialize some necessary optimizer
        # functionality such as hooks.
        Optimizer.__init__(self, all_params, optimizer_kwargs)


class MuonOptimizersContainer(OptimizersContainer):
    """Muon for hidden 2-D matrices, AdamW for the rest -- one optimizer per part.

    See `titan.components.muon`: it orthogonalizes an FSDP-sharded matrix as
    the full matrix rather than per shard, and under the default
    `muon_adjust_lr = "match_rms_adamw"` takes the same learning rate and
    weight decay as AdamW for both halves.

    Param groups, per part: the Muon matrices; the fused `attn_qkv` matrices
    (orthogonalized per Q/K/V block under `muon_split_qkv`); the AdamW tensors
    that decay (the output head); and the AdamW tensors that do not (the
    embedding, norms, biases, gates -- unless `weight_decay_1d`).
    """

    def __init__(self, model_parts: list[nn.Module], optimizer_config) -> None:
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        lr = optimizer_config.lr
        wd = optimizer_config.weight_decay
        muon_lr = optimizer_config.muon_lr if optimizer_config.muon_lr is not None else lr
        kwargs = dict(
            lr=lr,
            weight_decay=wd,
            momentum=optimizer_config.momentum,
            nesterov=optimizer_config.muon_nesterov,
            ns_steps=optimizer_config.muon_ns_steps,
            adjust_lr=optimizer_config.muon_adjust_lr,
            betas=(optimizer_config.beta1, optimizer_config.beta2),
            eps=optimizer_config.eps,
        )
        for model in self.model_parts:
            muon_params, adamw_params = split_muon_params(model)
            groups = [dict(params=muon_params, use_muon=True, lr=muon_lr)]
            if optimizer_config.muon_split_qkv:
                # attn_qkv's output is viewed as (3, heads, head_dim), so its
                # rows are [Q; K; V]: one row block per chunk, each (dim, dim).
                names = {id(p): n for n, p in model.named_parameters()}
                qkv = [p for p in muon_params if names[id(p)].endswith("attn_qkv.weight")]
                if not qkv:
                    logger.info("muon_split_qkv: no attn_qkv.weight in this model, "
                                "Muon updates every matrix as a whole")
                else:
                    chunks = {p.shape[0] // p.shape[1] for p in qkv}
                    if len(chunks) != 1 or any(p.shape[0] % p.shape[1] for p in qkv):
                        raise ValueError(f"attn_qkv shapes {[tuple(p.shape) for p in qkv]} "
                                         "are not a stack of (dim, dim) blocks")
                    qkv_ids = {id(p) for p in qkv}
                    groups = [
                        dict(params=[p for p in muon_params if id(p) not in qkv_ids],
                             use_muon=True, lr=muon_lr),
                        dict(params=qkv, use_muon=True, lr=muon_lr, split_rows=chunks.pop()),
                    ]
            decayed, undecayed = split_by_decay(
                model, adamw_params, optimizer_config.weight_decay_1d
            )
            groups.append(dict(params=decayed, use_muon=False, lr=lr))
            groups.append(dict(params=undecayed, use_muon=False, lr=lr, weight_decay=0.0))
            optimizer = MuonWithAdamW(groups, **kwargs)
            shapes = collections.Counter(optimizer.orthogonalized_shapes())
            logger.info(
                f"Muon param split: {len(muon_params)} Muon matrices "
                f"({sum(p.numel() for p in muon_params):,} params, lr {muon_lr}), "
                f"{len(adamw_params)} AdamW tensors "
                f"({sum(p.numel() for p in adamw_params):,} params, lr {lr}; "
                f"{len(undecayed)} without weight decay); "
                f"lr rule {optimizer_config.muon_adjust_lr}; "
                f"split_qkv {optimizer_config.muon_split_qkv}; Newton-Schulz sees "
                + ", ".join(f"{n} x {shape}" for shape, n in sorted(shapes.items()))
            )
            self.optimizers.append(optimizer)
            all_params.extend(muon_params)
            all_params.extend(adamw_params)
        self._post_init(all_params, kwargs)


def build_optimizers(
    model_parts: list[nn.Module],
    optimizer_config: OptimizerConfig,
    parallel_dims=None,
) -> OptimizersContainer:
    """`Muon` (Muon + AdamW in one optimizer) or plain `AdamW`.

    Both leave 1-D parameters and the embedding table undecayed unless
    `optimizer.weight_decay_1d`.
    """
    del parallel_dims
    name = optimizer_config.name
    if name == "Muon":
        return MuonOptimizersContainer(model_parts, optimizer_config)
    if name != "AdamW":
        raise NotImplementedError(f"Optimizer {name} not added.")

    implementation = optimizer_config.implementation
    assert implementation in ["fused", "foreach", "for-loop"]
    optimizer_kwargs = {
        "lr": optimizer_config.lr,
        "betas": (optimizer_config.beta1, optimizer_config.beta2),
        "eps": optimizer_config.eps,
        "weight_decay": optimizer_config.weight_decay,
        "fused": implementation == "fused",
        "foreach": implementation == "foreach",
    }
    optimizer_inputs = []
    for model in model_parts:
        params = [p for p in model.parameters() if p.requires_grad]
        decayed, undecayed = split_by_decay(
            model, params, optimizer_config.weight_decay_1d
        )
        groups = [dict(params=decayed)]
        if undecayed:
            groups.append(dict(params=undecayed, weight_decay=0.0))
        optimizer_inputs.append(groups)
    return OptimizersContainer(
        model_parts, torch.optim.AdamW, optimizer_kwargs,
        optimizer_inputs=optimizer_inputs,
    )
