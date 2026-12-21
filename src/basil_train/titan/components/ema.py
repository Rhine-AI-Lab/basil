"""Exponential moving average of the model weights.

Kept during pretraining and SFT (decay 0.999); SFT starts from the pretraining
EMA weights. Validation reads the EMA copy when it is enabled.

The shadow is allocated up front and mirrors the parameters until
`start_step`, after which it averages. Allocating eagerly rather than at
`start_step` keeps the checkpoint schema fixed from step 0 -- DCP loads only
keys the destination declares, so a shadow that appears partway through a run
would be silently dropped by any resume taken before it existed.
"""

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor

from basil_train.titan.tools.logging import logger

__all__ = ["ExponentialMovingAverage", "build_ema", "canonical_name"]

# Wrapper segments torch.compile and activation checkpointing add to parameter
# names. `get_model_state_dict` strips them, so the shadow does too: its
# checkpoint keys are then the model's own state-dict keys, and an EMA shadow
# loads straight into a model (`ckpt_ema:mem_model`, `duo.checkpoint`).
_WRAPPER_SEGMENTS = ("_orig_mod.", "_checkpoint_wrapped_module.")


def canonical_name(name: str) -> str:
    for segment in _WRAPPER_SEGMENTS:
        name = name.replace(segment, "")
    return name


def _local(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Each rank's own shard. The `_foreach` ops have no DTensor sharding
    strategy, so under FSDP they run on the local shards; a shadow cloned from
    its parameter shares its placement, so shard i pairs with shard i."""
    return [t.to_local() if isinstance(t, DTensor) else t for t in tensors]


class ExponentialMovingAverage(Stateful):
    """`shadow <- decay * shadow + (1 - decay) * param`, checkpointed."""

    def __init__(
        self,
        model_parts: list[nn.Module],
        decay: float,
        start_step: int = 0,
    ) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema.decay must be in (0, 1), got {decay}")
        if len(model_parts) != 1:
            # Pipeline parallelism would need part-qualified names, and no
            # config here uses it. Fail loudly rather than average one stage.
            raise NotImplementedError(
                f"EMA supports a single model part, got {len(model_parts)}"
            )
        self.decay = decay
        self.start_step = start_step
        self._model = model_parts[0]
        self._names: list[str] = []
        self._params: list[torch.Tensor] = []
        self._shadow: list[torch.Tensor] = []
        self._shadow_loaded = False
        for name, param in self._model.named_parameters():
            if not param.requires_grad:
                continue
            self._names.append(canonical_name(name))
            self._params.append(param)
            self._shadow.append(param.detach().clone().float())
        horizon = 1.0 / (1.0 - decay)
        logger.info(
            f"EMA over {len(self._params)} tensors, decay {decay} "
            f"(horizon ~{horizon:,.0f} steps), starting at step {start_step}"
        )

    @torch.no_grad()
    def update(self, step: int) -> None:
        """Advance the average. Call once per optimizer step."""
        if step <= self.start_step:
            # Track the weights exactly, so the average starts from the
            # post-warmup point rather than dragging the initialisation along.
            torch._foreach_copy_(
                _local(self._shadow), [p.float() for p in _local(self._params)]
            )
            return
        torch._foreach_lerp_(
            _local(self._shadow), [p.float() for p in _local(self._params)],
            1.0 - self.decay,
        )

    @torch.no_grad()
    def initialize_from_model_if_missing(self) -> None:
        """Start the shadow from the (possibly just loaded) model weights.

        Called after checkpoint loading. On a stage handoff, or any warm start
        that loads weights only, no EMA state was loaded, so the shadow is
        copied from the loaded weights rather than keeping the random pre-load
        initialization from ``__init__``.
        """
        if self._shadow_loaded:
            return
        torch._foreach_copy_(
            _local(self._shadow), [p.float() for p in _local(self._params)]
        )
        self._shadow_loaded = True

    @contextmanager
    def as_weights(self):
        """Temporarily install the averaged weights on the live model."""
        backup = [p.detach().clone() for p in self._params]
        try:
            with torch.no_grad():
                for param, shadow in zip(self._params, self._shadow):
                    param.copy_(shadow)
            yield self._model
        finally:
            with torch.no_grad():
                for param, saved in zip(self._params, backup):
                    param.copy_(saved)

    def shadow_state_dict(self) -> dict[str, torch.Tensor]:
        """The averaged weights under the model's own parameter names."""
        return dict(zip(self._names, self._shadow))

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "start_step": self.start_step,
            "shadow": self.shadow_state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_decay = state_dict.get("decay", self.decay)
        if saved_decay != self.decay:
            logger.warning(
                f"EMA decay changed across resume: checkpoint {saved_decay}, "
                f"config {self.decay}. Continuing with the config value."
            )
        shadow = state_dict.get("shadow", {})
        with torch.no_grad():
            for name, tensor in zip(self._names, self._shadow):
                if name in shadow:
                    tensor.copy_(shadow[name])
        self._shadow_loaded = bool(shadow)


def build_ema(
    model_parts: list[nn.Module], ema_config, warmup_steps: int
) -> ExponentialMovingAverage | None:
    """None when disabled. `start_step` defaults to the end of LR warmup."""
    if not ema_config.enable:
        return None
    start_step = (
        warmup_steps if ema_config.start_step is None else ema_config.start_step
    )
    return ExponentialMovingAverage(
        model_parts, ema_config.decay, start_step=start_step
    )
