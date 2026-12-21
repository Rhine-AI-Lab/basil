"""Restoring a trainer DCP checkpoint into a single-process model."""

import copy
import os
from collections.abc import Mapping
from typing import Any, TypeVar

import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint import FileSystemReader

ModelT = TypeVar("ModelT", bound=nn.Module)


def resolve_step(checkpoint_dir: str, step: str | int = "last") -> str:
    """Accept a ``step-N`` directory itself, or its parent plus N or ``last``."""
    if os.path.isfile(os.path.join(checkpoint_dir, ".metadata")):
        return checkpoint_dir
    entries = {
        int(name[5:]): os.path.join(checkpoint_dir, name)
        for name in os.listdir(checkpoint_dir)
        if name.startswith("step-") and name[5:].isdigit()
        and os.path.isfile(os.path.join(checkpoint_dir, name, ".metadata"))
    }
    if not entries:
        raise FileNotFoundError(f"no complete step-N checkpoints under {checkpoint_dir}")
    if step == "last":
        return entries[max(entries)]
    wanted = int(str(step).removeprefix("step-"))
    if wanted not in entries:
        raise FileNotFoundError(
            f"step {wanted} not in {checkpoint_dir}; have {sorted(entries)}"
        )
    return entries[wanted]


def model_args_from_config(
    flavors: Mapping[str, Any],
    config: Any,
    *,
    vocab_size: int,
    pad_token_id: int,
    flavor: str | None = None,
    overrides: Mapping[str, Any] | None = None,
):
    """The model args a run trained with: its flavor, then its config.

    `config` is the run's resolved job config (see
    `duo.inference.load_run_config`). Its `[diffusion]`, `[loop]` and `[data]`
    settings -- block size, masks, loop count, `loop_state_init`, alignment --
    are applied through the args' own `update_from_config`, the same call the
    trainer made, because a checkpoint records none of them. `overrides` wins
    over both (an inference-time sweep of `loop_inference_loops`, say).
    """
    flavor = flavor or config.model.flavor
    if flavor not in flavors:
        raise ValueError(f"unknown flavor {flavor!r}; choose from {sorted(flavors)}")
    args = copy.deepcopy(flavors[flavor])
    args.update_from_config(config, vocab_size=vocab_size, pad_token_id=pad_token_id)
    for key, value in (overrides or {}).items():
        if not hasattr(args, key):
            raise ValueError(f"{type(args).__name__} has no field {key!r}")
        setattr(args, key, value)
    args.validate()
    return args


def check_checkpoint_geometry(checkpoint_dir: str, state: dict) -> None:
    """Fail when checkpoint tensors do not exactly match model geometry."""
    metadata = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
    saved = {
        name: meta for name, meta in metadata.items()
        if "." in name and name.split(".", 1)[0] == "backbone"
        and hasattr(meta, "size")
    }
    extra = sorted(set(saved) - set(state))
    missing = sorted(set(state) - set(saved))
    mismatched = [
        (name, tuple(saved[name].size), tuple(state[name].shape))
        for name in sorted(set(saved) & set(state))
        if tuple(saved[name].size) != tuple(state[name].shape)
    ]
    if not (extra or missing or mismatched):
        return
    lines = [f"checkpoint at {checkpoint_dir} does not match this model:"]
    if extra:
        lines.append(
            f"  {len(extra)} tensor(s) in the checkpoint the model has no slot "
            f"for, e.g. {extra[:3]}"
        )
    if missing:
        lines.append(
            f"  {len(missing)} tensor(s) the model needs and the checkpoint "
            f"lacks, e.g. {missing[:3]}"
        )
    for name, saved_shape, model_shape in mismatched[:3]:
        lines.append(f"  {name}: checkpoint {saved_shape}, model {model_shape}")
    lines.append("  use the run config that created this checkpoint")
    raise ValueError("\n".join(lines))


def has_ema(checkpoint_dir: str) -> bool:
    """Does this checkpoint carry an EMA shadow?"""
    metadata = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
    return any(name.startswith("ema.shadow.") for name in metadata)


def restore_model(
    model: ModelT,
    checkpoint: str,
    step: str | int = "last",
    device: torch.device | str = "cuda",
    *,
    weights: str = "raw",
) -> tuple[ModelT, str]:
    """Resolve, geometry-check, load and place a DCP checkpoint.

    `weights="ema"` reads the averaged copy (`ema.shadow.<fqn>`, the trainer
    stores it under the model's own state-dict names) instead of the live
    parameters; buffers, which the shadow does not average, come from the live
    side. Returns the fp32 model in eval mode, and the resolved step folder.
    """
    if weights not in ("raw", "ema"):
        raise ValueError(f"weights must be 'raw' or 'ema', got {weights!r}")
    resolved = resolve_step(os.path.expanduser(checkpoint), step)
    state = model.state_dict()
    check_checkpoint_geometry(resolved, state)
    if weights == "ema":
        if not has_ema(resolved):
            raise ValueError(
                f"{resolved} has no EMA shadow (was the run trained with "
                "[ema] enable = true?); use weights='raw'"
            )
        params = {name for name, _ in model.named_parameters()}
        buffers = {k: v for k, v in state.items() if k not in params}
        if buffers:
            dcp.load(buffers, checkpoint_id=resolved)
        shadow = {k: v for k, v in state.items() if k in params}
        dcp.load({"ema": {"shadow": shadow}}, checkpoint_id=resolved)
    else:
        dcp.load(state, checkpoint_id=resolved)
    model.load_state_dict(state)
    return model.to(device=device, dtype=torch.float32).eval(), resolved
