"""FSDP2 or DDP for the DiT, with activation checkpointing and compile.

Order: activation checkpointing, then `torch.compile(model.backbone,
dynamic=False)`, then `apply_fsdp` or `apply_ddp`. There is no TP/PP/CP plan:
`attn_qkv` is fused and `adaLN_modulation` is a compact conditioning
projection, so a tensor-parallel plan has to be designed, not copied.
"""

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule

from basil_train.titan.config import JobConfig, TORCH_DTYPE_MAP
from basil_train.titan.distributed import ParallelDims
from basil_train.titan.distributed.activation_checkpoint import apply_ac
from basil_train.titan.distributed.fsdp import apply_ddp, apply_fsdp
from basil_train.titan.tools.logging import logger


def _keep_looped_blocks_gathered(model: nn.Module) -> None:
    """Stop the looped blocks resharding between visits.

    A revisited block is correct either way: FSDP2 re-all-gathers on each
    forward call. With `reshard_after_forward` on, a block looped S times pays
    S all-gathers per step for parameters it is about to need again; turning
    it off costs holding one loop body's unsharded parameters for the forward.

    Read off the backbone rather than the config so this cannot disagree with
    the schedule the forward actually runs.
    """
    backbone = getattr(model, "backbone", None)
    backbone = getattr(backbone, "_orig_mod", backbone)
    loop_layers = getattr(backbone, "loop_layers", None)
    if not loop_layers:
        return
    kept = []
    for index in loop_layers:
        block = model.layers[str(index)]
        if isinstance(block, FSDPModule):
            block.set_reshard_after_forward(False)
            kept.append(index)
        else:
            logger.warning(
                f"looped block {index} is not an FSDPModule "
                f"({type(block).__name__}); it will reshard between visits"
            )
    if kept:
        logger.info(
            f"Looped blocks {kept} stay gathered across their up to "
            f"{backbone.train_max_loops} visits"
        )


def parallelize_duodit(
    model: nn.Module, parallel_dims: ParallelDims, job_config: JobConfig
) -> nn.Module:
    model_compile_enabled = (
        job_config.compile.enable and "model" in job_config.compile.components
    )
    if job_config.activation_checkpoint.mode != "none":
        apply_ac(
            model,
            job_config.activation_checkpoint,
            model_compile_enabled=model_compile_enabled,
            base_folder=job_config.job.dump_folder,
        )
    if model_compile_enabled:
        # The whole deterministic backbone; diffusion preprocessing, mask
        # construction and the fused loss stay outside the graph. dynamic=False
        # is safe because packing emits exactly one row width; one graph is
        # built per distinct loop count S.
        model.backbone = torch.compile(
            model.backbone, dynamic=False, backend=job_config.compile.backend
        )
        logger.info("Compiled the transformer backbone with torch.compile")

    if parallel_dims.fsdp_enabled:
        apply_fsdp(
            model,
            parallel_dims.world_mesh if parallel_dims.dp_replicate_enabled
            else parallel_dims.get_mesh("fsdp"),
            param_dtype=TORCH_DTYPE_MAP[job_config.training.mixed_precision_param],
            reduce_dtype=TORCH_DTYPE_MAP[job_config.training.mixed_precision_reduce],
            pp_enabled=False,
            cpu_offload=job_config.training.enable_cpu_offload,
            reshard_after_forward_policy=job_config.parallelism.fsdp_reshard_after_forward,
        )
        logger.info(
            "Applied HSDP to the model" if parallel_dims.dp_replicate_enabled
            else "Applied FSDP to the model"
        )
        _keep_looped_blocks_gathered(model)
    elif parallel_dims.dp_replicate_enabled:
        apply_ddp(
            model,
            parallel_dims.get_mesh("dp_replicate"),
            enable_compile=model_compile_enabled,
            bucket_cap_mb=job_config.parallelism.ddp_bucket_cap_mb,
            gradient_as_bucket_view=(
                job_config.parallelism.ddp_gradient_as_bucket_view
            ),
        )
    return model
