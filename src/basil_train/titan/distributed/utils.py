# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import os
from collections.abc import Iterable
from datetime import timedelta

import torch
import torch.distributed._functional_collectives as funcol
import torch.distributed.distributed_c10d as c10d
import torch.distributed.tensor._random
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from basil_train.titan.config import Comm as CommConfig, Debug as DebugConfig, TORCH_DTYPE_MAP
from basil_train.titan.distributed.parallel_dims import ParallelDims
from basil_train.titan.tools.logging import logger
from basil_train.titan.tools.utils import device_module, device_type


def _dist_reduce(x: torch.Tensor, reduceOp: str, mesh: DeviceMesh | None) -> float:
    """Reduce a one-element tensor over `mesh` (None: no reduction) to a float."""
    if isinstance(x, DTensor):
        # functional collectives do not support DTensor inputs
        x = x.full_tensor()
    if mesh is None:
        return x.item()
    assert x.numel() == 1  # required by `.item()`
    return funcol.all_reduce(x, reduceOp=reduceOp, group=mesh).item()


def dist_max(x: torch.Tensor, mesh: DeviceMesh | None = None) -> float:
    return _dist_reduce(x, reduceOp=c10d.ReduceOp.MAX.name, mesh=mesh)


def dist_sum(x: torch.Tensor, mesh: DeviceMesh | None = None) -> float:
    return _dist_reduce(x, reduceOp=c10d.ReduceOp.SUM.name, mesh=mesh)


def dist_mean(x: torch.Tensor, mesh: DeviceMesh | None = None) -> float:
    return _dist_reduce(x, reduceOp=c10d.ReduceOp.AVG.name, mesh=mesh)


def set_determinism(
    parallel_dims: ParallelDims, device: torch.device, debug_config: DebugConfig
) -> None:
    """One seed on every rank (DTensor RNG included), and optionally
    deterministic kernels. Per-rank noise comes from `reseed_rng_each_step`."""
    if debug_config.deterministic:
        logger.info("Deterministic algorithm enabled (expect perf degradation).")
        torch.use_deterministic_algorithms(
            True, warn_only=debug_config.deterministic_warn_only
        )
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # env var for deterministic CuBLAS
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    seed = debug_config.seed
    torch.manual_seed(seed)
    # PYTHONHASHSEED can be a decimal number in the range [0, 2**32 - 1]
    os.environ["PYTHONHASHSEED"] = str(seed % 2**32)
    if parallel_dims.world_size > 1:
        torch.distributed.tensor._random.manual_seed(seed, parallel_dims.world_mesh)


def maybe_enable_amp(
    parallel_dims: ParallelDims, mixed_precision_param: str, device_type: str
) -> contextlib.AbstractContextManager[None]:
    if parallel_dims.fsdp_enabled:
        # FSDP handles mixed precision internally
        logger.info("Mixed precision training is handled by fully_shard")
        return contextlib.nullcontext()
    # DDP or single-device training
    logger.info("Mixed precision training is handled by AMP")
    return torch.autocast(device_type, dtype=TORCH_DTYPE_MAP[mixed_precision_param])


def init_distributed(
    comm_config: CommConfig, enable_cpu_backend: bool = False, base_folder: str = ""
) -> int:
    def _warn_overwrite_env(env, val):
        if env in os.environ:
            logger.warning(
                f"ENV[{env}] = {os.environ[env]} will be overridden to {val} based on job config"
            )
        os.environ[env] = val

    def _get_distributed_backend(enable_cpu_backend):
        backend = "nccl"
        if device_type in torch.distributed.Backend.default_device_backend_map:
            backend = torch.distributed.Backend.default_device_backend_map.get(
                device_type
            )
        if enable_cpu_backend:
            backend = f"{device_type}:{backend},cpu:gloo"
        return backend

    # FlightRecorder is incompatible with =1 mode where watchdog aborts work, must use =3 (skipcleanup)
    # to get flight recorder dumps. See https://github.com/pytorch/pytorch/issues/121055
    _warn_overwrite_env("TORCH_NCCL_ASYNC_ERROR_HANDLING", "3")
    _warn_overwrite_env("TORCH_FR_BUFFER_SIZE", str(comm_config.trace_buf_size))
    if comm_config.trace_buf_size > 0:
        _warn_overwrite_env("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
        dump_dir = os.path.join(base_folder, comm_config.save_traces_folder)
        os.makedirs(dump_dir, exist_ok=True)
        _warn_overwrite_env(
            "TORCH_FR_DUMP_TEMP_FILE",
            f"{dump_dir}/{comm_config.save_traces_file_prefix}",
        )

    torch.distributed.init_process_group(
        backend=_get_distributed_backend(enable_cpu_backend),
        timeout=timedelta(seconds=comm_config.init_timeout_seconds),
    )
    return torch.distributed.get_world_size()


def set_pg_timeouts(timeout: timedelta, parallel_dims: ParallelDims):
    """Set the timeout of every process group, after a barrier so no rank
    issues collectives under the new, shorter timeout while another is still
    initializing under the old one."""
    logger.info(
        f"Synchronizing and adjusting timeout for all ProcessGroups to {timeout}"
    )
    torch.distributed.barrier(device_ids=[device_module.current_device()])
    device_module.synchronize()
    groups: list[torch.distributed.ProcessGroup | None] = [
        mesh.get_group()
        for mesh in parallel_dims.get_all_one_dimensional_meshes().values()
    ] + [None]
    for group in groups:
        torch.distributed.distributed_c10d._set_pg_timeout(timeout, group)


@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
) -> torch.Tensor:
    """Clip the global gradient norm; returns it as a plain (reduced) tensor."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        parameters = list(parameters)
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = torch.nn.utils.get_total_norm(
        grads, norm_type, error_if_nonfinite, foreach
    )
    if isinstance(total_norm, DTensor):
        # Under FSDP the norm is a partial DTensor; reduce it to the global one.
        total_norm = total_norm.full_tensor()
    torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm
