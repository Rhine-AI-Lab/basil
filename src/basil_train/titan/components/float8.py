# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# The FP8 option: `--model.converters quantize.linear.float8`, configured by
# `[quantize.linear.float8]`. Needs the `fp8` extra (torchao). Based on
# TorchTitan's dense-linear float8 converter.

from functools import partial

import torch
import torch._inductor.config
import torch.nn as nn

from basil_train.titan.config import JobConfig
from basil_train.titan.config.job_config import Float8Linear
from basil_train.titan.distributed import ParallelDims
from basil_train.titan.protocols.model_converter import ModelConverter, register_model_converter
from basil_train.titan.tools.logging import logger
from basil_train.titan.tools.utils import has_cuda_capability

AUTO_FILTER_SMALL_KN_FLAG = "auto_filter_small_kn"


def module_filter_fn(mod: nn.Module, fqn: str, filter_fqns: list[str]) -> bool:
    """Convert only nn.Linear with both dims divisible by 16 (float8 tensor
    core requirement) whose fqn matches none of `filter_fqns`."""
    if not isinstance(mod, nn.Linear):
        return False
    dims_multiples_of_16 = (
        mod.weight.shape[0] % 16 == 0 and mod.weight.shape[1] % 16 == 0
    )
    is_filtered_fqn = any(filter_fqn in fqn for filter_fqn in filter_fqns)
    return dims_multiples_of_16 and not is_filtered_fqn


class Float8LinearConverter(ModelConverter):
    enabled: bool = False

    def __init__(self, job_config: JobConfig, parallel_dims: ParallelDims):
        float8_config: Float8Linear = job_config.quantize.linear.float8
        compile_config = job_config.compile
        model_compile_enabled = (
            compile_config.enable and "model" in compile_config.components
        )
        if not (
            has_cuda_capability(8, 9)
            or (float8_config.emulate and not model_compile_enabled)
        ):
            raise ValueError(
                "Failed to swap to Float8Linear because float8 is only supported on SM89 or later."
                "To enable testing on older hardware, set `float8.emulate` to True in eager mode.",
            )
        try:
            from torchao.float8 import Float8LinearConfig as TorchAOFloat8LinearConfig
        except ImportError as e:
            raise ImportError(
                "torchao is not installed; install the `fp8` extra to use float8 linear layers."
            ) from e

        self.filter_fqns = float8_config.filter_fqns
        self.filter_fn = self._init_filter_fn(float8_config)

        if float8_config.recipe_name is not None:
            assert not float8_config.enable_fsdp_float8_all_gather, (
                "using `float8_config.enable_fsdp_float8_all_gather` together "
                "with `float8_config.recipe_name` is not supported"
            )
            self.config = TorchAOFloat8LinearConfig.from_recipe_name(
                float8_config.recipe_name
            )
            self.precompute_scale = False
            logger.info(
                f"Float8 training active with recipe {float8_config.recipe_name}"
            )
            # short-term solution for https://github.com/pytorch/pytorch/issues/150859
            if float8_config.recipe_name == "rowwise":
                torch._inductor.config.emulate_precision_casts = True
        else:
            enable_fsdp_float8_all_gather = (
                parallel_dims.dp_shard_enabled
                and float8_config.enable_fsdp_float8_all_gather
            )
            self.config = TorchAOFloat8LinearConfig(
                enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
                emulate=float8_config.emulate,
            )
            self.precompute_scale = (
                enable_fsdp_float8_all_gather
                and float8_config.precompute_float8_dynamic_scale_for_fsdp
            )
            logger.info("Float8 tensorwise scaled training active")
        self.enabled = True

    def _init_filter_fn(self, float8_config: Float8Linear):
        if AUTO_FILTER_SMALL_KN_FLAG in float8_config.filter_fqns:
            try:
                from torchao.float8 import _auto_filter_for_recipe

                recipe_name = float8_config.recipe_name or "tensorwise"
                filter_fqns = [
                    f for f in float8_config.filter_fqns if f != AUTO_FILTER_SMALL_KN_FLAG
                ]
                return _auto_filter_for_recipe(recipe_name, filter_fqns=filter_fqns)
            except ImportError:
                logger.warning(
                    "Using default module_filter_fn for float8 model conversion."
                )
        return partial(module_filter_fn, filter_fqns=float8_config.filter_fqns)

    def convert(self, model: nn.Module):
        """Swap qualifying nn.Linear for Float8Linear, in place."""
        if not self.enabled:
            return
        from torchao.float8 import convert_to_float8_training

        convert_to_float8_training(
            model, config=self.config, module_filter_fn=self.filter_fn
        )
        logger.info(
            "Swapped to Float8Linear layers with enable_fsdp_float8_all_gather="
            f"{self.config.enable_fsdp_float8_all_gather}"
        )

    def post_optimizer_hook(self, model: nn.Module | list[nn.Module]):
        if not self.enabled or not self.precompute_scale:
            return
        from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp

        models = [model] if isinstance(model, nn.Module) else model
        for m in models:
            precompute_float8_dynamic_scale_for_fsdp(m)


register_model_converter(Float8LinearConverter, "quantize.linear.float8")
