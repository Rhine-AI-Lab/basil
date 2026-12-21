# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from contextlib import AbstractContextManager

import torch
import torch.distributed._functional_collectives as funcol
import torch.nn as nn

from basil_train.titan.components.dataloader import build_dataloader
from basil_train.titan.components.loss import LossFunction
from basil_train.titan.components.metrics import MetricsProcessor
from basil_train.titan.config import JobConfig
from basil_train.titan.distributed import ParallelDims, utils as dist_utils
from basil_train.titan.tools import utils
from basil_train.titan.tools.logging import logger

# Arbitrary, fixed: validation draws the same noise at every run.
VALIDATION_SEED_OFFSET = 7_919


class Validator:
    """Held-out DUO ELBO on the mixture's validation split.

    Every run sees the same batches and the same noise -- timesteps,
    corruption, the loop's starting noise -- so the number moves only with the weights:
    the loader's stream is restored to its start before each run, and the
    forward runs under a forked RNG seeded from `debug.seed`. The training
    RNG is untouched.
    """

    def __init__(
        self,
        job_config: JobConfig,
        dp_world_size: int,
        dp_rank: int,
        tokenizer,
        parallel_dims: ParallelDims,
        loss_fn: LossFunction,
        maybe_enable_amp: AbstractContextManager[None],
        metrics_processor: MetricsProcessor,
    ):
        self.job_config = job_config
        self.parallel_dims = parallel_dims
        self.loss_fn = loss_fn
        self.maybe_enable_amp = maybe_enable_amp
        self.metrics_processor = metrics_processor
        self.dataloader = build_dataloader(
            job_config, tokenizer, dp_rank, dp_world_size, split="valid",
        )
        self._start = copy.deepcopy(self.dataloader.dataset.state_dict())
        # Other stages' splits ([[validation.extra]]): (spec, loader, start).
        self.extra = []
        for spec in job_config.validation.extra:
            loader = build_dataloader(
                job_config, tokenizer, dp_rank, dp_world_size, split="valid",
                tokenized_stage=spec.tokenized_stage,
            )
            self.extra.append(
                (spec, loader, copy.deepcopy(loader.dataset.state_dict()))
            )
        self._warned_no_loop = False
        self._warned_extrapolation = False
        if job_config.validation.steps == -1:
            logger.warning(
                "validation.steps = -1 runs the whole split; ranks with "
                "different split sizes then disagree and can hang."
            )

    def should_validate(self, step: int) -> bool:
        return step == 1 or step % self.job_config.validation.freq == 0

    @staticmethod
    def _backbone(model_parts: list[nn.Module]) -> nn.Module:
        """The backbone whose `inference_loops` fixes S in eval (unwrapped from
        torch.compile, whose wrapper would shadow the attribute)."""
        backbone = model_parts[0].backbone
        return getattr(backbone, "_orig_mod", backbone)

    def _pass(self, model_parts, dataloader, start, steps):
        """One pass over a fixed validation slice: the loader restored to its
        start and the noise reseeded, so repeated passes see identical data.

        Returns (mean loss, {source name: loss} or None). Per-source losses
        (`validation.per_source`, tokenized stages) are token-weighted means
        over each source's scored tokens, summed across ranks."""
        dataloader.dataset.load_state_dict(copy.deepcopy(start))
        names = (
            getattr(dataloader.dataset, "mixture_source_names", None)
            if self.job_config.validation.per_source else None
        )
        sums = counts = None
        device_type = utils.device_type
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        seed = self.job_config.debug.seed + VALIDATION_SEED_OFFSET + 1_000_033 * rank

        losses = []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            for num_steps, (input_dict, labels) in enumerate(dataloader):
                if steps != -1 and num_steps >= steps:
                    break
                self.metrics_processor.ntokens_since_last_log += labels.numel()
                sources = input_dict.pop("_sources", None)
                input_dict = {k: v.to(device_type) for k, v in input_dict.items()}
                labels = labels.to(device_type)
                inputs = input_dict.pop("input")
                with self.maybe_enable_amp:
                    predictions = model_parts[0](inputs, **input_dict)  # labels ride in the dict
                    loss = self.loss_fn(predictions, labels)
                losses.append(loss.detach())
                if names and sources is not None:
                    if sums is None:
                        sums = torch.zeros(len(names), dtype=torch.float64, device=loss.device)
                        counts = torch.zeros_like(sums)
                    valid = predictions["valid"]
                    index = sources.to(loss.device)[valid]
                    # The model's per-token values carry the loss-reduction
                    # weights; divided out, each is that token's own term.
                    per_token = (
                        predictions["per_token_loss"][valid].double()
                        / predictions["token_weights"].expand_as(valid)[valid].double()
                    )
                    sums.index_add_(0, index, per_token)
                    counts.index_add_(0, index, torch.ones_like(index, dtype=torch.float64))

        if not losses:
            raise RuntimeError("the validation split produced no batches")
        mesh = self.parallel_dims.get_optional_mesh("loss")
        loss = dist_utils.dist_mean(torch.stack(losses).mean(), mesh)
        if not names:
            return loss, None
        if sums is None:  # this rank's rows carried no source ids
            sums = torch.zeros(len(names), dtype=torch.float64, device=losses[0].device)
            counts = torch.zeros_like(sums)
        totals = torch.stack([sums, counts])
        if mesh is not None:
            totals = funcol.all_reduce(totals, reduceOp="sum", group=mesh)
        sums, counts = totals.tolist()
        return loss, {n: s / c for n, s, c in zip(names, sums, counts) if c > 0}

    def _loop_counts(self, backbone: nn.Module, loops) -> tuple[int, list[int]]:
        """(the default S, the extra S values to validate at)."""
        default = int(backbone.inference_loops)
        wanted = sorted({int(k) for k in loops})
        if getattr(backbone, "loop_layers", None) is None:
            if wanted and not self._warned_no_loop:
                logger.warning("validation loops are set but the model does not loop; ignored")
                self._warned_no_loop = True
            return default, []
        too_many = [k for k in wanted if k > backbone.train_max_loops]
        if too_many and not self._warned_extrapolation:
            logger.warning(
                f"validation loops {too_many} exceed loop.train_max_loops "
                f"({backbone.train_max_loops}): extrapolated depth"
            )
            self._warned_extrapolation = True
        return default, [k for k in wanted if k != default]

    def _evaluate(self, model_parts, dataloader, start, steps, loops):
        """(loss at the default S, {S: loss} incl. the default, {} without
        looping; per-source losses: {name: loss} at the default S, and
        {S: {name: loss}} matching the per-loop dict -- empty when off)."""
        backbone = self._backbone(model_parts)
        default, extra = self._loop_counts(backbone, loops)
        loss, sources = self._pass(model_parts, dataloader, start, steps)
        per_loop, sources_per_loop = {}, {}
        if getattr(backbone, "loop_layers", None) is not None:
            per_loop[default], sources_per_loop[default] = loss, sources
            try:
                for k in extra:
                    backbone.inference_loops = k
                    per_loop[k], sources_per_loop[k] = self._pass(
                        model_parts, dataloader, start, steps
                    )
            finally:
                backbone.inference_loops = default
        sources_per_loop = {k: v for k, v in sources_per_loop.items() if v}
        return loss, per_loop, sources or {}, sources_per_loop

    @staticmethod
    def _source_metrics(prefix, sources, sources_per_loop) -> dict[str, float]:
        """`<prefix>/source/<name>/loss` (default S) and `.../loss_loop_{k}`."""
        metrics = {f"{prefix}/source/{n}/loss": v for n, v in sources.items()}
        for k, by_name in sorted(sources_per_loop.items()):
            metrics.update(
                {f"{prefix}/source/{n}/loss_loop_{k}": v for n, v in by_name.items()}
            )
        return metrics

    @staticmethod
    def _source_line(label, sources) -> str:
        return f"{label}: " + "  ".join(f"{n}={v:.4f}" for n, v in sources.items())

    @torch.no_grad()
    def validate(self, model_parts: list[nn.Module], step: int) -> float:
        """The mean validation loss at the default loop count, reduced across
        ranks (so every rank can branch on it collectively).

        Also logged, never returned: the loss at each `validation.loops` count
        (`val/loss_loop_{k}`), and for each `[[validation.extra]]` set its loss
        (`val/<name>/total_loss`) and per-loop losses (`val/<name>/loss_loop_{k}`)."""
        for model in model_parts:
            model.eval()
        cfg = self.job_config.validation

        global_avg_loss, per_loop, sources, sources_per_loop = self._evaluate(
            model_parts, self.dataloader, self._start, cfg.steps, cfg.loops
        )
        metrics = {f"val/loss_loop_{k}": float(v) for k, v in sorted(per_loop.items())}
        metrics.update(self._source_metrics("val", sources, sources_per_loop))
        lines = []
        if per_loop:
            lines.append("loss loops: " + "  ".join(
                f"{k}={float(v):.4f}" for k, v in sorted(per_loop.items())))
        if sources:
            lines.append(self._source_line("sources", sources))
        for spec, loader, start in self.extra:
            steps = cfg.steps if spec.steps is None else spec.steps
            loops = cfg.loops if spec.loops is None else spec.loops
            loss, set_loops, set_sources, set_sources_loops = self._evaluate(
                model_parts, loader, start, steps, loops
            )
            metrics[f"val/{spec.name}/total_loss"] = float(loss)
            metrics.update(
                self._source_metrics(f"val/{spec.name}", set_sources, set_sources_loops)
            )
            metrics.update({
                f"val/{spec.name}/loss_loop_{k}": float(v)
                for k, v in sorted(set_loops.items())
            })
            lines.append(f"{spec.name}: {float(loss):.4f}" + (
                "  loops: " + "  ".join(f"{k}={float(v):.4f}" for k, v in sorted(set_loops.items()))
                if set_loops else ""))
            if set_sources:
                lines.append(self._source_line(f"{spec.name} sources", set_sources))

        self.metrics_processor.log_validation(
            loss=global_avg_loss, step=step, extra_metrics=metrics or None
        )
        for line in lines:
            logger.info(f"validate step: {step:2}  {line}")

        for model in model_parts:
            model.train()
        return global_avg_loss
