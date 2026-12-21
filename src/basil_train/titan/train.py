# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Based on TorchTitan's trainer, for the DuoDiT path: FSDP2/DDP, one model,
# one objective. What it adds: token-budgeted batch
# sizes, the nested token counters (padded / real / scored), the exact
# per-microbatch FLOP bill, per-source mixture counters, per-step RNG reseeding
# (global and loop count), EMA, validation on EMA weights, and stage handoff.

import copy
import dataclasses
import json
import os
import sys
import time
from datetime import timedelta
from typing import Any, Iterable

import torch
import torch.distributed.checkpoint.stateful
from torch.distributed.elastic.multiprocessing.errors import record

from basil_train.duo.packing import IGNORE_INDEX
from basil_train.titan.components.checkpoint import CheckpointManager, resolve_checkpoint_folder
from basil_train.titan.components.dataloader import (
    build_dataloader,
    build_tokenizer,
    DataloaderExhaustedError,
)
from basil_train.titan.components.ema import build_ema
from basil_train.titan.components.loss import rescale_accumulated_loss
from basil_train.titan.components.lr_scheduler import build_lr_schedulers
from basil_train.titan.components.metrics import build_metrics_processor
from basil_train.titan.components.optimizer import build_optimizers
from basil_train.titan.components.validate import Validator
from basil_train.titan.config import ConfigManager, JobConfig
from basil_train.titan.distributed import ParallelDims, utils as dist_utils
from basil_train.titan.models.duodit import build_duodit_loss, DuoDiT, duodit_args
from basil_train.titan.models.duodit.parallelize import parallelize_duodit
from basil_train.titan.protocols.model_converter import build_model_converters
from basil_train.titan.tools import utils
from basil_train.titan.tools.logging import init_logger, logger
from basil_train.titan.tools.profiling import maybe_enable_memory_snapshot, maybe_enable_profiling

# Per-step reseeding: seed + STEP_STRIDE * step (+ RANK_STRIDE * rank for the
# global generator). The loop-count generator gets no rank term: every rank
# must draw the same S, or FSDP's all-gathers mismatch and the step hangs.
STEP_STRIDE = 1_000_003
RANK_STRIDE = 1_000_033
LOOP_SEED_SALT = 0x5EED_100B


def batch_sizes_for_token_target(
    tokens_per_step: int, seq_len: int, batch_degree: int,
    max_local_batch_size: int,
) -> tuple[int, int, int]:
    """Return local/global sequence batches and accumulation, rounding up."""
    if min(tokens_per_step, seq_len, batch_degree, max_local_batch_size) <= 0:
        raise ValueError(
            "tokens_per_step, seq_len, batch_degree, and local_batch_size "
            "must be positive"
        )
    target_sequences = (tokens_per_step + seq_len - 1) // seq_len
    sequences_per_rank = (target_sequences + batch_degree - 1) // batch_degree
    accumulation_steps = (
        sequences_per_rank + max_local_batch_size - 1
    ) // max_local_batch_size
    # Once accumulation is known, shrink the microbatch to the smallest value
    # that still reaches the target. This avoids needless rounding overhead.
    local_batch_size = (
        sequences_per_rank + accumulation_steps - 1
    ) // accumulation_steps
    global_batch_size = local_batch_size * batch_degree * accumulation_steps
    return local_batch_size, global_batch_size, accumulation_steps


def loop_seed_for_step(seed: int, step: int) -> int:
    """The loop-count generator's seed for `step`: rank-free, step-exact."""
    return (seed ^ LOOP_SEED_SALT) + STEP_STRIDE * step


class Trainer(torch.distributed.checkpoint.stateful.Stateful):
    job_config: JobConfig
    parallel_dims: ParallelDims
    model_parts: list[torch.nn.Module]
    checkpointer: CheckpointManager
    validator: Validator | None

    # Three nested counts of the same stream: every position the loader
    # emitted, the subset carrying corpus tokens rather than packing padding,
    # and the subset the loss actually scored; plus the model FLOPs (fwd+bwd)
    # billed for them. These attributes are THIS RANK's counts since this
    # process started. The run's global totals are `counter_base` (restored
    # from the checkpoint) plus the sum of these over ranks; see
    # `_global_counters`.
    step: int
    ntokens_seen: int
    nreal_tokens_seen: int
    nloss_tokens_seen: int
    nflops_seen: int
    # Per source: selected draws, emitted documents, skipped rows, truncated
    # documents. Workers attach deltas to the packed rows they emit.
    mixture_counts: list[list[int]]
    counter_base: dict[str, Any]
    # `nreal_tokens_seen` summed across ranks. Held rather than recomputed on
    # demand because the sum is a collective: refreshed on the steps that
    # already reduce for metrics, and read every step by the checkpointer.
    global_nreal_tokens_seen: int
    best_val_loss: float
    best_val_step: int

    @record
    def __init__(self, job_config: JobConfig):
        self.job_config = job_config
        logger.info(f"Starting job: {job_config.job.description}")

        device_module, device_type = utils.device_module, utils.device_type
        torch.set_float32_matmul_precision(job_config.training.float32_matmul_precision)
        self.device = torch.device(f"{device_type}:{int(os.environ['LOCAL_RANK'])}")
        device_module.set_device(self.device)

        world_size = dist_utils.init_distributed(
            job_config.comm,
            enable_cpu_backend=job_config.training.enable_cpu_offload,
            base_folder=job_config.job.dump_folder,
        )
        self.parallel_dims = parallel_dims = ParallelDims(
            dp_replicate=job_config.parallelism.data_parallel_replicate_degree,
            dp_shard=job_config.parallelism.data_parallel_shard_degree,
            world_size=world_size,
        )
        if parallel_dims.dp_enabled:
            batch_mesh = parallel_dims.get_mesh("batch")
            batch_degree, batch_rank = batch_mesh.size(), batch_mesh.get_local_rank()
        else:
            batch_degree, batch_rank = 1, 0
        # How many ranks hold distinct rows.
        self.batch_degree = batch_degree
        self._check_stage_folders()
        job_config.maybe_log()

        if job_config.training.tokens_per_step is not None:
            local_batch_size, global_batch_size, accumulation_steps = (
                batch_sizes_for_token_target(
                    job_config.training.tokens_per_step,
                    job_config.training.seq_len,
                    batch_degree,
                    job_config.training.local_batch_size,
                )
            )
            job_config.training.local_batch_size = local_batch_size
            job_config.training.global_batch_size = global_batch_size
            logger.info(
                "Resolved token batch target: "
                f"{job_config.training.tokens_per_step:,} requested tokens -> "
                f"{global_batch_size:,} global sequences / "
                f"{local_batch_size:,} sequences per rank x "
                f"{accumulation_steps:,} accumulation steps -> "
                f"{global_batch_size * job_config.training.seq_len:,} tokens per optimizer step"
            )

        # take control of garbage collection to avoid stragglers
        self.gc_handler = utils.GarbageCollection(
            gc_freq=job_config.training.gc_freq, debug=job_config.training.gc_debug
        )
        dist_utils.set_determinism(parallel_dims, self.device, job_config.debug)

        self.tokenizer = build_tokenizer(job_config)
        self.dataloader = build_dataloader(
            job_config, self.tokenizer, batch_rank, batch_degree, split="train"
        )
        self.mixture_source_names = self.dataloader.dataset.mixture_source_names

        # build model (meta init)
        if job_config.model.flavor not in duodit_args:
            raise ValueError(
                f"unknown model.flavor {job_config.model.flavor!r}; "
                f"choose one of {sorted(duodit_args)}"
            )
        model_args = copy.deepcopy(duodit_args[job_config.model.flavor])
        model_args.update_from_config(
            job_config,
            vocab_size=self.tokenizer.vocab_size,
            pad_token_id=self.tokenizer.pad_id,
        )
        self.model_args = model_args
        logger.info(
            f"Building duodit {job_config.model.flavor} with "
            f"{json.dumps(dataclasses.asdict(model_args), indent=2, ensure_ascii=False)}"
        )
        with torch.device("meta"):
            model = DuoDiT(model_args)

        model_converters = build_model_converters(job_config, parallel_dims)
        model_converters.convert(model)

        self.metrics_processor = build_metrics_processor(job_config, parallel_dims)
        color = self.metrics_processor.color
        model_param_count, self.metrics_processor.num_flops_per_token = (
            model_args.get_nparams_and_flops(model, job_config.training.seq_len)
        )
        # Attention billed by the pairs each microbatch's mask admits.
        self.batch_flops = model_args.build_flops_counter(
            model, job_config.training.seq_len
        )
        logger.info(
            f"{color.blue}Model duodit {job_config.model.flavor} "
            f"{color.red}size: {model_param_count:,} total parameters{color.reset}"
        )

        if job_config.training.enable_cpu_offload:
            init_device, buffer_device = "cpu", device_type
        else:
            init_device, buffer_device = device_type, None

        # verify batch sizes
        global_batch_size = job_config.training.global_batch_size
        if global_batch_size < 0:
            global_batch_size = job_config.training.local_batch_size * batch_degree
        assert global_batch_size > 0
        assert (
            global_batch_size % (job_config.training.local_batch_size * batch_degree) == 0
        ), (
            f"global batch size must be multiple of local batch size times "
            f"data-parallel degree ({global_batch_size} "
            f"% ({job_config.training.local_batch_size} * {batch_degree}) != 0)"
        )
        self.gradient_accumulation_steps = global_batch_size // (
            job_config.training.local_batch_size * batch_degree
        )
        self.loss_fn = rescale_accumulated_loss(
            build_duodit_loss(job_config), self.gradient_accumulation_steps
        )

        # parallelisms, then materialize and initialize
        model = parallelize_duodit(model, parallel_dims, job_config)
        model.to_empty(device=init_device)
        with torch.no_grad():
            model.init_weights(buffer_device=buffer_device)
        model.train()
        self.model_parts = [model]

        device_memory_monitor = self.metrics_processor.device_memory_monitor
        logger.info(
            f"Peak FLOPS used for computing MFU: "
            f"{utils.get_peak_flops(device_memory_monitor.device_name):.3e}"
        )
        device_mem_stats = device_memory_monitor.get_peak_stats()
        logger.info(
            f"{device_type.upper()} memory usage for model: "
            f"{device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({device_mem_stats.max_reserved_pct:.2f}%)"
        )

        self.optimizers = build_optimizers(self.model_parts, job_config.optimizer)
        self.lr_schedulers = build_lr_schedulers(
            self.optimizers, job_config.lr_scheduler, job_config.training.steps
        )
        # Built before the checkpointer so its shadow is registered as state
        # from step 0; see titan/components/ema.py on why it is eager.
        self.ema = build_ema(
            self.model_parts, job_config.ema, job_config.lr_scheduler.warmup_steps
        )
        # e.g. float8 dynamic scales for all parameters at once under FSDP2
        self.optimizers.register_step_post_hook(
            lambda *args, **kwargs: model_converters.post_optimizer_hook(
                self.model_parts
            )
        )

        # Trainer states saved in checkpoints; initialized before loading.
        self.step = 0
        self.ntokens_seen = 0
        self.nreal_tokens_seen = 0
        self.nloss_tokens_seen = 0
        self.nflops_seen = 0
        self.mixture_counts = [[0, 0, 0, 0] for _ in self.mixture_source_names]
        self.counter_base = {
            "ntokens_seen": 0,
            "nreal_tokens_seen": 0,
            "nloss_tokens_seen": 0,
            "nflops_seen": 0,
            "mixture_counts": [[0, 0, 0, 0] for _ in self.mixture_source_names],
        }
        self.global_nreal_tokens_seen = 0
        self.best_val_loss = float("inf")
        self.best_val_step = -1

        states = {"train_state": self}
        if self.ema is not None:
            states["ema"] = self.ema
        self.checkpointer = CheckpointManager(
            dataloader=self.dataloader,
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            states=states,
            checkpoint_config=job_config.checkpoint,
            base_folder=job_config.job.dump_folder,
        )
        self.maybe_enable_amp = dist_utils.maybe_enable_amp(
            parallel_dims, job_config.training.mixed_precision_param, device_type
        )

        self.validator = None
        if job_config.validation.enable:
            self.validator = Validator(
                job_config=job_config,
                dp_world_size=batch_degree,
                dp_rank=batch_rank,
                tokenizer=self.tokenizer,
                parallel_dims=parallel_dims,
                loss_fn=self.loss_fn,
                maybe_enable_amp=self.maybe_enable_amp,
                metrics_processor=self.metrics_processor,
            )

        logger.info(
            "Trainer is initialized with "
            f"local batch size {job_config.training.local_batch_size}, "
            f"global batch size {global_batch_size}, "
            f"gradient accumulation steps {self.gradient_accumulation_steps}, "
            f"sequence length {job_config.training.seq_len}, "
            f"total steps {job_config.training.steps} "
            f"(warmup {job_config.lr_scheduler.warmup_steps})"
        )

    def _check_stage_folders(self) -> None:
        """A stage must write somewhere other than where it initializes from:
        the trainer resumes from its own folder first, so sharing it would
        resume the previous stage instead of starting this one."""
        cfg = self.job_config
        if not cfg.stage.init_from:
            return
        own = os.path.realpath(
            resolve_checkpoint_folder(cfg.checkpoint.folder, cfg.job.dump_folder)
        )
        source = os.path.realpath(os.path.dirname(cfg.stage.init_from.rstrip("/")))
        if own == source:
            raise ValueError(
                f"checkpoint.folder ({own}) is the folder stage.init_from points "
                "into; give this stage its own checkpoint folder"
            )

    def _sum_over_batch(self, counts: list[int]) -> list[int]:
        """Sum per-rank counters over the ranks holding distinct rows, in one
        collective. A device sync -- call it on a step that syncs anyway."""
        if not self.parallel_dims.dp_enabled:
            return list(counts)
        # Reduced as two 31-bit limbs per counter, exact at any size: a single
        # int64 overflows once one rank's FLOP count passes 2**63 (~9.2e18,
        # about step 3,500 of a 1B run on 8 GPUs).
        if any(v < 0 for v in counts):
            raise ValueError(f"counters must be non-negative, got {counts}")
        mask = (1 << 31) - 1
        limbs = [v & mask for v in counts] + [v >> 31 for v in counts]
        tensor = torch.tensor(limbs, dtype=torch.int64, device=self.device)
        torch.distributed.all_reduce(
            tensor, group=self.parallel_dims.get_mesh("batch").get_group()
        )
        summed = [int(v) for v in tensor.tolist()]
        n = len(counts)
        return [(summed[n + i] << 31) + summed[i] for i in range(n)]

    @property
    def global_ntokens_seen(self) -> int:
        """Tokens seen across all ranks, padding included.

        Derived rather than reduced: every rank gets the same fixed shape, so
        the local count times the batch degree is exact, and being
        collective-free it is safe to branch on.
        """
        return self.counter_base["ntokens_seen"] + self.ntokens_seen * self.batch_degree

    def _global_counters(self) -> dict[str, Any]:
        """The run's totals: the restored base plus every rank's local counts.

        Collective. These are what a checkpoint stores. Storing the
        per-rank counts under one replicated DCP key, which DCP de-duplicates:
        one rank's count was saved and every rank resumed with it, so after a
        multi-GPU resume the content-dependent totals (real and scored
        tokens, FLOPs, per-source counts) were wrong by the ranks' difference.
        """
        n_sources = len(self.mixture_counts)
        local = [self.nreal_tokens_seen, self.nloss_tokens_seen, self.nflops_seen]
        local += [v for counts in self.mixture_counts for v in counts]
        summed = self._sum_over_batch(local)
        base = self.counter_base
        mixture = [
            [base["mixture_counts"][i][j] + summed[3 + 4 * i + j] for j in range(4)]
            for i in range(n_sources)
        ]
        return {
            "ntokens_seen": self.global_ntokens_seen,
            "nreal_tokens_seen": base["nreal_tokens_seen"] + summed[0],
            "nloss_tokens_seen": base["nloss_tokens_seen"] + summed[1],
            "nflops_seen": base["nflops_seen"] + summed[2],
            "mixture_counts": mixture,
        }

    @staticmethod
    def _scored_positions(input_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        """Positions the DUO loss scores: mirrors `DuoDiT.diffusion_valid`."""
        mask = input_dict.get("diffusion_mask")
        if mask is None:
            return input_dict["labels"] != IGNORE_INDEX
        return mask.bool()

    def batch_generator(
        self, data_iterable: Iterable[tuple[dict[str, torch.Tensor], torch.Tensor]]
    ) -> Iterable[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        """Count the batch on the CPU, then move it to the device."""
        device_type = utils.device_type
        data_iterator = iter(data_iterable)

        while True:
            data_load_start = time.perf_counter()
            try:
                batch = next(data_iterator)
            except StopIteration as ex:
                # If data runs out during gradient accumulation, that
                # entire step will not be executed.
                raise DataloaderExhaustedError() from ex
            input_dict, labels = batch
            mixture_counts = input_dict.pop("_mixture_counts", None)
            if mixture_counts is not None:
                for total, delta in zip(
                    self.mixture_counts, mixture_counts.sum(dim=0).tolist(), strict=True
                ):
                    for index, value in enumerate(delta):
                        total[index] += int(value)
            ntokens_batch = labels.numel()
            self.ntokens_seen += ntokens_batch
            # Counted here, before the move below, so neither forces a device
            # sync. `real` drops the pad the packer inserts (block alignment
            # and row tails); `loss` is what the objective scores, which does
            # not nest inside `real`: alignment pad is a pad token that the
            # diffusion objective still denoises.
            self.nreal_tokens_seen += int(
                (input_dict["input"] != self.model_args.pad_token_id).sum()
            )
            input_dict["labels"] = labels
            self.nloss_tokens_seen += int(self._scored_positions(input_dict).sum())
            # This microbatch's model FLOPs, attention billed by the pairs its
            # mask admits, from the CPU `doc_ids`. MFU is computed from this.
            nflops_batch = self.batch_flops(input_dict["doc_ids"])
            self.nflops_seen += nflops_batch
            self.metrics_processor.nflops_since_last_log += nflops_batch
            self.metrics_processor.ntokens_since_last_log += ntokens_batch
            self.metrics_processor.data_loading_times.append(
                time.perf_counter() - data_load_start
            )
            input_dict = {k: v.to(device_type) for k, v in input_dict.items()}
            yield input_dict, input_dict["labels"]

    def forward_backward_step(
        self, input_dict: dict[str, torch.Tensor], labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.model_parts[0]
        inputs = input_dict["input"]
        extra_inputs = {k: v for k, v in input_dict.items() if k != "input"}
        pred = model(inputs, **extra_inputs)
        loss = self.loss_fn(pred, labels)
        diffusion_loss = pred["diffusion_loss"]
        # free pred before backward to avoid peaking memory
        del pred
        loss.backward()
        return loss, diffusion_loss

    def _reseed_rng_for_step(self) -> None:
        """Make this step's draws a pure function of (seed, step, rank).

        Diffusion timesteps and corruption come off torch's global generator,
        otherwise seeded once at startup, so a resumed run would replay the
        same data under different noise. The rank term splits the stream per
        rank, so a global batch samples distinct t on every rank.

        The loop count S comes from the backbone's private CPU generator,
        reseeded here from (seed, step) with NO rank term -- every rank must
        draw the same S. Without this, `_loop_rng` (not checkpointed) would
        restart its sequence on every resume.
        """
        seed = self.job_config.debug.seed
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        torch.manual_seed(
            (seed + STEP_STRIDE * self.step + RANK_STRIDE * rank) % 2**63
        )
        self.model_parts[0].reseed_loops(loop_seed_for_step(seed, self.step) % 2**63)

    def train_step(
        self, data_iterator: Iterable[tuple[dict[str, torch.Tensor], torch.Tensor]]
    ):
        if self.job_config.debug.reseed_rng_each_step:
            self._reseed_rng_for_step()
        self.optimizers.zero_grad()
        # Save the current step learning rate for logging
        lr = self.lr_schedulers.schedulers[0].get_last_lr()[0]
        parallel_dims = self.parallel_dims
        model = self.model_parts[0]

        accumulated_losses = []
        diffusion_losses = []
        # One AMP region lets DDP reuse autocast's cached BF16 views of its
        # FP32 replicated weights throughout the accumulation window. Under
        # FSDP this is a nullcontext because its mixed-precision policy casts
        # parameters while gathering them.
        with self.maybe_enable_amp:
            for microbatch in range(self.gradient_accumulation_steps):
                # FSDP2 and composable DDP otherwise communicate gradients after
                # every backward. During accumulation, keep gradients local for
                # all but the final microbatch; that final backward reduces the
                # complete accumulated gradient. FSDPModule applies this setting
                # recursively to its fully-sharded children.
                if parallel_dims.dp_enabled:
                    model.set_requires_gradient_sync(
                        microbatch == self.gradient_accumulation_steps - 1
                    )
                input_dict, labels = next(data_iterator)
                loss, diffusion_loss = self.forward_backward_step(input_dict, labels)
                accumulated_losses.append(loss.detach())
                diffusion_losses.append(diffusion_loss)

        grad_norm = dist_utils.clip_grad_norm_(
            [p for m in self.model_parts for p in m.parameters()],
            self.job_config.training.max_norm,
            foreach=True,
        )
        self.checkpointer.maybe_wait_for_staging()
        # TITAN_OPTIM_TIMING=1: time the optimizer step (and Muon's
        # Newton-Schulz share of it) on logging steps only, so the device
        # syncs it needs touch one step in `log_freq`.
        time_optim = (
            os.environ.get("TITAN_OPTIM_TIMING") == "1"
            and self.metrics_processor.should_log(self.step)
        )
        if time_optim:
            for optimizer in self.optimizers:
                if hasattr(optimizer, "timing"):
                    optimizer.timing = True
            torch.cuda.synchronize()
            optim_start = time.perf_counter()
        self.optimizers.step()
        if time_optim:
            torch.cuda.synchronize()
            optim_ms = (time.perf_counter() - optim_start) * 1e3
            ns_ms = sum(getattr(o, "last_ns_ms", 0.0) for o in self.optimizers)
            for optimizer in self.optimizers:
                if hasattr(optimizer, "timing"):
                    optimizer.timing = False
            logger.info(
                f"step {self.step}: optimizer step {optim_ms:.1f} ms "
                f"(Muon Newton-Schulz {ns_ms:.1f} ms)"
            )
        self.lr_schedulers.step()
        if self.ema is not None:
            self.ema.update(self.step)

        if not self.metrics_processor.should_log(self.step):
            return

        # The objective summed over accumulation microbatches (each already
        # divided by their count), so a mean over microbatches.
        loss = torch.sum(torch.stack(accumulated_losses))
        diffusion_loss = torch.stack(diffusion_losses).mean()
        loss_mesh = parallel_dims.get_optional_mesh("loss")
        global_avg_loss = dist_utils.dist_mean(loss, loss_mesh)
        global_max_loss = dist_utils.dist_max(loss, loss_mesh)
        global_diffusion_loss = dist_utils.dist_mean(diffusion_loss, loss_mesh)
        totals = self._global_counters()
        global_ntokens_seen = totals["ntokens_seen"]
        global_nreal_tokens_seen = totals["nreal_tokens_seen"]
        global_nloss_tokens_seen = totals["nloss_tokens_seen"]
        # Republished for the checkpointer, which needs a real-token total that
        # every rank agrees on and cannot reduce one itself without adding a
        # device sync to every step.
        self.global_nreal_tokens_seen = global_nreal_tokens_seen

        extra_metrics = {
            "n_tokens_seen": global_ntokens_seen,
            "n_real_tokens_seen": global_nreal_tokens_seen,
            "n_loss_tokens_seen": global_nloss_tokens_seen,
            # Padding: block alignment plus the tail of a short row.
            "n_pad_tokens_seen": global_ntokens_seen - global_nreal_tokens_seen,
            "real_token_frac": (
                global_nreal_tokens_seen / global_ntokens_seen
                if global_ntokens_seen
                else 0.0
            ),
            # Cumulative model FLOPs (fwd+bwd). Logged as a float: past ~9e15
            # this no longer fits a float32, and W&B/TensorBoard store float64.
            "n_flops_seen": float(totals["nflops_seen"]),
            "lr": lr,
            "train/total_loss": global_avg_loss,
            "train/diffusion_loss": global_diffusion_loss,
        }
        global_mixture_counts = totals["mixture_counts"]
        total_emitted = sum(values[1] for values in global_mixture_counts)
        for source_name, (selected, emitted, skipped, truncated) in zip(
            self.mixture_source_names, global_mixture_counts, strict=True
        ):
            prefix = f"data/{source_name}"
            extra_metrics[f"{prefix}/selected_rows"] = selected
            extra_metrics[f"{prefix}/emitted_rows"] = emitted
            extra_metrics[f"{prefix}/skipped_rows"] = skipped
            extra_metrics[f"{prefix}/truncated_rows"] = truncated
            extra_metrics[f"{prefix}/emitted_fraction"] = (
                emitted / total_emitted if total_emitted else 0.0
            )
        # `loops`: S of the last microbatch. Must vary over 1..max, or dynamo
        # has traced the draw.
        extra_metrics.update(self.model_parts[0].get_aux_metrics())

        self.metrics_processor.log(
            self.step,
            global_avg_loss,
            global_max_loss,
            grad_norm.item(),
            extra_metrics=extra_metrics,
        )

    @record
    def train(self):
        job_config = self.job_config
        self.checkpointer.load(step=job_config.checkpoint.load_step)
        # On a stage handoff (weights only) or any checkpoint without an EMA
        # state, start the shadow from the just-loaded weights.
        if self.ema is not None:
            self.ema.initialize_from_model_if_missing()
        # Seed the published total from what was just loaded, so the first
        # metrics step of a resumed run does not look like a jump.
        self.global_nreal_tokens_seen = self._global_counters()["nreal_tokens_seen"]
        logger.info(f"Training starts at step {self.step + 1}")

        with (
            maybe_enable_profiling(
                job_config.profiling,
                global_step=self.step,
                base_folder=job_config.job.dump_folder,
            ) as torch_profiler,
            maybe_enable_memory_snapshot(
                job_config.profiling,
                global_step=self.step,
                base_folder=job_config.job.dump_folder,
            ) as memory_profiler,
        ):
            data_iterator = self.batch_generator(self.dataloader)
            while self.step < job_config.training.steps:
                self.step += 1
                self.gc_handler.run(self.step)
                try:
                    self.train_step(data_iterator)
                except DataloaderExhaustedError:
                    logger.warning("Ran out of data; last step was canceled.")
                    break

                self.checkpointer.save(
                    self.step,
                    last_step=(self.step == job_config.training.steps),
                    tokens_seen=self.global_nreal_tokens_seen,
                )

                if self.validator is not None and self.validator.should_validate(
                    self.step
                ):
                    with self.loss_fn.no_rescale():
                        # Validate the averaged weights when EMA is on: they are
                        # what gets reported and exported, so
                        # `save_best_validation` selects on them too.
                        if self.ema is None:
                            val_loss = self.validator.validate(self.model_parts, self.step)
                        else:
                            with self.ema.as_weights():
                                val_loss = self.validator.validate(
                                    self.model_parts, self.step
                                )
                    # Already reduced across ranks, so every rank takes this
                    # branch together and the save inside stays collective.
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.best_val_step = self.step
                        self.checkpointer.save_best_checkpoint(self.step)

                if torch_profiler:
                    torch_profiler.step()
                if memory_profiler:
                    memory_profiler.step()

                # reduce timeout after first train step for faster signal
                # (assuming lazy init and compilation are finished)
                if self.step == 1:
                    dist_utils.set_pg_timeouts(
                        timeout=timedelta(seconds=job_config.comm.train_timeout_seconds),
                        parallel_dims=self.parallel_dims,
                    )

        if torch.distributed.get_rank() == 0:
            logger.info("Sleeping 2 seconds for other ranks to complete")
            time.sleep(2)
        logger.info("Training completed")

    def state_dict(self) -> dict[str, Any]:
        # Global totals (a collective; DCP calls this on every rank), so the
        # replicated key holds the same value on every rank.
        sd = {
            "step": self.step,
            **self._global_counters(),
            "best_val_loss": self.best_val_loss,
            "best_val_step": self.best_val_step,
            # Keep the DCP schema stable before W&B has initialized: DCP loads
            # only keys the destination declares.
            "wandb_run_id": "",
        }
        # Only rank 0 knows the run id, and this key is replicated across
        # ranks: DCP's dedup hands duplicates to whichever rank has the least
        # to write, which is never rank 0. Broadcast so every rank writes the
        # same string and the dedup choice cannot matter.
        wandb_run_id = self.metrics_processor.wandb_run_id()
        if torch.distributed.is_initialized():
            id_holder = [wandb_run_id]
            torch.distributed.broadcast_object_list(id_holder, src=0)
            wandb_run_id = id_holder[0]
        if wandb_run_id:
            sd["wandb_run_id"] = wandb_run_id
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]):
        self.step = state_dict["step"]
        # The checkpoint holds global totals; they become the base, and this
        # process's per-rank counts start again from zero on top of them. That
        # is exact at any data-parallel degree, so a world-size change needs
        # no rescaling.
        mixture_counts = state_dict["mixture_counts"]
        if len(mixture_counts) != len(self.mixture_counts):
            if "dataloader" not in self.job_config.checkpoint.exclude_from_loading:
                raise ValueError("Checkpoint has a different dataset mixture")
            # A deliberate switch to new data (the dataloader state is excluded):
            # the step and token totals carry on, the per-source counts restart.
            logger.info("Checkpoint has a different dataset mixture; dataloader state "
                        "excluded, so the per-source counts restart from zero")
            mixture_counts = [[0, 0, 0, 0] for _ in self.mixture_counts]
        self.counter_base = {
            "ntokens_seen": int(state_dict["ntokens_seen"]),
            "nreal_tokens_seen": int(state_dict["nreal_tokens_seen"]),
            "nloss_tokens_seen": int(state_dict["nloss_tokens_seen"]),
            "nflops_seen": int(state_dict["nflops_seen"]),
            "mixture_counts": [
                [int(v) for v in values] for values in mixture_counts
            ],
        }
        self.ntokens_seen = self.nreal_tokens_seen = 0
        self.nloss_tokens_seen = self.nflops_seen = 0
        self.mixture_counts = [[0, 0, 0, 0] for _ in self.mixture_counts]
        self.best_val_loss = state_dict["best_val_loss"]
        self.best_val_step = state_dict["best_val_step"]
        # Keep logging into the checkpoint's wandb run unless told not to.
        run_id = state_dict.get("wandb_run_id")
        if run_id and self.job_config.metrics.wandb_resume:
            self.metrics_processor.attach_wandb_run(run_id)
        elif run_id:
            logger.info(f"Not resuming WandB run {run_id}: starting a new run")

    def close(self) -> None:
        if getattr(self, "checkpointer", None) is not None:
            self.checkpointer.close()
        if getattr(self, "metrics_processor", None) is not None:
            self.metrics_processor.logger.close()


def main(args: list[str] | None = None) -> None:
    init_logger()
    config = ConfigManager().parse_args(sys.argv[1:] if args is None else args)
    trainer: Trainer | None = None
    try:
        trainer = Trainer(config)
        trainer.train()
    except Exception:
        if trainer:
            trainer.close()
        raise
    else:
        trainer.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        logger.info("Process group destroyed")


if __name__ == "__main__":
    main()
