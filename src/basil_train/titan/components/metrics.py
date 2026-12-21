# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import time
from collections import namedtuple
from datetime import datetime
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from basil_train.titan.config import JobConfig
from basil_train.titan.distributed import ParallelDims
from basil_train.titan.tools import utils
from basil_train.titan.tools.logging import logger
from basil_train.titan.tools.utils import device_module, device_type


# named tuple for passing device memory stats for logging
DeviceMemStats = namedtuple(
    "DeviceMemStats",
    [
        "max_active_gib",
        "max_active_pct",
        "max_reserved_gib",
        "max_reserved_pct",
        "num_alloc_retries",
        "num_ooms",
    ],
)


class DeviceMemoryMonitor:
    def __init__(self, device: str = f"{device_type}:0"):
        # pyrefly: ignore [read-only]
        self.device = torch.device(device)  # device object
        self.device_name = device_module.get_device_name(self.device)
        self.device_index = device_module.current_device()
        self.device_capacity = device_module.get_device_properties(
            self.device
        ).total_memory
        self.device_capacity_gib = self._to_gib(self.device_capacity)

        device_module.reset_peak_memory_stats()
        device_module.empty_cache()

    def _to_gib(self, memory_in_bytes):
        # NOTE: GiB (gibibyte) is 1024, vs GB is 1000
        _gib_in_bytes = 1024 * 1024 * 1024
        memory_in_gib = memory_in_bytes / _gib_in_bytes
        return memory_in_gib

    def _to_pct(self, memory):
        return 100 * memory / self.device_capacity

    def get_peak_stats(self):
        device_info = device_module.memory_stats(self.device)

        max_active = device_info.get("active_bytes.all.peak", -1)
        max_active_gib = self._to_gib(max_active)
        max_active_pct = self._to_pct(max_active)

        max_reserved = device_info.get("reserved_bytes.all.peak", -1)
        max_reserved_gib = self._to_gib(max_reserved)
        max_reserved_pct = self._to_pct(max_reserved)

        num_retries = device_info.get("num_alloc_retries", -1)
        num_ooms = device_info.get("num_ooms", -1)

        if num_retries > 0:
            logger.warning(
                f"{num_retries} {device_type.upper()} memory allocation retries."
            )
        if num_ooms > 0:
            logger.warning(f"{num_ooms} {device_type.upper()} OOM errors thrown.")

        return DeviceMemStats(
            max_active_gib,
            max_active_pct,
            max_reserved_gib,
            max_reserved_pct,
            num_retries,
            num_ooms,
        )

    def reset_peak_stats(self):
        device_module.reset_peak_memory_stats()


def build_device_memory_monitor():
    device_memory_monitor = DeviceMemoryMonitor(device_type)
    logger.info(
        f"{device_type.upper()} capacity: {device_memory_monitor.device_name} "
        f"with {device_memory_monitor.device_capacity_gib:.2f}GiB memory"
    )
    return device_memory_monitor


class BaseLogger:
    """Logger that does nothing, used when logging is disabled."""

    def log(self, metrics: dict[str, Any], step: int) -> None:
        pass

    def close(self) -> None:
        pass


class TensorBoardLogger(BaseLogger):
    """Logger implementation for TensorBoard."""

    def __init__(self, log_dir: str, tag: str | None = None):
        self.tag = tag
        self.writer = SummaryWriter(log_dir, max_queue=1000)
        logger.info(f"TensorBoard logging enabled. Logs will be saved at {log_dir}")

    def log(self, metrics: dict[str, Any], step: int) -> None:
        for k, v in metrics.items():
            tag = k if self.tag is None else f"{self.tag}/{k}"
            self.writer.add_scalar(tag, v, step)

    def close(self) -> None:
        self.writer.close()


class WandBLogger(BaseLogger):
    """Weights & Biases, written from rank 0 only.

    The wandb run starts on the first `log`, not here, so that a resumed
    trainer can first hand over the run id stored in its checkpoint
    (`attach_run`) and keep logging into the same run. A failure to reach
    wandb is logged and swallowed: losing metrics must never stop training.

    Each setting is read from the environment first, then from `[metrics]`:
    `WANDB_BASE_URL`, `WANDB_MODE`, `WANDB_PROJECT`, `WANDB_ENTITY` and
    `WANDB_NAME` (default: the dump folder's name). `WANDB_RUN_ID` attaches to
    an existing run; `WANDB_RESUME_FROM` / `WANDB_FORK_FROM` apply to new runs.
    Credentials stay in the environment, where wandb reads them itself.
    """

    def __init__(self, log_dir: str, job_config: JobConfig, tag: str | None = None):
        import wandb  # imported here: it is slow to import and optional

        self.wandb = wandb
        self.tag = tag
        self.run = None
        cfg = job_config.metrics

        def setting(env: str, value):
            return os.getenv(env) or value

        mode = setting("WANDB_MODE", cfg.wandb_mode)
        rank0 = not dist.is_initialized() or dist.get_rank() == 0
        self.active = rank0 and mode != "disabled"
        self.base_url = setting("WANDB_BASE_URL", cfg.wandb_base_url)
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        default_name = os.path.basename(os.path.normpath(job_config.job.dump_folder))
        self.run_args = dict(
            project=setting("WANDB_PROJECT", cfg.wandb_project),
            entity=setting("WANDB_ENTITY", cfg.wandb_entity),
            name=setting("WANDB_NAME", cfg.wandb_name) or default_name,
            notes=os.getenv("WANDB_RUN_NOTES"),
            tags=os.getenv("WANDB_RUN_TAGS"),
            group=os.getenv("WANDB_RUN_GROUP"),
            job_type=os.getenv("WANDB_RUN_JOB_TYPE"),
            mode=mode,
            dir=log_dir,
            config=job_config.to_dict(),
        )
        if mode == "disabled":
            logger.info("WandB logging disabled (mode=disabled)")

    def _start(self, run_id: str | None = None) -> None:
        """Start (or continue) the wandb run; on failure, stop using wandb."""
        if self.base_url:
            os.environ["WANDB_BASE_URL"] = self.base_url
        run_id = run_id or os.getenv("WANDB_RUN_ID")
        if run_id:
            how = dict(id=run_id, resume="allow")
        else:
            how = dict(
                resume_from=os.getenv("WANDB_RESUME_FROM"),
                fork_from=os.getenv("WANDB_FORK_FROM"),
            )
        settings = self.wandb.Settings(init_timeout=5)
        # Second attempt: a plain new run, in case the resume arguments were the problem.
        for attempt in (how, {}):
            try:
                self.run = self.wandb.init(**self.run_args, **attempt, settings=settings) or self.wandb.run
                break
            except Exception as exc:
                last = not attempt
                logger.warning(f"WandB init failed: {exc}. "
                               + ("Disabling WandB logging." if last else "Retrying as a new run."))
        if self.run is None:
            self.active = False
            return
        url = getattr(self.run, "url", None)
        if url:
            path = os.path.join(self.log_dir, "wandb_url.log")
            with open(path, "w") as f:
                f.write(url)
            logger.info(f"WandB logging enabled. URL saved to {path}")
        else:
            logger.info("WandB logging enabled")

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if not self.active:
            return
        if self.run is None:
            self._start()
            if self.run is None:
                return
        prefix = "" if self.tag is None else f"{self.tag}/"
        self.wandb.log(
            {prefix + k: v.item() if isinstance(v, torch.Tensor) else v for k, v in metrics.items()},
            step=step,
        )

    @property
    def run_id(self) -> str | None:
        return self.run.id if self.active and self.run is not None else None

    def attach_run(self, run_id: str) -> None:
        """Log into the existing run `run_id` (from a checkpoint) from now on."""
        if not self.active:
            return
        if self.run is not None:
            if self.run.id == run_id:
                return
            self.wandb.finish()
            self.run = None
        self._start(run_id)
        if self.run is not None:
            logger.info(f"WandB: continuing run {run_id}")

    def close(self) -> None:
        if self.run is not None:
            self.wandb.finish()
            self.run = None


class LoggerContainer(BaseLogger):
    """Container to call all loggers enabled in the job config."""

    def __init__(self) -> None:
        self._loggers: list[BaseLogger] = []

    def add_logger(self, logger_instance: BaseLogger) -> None:
        self._loggers.append(logger_instance)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        for logger_instance in self._loggers:
            logger_instance.log(metrics, step)

    @property
    def number_of_loggers(self) -> int:
        return len(self._loggers)

    @property
    def loggers(self) -> list[BaseLogger]:
        return list(self._loggers)

    def close(self) -> None:
        for logger_instance in self._loggers:
            logger_instance.close()


def _build_metric_logger(job_config: JobConfig, tag: str | None = None) -> BaseLogger:
    """WandB and/or TensorBoard on rank 0 (every rank under save_for_all_ranks),
    logging under `{dump_folder}/{save_tb_folder}/{timestamp}`."""
    metrics_config = job_config.metrics
    should_log = metrics_config.enable_tensorboard or metrics_config.enable_wandb
    if should_log and not metrics_config.save_for_all_ranks:
        should_log = torch.distributed.get_rank() == 0
    if not should_log:
        return BaseLogger()

    folder = metrics_config.save_tb_folder
    if not os.path.isabs(folder):
        folder = os.path.join(job_config.job.dump_folder, folder)
    base_log_dir = os.path.join(folder, datetime.now().strftime("%Y%m%d-%H%M"))
    if metrics_config.save_for_all_ranks:
        base_log_dir = os.path.join(base_log_dir, f"rank_{torch.distributed.get_rank()}")

    logger_container = LoggerContainer()
    if metrics_config.enable_wandb:
        try:
            logger_container.add_logger(WandBLogger(base_log_dir, job_config, tag))
        except Exception as e:
            logger.error(f"Failed to create WandB logger: {e}")
    if metrics_config.enable_tensorboard:
        logger_container.add_logger(TensorBoardLogger(base_log_dir, tag))
    return logger_container


def _progress_suffix(extra_metrics: dict[str, Any] | None) -> str:
    """Cumulative run progress for the console line: tokens and FLOPs so far.

    The per-step rates above say how fast the run is going; these say how far
    it has got, which is what a checkpoint or a scaling-law point is indexed
    by. Silently empty when the trainer did not supply the counters.
    """
    if not extra_metrics:
        return ""

    parts = []
    tokens = extra_metrics.get("n_tokens_seen")
    if tokens is not None:
        parts.append(f"tokens: {_si(tokens)}")
    real = extra_metrics.get("n_real_tokens_seen")
    if real is not None:
        parts.append(f"real: {_si(real)}")
    flops = extra_metrics.get("n_flops_seen")
    if flops is not None:
        parts.append(f"flops: {flops:.3e}")
    return ("  " + "  ".join(parts)) if parts else ""


def _si(count: float) -> str:
    """Token counts at a readable magnitude.

    A fixed unit does not work across the runs this prints for: billions is
    noise on a 10-step smoke test, and thousands is unreadable at 236B.
    """
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(count) >= scale:
            return f"{count / scale:.3f}{suffix}"
    return f"{count:.0f}"


class MetricsProcessor:
    """Metrics processor to processes the metrics and log metrics.

    The current MetricsProcessor log some metrics to STDOUT and some metrics to
    TensorBoard or WandB.

    Args:
        job_config (JobConfig): Job configuration.
        parallel_dims (ParallelDims): Parallel dimensions.
        tag (Optional[str]): Tag to use for TensorBoard or WandB. Defaults to None.
    """

    logger: BaseLogger
    parallel_dims: ParallelDims
    job_config: JobConfig
    device_memory_monitor: DeviceMemoryMonitor
    color: utils.NoColor | utils.Color

    gpu_peak_flops: float
    ntokens_since_last_log: int
    nflops_since_last_log: int
    data_loading_times: list[float]
    time_last_log: float

    num_flops_per_token: int

    def __init__(
        self,
        job_config: JobConfig,
        parallel_dims: ParallelDims,
        tag: str | None = None,
    ):
        self.logger = _build_metric_logger(job_config, tag)
        self.parallel_dims = parallel_dims
        self.job_config = job_config
        self.device_memory_monitor = build_device_memory_monitor()
        # used for colorful printing
        self.color = (
            utils.NoColor()
            if job_config.metrics.disable_color_printing
            else utils.Color()
        )

        self.gpu_peak_flops = utils.get_peak_flops(
            self.device_memory_monitor.device_name
        )
        self.ntokens_since_last_log = 0
        self.nflops_since_last_log = 0
        self.data_loading_times = []
        self.time_last_log = time.perf_counter()
        self.device_memory_monitor.reset_peak_stats()

        # Set by the trainer once the model is built.
        self.num_flops_per_token = -1

    def _wandb(self) -> "WandBLogger | None":
        loggers = self.logger.loggers if isinstance(self.logger, LoggerContainer) else [self.logger]
        return next((lg for lg in loggers if isinstance(lg, WandBLogger)), None)

    def wandb_run_id(self) -> str | None:
        """The active wandb run's id, for the checkpoint; None without one."""
        wandb_logger = self._wandb()
        return wandb_logger.run_id if wandb_logger else None

    def attach_wandb_run(self, run_id: str) -> None:
        """Continue logging into the wandb run a checkpoint recorded."""
        wandb_logger = self._wandb()
        if wandb_logger:
            wandb_logger.attach_run(run_id)

    def flops_rate(self, time_delta: float) -> tuple[float, float]:
        """`(mfu %, TFLOP/s)` per device since the last log.

        Model FLOPS utilization as the PaLM paper defines it
        (https://arxiv.org/abs/2204.02311), from the FLOPs the trainer billed
        since the last log -- which a model with masked attention counts per
        batch. With none billed it is the per-token estimate times the tokens
        seen, exactly as before.
        """
        flops = (
            self.nflops_since_last_log
            if self.nflops_since_last_log > 0
            else self.num_flops_per_token * self.ntokens_since_last_log
        )
        per_second = flops / (
            time_delta
        )
        return 100 * per_second / self.gpu_peak_flops, per_second / 1e12

    def should_log(self, step: int) -> bool:
        return step == 1 or step % self.job_config.metrics.log_freq == 0

    def log(
        self,
        step: int,
        global_avg_loss: float,
        global_max_loss: float,
        grad_norm: float,
        extra_metrics: dict[str, Any] | None = None,
    ):
        assert self.num_flops_per_token > 0, "num_flops_per_token must be set"

        time_delta = time.perf_counter() - self.time_last_log

        # tokens per second per device, abbreviated as tps
        tps = self.ntokens_since_last_log / (
            time_delta
        )
        mfu, tflops = self.flops_rate(time_delta)

        time_end_to_end = time_delta / self.job_config.metrics.log_freq
        time_data_loading = sum(self.data_loading_times) / len(self.data_loading_times)
        time_data_loading_pct = 100 * sum(self.data_loading_times) / time_delta

        device_mem_stats = self.device_memory_monitor.get_peak_stats()

        metrics = {
            "loss_metrics/global_avg_loss": global_avg_loss,
            "loss_metrics/global_max_loss": global_max_loss,
            "grad_norm": grad_norm,
            "throughput(tps)": tps,
            "tflops": tflops,
            "mfu(%)": mfu,
            "time_metrics/end_to_end(s)": time_end_to_end,
            "time_metrics/data_loading(s)": time_data_loading,
            "time_metrics/data_loading(%)": time_data_loading_pct,
            "memory/max_active(GiB)": device_mem_stats.max_active_gib,
            "memory/max_active(%)": device_mem_stats.max_active_pct,
            "memory/max_reserved(GiB)": device_mem_stats.max_reserved_gib,
            "memory/max_reserved(%)": device_mem_stats.max_reserved_pct,
            "memory/num_alloc_retries": device_mem_stats.num_alloc_retries,
            "memory/num_ooms": device_mem_stats.num_ooms,
        }

        if extra_metrics:
            metrics.update(extra_metrics)

        self.logger.log(metrics, step)

        color = self.color
        logger.info(
            f"{color.red}step: {step:2}  "
            f"{color.green}loss: {global_avg_loss:7.4f}  "
            f"{color.orange}grad_norm: {grad_norm:7.4f}  "
            f"{color.turquoise}memory: {device_mem_stats.max_reserved_gib:5.2f}GiB"
            f"({device_mem_stats.max_reserved_pct:.2f}%)  "
            f"{color.blue}tps: {round(tps):,}  "
            f"{color.cyan}tflops: {tflops:,.2f}  "
            f"{color.magenta}mfu: {mfu:.2f}%"
            f"{_progress_suffix(extra_metrics)}{color.reset}"
        )

        self.ntokens_since_last_log = 0
        self.nflops_since_last_log = 0
        self.data_loading_times.clear()
        self.time_last_log = time.perf_counter()
        self.device_memory_monitor.reset_peak_stats()

    def log_validation(
        self, loss: float, step: int, extra_metrics: dict[str, Any] | None = None
    ):
        time_delta = time.perf_counter() - self.time_last_log

        device_mem_stats = self.device_memory_monitor.get_peak_stats()

        # tokens per second per device, abbreviated as tps
        tps = self.ntokens_since_last_log / (
            time_delta
        )

        metrics = {
            "validation_metrics/loss": loss,
            "val/total_loss": loss,
            "validation_metrics/throughput(tps)": tps,
            "validation_metrics/memory/max_active(GiB)": device_mem_stats.max_active_gib,
            "validation_metrics/memory/max_active(%)": device_mem_stats.max_active_pct,
            "validation_metrics/memory/max_reserved(GiB)": device_mem_stats.max_reserved_gib,
            "validation_metrics/memory/max_reserved(%)": device_mem_stats.max_reserved_pct,
        }

        if extra_metrics:
            metrics.update(extra_metrics)

        self.logger.log(metrics, step)

        color = self.color
        logger.info(
            f"{color.yellow}validate step: {step:2}  "
            f"{color.green}loss: {loss:7.4f}  "
            f"{color.turquoise}memory: {device_mem_stats.max_reserved_gib:5.2f}GiB"
            f"({device_mem_stats.max_reserved_pct:.2f}%)  "
            f"{color.blue}tps: {round(tps):,}{color.reset}"
        )

        self.ntokens_since_last_log = 0
        self.nflops_since_last_log = 0
        self.time_last_log = time.perf_counter()
        self.device_memory_monitor.reset_peak_stats()


def build_metrics_processor(
    job_config: JobConfig, parallel_dims: ParallelDims, tag: str | None = None
) -> "MetricsProcessor":
    return MetricsProcessor(job_config, parallel_dims, tag)
