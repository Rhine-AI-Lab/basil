# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Based on TorchTitan's checkpoint manager, saving through DCP, with these
# additions -- token-milestone and
# best-validation markers exempt from purging, a batch-degree sidecar for
# world-size changes, and the stage warm-start: model weights only, raw or EMA,
# from a trainer checkpoint or a released safetensors checkpoint.

import enum
import functools
import os
import queue
import re
import shutil
import threading
import time
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    set_model_state_dict,
    StateDictOptions,
)
from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions

from basil_train.titan.components.ema import canonical_name
from basil_train.titan.components.lr_scheduler import LRSchedulersContainer
from basil_train.titan.components.optimizer import OptimizersContainer
from basil_train.titan.config import Checkpoint as CheckpointConfig, TORCH_DTYPE_MAP
from basil_train.titan.tools.logging import logger
from basil_train.titan.tools.utils import GarbageCollection


MODEL = "model"
OPTIMIZER = "optimizer"
LR_SCHEDULER = "lr_scheduler"
DATALOADER = "dataloader"
TRAIN_STATE = "train_state"
EMA = "ema"
# Written inside a checkpoint directory to exempt it from purging. A file
# rather than trainer state so it survives a restart, and rather than a folder
# name so `step-N` stays the one thing load() has to understand.
BEST_MARKER = ".best_validation"
# Written inside a checkpoint directory that `interval_tokens` produced. These
# are the run's history -- the token grid is what downstream evals are read
# against -- so keep_latest_k never purges them.
MILESTONE_MARKER = ".token_milestone"
# The data-parallel degree the checkpoint was written at. A record only: the
# trainer checkpoints global counter totals, which need no rescaling when a
# run resumes at another degree.
BATCH_DEGREE_MARKER = ".batch_degree"

class AsyncMode(str, enum.Enum):
    DISABLED = "disabled"
    ASYNC = "async"
    ASYNC_WITH_PINNED_MEM = "async_with_pinned_mem"


class ModelWrapper(Stateful):
    def __init__(self, model: nn.Module | list[nn.Module]) -> None:
        self.model = [model] if isinstance(model, nn.Module) else model
        self.cache_state_dict = self._get_state_dict()

    def _get_state_dict(self) -> dict[str, Any]:
        return {
            k: v for sd in map(get_model_state_dict, self.model) for k, v in sd.items()
        }

    def state_dict(self) -> dict[str, Any]:
        return self.cache_state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        func = functools.partial(
            set_model_state_dict,
            model_state_dict=state_dict,
            options=StateDictOptions(strict=False),
        )
        list(map(func, self.model))
        # `set_model_state_dict()` changes the keys of the input state_dict.
        self.cache_state_dict = self._get_state_dict()


class Terminate:
    pass


def purge_thread(purge_queue: queue.Queue):
    """Delete old checkpoints off the training thread (keep_latest_k > 0)."""
    try:
        while True:
            path = purge_queue.get()
            if isinstance(path, Terminate):
                return
            assert isinstance(path, str)
            logger.info("Checkpointer is deleting %s.", path)
            begin = time.monotonic()
            shutil.rmtree(path, ignore_errors=True)
            logger.info(
                "Checkpointer deleted %s in %.2f seconds.",
                path,
                time.monotonic() - begin,
            )
    finally:
        logger.info("Destroying the purge thread.")


def resolve_checkpoint_folder(folder: str, base_folder: str) -> str:
    """`checkpoint.folder` as given when absolute, else under the dump folder."""
    return folder if os.path.isabs(folder) else os.path.join(base_folder, folder)


def find_latest_step(folder: str) -> int:
    """The highest complete `step-N` in `folder` (`.metadata` plus at least
    one `.distcp` shard), or -1."""
    if not os.path.isdir(folder):
        return -1
    steps = []
    for name in os.listdir(folder):
        match = re.fullmatch(r"step-(\d+)", name)
        step_dir = os.path.join(folder, name)
        if (
            match
            and os.path.isfile(os.path.join(step_dir, ".metadata"))
            and any(f.endswith(".distcp") for f in os.listdir(step_dir))
        ):
            steps.append(int(match.group(1)))
    return max(steps) if steps else -1


class CheckpointManager:
    """Saves and restores the trainer state through DCP.

    States: `model` (flattened into top-level keys), `optimizer`,
    `lr_scheduler`, `dataloader`, `train_state` and, when on, `ema`.

    Resume rule: if `folder` holds a complete step, load everything from it
    (crash-resume). Otherwise, if `initial_load_path` is set, warm-start the
    model weights from it (a stage handoff); see `_warm_start`.

    Args:
        dataloader: The dataloader used to load the data.
        model_parts (List[nn.Module]): List of model parts to be optimized.
        optimizers (OptimizersContainer): The optimizers used to optimize the model.
        lr_schedulers (LRSchedulersContainer): The lr schedulers used to optimize the model.
        states (Dict[str, Any]): Other states to save (train_state, ema).
        checkpoint_config (Checkpoint): The checkpoint config.
        base_folder (str): The dump folder a relative `checkpoint.folder` lives in.
    """

    def __init__(
        self,
        dataloader,
        model_parts: list[nn.Module],
        optimizers: OptimizersContainer,
        lr_schedulers: LRSchedulersContainer,
        states: dict[str, Any],
        checkpoint_config: CheckpointConfig,
        base_folder: str = "",
    ) -> None:
        self.enable = checkpoint_config.enable
        self.load_only = checkpoint_config.load_only

        self.states = states
        self.states.update(
            {
                MODEL: ModelWrapper(model_parts),
                OPTIMIZER: optimizers,
                DATALOADER: dataloader,
                LR_SCHEDULER: lr_schedulers,
            }
        )
        self.staging = False
        # Read every step by `maybe_wait_for_staging`, so it must exist even
        # when checkpointing is disabled.
        self.enable_staging = False
        self.stager = None
        self.purge_thread = None
        self.save_future = None
        self.staging_future = None
        if not self.enable:
            return

        self.folder = resolve_checkpoint_folder(checkpoint_config.folder, base_folder)
        self.initial_load_weights = checkpoint_config.initial_load_weights
        self.initial_load_path = checkpoint_config.initial_load_path
        self.initial_load_allow_partial = checkpoint_config.initial_load_allow_partial
        self.last_save_model_only = checkpoint_config.last_save_model_only
        self.export_dtype = TORCH_DTYPE_MAP[checkpoint_config.export_dtype]
        self.exclude_from_loading = checkpoint_config.exclude_from_loading
        self.interval = checkpoint_config.interval
        self.interval_tokens = checkpoint_config.interval_tokens
        self.save_best_validation = checkpoint_config.save_best_validation
        # Which step the last save() actually wrote, so a validation-best on
        # the same step marks that checkpoint instead of writing it twice.
        self._last_saved_step: int | None = None
        # Which multiple of interval_tokens the last save decision fell in.
        # None until the first save() call of this process, which only anchors
        # the grid: a run that resumes at 42.1B tokens must not immediately
        # re-save the 42B checkpoint it just loaded.
        self._token_bucket: int | None = None
        # Set by _should_save when the pending save is a token-grid crossing,
        # consumed by save() to write MILESTONE_MARKER.
        self._pending_milestone = False
        if self.interval_tokens > 0:
            logger.info(
                f"Checkpointing every {self.interval_tokens:,} real tokens seen "
                f"(checkpoint.interval={self.interval} steps is ignored)."
            )
        self.enable_first_step_checkpoint = (
            checkpoint_config.enable_first_step_checkpoint
        )

        self.async_mode = AsyncMode(checkpoint_config.async_mode.lower())
        self.enable_staging = self.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM
        if self.async_mode != AsyncMode.DISABLED:
            self.pg = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))

        self.keep_latest_k = checkpoint_config.keep_latest_k
        if self.keep_latest_k > 0:
            if self.keep_latest_k == 1:
                raise ValueError(
                    "We need to maintain at least 2 checkpoint replicas, "
                    "as the last one may be in the process of being saved."
                )
            self.purge_queue = queue.Queue()
            self.purge_thread = threading.Thread(
                target=purge_thread, args=(self.purge_queue,), daemon=True
            )
            self.purge_thread.start()

        logger.info(
            f"Checkpointing active. Checkpoints will be loaded from and saved to {self.folder}"
        )

    def __del__(self):
        self.close()

    def close(self):
        if getattr(self, "enable", False):
            self._async_wait()
            if self.purge_thread and self.purge_thread.is_alive():
                self.purge_queue.put(Terminate())
                self.purge_thread.join()
            if self.stager is not None:
                self.stager.close()
                self.stager = None

    # ---- save ----

    @torch.no_grad()
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        async_mode: AsyncMode,
        enable_garbage_collection: bool = False,
    ):
        """Save with DCP; returns a future (async) or None."""
        if async_mode == AsyncMode.ASYNC:
            ret = dcp.async_save(
                state_dict, checkpoint_id=checkpoint_id, process_group=self.pg
            )
        elif async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            ret = dcp.async_save(
                state_dict,
                checkpoint_id=checkpoint_id,
                process_group=self.pg,
                async_checkpointer_type=AsyncCheckpointerType.PROCESS,
                async_stager=self.stager,
            )
        else:
            ret = dcp.save(state_dict, checkpoint_id=checkpoint_id)
        if enable_garbage_collection:
            GarbageCollection.collect("GC collection invoked by checkpointer.")
        return ret

    @torch.no_grad()
    def save(
        self,
        curr_step: int,
        last_step: bool = False,
        tokens_seen: int | None = None,
        force: bool = False,
    ) -> None:
        """Save the checkpoint for `curr_step` if the cadence asks for it.

        Args:
            curr_step (int): The current step.
            last_step (bool, optional): The last step of training: always saved.
            tokens_seen (int, optional): Global real tokens seen so far,
                driving ``checkpoint.interval_tokens``. Must be identical on
                every rank -- the save path is collective, so a per-rank value
                here deadlocks the job.
            force (bool, optional): Save regardless of either interval. Like
                every other argument here it has to agree across ranks.
        """
        if not self._should_save(curr_step, last_step, tokens_seen, force):
            return

        self._last_saved_step = curr_step
        begin = time.monotonic()
        logger.info("Saving the checkpoint (or staging if async is enabled).")
        checkpoint_id = self._create_checkpoint_id(curr_step)
        self._async_wait()
        if last_step:
            self._save_last_step(curr_step)
            self._mark_milestone(checkpoint_id)
            self._write_batch_degree(checkpoint_id)
            return

        states = self._flattened_model_states_sd()
        if self.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            GarbageCollection.collect("GC collection invoked by checkpointer.")
            if self.stager is None:
                self.stager = DefaultStager(StagingOptions(True, True, True, True))
            result = self.dcp_save(
                states, checkpoint_id=checkpoint_id, async_mode=self.async_mode
            )
            self.save_future = result.upload_completion
            self.staging_future = result.staging_completion
            self.staging = True
        elif self.async_mode == AsyncMode.ASYNC:
            GarbageCollection.collect("GC collection invoked by checkpointer.")
            self.save_future = self.dcp_save(
                states, checkpoint_id=checkpoint_id, async_mode=self.async_mode
            )
            GarbageCollection.collect("GC collection invoked by checkpointer.")
        else:
            self.dcp_save(
                states,
                checkpoint_id=checkpoint_id,
                async_mode=AsyncMode.DISABLED,
                enable_garbage_collection=True,
            )
        self._mark_milestone(checkpoint_id)
        self._write_batch_degree(checkpoint_id)
        self._purge_stale_checkpoints()
        logger.info(
            "Finished saving the checkpoint (or staging if async is enabled) "
            f"in {time.monotonic() - begin:.2f} seconds."
        )

    def maybe_wait_for_staging(self) -> None:
        """Wait for async_with_pinned_mem staging before touching the weights."""
        if self.enable_staging and self.staging:
            assert self.staging_future is not None
            self.staging_future.result()
            self.staging = False

    def _save_last_step(self, curr_step: int) -> None:
        if self.last_save_model_only:
            states = self.states[MODEL].state_dict()
            if self.export_dtype != torch.float32:
                states = {k: v.to(self.export_dtype) for k, v in states.items()}
            logger.info(
                f"Saving a model only checkpoint in {self.export_dtype} "
                f"at last step, step {curr_step}."
            )
        else:
            logger.info(f"Saving a full checkpoint at last step, step {curr_step}.")
            states = self._flattened_model_states_sd()
        self.dcp_save(
            states,
            checkpoint_id=self._create_checkpoint_id(curr_step),
            async_mode=AsyncMode.DISABLED,
            enable_garbage_collection=True,
        )

    def _should_save(
        self,
        curr_step: int,
        last_step: bool = False,
        tokens_seen: int | None = None,
        force: bool = False,
    ) -> bool:
        if not self.enable or self.load_only:
            return False
        # Advance the token grid before the early returns below, so a step that
        # both crosses a token boundary and is the last step does not leave the
        # bucket stale.
        crossed_token_boundary = self._advance_token_bucket(tokens_seen)
        # Whatever else makes this step save, a crossing makes it a milestone.
        self._pending_milestone = crossed_token_boundary
        if force:
            return True
        if curr_step == 1 and self.enable_first_step_checkpoint:
            return True
        if last_step:
            return True
        if self.interval_tokens > 0 and tokens_seen is not None:
            return crossed_token_boundary
        return curr_step % self.interval == 0

    def save_best_checkpoint(self, curr_step: int) -> None:
        """Record ``curr_step`` as the best validation loss so far.

        Saves the step unless the interval already did, then moves the
        purge-exempt marker onto it. Collective, like every other save.
        """
        if not self.enable or self.load_only or not self.save_best_validation:
            return
        if self._last_saved_step != curr_step:
            self.save(curr_step, force=True)
        if dist.get_rank() != 0:
            return
        checkpoint_id = self._create_checkpoint_id(curr_step)
        # exist_ok because an async save has not necessarily created the
        # directory yet; DCP is happy to write into one that already exists.
        os.makedirs(checkpoint_id, exist_ok=True)
        for stale in self._checkpoints_marked_with(BEST_MARKER):
            if stale != checkpoint_id:
                os.remove(os.path.join(stale, BEST_MARKER))
        with open(os.path.join(checkpoint_id, BEST_MARKER), "w") as marker:
            marker.write(f"step {curr_step}\n")
        logger.info(f"Marked step {curr_step} as the best validation checkpoint.")

    def _write_batch_degree(self, checkpoint_id: str) -> None:
        if dist.get_rank() != 0:
            return
        batch_degree = getattr(self.states.get(DATALOADER), "dp_world_size", None)
        if batch_degree is None:
            return
        os.makedirs(checkpoint_id, exist_ok=True)
        with open(os.path.join(checkpoint_id, BATCH_DEGREE_MARKER), "w") as marker:
            marker.write(f"{batch_degree}\n")

    def _mark_milestone(self, checkpoint_id: str) -> None:
        """Mark ``checkpoint_id`` permanent if the token grid asked for it,
        before the purge that follows, so it is never briefly purgeable."""
        if not self._pending_milestone:
            return
        self._pending_milestone = False
        if dist.get_rank() != 0:
            return
        os.makedirs(checkpoint_id, exist_ok=True)
        with open(os.path.join(checkpoint_id, MILESTONE_MARKER), "w") as marker:
            marker.write(f"{self.interval_tokens}\n")
        logger.info(
            f"Marked {os.path.basename(checkpoint_id)} as a token milestone; "
            "it is exempt from keep_latest_k."
        )

    def _checkpoints_marked_with(self, marker: str) -> list[str]:
        if not os.path.isdir(self.folder):
            return []
        return [
            path
            for path in (
                os.path.join(self.folder, name) for name in os.listdir(self.folder)
            )
            if os.path.isfile(os.path.join(path, marker))
        ]

    def _advance_token_bucket(self, tokens_seen: int | None) -> bool:
        """Has ``tokens_seen`` crossed into a new multiple of interval_tokens?
        The first call only anchors the grid."""
        if self.interval_tokens <= 0 or tokens_seen is None:
            return False
        bucket = tokens_seen // self.interval_tokens
        previous, self._token_bucket = self._token_bucket, bucket
        return previous is not None and bucket > previous

    def _async_wait(self) -> None:
        if self.save_future is not None:
            self.save_future.result()
            self.save_future = None

    def _purge_stale_checkpoints(self):
        if self.keep_latest_k <= 0 or dist.get_rank() != 0:
            return
        if not os.path.isdir(self.folder):
            return
        discovered = []
        for filename in os.listdir(self.folder):
            match = re.fullmatch(r"step-(\d+)", filename)
            if match:
                discovered.append((int(match.group(1)), os.path.join(self.folder, filename)))
        # The marked best and the token milestones are outside the rolling
        # window entirely: kept, and not consuming one of the k slots.
        protected = set(self._checkpoints_marked_with(BEST_MARKER))
        protected |= set(self._checkpoints_marked_with(MILESTONE_MARKER))
        discovered = sorted(entry for entry in discovered if entry[1] not in protected)
        for _, path in discovered[: -1 * self.keep_latest_k]:
            assert self.purge_thread is not None
            self.purge_queue.put(path)

    # ---- load ----

    def dcp_load(self, state_dict: dict[str, Any], checkpoint_id: str) -> None:
        dcp.load(state_dict, checkpoint_id=checkpoint_id)
        # The model states are flattened into state_dict, so the model is
        # loaded explicitly.
        if MODEL in self.states:
            self.states[MODEL].load_state_dict(state_dict)

    @torch.no_grad()
    def load(self, step: int = -1) -> bool:
        """Load `folder`'s checkpoint (latest, or `step`), else warm-start
        from `initial_load_path`. Returns whether anything was loaded."""
        if not self.enable:
            return False

        local_step = find_latest_step(self.folder) if step == -1 else step
        if local_step != -1:
            checkpoint_id = self._create_checkpoint_id(local_step)
            if not os.path.isdir(checkpoint_id):
                raise FileNotFoundError(
                    f"--checkpoint.load_step={step} but checkpoint {checkpoint_id} is not found."
                )
            logger.info(f"Resuming from {checkpoint_id}.")
            begin = time.monotonic()
            self.dcp_load(self._states_to_load(model_only=local_step == 0), checkpoint_id)
        elif self.initial_load_path:
            checkpoint_id = self.initial_load_path
            if not os.path.isdir(checkpoint_id):
                raise ValueError(
                    f"checkpoint.initial_load_path {checkpoint_id} is not a directory"
                )
            logger.info(
                f"Warm-starting the {self.initial_load_weights} model weights from "
                f"{checkpoint_id} (allow_partial_load={self.initial_load_allow_partial})."
            )
            begin = time.monotonic()
            self._warm_start(checkpoint_id, self.initial_load_weights)
        else:
            return False

        GarbageCollection.collect("GC collection for checkpoint loading.")
        logger.info(
            f"Finished loading the checkpoint in {time.monotonic() - begin:.2f} seconds."
        )
        return True

    def _create_checkpoint_id(self, step: int) -> str:
        return os.path.join(self.folder, f"step-{step}")

    def _flattened_model_states_sd(
        self, state_dict: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """The states with the model's keys flattened to the top level."""
        states = state_dict if state_dict is not None else self.states
        sd = {k: v for k, v in states.items() if k != MODEL}
        if MODEL in states:
            sd.update(states[MODEL].state_dict())
        return sd

    def _states_to_load(self, model_only: bool) -> dict[str, Any]:
        if model_only:
            return self.states[MODEL].state_dict()
        for exclude_key in self.exclude_from_loading:
            if exclude_key not in self.states:
                raise ValueError(f"{exclude_key} not found in state_dict.")
        states_to_load = {
            k: v for k, v in self.states.items() if k not in self.exclude_from_loading
        }
        return self._flattened_model_states_sd(states_to_load)

    @staticmethod
    def _available_states(checkpoint_id: str) -> set[str]:
        """Which top-level states a DCP checkpoint holds."""
        reader = dcp.FileSystemReader(checkpoint_id)
        fqns = set(reader.read_metadata().state_dict_metadata.keys())
        keyed = [OPTIMIZER, LR_SCHEDULER, TRAIN_STATE, DATALOADER, EMA]
        available = {
            key for key in keyed
            if any(k == key or k.startswith(f"{key}.") for k in fqns)
        }
        prefixes = tuple(f"{k}." for k in keyed)
        if any(not k.startswith(prefixes) for k in fqns):
            available.add(MODEL)
        if EMA in available and not any(k.startswith(f"{EMA}.shadow.") for k in fqns):
            available.discard(EMA)
        return available

    def _warm_start(self, checkpoint_id: str, weights: str) -> None:
        """Load model weights only, from another run's checkpoint.

        `checkpoint_id` is a trainer step folder (DCP) or a released checkpoint
        folder holding `model.safetensors`. From a step folder, `weights`
        picks the live parameters (`raw`) or the EMA shadow (`ema`, stored as
        `ema.shadow.<model fqn>`, parameters only: buffers keep their
        deterministic init). A safetensors release holds one set of weights.
        With `initial_load_allow_partial`, a parameter the checkpoint lacks (a
        loop arm or loophole turned on at a stage boundary) keeps its
        initialization; otherwise it is an error.
        """
        model = self.states[MODEL]
        model_sd = model.state_dict()
        if os.path.isfile(os.path.join(checkpoint_id, "model.safetensors")):
            self._warm_start_safetensors(checkpoint_id)
            return

        available = self._available_states(checkpoint_id)
        if weights == "ema":
            if EMA not in available:
                raise ValueError(f"{checkpoint_id} has no EMA shadow; use raw weights")
            params = {
                canonical_name(name)
                for part in model.model
                for name, _ in part.named_parameters()
            }
            request = {EMA: {"shadow": {k: v for k, v in model_sd.items() if k in params}}}
        else:
            if MODEL not in available:
                raise ValueError(f"{checkpoint_id} has no model weights")
            request = model_sd
        dcp.load(
            request,
            checkpoint_id=checkpoint_id,
            planner=DefaultLoadPlanner(allow_partial_load=self.initial_load_allow_partial),
        )
        # `request` holds the model's own tensors, so they now carry the weights.
        model.load_state_dict(model_sd)

    def _warm_start_safetensors(self, folder: str) -> None:
        """Load a released `model.safetensors` (bf16) into the fp32 model.

        Every rank reads the full file and keeps its own shard. The keys are
        the model's own (`backbone.*`).
        """
        from safetensors.torch import load_file

        model = self.states[MODEL]
        model_sd = model.state_dict()
        loaded = load_file(os.path.join(folder, "model.safetensors"), device="cpu")
        extra = sorted(set(loaded) - set(model_sd))
        missing = sorted(set(model_sd) - set(loaded))
        if extra:
            raise ValueError(f"{folder}: {len(extra)} tensor(s) this model has no slot for, e.g. {extra[:3]}")
        if missing and not self.initial_load_allow_partial:
            raise ValueError(f"{folder}: {len(missing)} tensor(s) missing, e.g. {missing[:3]}")
        full = {}
        for name, tensor in loaded.items():
            target = model_sd[name]
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)}, model {tuple(target.shape)}")
            full[name] = tensor.to(target.dtype)
        for part in model.model:
            set_model_state_dict(
                part,
                full,
                options=StateDictOptions(full_state_dict=True, strict=False),
            )
        model.cache_state_dict = model._get_state_dict()
        logger.info(f"Loaded {len(full)} tensors from {folder}/model.safetensors"
                    + (f"; {len(missing)} kept their initialization" if missing else ""))
