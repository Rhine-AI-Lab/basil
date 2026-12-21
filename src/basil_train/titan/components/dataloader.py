# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import pickle
from typing import Any

from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader

from basil_train.duo.data.formatting import ChatTokenizer
from basil_train.duo.data.parquet import ParquetMixtureDataset, SourceSpec
from basil_train.duo.data.tokenized import TokenizedStageDataset
from basil_train.titan.config import JobConfig
from basil_train.titan.tools.logging import logger


class DataloaderExhaustedError(Exception):
    """The dataloader ran out. Not a StopIteration: PEP 479 would turn one
    raised inside a generator into a RuntimeError."""


class ParallelAwareDataloader(StatefulDataLoader, Stateful):
    """StatefulDataLoader that checkpoints per data-parallel rank.

    Args:
        dataset (IterableDataset): The dataset to iterate over.
        dp_rank: Data parallelism rank for this dataloader.
        dp_world_size: The world size of the data parallelism.
        **kwargs: Passed to StatefulDataLoader (batch_size, num_workers, ...).
    """

    dp_rank: int
    dp_world_size: int

    def __init__(
        self,
        dataset: IterableDataset,
        dp_rank: int,
        dp_world_size: int,
        **kwargs,
    ):
        self._validate_kwargs(kwargs)
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        self._rank_id = f"dp_rank_{dp_rank}"
        super().__init__(dataset, **kwargs)

    @staticmethod
    def _validate_kwargs(kwargs: dict[str, Any]) -> None:
        if "dataset" in kwargs:
            raise ValueError(
                "'dataset' should not be passed in kwargs; "
                "it must be provided as the first positional argument."
            )
        sig = inspect.signature(StatefulDataLoader.__init__)
        valid_kwargs = frozenset(
            name for name in sig.parameters.keys() if name not in ("self", "dataset")
        )
        invalid_kwargs = set(kwargs.keys()) - valid_kwargs
        if invalid_kwargs:
            raise ValueError(
                f"Invalid dataloader kwargs: {invalid_kwargs}. "
                f"Valid kwargs are: {sorted(valid_kwargs)}"
            )
        # persistent_workers and prefetch_factor are only valid when num_workers > 0.
        if kwargs.get("num_workers", 0) == 0:
            kwargs.pop("persistent_workers", None)
            kwargs.pop("prefetch_factor", None)

    def state_dict(self) -> dict[str, Any]:
        # Keyed by dp rank so DCP keeps one entry per rank. Pickled so the
        # worker states' Python structure survives DCP's flattening.
        return {
            self._rank_id: pickle.dumps(super().state_dict()),
            "world_size": self.dp_world_size,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        if self._rank_id not in state_dict:
            logger.warning(
                f"DataLoader state is empty for dp rank {self.dp_rank}, "
                f"expected key {self._rank_id}"
            )
            return
        if self.dp_world_size != state_dict["world_size"]:
            raise ValueError(
                f"data-parallel degree changed from {state_dict['world_size']} to "
                f"{self.dp_world_size}; the data stream cannot be resharded"
            )
        super().load_state_dict(pickle.loads(state_dict[self._rank_id]))


def build_tokenizer(job_config: JobConfig) -> ChatTokenizer:
    special = vars(job_config.tokenizer.special)
    return ChatTokenizer(job_config.model.tokenizer_path, special)


def source_specs(job_config: JobConfig) -> list[SourceSpec]:
    return [
        SourceSpec(
            name=s.name, path=s.path, weight=s.weight, kind=s.kind,
            columns=dict(s.columns), val_path=s.val_path,
            drop_overlength=s.drop_overlength,
        )
        for s in job_config.data.sources
    ]


def build_dataset(
    job_config: JobConfig,
    tokenizer: ChatTokenizer,
    dp_rank: int,
    dp_world_size: int,
    split: str,
    tokenized_stage: str | None = None,
) -> ParquetMixtureDataset | TokenizedStageDataset:
    """`tokenized_stage` overrides `data.tokenized_stage` (and the parquet
    sources), for validating on another stage's split."""
    data = job_config.data
    # Validation wraps whenever it runs a fixed number of steps, so every
    # rank runs exactly that many microbatches: FSDP's forward is
    # collective, and ranks stopping at different counts would hang.
    infinite = split == "train" or job_config.validation.steps != -1
    stage = tokenized_stage or data.tokenized_stage
    if stage:
        return TokenizedStageDataset(
            stage,
            tokenizer.pad_id,
            job_config.training.seq_len,
            job_config.diffusion.block_size,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            split=split,
            pack_lookahead=data.pack_lookahead,
            align_prompt_to_block=data.align_prompt_to_block,
            infinite=infinite,
            sft_ids=(
                tokenizer.ids["think"], tokenizer.ids["think_end"], tokenizer.separator_ids
            ),
            reasoning_drop_prob=data.reasoning_drop_prob,
            reasoning_drop_by_source=data.reasoning_drop_by_source,
        )
    return ParquetMixtureDataset(
        source_specs(job_config),
        tokenizer,
        job_config.training.seq_len,
        job_config.diffusion.block_size,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        seed=job_config.debug.seed,
        split=split,
        val_ratio=data.val_ratio,
        pack_lookahead=data.pack_lookahead,
        drop_overlength=data.drop_overlength,
        align_prompt_to_block=data.align_prompt_to_block,
        infinite=infinite,
        streaming=data.streaming,
        reasoning_drop_prob=data.reasoning_drop_prob,
        reasoning_drop_by_source=data.reasoning_drop_by_source,
    )


def build_dataloader(
    job_config: JobConfig,
    tokenizer: ChatTokenizer,
    dp_rank: int,
    dp_world_size: int,
    split: str = "train",
    tokenized_stage: str | None = None,
) -> ParallelAwareDataloader:
    """The training (infinite) or validation (one pass) packed loader."""
    dataset = build_dataset(
        job_config, tokenizer, dp_rank, dp_world_size, split, tokenized_stage
    )
    if split == "train":
        kwargs = vars(job_config.training.dataloader).copy()
        batch_size = job_config.training.local_batch_size
    else:
        kwargs = vars(job_config.validation.dataloader).copy()
        batch_size = (
            job_config.validation.local_batch_size
            or job_config.training.local_batch_size
        )
    return ParallelAwareDataloader(
        dataset, dp_rank, dp_world_size, batch_size=batch_size, **kwargs
    )
