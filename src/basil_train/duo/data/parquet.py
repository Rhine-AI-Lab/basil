"""A stateful, weighted mixture of parquet sources, packed into model rows.

Built from three pieces: the Nemotron mixture
sampler (one stateless hash per drawn document), OpenMathInstruct's O(1)-memory
affine shuffle and resume, and `duo.packing` unchanged.

Per drawn document:

  1. choose a source: `hash64(seed, split, shard, draw_epoch, draw_position)`
     / 2^64 against the cumulative normalized weights;
  2. take that source's next row in its own shuffled order, an affine
     permutation `(a*i + b) mod N` reseeded per (seed, source, epoch), sharded
     so shard `s` of `S` reads ordinals `s, s + S, s + 2S, ...` (shard =
     `dp_rank * num_workers + worker_id`, S = `dp_world * num_workers`); a
     source that runs out moves to its own next epoch;
  3. format it (`duo.data.formatting`), drop or truncate it if it is longer
     than a row, and hand it to the packer.

State per worker is the per-source (epoch, position) cursors, the draw
counter, the packer, the rows it has packed but not yet emitted, and a
fingerprint of everything that decides the stream. A changed fingerprint, or a
changed DP size / worker count, refuses to resume rather than silently
continuing a different stream.

Rows are read through HF `datasets` as memory-mapped Arrow (decision 3a): the
first load of a source converts its parquet files to an Arrow cache under
`HF_DATASETS_CACHE`, which then serves random rows without decompressing a row
group per read.

`streaming = True` is for throughput checks only: `_StreamSource` reads the
parquet row groups in file order with pyarrow (shard `s` of `S` takes row
groups `s, s + S, ...`), so nothing is converted or written. There is no
shuffle, no validation split and no exact resume.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset, get_worker_info

from basil_train.duo.data.formatting import ChatTokenizer, Document, format_row
from basil_train.duo.packing import BlockPacker, PackedRow

CANONICAL_COLUMNS = {"pretrain": ("text",), "sft": ("prompt", "reasoning", "answer")}
OPTIONAL_COLUMNS = {"reasoning"}
# Columns of the `_mixture_counts` tensor each batch carries.
COUNT_FIELDS = ("selected", "emitted", "skipped", "truncated")


def hash64(*values: object) -> int:
    data = "\0".join(str(value) for value in values).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def affine(size: int, seed: int, name: str, epoch: int) -> tuple[int, int]:
    """A deterministic O(1)-memory permutation of range(size): (a, b)."""
    if size <= 1:
        return 0, 0
    multiplier = (hash64(seed, name, epoch) | 1) % size or 1
    while math.gcd(multiplier, size) != 1:
        multiplier = (multiplier + 2) % size or 1
    offset = hash64("offset", seed, name, epoch) % size
    return multiplier, offset


def shard_count(total: int, shard: int, count: int) -> int:
    """How many of `range(total)` shard `shard` of `count` owns."""
    return 0 if shard >= total else (total - 1 - shard) // count + 1


def resolve_files(pattern: str) -> list[Path]:
    files = sorted(Path(p) for p in glob.glob(str(Path(pattern).expanduser())))
    files = [f for f in files if f.is_file()]
    if not files:
        raise FileNotFoundError(f"no parquet files match {pattern!r}")
    return files


@dataclass
class SourceSpec:
    """What a source is; `titan.config.DataSource` without the config types."""

    name: str
    path: str
    weight: float = 1.0
    kind: str = "pretrain"
    columns: dict[str, str] | None = None
    val_path: str = ""
    drop_overlength: bool | None = None


class _Source:
    def __init__(self, spec: SourceSpec, split: str, val_ratio: float):
        from datasets import load_dataset

        if spec.kind not in CANONICAL_COLUMNS:
            raise ValueError(
                f"source {spec.name}: kind must be 'pretrain' or 'sft', got {spec.kind!r}"
            )
        if not math.isfinite(spec.weight) or spec.weight <= 0:
            raise ValueError(f"source {spec.name}: weight must be finite and > 0")
        self.spec = spec
        self.name, self.kind, self.weight = spec.name, spec.kind, float(spec.weight)
        explicit_val = bool(spec.val_path)
        pattern = spec.val_path if (split == "valid" and explicit_val) else spec.path
        self.files = resolve_files(pattern)

        rename = dict(spec.columns or {})
        unknown = set(rename) - set(CANONICAL_COLUMNS[spec.kind])
        if unknown:
            raise ValueError(
                f"source {spec.name}: column renames {sorted(unknown)} are not "
                f"{spec.kind} columns {CANONICAL_COLUMNS[spec.kind]}"
            )
        data = load_dataset(
            "parquet", data_files=[str(f) for f in self.files], split="train"
        )
        # canonical -> actual; keep only what formatting reads.
        self.columns: dict[str, str] = {}
        for canonical in CANONICAL_COLUMNS[spec.kind]:
            actual = rename.get(canonical, canonical)
            if actual in data.column_names:
                self.columns[canonical] = actual
            elif canonical not in OPTIONAL_COLUMNS:
                raise ValueError(
                    f"source {spec.name}: no column {actual!r} in {self.files[0]} "
                    f"(has {data.column_names})"
                )
        self.data = data.select_columns(sorted(set(self.columns.values())))

        total = len(self.data)
        if explicit_val:
            self.offset, self.size = 0, total
        else:
            train = total if val_ratio <= 0 else int(total * (1 - val_ratio))
            self.offset, self.size = (0, train) if split == "train" else (train, total - train)
        if not self.size:
            raise ValueError(f"source {spec.name}: {split} split is empty")
        self.epoch = 0
        self.position = 0

    def row(self, index: int) -> dict[str, Any]:
        raw = self.data[self.offset + index]
        return {canonical: raw[actual] for canonical, actual in self.columns.items()}

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "weight": self.weight,
            "columns": self.columns,
            "drop_overlength": self.spec.drop_overlength,
            "offset": self.offset,
            "size": self.size,
            "files": [(str(f), f.stat().st_size) for f in self.files],
        }


class _StreamSource:
    """A source read straight from parquet, row group by row group (see the
    module docstring: `streaming`). Same `size`/`epoch`/`position` fields as
    `_Source`, so the mixture sampler and its counters work unchanged."""

    def __init__(self, spec: SourceSpec):
        import pyarrow.parquet as pq

        if spec.kind not in CANONICAL_COLUMNS:
            raise ValueError(
                f"source {spec.name}: kind must be 'pretrain' or 'sft', got {spec.kind!r}"
            )
        if not math.isfinite(spec.weight) or spec.weight <= 0:
            raise ValueError(f"source {spec.name}: weight must be finite and > 0")
        self.spec = spec
        self.name, self.kind, self.weight = spec.name, spec.kind, float(spec.weight)
        self.files = resolve_files(spec.path)
        rename = dict(spec.columns or {})
        names = pq.read_schema(self.files[0]).names
        self.columns: dict[str, str] = {}
        for canonical in CANONICAL_COLUMNS[spec.kind]:
            actual = rename.get(canonical, canonical)
            if actual in names:
                self.columns[canonical] = actual
            elif canonical not in OPTIONAL_COLUMNS:
                raise ValueError(
                    f"source {spec.name}: no column {actual!r} in {self.files[0]} (has {names})"
                )
        self.groups = [
            (path, group)
            for path in self.files
            for group in range(pq.ParquetFile(path).num_row_groups)
        ]
        self.size = sum(pq.ParquetFile(path).metadata.num_rows for path in self.files)
        self.offset, self.epoch, self.position = 0, 0, 0
        self._rows: list[dict[str, Any]] = []
        self._next_group = None  # the `_batches` generator, made on first read

    def _batches(self, shard: int, count: int):
        """Forever: this shard's row groups in file order, 1024 rows at a time
        (a row group here is 2-4 GB of text; it is never loaded whole)."""
        import pyarrow.parquet as pq

        mine = self.groups[shard % len(self.groups)::count] or self.groups
        columns = sorted(set(self.columns.values()))
        while True:
            for path, group in mine:
                reader = pq.ParquetFile(path)
                yield from reader.iter_batches(
                    batch_size=1024, row_groups=[group], columns=columns
                )

    def next_row(self, shard: int, count: int) -> dict[str, Any]:
        while not self._rows:
            if self._next_group is None:
                self._next_group = self._batches(shard, count)
            raw = next(self._next_group).to_pylist()
            self._rows = [
                {c: r[a] for c, a in self.columns.items()} for r in reversed(raw)
            ]
        self.position += 1
        return self._rows.pop()

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "weight": self.weight,
            "columns": self.columns, "streaming": True,
            "files": [(str(f), f.stat().st_size) for f in self.files],
        }


class ParquetMixtureDataset(IterableDataset, Stateful):
    """Weighted draws over parquet sources, formatted and packed into rows.

    `infinite` training streams wrap forever (each source wraps on its own).
    A finite stream (validation) makes one pass of draws -- as many as the
    sources' local rows combined -- then drains the packer.
    """

    def __init__(
        self,
        sources: list[SourceSpec],
        tokenizer: ChatTokenizer,
        seq_len: int,
        block_size: int,
        *,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        seed: int = 42,
        split: str = "train",
        val_ratio: float = 0.01,
        pack_lookahead: int = 16,
        drop_overlength: bool = True,
        align_prompt_to_block: bool = False,
        infinite: bool = True,
        streaming: bool = False,
        reasoning_drop_prob: float = 0.0,
        reasoning_drop_by_source: dict[str, float] | None = None,
    ):
        if streaming and split != "train":
            raise ValueError("streaming reads have no validation split")
        if split not in ("train", "valid"):
            raise ValueError(f"unknown split {split!r}")
        if not 0 <= val_ratio < 1:
            raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
        if not sources:
            raise ValueError("data.sources is empty: the mixture has no sources")
        names = [s.name for s in sources]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError(f"source names must be unique and non-empty, got {names}")

        self.streaming = streaming
        self.sources = [
            _StreamSource(spec) if streaming else _Source(spec, split, val_ratio)
            for spec in sources
        ]
        total = sum(s.weight for s in self.sources)
        self.probabilities = [s.weight / total for s in self.sources]
        self.tokenizer = tokenizer
        self.seq_len, self.block_size = seq_len, block_size
        self.dp_rank, self.dp_world_size = dp_rank, dp_world_size
        self.seed, self.split, self.infinite = seed, split, infinite
        self.drop_overlength = drop_overlength
        self.align_block = block_size if align_prompt_to_block else None
        self.packer = BlockPacker(
            seq_len, block_size, tokenizer.pad_id, lookahead=pack_lookahead
        )
        self.mixture_source_names = tuple(names)
        by_source = dict(reasoning_drop_by_source or {})
        unknown = set(by_source) - set(names)
        if unknown:
            raise ValueError(
                f"reasoning_drop_by_source names {sorted(unknown)} are not sources {names}"
            )
        probs = [float(by_source.get(n, reasoning_drop_prob)) for n in names]
        if any(not 0.0 <= q <= 1.0 for q in probs):
            raise ValueError(f"reasoning drop probabilities must lie in [0, 1], got {probs}")
        # Validation is fixed: its rows keep their own mode whatever p is.
        self.drop_probs = [q if split == "train" else 0.0 for q in probs]
        self._row_key: tuple = ()

        self.draw_epoch = 0
        self.draw_position = 0
        self.active_shard: tuple[int, int] | None = None
        self.pending: list[PackedRow] = []
        self.pending_counts = [[0] * len(COUNT_FIELDS) for _ in self.sources]
        self.fingerprint = self._fingerprint(val_ratio, pack_lookahead)

    def _fingerprint(self, val_ratio: float, pack_lookahead: int) -> str:
        value = {
            "split": self.split,
            "seed": self.seed,
            "val_ratio": val_ratio,
            "seq_len": self.seq_len,
            "block_size": self.block_size,
            "pack_lookahead": pack_lookahead,
            "drop_overlength": self.drop_overlength,
            "align_prompt_to_block": self.align_block is not None,
            "sft_layout": "no-think-prefill-v1",
            "reasoning_drop": self.drop_probs,
            "tokenizer": self.tokenizer.sha256,
            "special": self.tokenizer.special,
            "sources": [s.describe() for s in self.sources],
        }
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def _worker_shard(self) -> tuple[int, int]:
        worker = get_worker_info()
        count, index = (worker.num_workers, worker.id) if worker else (1, 0)
        return self.dp_rank * count + index, self.dp_world_size * count

    def _choose_source(self, shard: int) -> int:
        value = hash64(
            "mixture", self.seed, self.split, shard, self.draw_epoch,
            self.draw_position,
        ) / 2**64
        cumulative = 0.0
        for index, probability in enumerate(self.probabilities):
            cumulative += probability
            if value < cumulative:
                return index
        return len(self.sources) - 1

    def _next_row(self, source: _Source, shard: int, count: int) -> dict[str, Any]:
        if self.streaming:
            self._row_key = (source.name, source.epoch, shard, source.position)
            return source.next_row(shard, count)
        local = shard_count(source.size, shard, count)
        if not local:
            raise ValueError(
                f"source {source.name} has fewer {self.split} rows ({source.size}) "
                f"than rank/worker shards ({count})"
            )
        if source.position >= local:
            source.epoch += 1
            source.position = 0
        sequence = shard + source.position * count
        a, b = affine(source.size, self.seed, f"{source.name}:{self.split}", source.epoch)
        ordinal = 0 if source.size == 1 else (a * sequence + b) % source.size
        source.position += 1
        self._row_key = (source.name, source.epoch, ordinal)
        return source.row(ordinal)

    def _drops(self, index: int) -> bool:
        """The reasoning-drop coin for the row just read: deterministic in
        (seed, source, epoch, row), so resume and reruns agree."""
        p = self.drop_probs[index]
        if p <= 0.0:
            return False
        return hash64("reasoning-drop", self.seed, self.split, *self._row_key) / 2**64 < p

    def _drop(self, source: _Source) -> bool:
        override = source.spec.drop_overlength
        return self.drop_overlength if override is None else override

    def _draw_document(self, shard: int, count: int) -> Document:
        index = self._choose_source(shard)
        self.draw_position += 1
        counts = self.pending_counts[index]
        counts[0] += 1
        source = self.sources[index]
        # Bounded: one local epoch of unusable rows is an error, not a hang.
        for _ in range(shard_count(source.size, shard, count)):
            doc = format_row(
                self.tokenizer, source.kind, self._next_row(source, shard, count),
                self.align_block, drop=self._drops(index),
            )
            if doc is None:
                counts[2] += 1
                continue
            if len(doc.tokens) > self.seq_len:
                if self._drop(source):
                    counts[2] += 1
                    continue
                # The packer truncates to the row; an SFT row loses its end.
                counts[3] += 1
            counts[1] += 1
            return doc
        raise ValueError(
            f"source {source.name}: no usable row in one local epoch "
            "(all malformed or over-length)"
        )

    def _batch(self, row: PackedRow):
        inputs = {
            "input": torch.tensor(row.tokens, dtype=torch.long),
            "labels": torch.tensor(row.labels, dtype=torch.long),
            "doc_ids": torch.tensor(row.doc_ids, dtype=torch.long),
            "diffusion_mask": torch.tensor(row.diffusion_mask, dtype=torch.bool),
        }
        if self.split == "train":
            # Per source: selected draws, emitted documents, skipped rows,
            # truncated documents -- since the previous emitted row, so the
            # counts reach the trainer only when it consumes the row.
            inputs["_mixture_counts"] = torch.tensor(self.pending_counts, dtype=torch.long)
            self.pending_counts = [[0] * len(COUNT_FIELDS) for _ in self.sources]
        return inputs, inputs["labels"]

    def __iter__(self):
        shard, count = self._worker_shard()
        if self.active_shard not in (None, (shard, count)):
            raise ValueError("Cannot resume with a different rank/worker topology")
        self.active_shard = (shard, count)
        draws_per_epoch = sum(
            shard_count(source.size, shard, count) for source in self.sources
        )
        while True:
            while self.pending:
                yield self._batch(self.pending.pop(0))
            while self.draw_position < draws_per_epoch:
                doc = self._draw_document(shard, count)
                self.pending.extend(self.packer.add(doc.tokens, doc.labels))
                while self.pending:
                    yield self._batch(self.pending.pop(0))
            self.draw_epoch += 1
            self.draw_position = 0
            if self.infinite:
                continue
            self.pending.extend(self.packer.drain())
            while self.pending:
                yield self._batch(self.pending.pop(0))
            self.active_shard = None
            return

    def state_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "draw_epoch": self.draw_epoch,
            "draw_position": self.draw_position,
            "active_shard": self.active_shard,
            "source_cursors": [
                {"epoch": s.epoch, "position": s.position} for s in self.sources
            ],
            "pending_counts": [list(values) for values in self.pending_counts],
            "packer": self.packer.state_dict(),
            "pending": [
                {
                    "tokens": row.tokens,
                    "labels": row.labels,
                    "doc_ids": row.doc_ids,
                    "diffusion_mask": row.diffusion_mask,
                }
                for row in self.pending
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("fingerprint") != self.fingerprint:
            raise ValueError(
                "the data mixture changed since this checkpoint was written "
                "(files, sizes, weights, val_ratio, seq_len, block_size, "
                "tokenizer or alignment); refusing to resume a different stream"
            )
        self.draw_epoch = int(state["draw_epoch"])
        self.draw_position = int(state["draw_position"])
        active = state.get("active_shard")
        self.active_shard = tuple(active) if active is not None else None
        for source, cursor in zip(self.sources, state["source_cursors"], strict=True):
            source.epoch = int(cursor["epoch"])
            source.position = int(cursor["position"])
        self.pending_counts = [list(values) for values in state["pending_counts"]]
        self.packer.load_state_dict(state["packer"])
        self.pending = [
            PackedRow(r["tokens"], r["labels"], r["doc_ids"], r["diffusion_mask"])
            for r in state["pending"]
        ]
