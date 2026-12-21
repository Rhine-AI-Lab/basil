"""A stage's pre-tokenized documents, packed into model rows at load time.

Reads the layout the data repo builds (`data/tokenized/<mixture>/`):

    documents/<stage>/<dataset>/
        tokens_NNNNN.bin   uint16 little-endian, whole formatted documents back to back
        index_NNNNN.npy    per document: offset <u8 (tokens), length <u4,
                           scored_from <u4, manifest_row <u8
    stages/<stage>/
        plan.json          source ids -> dataset folders, context length, seed
        documents.npy      training entries, in order:
                           source <u2, shard <u2, doc <u4, start <u4, length <u4
        validation.npy     held-out entries, same fields

A stored document is exactly what `duo.data.formatting.format_row` produces
without alignment; token `p` of a document is scored iff `p >= scored_from`.
An entry takes `[start, start + length)` of its document, so a split document
is several entries. Nothing is padded or packed on disk: this loader adds the
SFT prompt alignment (`align_prompt_to_block`, the same left padding
`format_row` applies) and packs with `duo.packing.BlockPacker`, so the rows are
the ones the parquet loader would build from the same documents in the same
order.

The plan fixes the mixture exactly -- which entries, how many of each source,
any repeats -- in a canonical order; nothing is sampled. The training split
reads it through a seeded pseudorandom permutation (`FeistelPermutation`,
keyed by the plan's `seed` and the pass number, O(1) memory), applied to the
global entry index BEFORE it is divided: shard `s` of `S`
(`dp_rank * num_workers + worker_id` of `dp_world * num_workers`) takes
permuted positions `s, s + S, s + 2S, ...`, so shards are disjoint and together
cover the plan once per pass. Validation reads its entries in plan order.

State per worker is that cursor, the pass number, the packer and its pending
rows, so resume is exact (and refuses a different rank/worker topology).

Equal steps on every rank: each rank's stream is infinite -- when its share of
the plan is used up it starts the next pass (logged) -- and every optimizer
step takes exactly `local_batch_size x accumulation` rows from every rank, so
ranks can never run out at different times or disagree on the step count.
Packing makes ranks consume their shares at slightly different speeds, so set
`training.steps` from the plan's token count (minus a small margin for padding)
and expect at most a few rows per rank to come from the next pass, or a few
entries per rank to go unused.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset, get_worker_info

from basil_train.duo.data.formatting import align_document, sft_layout
from basil_train.duo.data.parquet import hash64
from basil_train.duo.packing import IGNORE_INDEX, BlockPacker, PackedRow

logger = logging.getLogger(__name__)

# Columns of the `_mixture_counts` tensor each batch carries (as the parquet loader).
COUNT_FIELDS = ("selected", "emitted", "skipped", "truncated")
ENTRY_FIELDS = ("source", "shard", "doc", "start", "length")
INDEX_FIELDS = ("offset", "length", "scored_from")
_SHARD = re.compile(r"tokens_(\d+)\.bin$")
_MASK64 = (1 << 64) - 1


def _mix64(value: int) -> int:
    """splitmix64's finalizer: a fast, well-mixed 64-bit hash of an integer."""
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


class FeistelPermutation:
    """A seeded pseudorandom permutation of `range(size)` in O(1) memory.

    A 4-round Feistel network over the smallest even-bit domain >= size, with
    cycle walking back into range: a bijection whatever the round function, and
    unlike an affine map `(a*i + b) mod n` it has no stride, so a plan stored
    grouped by source comes out evenly interleaved.
    """

    def __init__(self, size: int, *key: int):
        if size < 1:
            raise ValueError("cannot permute an empty range")
        self.size = size
        bits = max(2, (size - 1).bit_length())
        bits += bits % 2
        self.half = bits // 2
        self.mask = (1 << self.half) - 1
        seed = 0
        for part in key:
            seed = _mix64(seed ^ (int(part) & _MASK64))
        self.keys = [_mix64(seed ^ round_) for round_ in range(4)]

    def __call__(self, index: int) -> int:
        if not 0 <= index < self.size:
            raise IndexError(index)
        value = index
        while True:
            left, right = value >> self.half, value & self.mask
            for key in self.keys:
                left, right = right, left ^ (_mix64(right ^ key) & self.mask)
            value = (left << self.half) | right
            if value < self.size:
                return value


def _source_dirs(plan: dict[str, Any], root: Path, stage: str) -> list[tuple[str, Path]]:
    """`(name, folder)` per source id, from `plan["sources"]` in id order.

    An entry is a dataset name (resolved to `documents/<stage>/<name>`) or a
    dict with `name` and optionally `id` and `documents_dir` / `path`
    (relative to the mixture root)."""
    sources = plan.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("plan.json has no 'sources' list mapping source ids to datasets")
    if all(isinstance(s, dict) and "id" in s for s in sources):
        sources = sorted(sources, key=lambda s: int(s["id"]))
        if [int(s["id"]) for s in sources] != list(range(len(sources))):
            raise ValueError("plan.json source ids must be 0..n-1")
    out = []
    for source in sources:
        if isinstance(source, str):
            name, rel = source, None
        else:
            name = source.get("name") or source.get("dataset")
            rel = source.get("documents_dir") or source.get("path")
        if not name:
            raise ValueError(f"plan.json source without a name: {source!r}")
        folder = root / rel if rel else root / "documents" / stage / name
        if not folder.is_dir():
            raise ValueError(f"source {name}: no documents folder {folder}")
        out.append((name, folder))
    return out


class _Documents:
    """One dataset's token shards and document index, opened lazily per process."""

    def __init__(self, name: str, folder: Path):
        self.name, self.folder = name, folder
        self.shards: dict[int, tuple[Path, Path]] = {}
        for path in sorted(folder.glob("tokens_*.bin")):
            number = int(_SHARD.search(path.name).group(1))
            index = path.with_name(path.name.replace("tokens_", "index_")).with_suffix(".npy")
            if not index.exists():
                raise ValueError(f"source {name}: {path.name} has no {index.name}")
            self.shards[number] = (path, index)
        if not self.shards:
            raise ValueError(f"source {name}: no tokens_*.bin in {folder}")
        self._open: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __getstate__(self):  # memmaps are reopened in each worker
        return {**self.__dict__, "_open": {}}

    def _shard(self, shard: int) -> tuple[np.ndarray, np.ndarray]:
        if shard not in self._open:
            if shard not in self.shards:
                raise ValueError(f"source {self.name}: entry names missing shard {shard}")
            tokens_path, index_path = self.shards[shard]
            index = np.load(index_path, mmap_mode="r")
            missing = [f for f in INDEX_FIELDS if f not in (index.dtype.names or ())]
            if missing:
                raise ValueError(f"{index_path}: index lacks fields {missing}")
            tokens = np.memmap(tokens_path, dtype="<u2", mode="r")
            self._open[shard] = (tokens, index)
        return self._open[shard]

    def piece(self, shard: int, doc: int, start: int, length: int) -> tuple[np.ndarray, int]:
        """Tokens `[start, start + length)` of a document, and its `scored_from`."""
        tokens, index = self._shard(shard)
        record = index[doc]
        doc_length = int(record["length"])
        if start + length > doc_length:
            raise ValueError(
                f"source {self.name}: entry [{start}, {start + length}) exceeds "
                f"document {shard}/{doc} of length {doc_length}"
            )
        offset = int(record["offset"]) + start
        return np.asarray(tokens[offset:offset + length]), int(record["scored_from"])


class TokenizedStageDataset(IterableDataset, Stateful):
    """A stage's documents, in plan order, formatted to labels and packed."""

    def __init__(
        self,
        stage_dir: str | Path,
        pad_id: int,
        seq_len: int,
        block_size: int,
        *,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        split: str = "train",
        pack_lookahead: int = 16,
        align_prompt_to_block: bool = False,
        infinite: bool = True,
        sft_ids: tuple[int, int, list[int]] | None = None,
        reasoning_drop_prob: float = 0.0,
        reasoning_drop_by_source: dict[str, float] | None = None,
    ):
        """`sft_ids` = (`<think>` id, `</think>` id, separator ids): lays SFT
        documents out in their think / no-think mode (`duo.data.formatting.
        sft_layout`); None keeps the stored layout. `reasoning_drop_prob` (and
        per-source overrides by plan name) puts that fraction of reasoning rows
        in no-think mode, deterministically per (seed, document, pass); the
        validation split never drops."""
        if split not in ("train", "valid"):
            raise ValueError(f"unknown split {split!r}")
        self.stage_dir = Path(stage_dir)
        plan_path = self.stage_dir / "plan.json"
        if not plan_path.exists():
            raise ValueError(f"{self.stage_dir} is not a stage folder: no plan.json")
        plan = json.loads(plan_path.read_text())
        root = self.stage_dir.parent.parent
        stage = plan.get("stage") or self.stage_dir.name
        context = plan.get("context_length") or plan.get("seq_len")
        if context is not None and int(context) > seq_len:
            raise ValueError(
                f"the plan admits documents up to {context} tokens but "
                f"training.seq_len is {seq_len}: they would not fit a row"
            )

        named = _source_dirs(plan, root, stage)
        self.sources = [_Documents(name, folder) for name, folder in named]
        self.mixture_source_names = tuple(name for name, _ in named)

        entries_path = self.stage_dir / ("documents.npy" if split == "train" else "validation.npy")
        self.entries = np.load(entries_path, mmap_mode="r")
        missing = [f for f in ENTRY_FIELDS if f not in (self.entries.dtype.names or ())]
        if missing:
            raise ValueError(f"{entries_path}: entries lack fields {missing}")
        if not len(self.entries):
            raise ValueError(f"{entries_path} is empty")

        self.pad_id = pad_id
        self.seq_len, self.block_size = seq_len, block_size
        self.align_block = block_size if align_prompt_to_block else None
        self.dp_rank, self.dp_world_size = dp_rank, dp_world_size
        self.split, self.infinite = split, infinite
        self.sft_ids = sft_ids
        by_source = dict(reasoning_drop_by_source or {})
        unknown = set(by_source) - set(self.mixture_source_names)
        # Only training drops, so only its names must match: a validation
        # split -- possibly another stage's, as an extra set -- ignores them.
        if unknown and split == "train":
            raise ValueError(
                f"reasoning_drop_by_source names {sorted(unknown)} are not sources of "
                f"this stage {list(self.mixture_source_names)}"
            )
        probs = [by_source.get(n, reasoning_drop_prob) for n in self.mixture_source_names]
        if any(not 0.0 <= float(q) <= 1.0 for q in probs):
            raise ValueError(f"reasoning drop probabilities must lie in [0, 1], got {probs}")
        if probs and any(probs) and sft_ids is None:
            raise ValueError("a reasoning drop needs sft_ids")
        # Validation is fixed: its rows keep their own mode whatever p is.
        self.drop_probs = [float(q) if split == "train" else 0.0 for q in probs]
        self.seed = int(plan.get("seed", 0))
        self._permutation: tuple[int, FeistelPermutation] | None = None
        # Validation rows carry each token's source id, for per-source losses.
        self.packer = BlockPacker(
            seq_len, block_size, pad_id, lookahead=pack_lookahead,
            track_sources=split != "train",
        )

        self.position = 0  # this worker's entries consumed, in the current pass
        self.passes = 0
        self.active_shard: tuple[int, int] | None = None
        self.pending: list[PackedRow] = []
        self.pending_counts = [[0] * len(COUNT_FIELDS) for _ in self.sources]

    def _worker_shard(self) -> tuple[int, int]:
        worker = get_worker_info()
        count, index = (worker.num_workers, worker.id) if worker else (1, 0)
        return self.dp_rank * count + index, self.dp_world_size * count

    def _entry(self, position: int):
        """The entry at global position `position` of the current pass."""
        if self.split != "train":
            return self.entries[position]
        if self._permutation is None or self._permutation[0] != self.passes:
            self._permutation = (
                self.passes, FeistelPermutation(len(self.entries), self.seed, self.passes)
            )
        return self.entries[self._permutation[1](position)]

    def _document(self, entry) -> tuple[list[int], list[int]] | None:
        """`(tokens, labels)` for one entry, aligned when asked; None if it
        cannot fit a row (counted as skipped)."""
        source = int(entry["source"])
        start, length = int(entry["start"]), int(entry["length"])
        tokens, scored_from = self.sources[source].piece(
            int(entry["shard"]), int(entry["doc"]), start, length
        )
        tokens = tokens.astype(np.int64).tolist()
        if start == 0 and 0 < scored_from < length:
            # A whole SFT document: its mode (format_sft's layout), then the
            # alignment computed from the final context.
            if self.sft_ids is not None:
                think, think_end, separator = self.sft_ids
                tokens, scored_from = sft_layout(
                    tokens, scored_from, think, think_end, separator,
                    drop=self._drops(entry),
                )
            doc = align_document(tokens, scored_from, self.pad_id, self.align_block)
            tokens, labels = doc.tokens, doc.labels
        else:
            # Pretraining text, or a piece of a split document: score by the
            # document position; only a piece at the head carries a context.
            labels = [
                t if start + i >= scored_from else IGNORE_INDEX
                for i, t in enumerate(tokens)
            ]
        if len(tokens) > self.seq_len:
            return None
        return tokens, labels

    def _drops(self, entry) -> bool:
        """This pass's reasoning-drop coin for one document: deterministic in
        (seed, source, shard, doc, pass), so resume and reruns agree."""
        p = self.drop_probs[int(entry["source"])]
        if p <= 0.0:
            return False
        value = hash64(
            "reasoning-drop", self.seed, int(entry["source"]), int(entry["shard"]),
            int(entry["doc"]), self.passes,
        ) / 2**64
        return value < p

    def _batch(self, row: PackedRow):
        inputs = {
            "input": torch.tensor(row.tokens, dtype=torch.long),
            "labels": torch.tensor(row.labels, dtype=torch.long),
            "doc_ids": torch.tensor(row.doc_ids, dtype=torch.long),
            "diffusion_mask": torch.tensor(row.diffusion_mask, dtype=torch.bool),
        }
        if row.sources is not None:
            inputs["_sources"] = torch.tensor(row.sources, dtype=torch.long)
        if self.split == "train":
            inputs["_mixture_counts"] = torch.tensor(self.pending_counts, dtype=torch.long)
            self.pending_counts = [[0] * len(COUNT_FIELDS) for _ in self.sources]
        return inputs, inputs["labels"]

    def __iter__(self):
        shard, count = self._worker_shard()
        if self.active_shard not in (None, (shard, count)):
            raise ValueError("Cannot resume with a different rank/worker topology")
        self.active_shard = (shard, count)
        local = len(range(shard, len(self.entries), count))
        if not local:
            raise ValueError(
                f"{len(self.entries)} {self.split} entries for {count} rank/worker shards"
            )
        while True:
            while self.pending:
                yield self._batch(self.pending.pop(0))
            while self.position < local:
                entry = self._entry(shard + self.position * count)
                self.position += 1
                counts = self.pending_counts[int(entry["source"])]
                counts[0] += 1
                doc = self._document(entry)
                if doc is None:
                    counts[2] += 1
                    continue
                counts[1] += 1
                self.pending.extend(self.packer.add(*doc, source=int(entry["source"])))
                while self.pending:
                    yield self._batch(self.pending.pop(0))
            self.passes += 1
            self.position = 0
            if self.infinite:
                if self.split == "train":
                    logger.warning(
                        f"{self.stage_dir.name}: shard {shard}/{count} finished pass "
                        f"{self.passes} over the plan's entries; starting again"
                    )
                continue
            self.pending.extend(self.packer.drain())
            while self.pending:
                yield self._batch(self.pending.pop(0))
            self.active_shard = None
            return

    def state_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "passes": self.passes,
            "active_shard": self.active_shard,
            "pending_counts": [list(v) for v in self.pending_counts],
            "packer": self.packer.state_dict(),
            "pending": [
                {"tokens": r.tokens, "labels": r.labels, "doc_ids": r.doc_ids,
                 "diffusion_mask": r.diffusion_mask,
                 **({"sources": r.sources} if r.sources is not None else {})}
                for r in self.pending
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.position = int(state["position"])
        self.passes = int(state["passes"])
        active = state.get("active_shard")
        self.active_shard = tuple(active) if active is not None else None
        self.pending_counts = [list(v) for v in state["pending_counts"]]
        self.packer.load_state_dict(state["packer"])
        self.pending = [
            PackedRow(r["tokens"], r["labels"], r["doc_ids"], r["diffusion_mask"],
                      sources=r.get("sources"))
            for r in state["pending"]
        ]
