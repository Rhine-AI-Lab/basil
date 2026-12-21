"""Block-aligned document packing for training rows.

Documents are packed whole into rows of `seq_len` tokens, with two invariants
the mask and the loss depend on:

  * every document starts at a multiple of `block_size`, so no diffusion block
    holds tokens of two documents: a document whose length is not a multiple
    of `block_size` is padded up to the next block boundary;
  * no document is split across rows, so a row's document set is closed.

Whatever is left at the end of a row is filled with padding that gets a
document id of its own: the mask isolates it and nothing scores it.

`lookahead` controls how rows are filled:

  * 0 -- documents are placed in stream order and the row is emitted as soon
    as the next one does not fit.
  * n -- hold n documents and repeatedly place the *longest* one that still
    fits, emitting the row only once nothing in hand does. With documents of a
    few hundred tokens in 1024-token rows, in-order packing wastes about a fifth
    of every row on tail padding; a window of 16 nearly always has a short
    document to fill the gap.

Lookahead reorders documents relative to the stream -- short ones get pulled
forward into gaps -- but drops none: `drain` empties the pool at epoch end.
Selection is deterministic (longest fitting, earliest on a tie) and the pool is
checkpointed, so a resumed run packs identically to one that never stopped.
"""

from dataclasses import dataclass, field

# Torch's cross_entropy default, and what every label-producing path here emits
# for a position the loss must skip. Lives in this module because it is the only
# one with no dependencies, so the trainer can import it without pulling in a
# dataset or a model.
IGNORE_INDEX = -100


@dataclass
class PackedRow:
    tokens: list[int]
    labels: list[int]
    doc_ids: list[int]
    diffusion_mask: list[bool]
    # Per-token source id (the `source` passed to `add`; -1 on tail padding),
    # only from a packer built with `track_sources`.
    sources: list[int] | None = None


@dataclass
class BlockPacker:
    """Greedy bin-packer over `(tokens, labels)` pairs.

    Feed it with `add`, which yields zero or more complete rows. State is
    plain lists so it round-trips through a checkpoint.
    """

    seq_len: int
    block_size: int
    pad_token_id: int
    ignore_index: int = IGNORE_INDEX
    lookahead: int = 0
    # Carry each document's `source` through to `PackedRow.sources` (for
    # per-source validation). Off, the packer and its state are unchanged.
    track_sources: bool = False

    _tokens: list[int] = field(default_factory=list)
    _labels: list[int] = field(default_factory=list)
    _docs: list[int] = field(default_factory=list)
    _diffusion_mask: list[bool] = field(default_factory=list)
    _next_doc: int = 0
    _pool: list[tuple[list[int], list[int], list[bool]]] = field(default_factory=list)
    _sources: list[int] = field(default_factory=list)
    _pool_sources: list[int] = field(default_factory=list)

    def __post_init__(self):
        if self.seq_len % self.block_size != 0:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be a multiple of block_size "
                f"({self.block_size}); otherwise the row's last block is short "
                "and document starts drift off the block grid"
            )

    @property
    def max_document_len(self) -> int:
        return (self.seq_len // self.block_size) * self.block_size

    def _align(self, tokens, labels, diffusion_mask):
        """Pad a document up to the next multiple of `block_size`."""
        short = -len(tokens) % self.block_size
        if not short:
            return tokens, labels, diffusion_mask
        # The padding completes the document's last diffusion block and is
        # noised and scored with it, so the model learns to emit `pad` after
        # the stop token inside a block.
        return (
            tokens + [self.pad_token_id] * short,
            labels + [self.ignore_index] * short,
            diffusion_mask + [True] * short,
        )

    def add(
        self, tokens: list[int], labels: list[int], source: int = -1
    ) -> list[PackedRow]:
        """Append one document; return the rows it completed.

        Returns a list rather than yielding. A generator would suspend at the
        first yield with the document that *caused* the flush not yet in the
        buffer, so a checkpoint taken there would drop it on resume.
        """
        # The loader drops over-length documents by default
        # (`data.drop_overlength`); this truncation is the opt-out.
        limit = self.max_document_len
        if len(tokens) > limit:
            tokens, labels = tokens[:limit], labels[:limit]
        diffusion_mask = [label != self.ignore_index for label in labels]
        tokens, labels, diffusion_mask = self._align(
            tokens, labels, diffusion_mask
        )

        if self.lookahead > 0:
            self._pool.append((tokens, labels, diffusion_mask))
            if self.track_sources:
                self._pool_sources.append(source)
            rows = []
            # Place only while the pool stays full, so every choice is made
            # against a complete window rather than a draining one.
            while len(self._pool) > self.lookahead:
                rows.extend(self._place())
            return rows

        rows = []
        if len(self._tokens) + len(tokens) > self.seq_len:
            row = self.flush()
            if row is not None:
                rows.append(row)

        self._append(tokens, labels, diffusion_mask, source)

        if len(self._tokens) == self.seq_len:
            row = self.flush()
            if row is not None:
                rows.append(row)
        return rows

    def _append(
        self, tokens: list[int], labels: list[int], diffusion_mask: list[bool],
        source: int = -1,
    ) -> None:
        doc_id = self._next_doc
        self._next_doc += 1
        self._tokens.extend(tokens)
        self._labels.extend(labels)
        self._diffusion_mask.extend(diffusion_mask)
        self._docs.extend([doc_id] * len(tokens))
        if self.track_sources:
            self._sources.extend([source] * len(tokens))

    def _place(self) -> list[PackedRow]:
        """Move one pooled document into the row, or flush to make space.

        Always makes progress: either the pool shrinks by one, or the row is
        emitted. Since no document exceeds `max_document_len == seq_len`, a
        freshly flushed row always has room for the next one, so the caller's
        loop cannot spin.
        """
        remaining = self.seq_len - len(self._tokens)
        best = -1
        for i, (tokens, _, _) in enumerate(self._pool):
            if len(tokens) <= remaining and (best < 0 or len(tokens) > len(self._pool[best][0])):
                best = i
        if best < 0:
            row = self.flush()
            return [row] if row is not None else []

        source = self._pool_sources.pop(best) if self.track_sources else -1
        self._append(*self._pool.pop(best), source)
        if len(self._tokens) == self.seq_len:
            row = self.flush()
            return [row] if row is not None else []
        return []

    def drain(self) -> list[PackedRow]:
        """Empty the pool and the current row. Call at end of epoch.

        `flush` alone is not enough once `lookahead` is set: it emits the row
        being built but would silently discard everything still pooled.
        """
        rows = []
        while self._pool:
            rows.extend(self._place())
        row = self.flush()
        if row is not None:
            rows.append(row)
        return rows

    def flush(self) -> PackedRow | None:
        """Pad the buffer out to `seq_len` and emit it. None if unscorable."""
        if not self._tokens:
            return None
        pad = self.seq_len - len(self._tokens)
        if pad > 0:
            # Sentinel document: isolated by the mask, scored by nothing.
            self._tokens.extend([self.pad_token_id] * pad)
            self._labels.extend([self.ignore_index] * pad)
            # Packed-row tail padding is structural slack, not part of any
            # document or objective.
            self._diffusion_mask.extend([False] * pad)
            self._docs.extend([self._next_doc] * pad)
            self._next_doc += 1
            if self.track_sources:
                self._sources.extend([-1] * pad)

        row = PackedRow(
            self._tokens, self._labels, self._docs, self._diffusion_mask,
            sources=self._sources if self.track_sources else None,
        )
        self._tokens, self._labels, self._docs, self._diffusion_mask = [], [], [], []
        self._sources = []
        self._next_doc = 0

        if not any(row.diffusion_mask):
            return None
        return row

    def state_dict(self) -> dict:
        state = {
            "tokens": list(self._tokens),
            "labels": list(self._labels),
            "diffusion_mask": list(self._diffusion_mask),
            "doc_ids": list(self._docs),
            "next_doc": self._next_doc,
            # Documents drawn from the sampler but not yet placed. They are not
            # recoverable from anywhere else -- the sampler has already moved
            # past them -- so leaving them out drops up to `lookahead`
            # documents on every resume.
            "pool": [
                [list(t), list(l), list(m)] for t, l, m in self._pool
            ],
        }
        if self.track_sources:
            state["sources"] = list(self._sources)
            state["pool_sources"] = list(self._pool_sources)
        return state

    def load_state_dict(self, state: dict) -> None:
        self._tokens = list(state["tokens"])
        self._labels = list(state["labels"])
        self._diffusion_mask = list(state["diffusion_mask"])
        self._docs = list(state["doc_ids"])
        self._next_doc = int(state["next_doc"])
        self._pool = [(list(t), list(l), list(m)) for t, l, m in state["pool"]]
        if self.track_sources:
            self._sources = list(state["sources"])
            self._pool_sources = list(state["pool_sources"])
