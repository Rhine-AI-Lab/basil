"""The on-disk layout of a tokenized stage, as `duo.data.tokenized` reads it.

    documents/<stage>/<source>/tokens_NNNNN.bin   uint16 LE token ids, whole documents back to back
    documents/<stage>/<source>/index_NNNNN.npy    one INDEX_DTYPE entry per document
    stages/<stage>/plan.json                      source ids -> documents folders, context length, seed
    stages/<stage>/documents.npy, validation.npy  ENTRY_DTYPE entries, in the split's order
"""

import hashlib
from pathlib import Path

import numpy as np

INDEX_DTYPE = np.dtype([("offset", "<u8"), ("length", "<u4"), ("scored_from", "<u4"), ("manifest_row", "<u8")])
ENTRY_DTYPE = np.dtype([("source", "<u2"), ("shard", "<u2"), ("doc", "<u4"), ("start", "<u4"), ("length", "<u4")])
DOC_HASH_BYTES = 16


def doc_hash(tokens) -> bytes:
    """blake2b-128 of a document's token ids as uint16 little-endian."""
    return hashlib.blake2b(np.ascontiguousarray(tokens, dtype="<u2").tobytes(), digest_size=DOC_HASH_BYTES).digest()


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class ShardWriter:
    """Whole documents back to back; a new shard starts once the current one holds `shard_tokens` tokens.

    A shard is written as `*.tmp` and renamed when complete. `shards` lists each finished shard's documents,
    tokens and SHA-256s; `manifest_row` is the document's number in the source (0, 1, ...)."""

    def __init__(self, folder: Path, shard_tokens: int):
        self.folder, self.shard_tokens = Path(folder), int(shard_tokens)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.shards: list[dict] = []
        self.rows = 0
        self.handle = None
        self._open()

    def _open(self):
        self.number = len(self.shards)
        self.tmp = self.folder / f"tokens_{self.number:05d}.bin.tmp"
        self.handle = open(self.tmp, "wb")
        self.index, self.offset = [], 0

    def add(self, tokens, scored_from: int = 0, row: int | None = None) -> tuple[int, int]:
        """Append one document; returns its (shard, doc) position. `row` (default: the document's number)
        is stored as its `manifest_row`."""
        if self.offset >= self.shard_tokens:
            self._close_shard()
            self._open()
        tokens = np.asarray(tokens)
        if len(tokens) and (tokens.min() < 0 or tokens.max() >= 1 << 16):
            raise ValueError("token ids do not fit uint16")
        self.handle.write(tokens.astype("<u2").tobytes())
        self.index.append((self.offset, len(tokens), scored_from, self.rows if row is None else row))
        self.offset += len(tokens)
        self.rows += 1
        return self.number, len(self.index) - 1

    def _close_shard(self):
        self.handle.close()
        self.handle = None
        if not self.index:
            self.tmp.unlink()
            return
        tokens = self.folder / f"tokens_{self.number:05d}.bin"
        index = self.folder / f"index_{self.number:05d}.npy"
        with open(index.with_suffix(".npy.tmp"), "wb") as f:
            np.save(f, np.array(self.index, INDEX_DTYPE))
        self.tmp.rename(tokens)
        index.with_suffix(".npy.tmp").rename(index)
        self.shards.append({"shard": self.number, "documents": len(self.index), "tokens": self.offset,
                            "tokens_sha256": sha256_file(tokens), "index_sha256": sha256_file(index)})

    def close(self) -> list[dict]:
        if self.handle is not None:
            self._close_shard()
        return self.shards
