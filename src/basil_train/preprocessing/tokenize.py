"""Tokenize jsonl / parquet files into a stage the trainer reads (`data.tokenized_stage`).

    uv run --extra train python src/basil_train/scripts/tokenize_data.py OUT_ROOT --stage finetune \\
        --seq-len 8192 --source mydata='data/train-*.jsonl' [--source other=sft:more.parquet ...]

Each `--source NAME=[KIND:]FILES` is one dataset: a file, a glob, or several
separated by commas, read in sorted order. KIND is the row format, detected from
the first row when left out:

    pretrain   {"text": ...}                                    every token scored
    sft        {"prompt": ..., "reasoning": ..., "answer": ...} the reply scored
               (`reasoning` optional: missing, null or "" trains no-think mode)

Rows are formatted exactly as Basil-1B's data was (`duo.data.formatting.format_row`,
the tokenizer's chat template) and written in the layout `duo.data.tokenized`
reads:

    OUT_ROOT/documents/<stage>/<name>/tokens_NNNNN.bin, index_NNNNN.npy
    OUT_ROOT/stages/<stage>/plan.json, documents.npy, validation.npy

Then point a config at it: `data.tokenized_stage = "OUT_ROOT/stages/<stage>"`.
A document that cannot fit one training row of `--seq-len` tokens is dropped
(chat documents keep `block_size` tokens of room for the prompt alignment the
loader adds). `--valid-fraction` of each source (at most `--valid-max`
documents) is held out for validation, chosen by a hash of the row, so a
rerun picks the same rows. The tokenizer defaults to the one released with
Basil-1B; it must be the tokenizer of the checkpoint you fine-tune.
"""

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from basil_train.duo.data.formatting import ChatTokenizer, format_row
from basil_train.preprocessing.layout import ENTRY_DTYPE, ShardWriter

SPECIAL = dict(
    im_start="<|im_start|>", im_end="<|im_end|>", think="<think>",
    think_end="</think>", eos="<|endoftext|>", pad="<|pad|>",
)
SHARD_TOKENS = 1 << 30  # ~2 GB of uint16 per shard


def resolve_tokenizer(spec: str) -> str:
    """A local tokenizer folder / tokenizer.json, or a Hugging Face checkpoint's `tokenizer/`."""
    if Path(spec).expanduser().exists():
        return str(Path(spec).expanduser())
    from huggingface_hub import snapshot_download

    repo, _, revision = spec.partition("@")
    root = snapshot_download(repo_id=repo, revision=revision or None, allow_patterns=["tokenizer/*"])
    return str(Path(root) / "tokenizer")


def parse_source(spec: str) -> tuple[str, str | None, list[str]]:
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise SystemExit(f"--source {spec!r}: expected NAME=[KIND:]FILES")
    kind = None
    head, sep, tail = rest.partition(":")
    if sep and head in ("pretrain", "sft"):
        kind, rest = head, tail
    files = sorted({f for pattern in rest.split(",") for f in glob.glob(pattern)})
    if not files:
        raise SystemExit(f"--source {name}: no files match {rest!r}")
    return name, kind, files


def read_rows(path: str):
    if path.endswith((".jsonl", ".json")):
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif path.endswith(".parquet"):
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    else:
        raise SystemExit(f"{path}: expected .jsonl or .parquet")


def detect_kind(row: dict) -> str:
    if "prompt" in row and "answer" in row:
        return "sft"
    if "text" in row:
        return "pretrain"
    raise SystemExit(f"cannot tell the row format from columns {sorted(row)}; "
                     "expected `text`, or `prompt` + `answer` (+ `reasoning`)")


def held_out(seed: int, name: str, row: int, fraction: float) -> bool:
    digest = hashlib.blake2b(f"{seed}/{name}/{row}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") / 2**64 < fraction


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="output root (gets documents/ and stages/)")
    parser.add_argument("--stage", default="finetune", help="stage name (default: finetune)")
    parser.add_argument("--source", action="append", required=True, help="NAME=[KIND:]FILES")
    parser.add_argument("--seq-len", type=int, default=8192, help="the training row length (training.seq_len)")
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--valid-fraction", type=float, default=0.01)
    parser.add_argument("--valid-max", type=int, default=1000, help="validation documents per source, at most")
    parser.add_argument("--seed", type=int, default=0, help="validation split and training order")
    parser.add_argument("--tokenizer", default="Rhine-AI/basil-1b",
                        help="tokenizer folder, or a Hugging Face checkpoint (default: Rhine-AI/basil-1b)")
    args = parser.parse_args()

    tok = ChatTokenizer(resolve_tokenizer(args.tokenizer), SPECIAL)
    think = tok.ids["think"]
    if max(tok.ids.values()) >= 1 << 16 or tok.tokenizer.get_vocab_size() > 1 << 16:
        raise SystemExit("the token ids do not fit uint16")
    out = Path(args.out)
    sources = [parse_source(s) for s in args.source]
    if len({name for name, _, _ in sources}) != len(sources):
        raise SystemExit("source names must be unique")

    train, valid, plan_sources = [], [], []
    for source_id, (name, kind, files) in enumerate(sources):
        writer = ShardWriter(out / "documents" / args.stage / name, SHARD_TOKENS)
        counts = dict(rows=0, train=0, valid=0, tokens=0, too_long=0, unusable=0)
        row_id = -1
        for path in files:
            for row in read_rows(path):
                row_id += 1
                counts["rows"] += 1
                kind = kind or detect_kind(row)
                doc = format_row(tok, kind, row)
                if doc is None:
                    counts["unusable"] += 1
                    continue
                tokens = list(doc.tokens)
                if kind == "pretrain":
                    scored_from, limit = 0, args.seq_len
                else:
                    # The template's `<think>` opens the reply; the loader lays the
                    # document out in think / no-think mode from there.
                    scored_from, limit = tokens.index(think), args.seq_len - args.block_size
                if len(tokens) > limit:
                    counts["too_long"] += 1
                    continue
                shard, doc_index = writer.add(tokens, scored_from, row=row_id)
                entry = (source_id, shard, doc_index, 0, len(tokens))
                if counts["valid"] < args.valid_max and held_out(args.seed, name, row_id, args.valid_fraction):
                    valid.append(entry)
                    counts["valid"] += 1
                else:
                    train.append(entry)
                    counts["train"] += 1
                    counts["tokens"] += len(tokens)
        writer.close()
        plan_sources.append({"id": source_id, "name": name, "kind": kind,
                             "documents_dir": f"documents/{args.stage}/{name}", **counts})
        print(f"{name} ({kind}): {counts['train']:,} training documents ({counts['tokens']:,} tokens), "
              f"{counts['valid']:,} validation; dropped {counts['too_long']:,} too long, "
              f"{counts['unusable']:,} without the required fields")

    if not train:
        raise SystemExit("no training documents")
    stage = out / "stages" / args.stage
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "plan.json").write_text(json.dumps({
        "stage": args.stage,
        "context_length": args.seq_len,
        "seed": args.seed,
        "sources": plan_sources,
    }, indent=1))
    np.save(stage / "documents.npy", np.array(train, ENTRY_DTYPE))
    np.save(stage / "validation.npy", np.array(valid, ENTRY_DTYPE))
    total = sum(e[4] for e in train)
    print(f"{stage}: {len(train):,} training documents ({total:,} tokens), {len(valid):,} validation")
    print(f'data.tokenized_stage = "{stage.resolve()}"')


if __name__ == "__main__":
    main()
