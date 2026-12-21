"""Packing statistics for a run's data mixture, before launching it.

    uv run python src/basil_train/scripts/check_packing.py --job.config_file src/basil_train/configs/duodit_1b_w2048.toml \
        --job.config_file src/basil_train/configs/stages/sft.toml [--rows 200] [trainer overrides...]

Resolves the layered config exactly as the trainer does, draws `--rows` packed
rows from the training split on rank 0 of 1, and reports what a row holds:
documents per row, and how its positions split into corpus tokens, alignment
pad (scored), row-tail pad (unscored), clean context (prompts) and scored
targets -- plus per-source draw/skip/truncate counts and document lengths.
"""

import argparse
import sys

import numpy as np

from basil_train.titan.components.dataloader import build_dataset, build_tokenizer
from basil_train.titan.config import ConfigManager


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rows", type=int, default=200)
    ours, rest = parser.parse_known_args()
    cfg = ConfigManager().parse_args(rest)
    tok = build_tokenizer(cfg)
    dataset = build_dataset(cfg, tok, dp_rank=0, dp_world_size=1, split="train")
    names = dataset.mixture_source_names
    counts = np.zeros((len(names), 4), dtype=np.int64)
    seq = cfg.training.seq_len
    totals = dict(rows=0, docs=0, real=0, align_pad=0, tail_pad=0, context=0, scored=0)
    doc_lengths = []
    it = iter(dataset)
    for _ in range(ours.rows):
        row, _ = next(it)
        counts += row["_mixture_counts"].numpy()
        tokens, mask = row["input"].numpy(), row["diffusion_mask"].numpy()
        labels, doc = row["labels"].numpy(), row["doc_ids"].numpy()
        pad = tokens == tok.pad_id
        starts = np.flatnonzero(np.r_[True, doc[1:] != doc[:-1]])
        lengths = np.diff(np.r_[starts, seq])
        tail = pad & ~mask & (doc == doc[-1]) if pad[-1] and not mask[-1] else np.zeros(seq, bool)
        totals["rows"] += 1
        totals["docs"] += len(starts) - int(tail.any())
        totals["real"] += int((~pad).sum())
        totals["align_pad"] += int((pad & mask).sum())
        totals["tail_pad"] += int(tail.sum())
        totals["scored"] += int(mask.sum())
        totals["context"] += int((~mask & (labels == -100) & ~tail).sum())
        doc_lengths += lengths[: len(lengths) - int(tail.any())].tolist()

    positions = totals["rows"] * seq
    pct = lambda n: f"{100 * n / positions:5.1f}%"
    lengths = np.array(doc_lengths)
    print(f"seq_len {seq}, block_size {cfg.diffusion.block_size}, "
          f"lookahead {cfg.data.pack_lookahead}, align_prompt_to_block "
          f"{cfg.data.align_prompt_to_block}, {totals['rows']} rows")
    print(f"documents/row {totals['docs'] / totals['rows']:.2f}; packed length "
          f"median {int(np.median(lengths))} mean {lengths.mean():.0f} max {lengths.max()}")
    print(f"corpus tokens {pct(totals['real'])} | alignment pad (scored) "
          f"{pct(totals['align_pad'])} | row-tail pad {pct(totals['tail_pad'])}")
    print(f"scored {pct(totals['scored'])} | clean context (prompts + their pads) "
          f"{pct(totals['context'])}")
    print(f"{'source':>24} {'selected':>9} {'emitted':>8} {'skipped':>8} {'truncated':>9}")
    for name, (selected, emitted, skipped, truncated) in zip(names, counts):
        print(f"{name:>24} {selected:>9} {emitted:>8} {skipped:>8} {truncated:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
