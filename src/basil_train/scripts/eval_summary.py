"""A table over eval results: one row per (run name, task, metric).

    uv run python src/basil_train/scripts/eval_summary.py [outputs/evals] [--csv out.csv]

Reads every `<output_dir>/<name>/<task>/results.json` and prints the scores
next to the setting that produced them (checkpoint step, weights, think mode,
loops, decoder, few-shot, budget).
"""

import argparse
import csv
import json
import sys
from pathlib import Path


def rows(root: Path):
    for path in sorted(root.glob("*/*/results.json")):
        record = json.loads(path.read_text())
        duo = record.get("duo_eval", {})
        cfg = duo.get("config", {})
        inf, model = cfg.get("inference", {}), cfg.get("model", {})
        task = duo.get("task", path.parent.name)
        fewshot = duo.get("overrides", {}).get("num_fewshot", {}).get("used")
        setting = {
            "name": path.parent.parent.name,
            "task": task,
            "checkpoint": duo.get("checkpoint_loaded", ""),
            "weights": model.get("weights"),
            "think": inf.get("think"),
            "loops": duo.get("inference_loops"),
            "decoder": inf.get("decoder"),
            "num_fewshot": fewshot,
            "max_new_tokens": inf.get("max_new_tokens"),
            "n": (record.get("n-samples") or {}).get(task, {}).get("effective"),
        }
        for metric, value in (record.get("results") or {}).get(task, {}).items():
            # Scores are "<metric>,<filter>"; skip counts such as sample_len.
            if "," not in metric or "_stderr" in metric or not isinstance(value, (int, float)):
                continue
            stderr = record["results"][task].get(metric.replace(",", "_stderr,", 1))
            yield {**setting, "metric": metric, "value": value, "stderr": stderr}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default="outputs/evals")
    p.add_argument("--csv")
    args = p.parse_args()
    table = list(rows(Path(args.root)))
    if not table:
        raise SystemExit(f"no results.json under {args.root}")
    cols = ["name", "task", "metric", "value", "stderr", "think", "loops", "decoder",
            "num_fewshot", "max_new_tokens", "weights", "n", "checkpoint"]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(table)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for row in table:
        cells = [f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in cols]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    sys.exit(main())
