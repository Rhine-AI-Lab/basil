"""One task split into shards, each its own job, and merged back into one result.

A shard is every `count`-th doc of the task's (capped) eval set, starting at
`index`: interleaved rather than contiguous, so problems that are harder in one
stretch of the dataset spread over all shards. A sharded task writes

    <task>/shards/<index>-of-<count>/results.json, samples.jsonl, eval.log

and `merge` turns them into the usual `<task>/results.json` and samples.jsonl.
Every task here scores with per-sample means (`aggregation: mean`), so the
merged scores are what one job over all docs would have reported: the mean of
the per-sample values, and lm-eval's own `mean_stderr`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def shard_ids(n_docs: int, limit: int, index: int, count: int) -> list[int]:
    """The doc ids of shard `index` of `count`, after capping at `limit` (0: all)."""
    if not 0 <= index < count:
        raise ValueError(f"shard index {index} outside 0..{count - 1}")
    total = min(n_docs, limit) if limit else n_docs
    return list(range(index, total, count))


def shard_dir(task_dir: Path, index: int, count: int) -> Path:
    return Path(task_dir) / "shards" / f"{index}-of-{count}"


def parse_shard(text: str) -> tuple[int, int]:
    """`"i/N"` -> `(i, N)`."""
    index, sep, count = text.partition("/")
    if not sep or not index.isdigit() or not count.isdigit() or int(count) < 1:
        raise ValueError(f"--shard expects i/N, got {text!r}")
    if int(index) >= int(count):
        raise ValueError(f"shard index {index} outside 0..{int(count) - 1}")
    return int(index), int(count)


def shards_done(task_dir: Path, count: int) -> list[int]:
    return [i for i in range(count) if (shard_dir(task_dir, i, count) / "results.json").exists()]


def _mean_stderr(values: list[float]) -> float | str:
    """lm-eval's `mean_stderr`: sample standard deviation over sqrt(n)."""
    n = len(values)
    if n < 2:
        return "N/A"
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) / math.sqrt(n)


def merge(task_dir: Path, count: int) -> dict:
    """Merge the `count` shards of one task into `<task_dir>/results.json` and
    `samples.jsonl`; returns the merged record."""
    task_dir = Path(task_dir)
    missing = sorted(set(range(count)) - set(shards_done(task_dir, count)))
    if missing:
        raise ValueError(f"{task_dir}: shards {missing} of {count} have no results.json")
    records, samples = [], []
    for index in range(count):
        folder = shard_dir(task_dir, index, count)
        records.append(json.loads((folder / "results.json").read_text()))
        with (folder / "samples.jsonl").open() as f:
            samples += [json.loads(line) for line in f if line.strip()]

    expected = sorted(i for r in records for i in r["duo_eval"]["shard"]["doc_ids"])
    # A shard past the end of a capped set ran nothing and loaded no model.
    records = [r for r in records if not r["duo_eval"].get("empty")]
    if not records:
        raise ValueError(f"{task_dir}: every shard is empty")
    first = records[0]
    duo = first["duo_eval"]
    task = duo["task"]
    for record in records[1:]:
        other = record["duo_eval"]
        for key in ("config", "task", "checkpoint_loaded", "inference_loops", "task_source"):
            if other.get(key) != duo.get(key):
                raise ValueError(f"{task_dir}: shards disagree on {key}")
    # lm-eval logs a doc once per filter; every filter must hold every doc once.
    filters = sorted({s.get("filter") or "none" for s in samples})
    for filt in filters:
        got = sorted(s["doc_id"] for s in samples if (s.get("filter") or "none") == filt)
        if got != expected:
            raise ValueError(f"{task_dir}: the shards' samples are not their doc ids "
                             f"exactly once (filter {filt!r})")

    samples.sort(key=lambda s: (s["doc_id"], s.get("filter") or "none"))
    metric_list = (first.get("configs") or {}).get(task, {}).get("metric_list") or []
    results = {"name": task, "alias": first["results"][task].get("alias", task),
               "sample_len": len(expected)}
    for entry in metric_list:
        metric = entry["metric"]
        if metric == "bypass":  # predict_only: nothing scored (src/basil_train/scripts/eval_score.py)
            continue
        if entry.get("aggregation", "mean") != "mean":
            raise ValueError(f"{task}: {metric} aggregates by {entry['aggregation']!r}; "
                             "only per-sample means merge exactly")
        for filt in filters:
            values = [float(s["metrics"][metric]) for s in samples
                      if (s.get("filter") or "none") == filt]
            results[f"{metric},{filt}"] = sum(values) / len(values)
            results[f"{metric}_stderr,{filt}"] = _mean_stderr(values)

    merged = dict(first)
    merged["results"] = {task: results}
    n_samples = dict((first.get("n-samples") or {}).get(task, {}))
    n_samples["effective"] = len(expected)
    merged["n-samples"] = {task: n_samples}
    shards = []
    for record in records:
        d = record["duo_eval"]
        shards.append({"index": d["shard"]["index"], "n": len(d["shard"]["doc_ids"]),
                       "seconds": d["seconds"], "command": d["command"], "git": d["git"]})
    merged["duo_eval"] = {
        **{k: v for k, v in duo.items() if k not in ("shard", "seconds", "command", "git")},
        "seconds": max(s["seconds"] for s in shards),  # wall clock, if run side by side
        "gpu_seconds": round(sum(s["seconds"] for s in shards), 1),
        "shards": shards,
    }
    (task_dir / "results.json").write_text(json.dumps(merged, indent=2, default=str))
    with (task_dir / "samples.jsonl").open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, default=str) + "\n")
    return merged
