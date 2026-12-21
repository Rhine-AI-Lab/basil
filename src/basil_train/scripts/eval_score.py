"""Score a task's saved outputs: a run made with `eval.predict_only = true`.

    uv run --group eval python src/basil_train/scripts/eval_score.py outputs/evals/<name>/<task> [...]

For each task folder (a merged `results.json` + `samples.jsonl`) it reloads the
task from the task folder the run recorded, so the docs and the scoring are the
run's own (warning if that folder's YAML or utils.py changed since), scores
every sample's `output` with the task's `process_results`, and rewrites
`samples.jsonl` with the metrics and `results.json` with their means and
`mean_stderr` (marked `duo_eval.scored`).

Code tasks (HumanEval, MBPP) EXECUTE THE MODEL-WRITTEN CODE, unsandboxed:
running this script on them is the opt-in (it sets HF_ALLOW_CODE_EVAL=1).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent  # src/basil_train
REPO = PKG.parent.parent


def score(task_dir: Path) -> dict:
    from lm_eval.api.metrics import mean_stderr
    from lm_eval.tasks import TaskManager, get_task_dict

    record = json.loads((task_dir / "results.json").read_text())
    duo = record["duo_eval"]
    task_name, source = duo["task"], duo["task_source"]
    if source.get("kind") != "ours":
        raise SystemExit(f"{task_dir}: scores only our tasks, not {source.get('kind')!r}")
    tasks_dir = Path(source["dir"])
    for name, digest in source["files"].items():
        if hashlib.sha256((tasks_dir / name).read_bytes()).hexdigest() != digest:
            print(f"warning: {tasks_dir / name} changed since the run", file=sys.stderr)
    task = get_task_dict([task_name], TaskManager(include_path=str(tasks_dir),
                                                  include_defaults=False))[task_name]
    docs = list(task.eval_docs)

    with (task_dir / "samples.jsonl").open() as f:
        samples = [json.loads(line) for line in f if line.strip()]
    for sample in samples:
        sample["metrics"] = task.process_results(docs[sample["doc_id"]], [sample["output"]])

    results = {"name": task_name, "alias": task_name, "sample_len": len(samples)}
    for metric in samples[0]["metrics"] if samples else []:
        values = [float(s["metrics"][metric]) for s in samples]
        results[f"{metric},none"] = sum(values) / len(values)
        results[f"{metric}_stderr,none"] = mean_stderr(values)
    record["results"] = {task_name: results}
    duo["scored"] = {"script": "src/basil_train/scripts/eval_score.py", "at": time.strftime("%Y-%m-%d %H:%M:%S")}

    with (task_dir / "samples.jsonl").open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, default=str) + "\n")
    (task_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task_dirs", nargs="+", type=Path)
    args = p.parse_args()
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"  # code tasks: see the module docstring
    for task_dir in args.task_dirs:
        print(json.dumps({str(task_dir): score(task_dir)}, indent=2))


if __name__ == "__main__":
    main()
