"""One eval job: one lm-eval task, one GPU, one config.

    CUDA_VISIBLE_DEVICES=<gpu> uv run python src/basil_train/scripts/eval_run.py CONFIG --task gsm8k \
        [--shard i/N] [--set inference.loops=1 ...]

Usually started by `src/basil_train/scripts/eval_launch.py`. Writes `<output_dir>/<name>/<task>/`
(with `--shard i/N`, `<task>/shards/<i>-of-<N>/`, which the launcher merges into
`<task>/` once every shard is done; see evaluation.shards):

    results.json    lm-eval's scores and task configs, plus `duo_eval`: the exact
                    resolved eval config, the checkpoint actually loaded, the git
                    commit, the lm-eval version, and every lm-eval default this
                    run overrode for the task (default vs used)
    samples.jsonl   per sample: the raw prompt, the formatted prompt, the full
                    output (reasoning included), the extracted answer, the target
                    and the metrics
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent  # src/basil_train
REPO = PKG.parent.parent
TASKS_DIR = PKG / "evaluation" / "tasks"  # our task definitions


def git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def task_default_config(task: str, task_manager) -> tuple[dict, int | None]:
    """The task's own config before any override (its YAML defaults), and the
    number of docs in its eval split -- None for a group (e.g. mmlu), whose
    first subtask's config stands for the rest."""
    from lm_eval.tasks import get_task_dict

    tasks = get_task_dict([task], task_manager)
    found = []

    def walk(node):
        for value in node.values():
            if isinstance(value, dict):
                walk(value)
            elif hasattr(value, "config"):
                found.append(value)

    walk(tasks)
    if not found:
        raise SystemExit(f"{task!r} has no lm-eval task to run")
    if any(t.config.output_type == "loglikelihood_rolling" for t in found):
        raise SystemExit(f"{task!r} is a perplexity (loglikelihood_rolling) task; not supported")
    single = task in tasks and hasattr(tasks[task], "config")
    return found[0].config.to_dict(), (len(found[0].eval_docs) if single else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--task", required=True)
    p.add_argument("--shard", metavar="i/N", help="run shard i (0-based) of N of the task")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = p.parse_args()

    import lm_eval
    from lm_eval.tasks import TaskManager

    from basil_train.evaluation.config import load_config
    from basil_train.evaluation.lm import DuoLM
    from basil_train.evaluation.output import task_overrides
    from basil_train.evaluation.shards import parse_shard, shard_dir, shard_ids

    cfg = load_config(args.config, args.set)
    if args.task not in cfg.eval.tasks:
        raise SystemExit(f"task {args.task!r} is not in eval.tasks {cfg.eval.tasks}")
    shard = parse_shard(args.shard) if args.shard else None
    out = Path(cfg.eval.output_dir) / cfg.eval.name / args.task
    if shard is not None:
        out = shard_dir(out, *shard)
    out.mkdir(parents=True, exist_ok=True)
    limit = cfg.task_limit(args.task)

    if cfg.eval.allow_code_execution:
        # Code tasks run model-written code (HumanEval, MBPP); opted in by config.
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    if cfg.eval.builtin_tasks:
        task_manager = TaskManager()
        task_source = {"kind": "lm-eval built-in"}
    else:
        tasks_dir = (REPO / cfg.eval.tasks_dir).resolve() if cfg.eval.tasks_dir else TASKS_DIR
        task_manager = TaskManager(include_path=str(tasks_dir), include_defaults=False)
        files = [tasks_dir / f"{args.task}.yaml", tasks_dir / "utils.py",
                 tasks_dir / "data" / f"{args.task}.jsonl"]  # a local eval set, if any
        task_source = {"kind": "ours", "dir": str(tasks_dir), "files": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()}}
    defaults, n_docs = task_default_config(args.task, task_manager)
    if shard is not None and n_docs is None:
        raise SystemExit(f"{args.task!r} is a group of tasks; groups run unsharded (eval.shards = 1)")
    started = time.time()
    if shard is None:
        selection = {"limit": limit or None}
    else:
        doc_ids = shard_ids(n_docs, limit, *shard)
        shard_record = {"index": shard[0], "count": shard[1], "doc_ids": doc_ids}
        if not doc_ids:  # more shards than capped docs: nothing to run
            (out / "samples.jsonl").write_text("")
            (out / "results.json").write_text(json.dumps({"duo_eval": {
                "config": cfg.to_dict(), "task": args.task, "shard": shard_record,
                "empty": True, "git": git_state(), "command": " ".join(sys.argv),
                "seconds": 0.0}}, indent=2))
            return
        selection = {"samples": {args.task: doc_ids}}
    lm = DuoLM(cfg)
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[args.task],
        task_manager=task_manager,
        num_fewshot=cfg.fewshot,
        **selection,
        log_samples=True,
        predict_only=cfg.eval.predict_only,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        random_seed=cfg.inference.seed,
        numpy_random_seed=cfg.inference.seed,
        torch_random_seed=cfg.inference.seed,
        fewshot_random_seed=cfg.inference.seed,
        # predict_only scores nothing, so a code task executes nothing.
        confirm_run_unsafe_code=cfg.eval.allow_code_execution or cfg.eval.predict_only,
    )
    if results is None:  # non-zero ranks; we run one process per job
        return

    record = {
        "results": results.get("results"),
        "n-samples": results.get("n-samples"),
        "configs": results.get("configs"),
        "versions": results.get("versions"),
        "duo_eval": {
            "config": cfg.to_dict(),
            "task": args.task,
            "task_source": task_source,
            "checkpoint_loaded": str(lm.resolved_checkpoint),
            "inference_loops": lm.inference_loops,
            "lm_eval_version": lm_eval.__version__,
            "git": git_state(),
            "command": " ".join(sys.argv),
            "seconds": round(time.time() - started, 1),
            "overrides": task_overrides(defaults, cfg),
        },
    }
    if shard is not None:
        record["duo_eval"]["shard"] = shard_record
    (out / "results.json").write_text(json.dumps(record, indent=2, default=str))

    formatted = {r["context"]: r for r in lm.records}
    logged = results.get("samples") or {}
    with (out / "samples.jsonl").open("w") as f:
        # A group logs its subtasks' samples, each under the subtask's name.
        for task_name, sample in ((n, x) for n in sorted(logged) for x in logged[n]):
            context = sample["arguments"][0][0] if sample.get("arguments") else None
            extra = formatted.get(context, {})
            f.write(json.dumps({
                "task": task_name,
                "doc_id": sample.get("doc_id"),
                "filter": sample.get("filter"),
                "raw_prompt": context,
                "formatted_prompt": extra.get("formatted_prompt"),
                "output": extra.get("output"),
                "generated_tokens": extra.get("generated_tokens"),
                "think_forced_close": extra.get("think_forced_close"),
                "denoising_passes": extra.get("denoising_passes"),
                "blocks": extra.get("blocks"),
                "extracted": sample.get("filtered_resps"),
                "target": sample.get("target"),
                "metrics": {m: sample.get(m) for m in sample.get("metrics", [])},
            }, default=str) + "\n")
    print(json.dumps({"task": args.task, "name": cfg.eval.name,
                      "results": record["results"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
