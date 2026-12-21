"""Run an eval config: its tasks' jobs, spread over the config's idle GPUs.

    uv run python src/basil_train/scripts/eval_launch.py src/basil_train/configs/eval/example.toml \
        [--set inference.loops=1 --set inference.think=false ...] [--dry-run]

Each task in `eval.tasks` is one job (`src/basil_train/scripts/eval_run.py`), or `eval.shards`
jobs that each run every N-th doc (`--shard i/N`). All of them go into one
queue, so the GPUs stay busy until the last job rather than the largest task.
A job starts on a GPU from `eval.gpus` only when that GPU is idle -- under
1 GiB used, checked with nvidia-smi right before launch -- and never on a GPU
running another job of this launcher; otherwise it waits. When a task's last
shard finishes, its shards are merged into `<task>/results.json`
(evaluation.shards). A task whose results.json already exists is skipped, and
so is a finished shard, so re-running resumes a partial sweep. Every other
variation (loops, think mode, decoder, checkpoint) is its own config file or a
`--set` override (which also renames the run; see evaluation.config).
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent  # src/basil_train
REPO = PKG.parent.parent

from basil_train.evaluation.config import load_config  # noqa: E402
from basil_train.evaluation.shards import merge, shard_dir, shards_done  # noqa: E402

IDLE_MIB = 1024


def gpu_memory_used() -> dict[int, int]:
    """MiB used per GPU index."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    used = {}
    for line in out.strip().splitlines():
        index, mib = (part.strip() for part in line.split(","))
        used[int(index)] = int(mib)
    return used


def plan(cfg) -> tuple[list[tuple[str, int | None]], list[str]]:
    """(jobs to run as `(task, shard index or None)`, tasks already done).

    A sharded task whose shards are all done but not yet merged (the launcher
    stopped in between) is merged here and counts as done."""
    root = Path(cfg.eval.output_dir) / cfg.eval.name
    count = cfg.eval.shards
    todo, done = [], []
    for task in cfg.eval.tasks:
        if (root / task / "results.json").exists():
            done.append(task)
        elif count == 1:
            todo.append((task, None))
        else:
            finished = shards_done(root / task, count)
            if len(finished) == count:
                merge(root / task, count)
                done.append(task)
            else:
                todo += [(task, i) for i in range(count) if i not in finished]
    return todo, done


def job_name(task: str, shard: int | None, count: int) -> str:
    return task if shard is None else f"{task} [{shard + 1}/{count}]"


def free_gpu(allowed: list[int], busy: set[int], used=gpu_memory_used) -> int | None:
    """An allowed GPU that is idle and not running one of our jobs."""
    memory = used()
    for gpu in allowed:
        if gpu not in busy and memory.get(gpu, IDLE_MIB) < IDLE_MIB:
            return gpu
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--dry-run", action="store_true", help="print the jobs and exit")
    p.add_argument("--poll", type=int, default=60, help="seconds between GPU checks")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    if not cfg.eval.gpus:
        raise SystemExit("eval.gpus is empty: list the GPUs this eval may use")
    todo, done = plan(cfg)
    root = Path(cfg.eval.output_dir) / cfg.eval.name
    count = cfg.eval.shards
    names = [job_name(task, shard, count) for task, shard in todo]
    print(f"eval {cfg.eval.name}: {len(todo)} jobs to run {names}, {len(done)} tasks done "
          f"{done}; GPUs {cfg.eval.gpus}")
    if args.dry_run or not todo:
        return

    running: dict[int, tuple[tuple[str, int | None], subprocess.Popen]] = {}
    queue = list(todo)
    failed = []
    while queue or running:
        for gpu, ((task, shard), proc) in list(running.items()):
            if proc.poll() is not None:
                status = "done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"{time.strftime('%H:%M:%S')} {job_name(task, shard, count)} on GPU "
                      f"{gpu}: {status}", flush=True)
                del running[gpu]
                if proc.returncode != 0:
                    failed.append(job_name(task, shard, count))
                elif shard is not None and len(shards_done(root / task, count)) == count:
                    merge(root / task, count)
                    print(f"{time.strftime('%H:%M:%S')} {task}: {count} shards merged "
                          f"into {root / task / 'results.json'}", flush=True)
        while queue:
            gpu = free_gpu(cfg.eval.gpus, set(running))
            if gpu is None:
                break
            task, shard = queue.pop(0)
            folder = root / task if shard is None else shard_dir(root / task, shard, count)
            log = folder / "eval.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(PKG / "scripts" / "eval_run.py"), args.config,
                       "--task", task] + [f"--set={item}" for item in args.set]
            if shard is not None:
                command += ["--shard", f"{shard}/{count}"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with log.open("w") as handle:
                proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            running[gpu] = ((task, shard), proc)
            print(f"{time.strftime('%H:%M:%S')} {job_name(task, shard, count)} -> GPU {gpu} "
                  f"(log {log})", flush=True)
        if queue or running:
            time.sleep(args.poll)
    if failed:
        raise SystemExit(f"failed jobs: {failed} (see their eval.log)")
    print(f"eval {cfg.eval.name}: all tasks done; summary: "
          f"uv run python src/basil_train/scripts/eval_summary.py {cfg.eval.output_dir}")


if __name__ == "__main__":
    main()
