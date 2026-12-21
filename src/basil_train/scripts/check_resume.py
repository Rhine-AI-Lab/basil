"""The trainer's resume gate: a run killed after step N and resumed must match
an uninterrupted run at steps N+1..end, value for value.

    GPUS=6,7 DATA_ROOT=... TOKENIZER_PATH=... HF_DATASETS_CACHE=... \
        uv run python src/basil_train/scripts/check_resume.py [--config src/basil_train/configs/debug.toml] [--kill-after 20]

Runs `src/basil_train/scripts/train.sh` three times on the same GPUs: A uninterrupted; B with
the identical config, SIGKILLed (whole process group) once its step-N
checkpoint is complete; then B again, which resumes from step N. Every
metric is logged every step to TensorBoard, and the float32 scalars of A and
B are compared exactly for steps N+1..end.
"""

import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = (
    "loss_metrics/global_avg_loss",
    "grad_norm",
    "lr",
    "loops",
    "n_tokens_seen",
    "n_real_tokens_seen",
    "n_loss_tokens_seen",
    "n_flops_seen",
)


def launch(run, config, port, extra, wait=True):
    env = dict(os.environ, RUN_NAME=run, MODEL_CONFIG=config, MASTER_PORT=str(port),
               EXTRA_ARGS=extra)
    proc = subprocess.Popen(
        ["src/basil_train/scripts/train.sh"], env=env, start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if wait:
        if proc.wait() != 0:
            sys.exit(f"{run} failed; see logs/{run}/train.txt")
    return proc


def scalars(run):
    out = {}
    for folder in sorted(glob.glob(f"outputs/{run}/tb/*")):  # later runs overwrite
        events = EventAccumulator(folder)
        events.Reload()
        for tag in events.Tags()["scalars"]:
            if tag in TAGS or tag.startswith("data/"):
                for e in events.Scalars(tag):
                    out[(tag, e.step)] = e.value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="src/basil_train/configs/debug.toml")
    parser.add_argument("--kill-after", type=int, default=20)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    extra = (
        f"--training.steps {args.steps} --checkpoint.interval {args.kill_after} "
        "--checkpoint.interval_tokens 0 --checkpoint.async_mode disabled "
        "--metrics.log_freq 1 --metrics.enable_tensorboard --metrics.no-enable_wandb "
        f"--validation.freq {10 * args.steps}"
    )
    for run in ("resumeA", "resumeB"):
        shutil.rmtree(f"outputs/{run}", ignore_errors=True)
        shutil.rmtree(f"logs/{run}", ignore_errors=True)

    launch("resumeA", args.config, 29641, extra)
    print("A: uninterrupted run done")

    proc = launch("resumeB", args.config, 29642, extra, wait=False)
    marker = f"outputs/resumeB/checkpoint/step-{args.kill_after}/.metadata"
    while not os.path.isfile(marker):
        if proc.poll() is not None:
            sys.exit("B ended before writing its checkpoint")
        time.sleep(0.5)
    time.sleep(1)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    time.sleep(5)
    print(f"B: killed after its step-{args.kill_after} checkpoint")
    time.sleep(60)  # a new minute: the resumed run gets its own tb folder
    launch("resumeB", args.config, 29643, extra)
    print("B: resumed and finished")

    a, b = scalars("resumeA"), scalars("resumeB")
    tags = sorted({tag for tag, _ in a})
    bad = []
    for step in range(args.kill_after + 1, args.steps + 1):
        for tag in tags:
            if a.get((tag, step)) != b.get((tag, step)):
                bad.append((step, tag, a.get((tag, step)), b.get((tag, step))))
    loops = sorted({int(v) for (tag, _), v in a.items() if tag == "loops"})
    print(f"compared {len(tags)} metrics x {args.steps - args.kill_after} steps; "
          f"loop counts seen: {loops}")
    for row in bad[:20]:
        print("MISMATCH", row)
    print("RESUME GATE:", "PASS" if not bad else f"FAIL ({len(bad)} mismatches)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
