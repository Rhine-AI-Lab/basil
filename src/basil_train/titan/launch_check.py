"""Pre-launch checks and `--summary` for `src/basil_train/scripts/train.sh`.

    python -m basil_train.titan.launch_check RUN_NAME [--summary] <trainer args...>

Resolves the layered config exactly as the trainer will, then refuses to
start a stage whose `init_from` is missing, or whose checkpoint folder is the
one `init_from` points into (the trainer would resume the previous stage
instead of starting this one). `--summary` prints the resolved run, where it
initializes from, and the last logged step, and exits.
"""

import json
import os
import re
import sys

from basil_train.titan.components.checkpoint import find_latest_step, resolve_checkpoint_folder
from basil_train.titan.config import ConfigManager


def last_logged_step(log_file: str) -> int | None:
    if not os.path.isfile(log_file):
        return None
    last = None
    with open(log_file, errors="replace") as f:
        for line in f:
            if m := re.search(r"step:\s*(\d+)\s+loss", line):
                last = int(m.group(1))
    return last


def main(argv: list[str]) -> int:
    run_name, flag, *args = argv
    if flag and flag != "--summary":
        args = [flag, *args]
    try:
        cfg = ConfigManager().parse_args(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    own = resolve_checkpoint_folder(cfg.checkpoint.folder, cfg.job.dump_folder)
    stage = cfg.stage
    if stage.init_from:
        init_dir = os.path.dirname(stage.init_from.rstrip("/"))
        if os.path.realpath(init_dir) == os.path.realpath(own):
            print(f"refusing: checkpoint.folder {own} is where stage.init_from points",
                  file=sys.stderr)
            return 2
        if not os.path.isdir(cfg.checkpoint.initial_load_path or ""):
            print(f"refusing: stage.init_from {stage.init_from} does not exist",
                  file=sys.stderr)
            return 2
    if flag == "--summary":
        print(json.dumps(cfg.to_dict(), indent=2))
        print(f"\nrun:          {run_name}")
        print(f"stage:        {stage.name or '(unnamed)'}")
        print(f"init from:    {cfg.checkpoint.initial_load_path or '(scratch)'}"
              + (f" [{stage.init_weights} weights]" if stage.init_from else ""))
        step = find_latest_step(own)
        print(f"checkpoints:  {own} (latest step: {step if step >= 0 else 'none'})")
        print(f"last logged:  {last_logged_step(f'logs/{run_name}/train.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
