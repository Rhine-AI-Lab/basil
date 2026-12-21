"""Benchmark evaluation of DuoDiT checkpoints through lm-evaluation-harness.

Generation-only, on this repo's PyTorch decoder. Needs the `eval` dependency
group (`uv sync --group eval`). Entry points: `src/basil_train/scripts/eval_launch.py` (one job
per task, spread over idle GPUs), `src/basil_train/scripts/eval_run.py` (one job) and
`src/basil_train/scripts/eval_summary.py` (a table over results). See `src/basil_train/configs/eval/` for the
config format.
"""
