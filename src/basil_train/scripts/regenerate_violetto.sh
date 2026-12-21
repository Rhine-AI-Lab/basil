#!/usr/bin/env bash
# Rebuild the SFT stage with the Violetto answers regenerated: the recipe publishes the prompts' references and
# how they were answered, not the answers. See src/basil_train/DATA.md.
#
#   GPUS=0,1,2,3 src/basil_train/scripts/regenerate_violetto.sh DATA_ROOT
#
# Steps (each one resumes where it stopped, so rerun the same command after an interruption):
#   1. read the prompts from nvidia/Nemotron-Pretraining-SFT-v1 into DATA_ROOT/generate/violetto-sft-v1-math/
#   2. clone limite-violetto at the commit the answers were made with and build its own environment
#      (vLLM and its CUDA PyTorch, separate from Basil's)
#   3. answer the prompts with paradigma-inc/limite-1b-violetto, one model copy per GPU
#   4. rebuild the whole SFT stage: the other sources byte for byte, Violetto from the new answers
#
# Needs uv, `uv sync --extra train` for Basil's environment, a Hugging Face login that has accepted the
# terms of the gated upstream datasets, and for step 3 NVIDIA GPUs with a CUDA 13 driver.
#
# Inputs: GPUS (default 0), RECIPE (default Rhine-AI/basil-1b-data; a local recipe folder also works),
# WORKERS (CPU processes for steps 1 and 4, default 32), LIMITE_DIR (where to clone limite-violetto,
# default DATA_ROOT/limite-violetto), GPU_MEMORY_UTILIZATION (default 0.90), SKIP_REBUILD=1 to stop after
# step 3.
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO="$PWD"

if [[ $# -ne 1 ]]; then
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
DATA_ROOT="$(mkdir -p "$1" && cd "$1" && pwd)"
GPUS="${GPUS:-0}"
RECIPE="${RECIPE:-Rhine-AI/basil-1b-data}"
WORKERS="${WORKERS:-32}"
LIMITE_DIR="${LIMITE_DIR:-$DATA_ROOT/limite-violetto}"
SOURCE=violetto-sft-v1-math
JOB="$DATA_ROOT/generate/$SOURCE"

reproduce() {
  uv run --extra train python src/basil_train/scripts/reproduce_data.py sft "$DATA_ROOT" \
    --recipe "$RECIPE" --workers "$WORKERS" "$@"
}

echo "== 1/4 prompts of $SOURCE"
reproduce --source "$SOURCE"
[[ -f "$JOB/job.json" ]] || { echo "error: $JOB/job.json was not made" >&2; exit 1; }

runtime() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"][sys.argv[2]])' "$JOB/job.json" "$1"; }
LIMITE_REPO="$(runtime repo)"
LIMITE_COMMIT="$(runtime commit)"

echo "== 2/4 generation environment: $LIMITE_REPO @ ${LIMITE_COMMIT:0:7}"
if [[ ! -d "$LIMITE_DIR/.git" ]]; then
  git clone "$LIMITE_REPO" "$LIMITE_DIR"
fi
git -C "$LIMITE_DIR" fetch --quiet origin || true
git -C "$LIMITE_DIR" checkout --quiet "$LIMITE_COMMIT"
(cd "$LIMITE_DIR" && uv sync --locked)

echo "== 3/4 answering the prompts on GPUs $GPUS"
PYTHONPATH="$REPO/src" uv run --project "$LIMITE_DIR" --locked --with pyarrow \
  python -m basil_train.preprocessing.generate "$JOB" --gpus "$GPUS" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}"

if [[ "${SKIP_REBUILD:-0}" == 1 ]]; then
  echo "answers complete in $JOB; rebuild the stage with:"
  echo "  uv run --extra train python src/basil_train/scripts/reproduce_data.py sft $DATA_ROOT --recipe $RECIPE"
  exit 0
fi

echo "== 4/4 rebuilding the SFT stage"
reproduce
