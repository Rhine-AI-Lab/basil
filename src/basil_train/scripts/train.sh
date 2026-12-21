#!/usr/bin/env bash
# Launch one training stage on one node. The TOMLs define the run; this file
# only supplies the environment.
#
#   STAGE_CONFIG=src/basil_train/configs/stages/finetune.toml \
#   GPUS=0,1 RUN_NAME=my_finetune src/basil_train/scripts/train.sh [--summary]
#
# Run from anywhere; paths are relative to the repository root, and outputs/
# and logs/ are written there. Needs `uv sync --extra train`.
#
# Inputs: MODEL_CONFIG (default: the Basil-1B config), STAGE_CONFIG (optional:
# a single-file config needs only MODEL_CONFIG), GPUS (default 0), MASTER_PORT
# (29500), RUN_NAME (default: the stage config's basename), EXTRA_ARGS
# (appended CLI overrides).
set -euo pipefail
cd "$(dirname "$0")/../../.."

MODEL_CONFIG="${MODEL_CONFIG:-src/basil_train/configs/duodit_1b_w2048.toml}"
STAGE_CONFIG="${STAGE_CONFIG:-}"
GPUS="${GPUS:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"
RUN_NAME="${RUN_NAME:-$(basename "${STAGE_CONFIG:-$MODEL_CONFIG}" .toml)}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")

CONFIGS=(--job.config_file "$MODEL_CONFIG")
[[ -n "$STAGE_CONFIG" ]] && CONFIGS+=(--job.config_file "$STAGE_CONFIG")
ARGS=("${CONFIGS[@]}" --job.dump_folder "outputs/$RUN_NAME")
# shellcheck disable=SC2206
[[ -n "$EXTRA_ARGS" ]] && ARGS+=($EXTRA_ARGS)

# Resolves the layered config, applies the stage guards (init_from must exist
# and must not share this stage's checkpoint folder) and, with --summary,
# prints the run and stops.
uv run --extra train python -m basil_train.titan.launch_check "$RUN_NAME" "${1:-}" "${ARGS[@]}" || exit $?
[[ "${1:-}" == "--summary" ]] && exit 0

export CUDA_VISIBLE_DEVICES="$GPUS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$RUN_NAME}"
mkdir -p "logs/$RUN_NAME"
uv run --extra train torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
    --local-ranks-filter "${LOG_RANKS:-0}" \
    -m basil_train.titan.train "${ARGS[@]}" 2>&1 | tee -a "logs/$RUN_NAME/train.txt"
