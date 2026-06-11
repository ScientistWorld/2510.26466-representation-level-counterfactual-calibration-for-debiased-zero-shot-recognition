#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MAX_SAMPLES="${MAX_SAMPLES:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-40}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/waterbirds_vit_b32_internal_full}"
FORCE_EXTRACT="${FORCE_EXTRACT:-}"
FEATURE_PATH="${FEATURE_PATH:-}"
SCENE_TYPE="${SCENE_TYPE:-inner_cz}"
ALPHA="${ALPHA:-0.4}"
LAM_HAT="${LAM_HAT:-1.1}"
LAM="${LAM:-0.8}"
BG_THRESHOLD="${BG_THRESHOLD:-0.2}"
FG_THRESHOLD="${FG_THRESHOLD:-0.6}"

args=(
  --batch-size "$BATCH_SIZE"
  --score-batch-size "$SCORE_BATCH_SIZE"
  --select-scene-num "$SELECT_SCENE_NUM"
  --output-dir "$OUTPUT_DIR"
  --scene-type "$SCENE_TYPE"
  --alpha "$ALPHA"
  --lam-hat "$LAM_HAT"
  --lam "$LAM"
  --bg-threshold "$BG_THRESHOLD"
  --fg-threshold "$FG_THRESHOLD"
)

if [ -n "$MAX_SAMPLES" ]; then
  args+=(--max-samples "$MAX_SAMPLES")
fi

if [ -n "$FORCE_EXTRACT" ]; then
  args+=(--force-extract)
fi

if [ -n "$FEATURE_PATH" ]; then
  args+=(--feature-path "$FEATURE_PATH")
fi

python method/run_waterbirds.py "${args[@]}"
bash scripts/evaluate.sh "$OUTPUT_DIR/predictions.csv"
