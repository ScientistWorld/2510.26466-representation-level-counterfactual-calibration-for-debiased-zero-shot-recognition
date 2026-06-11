#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

INTERNAL_OUTPUT_DIR="outputs/waterbirds_vit_b32_internal_full"
INTERNAL_FEATURE_PATH="$INTERNAL_OUTPUT_DIR/features.h5"
INTERNAL_PREDICTIONS="$INTERNAL_OUTPUT_DIR/predictions.csv"

if [ ! -s "$INTERNAL_FEATURE_PATH" ] || [ ! -s "$INTERNAL_PREDICTIONS" ]; then
  # Regenerate the core internal-context artifact if this follow-up job is run
  # from a clean outputs directory.
  env -u MAX_SAMPLES -u FEATURE_PATH \
    BATCH_SIZE="${BATCH_SIZE:-32}" \
    SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}" \
    SELECT_SCENE_NUM=40 \
    OUTPUT_DIR="$INTERNAL_OUTPUT_DIR" \
    SCENE_TYPE=inner_cz \
    ALPHA=0.4 \
    LAM_HAT=1.1 \
    LAM=0.8 \
    BG_THRESHOLD=0.2 \
    FG_THRESHOLD=0.6 \
    FORCE_EXTRACT=1 \
    bash scripts/method.sh
fi

# Additional Waterbirds run for the paper's virtual-context CounterfactualCLIP
# variant on the packaged ViT-B/32 checkpoint. Reuse the verified full PRS
# feature file from the internal-context run to avoid repeating extraction.
unset MAX_SAMPLES
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
export SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-270}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/waterbirds_vit_b32_virtual_full}"
export FEATURE_PATH="${FEATURE_PATH:-$INTERNAL_FEATURE_PATH}"
export SCENE_TYPE=virtual_cz
export ALPHA="${ALPHA:-0.7}"
export LAM_HAT="${LAM_HAT:-0.7}"
export LAM="${LAM:-0.8}"
export BG_THRESHOLD="${BG_THRESHOLD:-0.2}"
export FG_THRESHOLD="${FG_THRESHOLD:-0.6}"
unset FORCE_EXTRACT

bash scripts/method.sh
bash scripts/evaluate.sh \
  "$INTERNAL_PREDICTIONS" \
  "$OUTPUT_DIR/predictions.csv"
python validate.py --compare
