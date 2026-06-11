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

# Additional Waterbirds run for the paper's virtual-context CounterfactualCLIP
# variant on the packaged ViT-B/32 checkpoint. Reuse the verified full PRS
# feature file from the internal-context run to avoid repeating extraction.
unset MAX_SAMPLES
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
export SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-270}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/waterbirds_vit_b32_virtual_full}"
export FEATURE_PATH="${FEATURE_PATH:-outputs/waterbirds_vit_b32_internal_full/features.h5}"
export SCENE_TYPE=virtual_cz
export ALPHA="${ALPHA:-0.7}"
export LAM_HAT="${LAM_HAT:-0.7}"
export LAM="${LAM:-0.8}"
unset FORCE_EXTRACT

bash scripts/method.sh
bash scripts/evaluate.sh \
  outputs/waterbirds_vit_b32_internal_full/predictions.csv \
  "$OUTPUT_DIR/predictions.csv"
python validate.py --compare
