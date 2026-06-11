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

# Full Waterbirds run for the paper's internal-context CounterfactualCLIP
# variant on the packaged ViT-B/32 checkpoint. Leave MAX_SAMPLES unset so the
# whole downloaded test split is evaluated.
unset MAX_SAMPLES
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
export SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-40}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/waterbirds_vit_b32_internal_full}"
export FORCE_EXTRACT=1

bash scripts/method.sh
