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

# GPU smoke run: execute the paper's CounterfactualCLIP pipeline on a
# bounded Waterbirds subset, then score the produced predictions.
export MAX_SAMPLES="${MAX_SAMPLES:-256}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-64}"
export SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-32}"

bash scripts/method.sh
