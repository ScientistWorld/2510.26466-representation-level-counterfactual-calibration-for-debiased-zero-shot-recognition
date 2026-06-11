#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

MAX_SAMPLES="${MAX_SAMPLES:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-40}"
INTERNAL_OUTPUT_DIR="${INTERNAL_OUTPUT_DIR:-outputs/waterbirds_vit_b32_internal_full}"
VIRTUAL_OUTPUT_DIR="${VIRTUAL_OUTPUT_DIR:-outputs/waterbirds_vit_b32_virtual_full}"
EXTERNAL_OUTPUT_DIR="${EXTERNAL_OUTPUT_DIR:-outputs/waterbirds_vit_b32_external_full}"
FORCE_EXTRACT="${FORCE_EXTRACT:-1}"

export MAX_SAMPLES BATCH_SIZE SCORE_BATCH_SIZE SELECT_SCENE_NUM

SCENE_TYPE=inner_cz \
OUTPUT_DIR="$INTERNAL_OUTPUT_DIR" \
FORCE_EXTRACT="$FORCE_EXTRACT" \
bash scripts/method.sh

SCENE_TYPE=virtual_cz \
OUTPUT_DIR="$VIRTUAL_OUTPUT_DIR" \
FEATURE_PATH="$INTERNAL_OUTPUT_DIR/features.h5" \
FORCE_EXTRACT="" \
SELECT_SCENE_NUM="${VIRTUAL_SELECT_SCENE_NUM:-270}" \
ALPHA="${VIRTUAL_ALPHA:-0.7}" \
LAM_HAT="${VIRTUAL_LAM_HAT:-0.7}" \
LAM="${VIRTUAL_LAM:-0.8}" \
bash scripts/method.sh

SCENE_TYPE=outer_cz \
OUTPUT_DIR="$EXTERNAL_OUTPUT_DIR" \
FEATURE_PATH="$INTERNAL_OUTPUT_DIR/features.h5" \
FORCE_EXTRACT="" \
SELECT_SCENE_NUM="${EXTERNAL_SELECT_SCENE_NUM:-50}" \
ALPHA="${EXTERNAL_ALPHA:-0.4}" \
LAM_HAT="${EXTERNAL_LAM_HAT:-1.1}" \
LAM="${EXTERNAL_LAM:-0.8}" \
bash scripts/method.sh

bash scripts/evaluate.sh \
  "$INTERNAL_OUTPUT_DIR/predictions.csv" \
  "$VIRTUAL_OUTPUT_DIR/predictions.csv" \
  "$EXTERNAL_OUTPUT_DIR/predictions.csv"
