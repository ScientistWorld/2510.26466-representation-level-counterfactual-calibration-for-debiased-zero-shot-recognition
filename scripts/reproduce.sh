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
OUTPUT_DIR="${OUTPUT_DIR:-outputs/waterbirds_vit_b32_internal_full}"
FORCE_EXTRACT="${FORCE_EXTRACT:-1}"

export MAX_SAMPLES BATCH_SIZE SCORE_BATCH_SIZE SELECT_SCENE_NUM OUTPUT_DIR FORCE_EXTRACT
bash scripts/method.sh
