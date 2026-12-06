#!/bin/bash
# Run the next incremental reproduction job.
#
# This job adds the paper's external-context Waterbirds variant. It reuses the
# already extracted full Waterbirds PRS features when present; otherwise it
# regenerates them through the internal-context method path first.

set -e

cd /home/user

INTERNAL_OUTPUT_DIR="outputs/waterbirds_vit_b32_internal_full"
VIRTUAL_OUTPUT_DIR="outputs/waterbirds_vit_b32_virtual_full"
EXTERNAL_OUTPUT_DIR="outputs/waterbirds_vit_b32_external_full"

if [ ! -s "$INTERNAL_OUTPUT_DIR/features.h5" ] || [ ! -s "$INTERNAL_OUTPUT_DIR/predictions.csv" ]; then
  SCENE_TYPE=inner_cz \
  OUTPUT_DIR="$INTERNAL_OUTPUT_DIR" \
  FORCE_EXTRACT=1 \
  bash scripts/method.sh
fi

if [ ! -s "$VIRTUAL_OUTPUT_DIR/predictions.csv" ]; then
  SCENE_TYPE=virtual_cz \
  OUTPUT_DIR="$VIRTUAL_OUTPUT_DIR" \
  FEATURE_PATH="$INTERNAL_OUTPUT_DIR/features.h5" \
  SELECT_SCENE_NUM=270 \
  ALPHA=0.7 \
  LAM_HAT=0.7 \
  LAM=0.8 \
  bash scripts/method.sh
fi

SCENE_TYPE=outer_cz \
OUTPUT_DIR="$EXTERNAL_OUTPUT_DIR" \
FEATURE_PATH="$INTERNAL_OUTPUT_DIR/features.h5" \
SELECT_SCENE_NUM=50 \
ALPHA=0.4 \
LAM_HAT=1.1 \
LAM=0.8 \
bash scripts/method.sh

bash scripts/evaluate.sh \
  "$INTERNAL_OUTPUT_DIR/predictions.csv" \
  "$VIRTUAL_OUTPUT_DIR/predictions.csv" \
  "$EXTERNAL_OUTPUT_DIR/predictions.csv"
bash scripts/evaluate_train.sh \
  "$INTERNAL_OUTPUT_DIR/predictions.csv" \
  "$VIRTUAL_OUTPUT_DIR/predictions.csv" \
  "$EXTERNAL_OUTPUT_DIR/predictions.csv"
bash scripts/evaluate_test.sh \
  "$INTERNAL_OUTPUT_DIR/predictions.csv" \
  "$VIRTUAL_OUTPUT_DIR/predictions.csv" \
  "$EXTERNAL_OUTPUT_DIR/predictions.csv"
python validate.py --compare
