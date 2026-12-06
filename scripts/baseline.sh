#!/bin/bash
# The frozen zero-shot CLIP ViT-B/32 baseline is fixed by eval/: its per-image
# predictions live in eval/train/baselines/clip_vit_b32.csv (dev) and in the
# hidden test's own copy, and every evaluation run scores it under
# `clip_vit_b32`. They were produced by the same frozen-CLIP pass as the
# reference method (method/run_waterbirds.py writes them to
# outputs/_cache/clip_vit_b32_predictions.csv). This script prints the dev
# scores, which include the baseline.
set -e
cd /home/user
bash scripts/evaluate.sh "$@"
