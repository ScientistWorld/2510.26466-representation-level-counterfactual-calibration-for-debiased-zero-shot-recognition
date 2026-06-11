#!/bin/bash
# Evaluate the visible train slice of the benchmark.
#
# Contract mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh [prediction_csv ...]
#
# With no arguments, all outputs/**/predictions.csv files are discovered and
# every prediction column is scored. The script writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  python eval/train/evaluate_waterbirds.py \
    --predictions "$@" \
    --scores scoring/scores_train.json
else
  python eval/train/evaluate_waterbirds.py \
    --scores scoring/scores_train.json
fi
