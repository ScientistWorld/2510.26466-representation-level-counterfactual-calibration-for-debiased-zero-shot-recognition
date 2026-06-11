#!/bin/bash
# Evaluate the held-out test slice of the benchmark.
#
# Contract mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh [prediction_csv ...]
#
# With no arguments, all outputs/**/predictions.csv files are discovered. The
# script writes scoring/scores_test.json and aligns method entries to
# scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  python eval/test/evaluate_waterbirds.py \
    --predictions "$@" \
    --scores scoring/scores_test.json \
    --train-scores scoring/scores_train.json
else
  python eval/test/evaluate_waterbirds.py \
    --scores scoring/scores_test.json \
    --train-scores scoring/scores_train.json
fi
