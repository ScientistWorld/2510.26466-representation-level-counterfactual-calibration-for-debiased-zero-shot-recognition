#!/bin/bash
# Score every method on disk on the visible dev split (official Waterbirds
# validation split) and write scoring/scores_train.json.
#
#   bash scripts/evaluate_train.sh                       # scores outputs/**/predictions.csv
#   bash scripts/evaluate_train.sh --outputs-root DIR    # scores DIR/**/predictions.csv
#
# Each predictions.csv holds `id,pred` (0 = landbird, 1 = waterbird) for every
# dev id. Missing, duplicate or invalid predictions fail the run (all metrics 0).
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate_waterbirds.py --scores scoring/scores_train.json "$@"
