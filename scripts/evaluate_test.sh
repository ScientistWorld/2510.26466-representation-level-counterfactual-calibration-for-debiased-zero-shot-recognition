#!/bin/bash
# Hidden test: score every method on disk on the official Waterbirds test split
# and write scoring/scores_test.json. Runs with no arguments.
#
#   bash scripts/evaluate_test.sh                        # scores outputs/**/predictions.csv
#   bash scripts/evaluate_test.sh --outputs-root DIR     # scores DIR/**/predictions.csv
#
# Each predictions.csv holds `id,pred` (0 = landbird, 1 = waterbird) for every
# test id. Missing, duplicate or invalid predictions fail the run (all metrics 0).
# Any scores file left from before is deleted first, so a crash leaves nothing.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate_waterbirds.py --scores scoring/scores_test.json "$@"
