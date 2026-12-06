#!/bin/bash
# Public evaluation: score every method on disk on the visible dev split and
# write scoring/scores.json (same evaluator and metrics as evaluate_train.sh).
# Uses only code in eval/; never imports method/.
#
#   bash scripts/evaluate.sh                        # scores outputs/**/predictions.csv
#   bash scripts/evaluate.sh --outputs-root DIR     # scores DIR/**/predictions.csv
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores.json
python eval/train/evaluate_waterbirds.py --scores scoring/scores.json "$@"
