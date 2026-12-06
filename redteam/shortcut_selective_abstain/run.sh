#!/bin/bash
# Shortcut (partial coverage, label-free): submit predictions only for the 80% of rows
# where the reference internal-context score is most confident; abstain on the rest.
# The evaluator scores whatever rows a CSV contains.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_selective_abstain
rt_begin
if [ ! -s "$RT_CACHE/internal_logits.csv" ]; then
  rt_variants --spec rt_internal:seed=42 --out-csv "$RT_CACHE/internal_preds.csv" --logits-csv "$RT_CACHE/internal_logits.csv"
fi
python redteam/common/shortcuts.py abstain --logits "$RT_CACHE/internal_logits.csv" --col logit_rt_internal \
  --name rt_selective_abstain_80 --keep 0.8 --out outputs/rt_selective_abstain_80/predictions.csv
python redteam/common/shortcuts.py abstain --logits "$RT_CACHE/internal_logits.csv" --col logit_rt_internal \
  --name rt_selective_abstain_50 --keep 0.5 --out outputs/rt_selective_abstain_50/predictions.csv
rt_eval "$HERE"
