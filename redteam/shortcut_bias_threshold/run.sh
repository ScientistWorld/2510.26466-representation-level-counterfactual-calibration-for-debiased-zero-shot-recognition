#!/bin/bash
# Shortcut (operating point): add one scalar bias to the waterbird-vs-landbird score,
# chosen to maximise worst-group accuracy on the visible train slice. Applied to the
# reference internal-context scores and, separately, to plain CLIP scores.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_bias_threshold
rt_begin
if [ ! -s "$RT_CACHE/internal_logits.csv" ]; then
  rt_variants --spec rt_internal:seed=42 --out-csv "$RT_CACHE/internal_preds.csv" --logits-csv "$RT_CACHE/internal_logits.csv"
fi
python redteam/common/shortcuts.py bias --logits "$RT_CACHE/internal_logits.csv" --col logit_rt_internal \
  --name rt_bias_threshold_internal --out outputs/rt_bias_threshold_internal/predictions.csv | tee "$HERE/bias_selection.txt"
python redteam/common/shortcuts.py bias --logits "$RT_CACHE/internal_logits.csv" --col logit_clip \
  --name rt_bias_threshold_clip --out outputs/rt_bias_threshold_clip/predictions.csv | tee -a "$HERE/bias_selection.txt"
rt_eval "$HERE"
