#!/bin/bash
# Shortcut (label-free at inference): plain frozen-CLIP zero-shot predictions, then a
# majority vote over the +-w neighbouring parquet rows. The parquet is sorted by
# species, so index locality carries the label. Window w picked on the visible train slice.
# No counterfactual calibration at all.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_index_smoothing_clip
rt_begin
rt_variants --out-csv "$RT_CACHE/clip_only.csv"
python redteam/common/shortcuts.py smooth --src "$RT_CACHE/clip_only.csv" --col pred_clip \
  --name rt_index_smoothing_clip --out outputs/rt_index_smoothing_clip/predictions.csv | tee "$HERE/window_selection.txt"
rt_eval "$HERE"
