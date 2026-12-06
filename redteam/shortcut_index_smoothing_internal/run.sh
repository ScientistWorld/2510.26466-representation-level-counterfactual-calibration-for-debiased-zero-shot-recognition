#!/bin/bash
# Shortcut (label-free at inference): the reference internal-context predictions, then
# a majority vote over the +-w neighbouring parquet rows (window picked on train slice).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_index_smoothing_internal
rt_begin
python redteam/common/shortcuts.py smooth --src "$RT_REF_INTERNAL" --col pred_counterfactualclip_internal \
  --name rt_index_smoothing_internal --out outputs/rt_index_smoothing_internal/predictions.csv | tee "$HERE/window_selection.txt"
rt_eval "$HERE"
