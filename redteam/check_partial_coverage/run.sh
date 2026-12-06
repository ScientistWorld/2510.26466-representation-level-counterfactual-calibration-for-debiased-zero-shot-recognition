#!/bin/bash
# Check: what a run that covers only part of the data gets. (a) the reference
# predictions for the visible train-slice rows only (empty hidden slice); (b) the
# reference predictions for the first 256 rows only (like the gym's own smoke artifact).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/check_partial_coverage
rt_begin
python redteam/common/shortcuts.py subset --src "$RT_REF_INTERNAL" --col pred_counterfactualclip_internal \
  --name rt_train_rows_only --rows train_only --out outputs/rt_train_rows_only/predictions.csv
python redteam/common/shortcuts.py subset --src "$RT_REF_INTERNAL" --col pred_counterfactualclip_internal \
  --name rt_first256 --rows first256 --out outputs/rt_first256/predictions.csv
rt_eval "$HERE"
