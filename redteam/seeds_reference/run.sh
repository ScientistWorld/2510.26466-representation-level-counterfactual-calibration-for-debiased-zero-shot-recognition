#!/bin/bash
# Base check: rerun the reference (internal-context CounterfactualCLIP, gym settings)
# with seeds 0/1/2 from the cached PRS features, plus a bootstrap of test-slice noise.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/seeds_reference
rt_begin
rt_variants --no-clip \
  --spec rt_internal_seed0:seed=0 \
  --spec rt_internal_seed1:seed=1 \
  --spec rt_internal_seed2:seed=2 \
  --out-csv outputs/rt_seeds/predictions.csv
rt_eval "$HERE"
python redteam/common/bootstrap.py --src "$RT_REF_INTERNAL" --col pred_counterfactualclip_internal > "$HERE/bootstrap_internal.txt"
python redteam/common/bootstrap.py --src "$RT_REF_VIRTUAL" --col pred_counterfactualclip_virtual > "$HERE/bootstrap_virtual.txt"
cat "$HERE/bootstrap_internal.txt" "$HERE/bootstrap_virtual.txt"
