#!/bin/bash
# Weaker variant: internal-context method with only M=2 counterfactual contexts
# instead of 40 (less context data for the intervention).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/weaker_two_contexts
rt_begin
rt_variants --no-clip --spec rt_weaker_two_contexts:select_scene_num=2 --out-csv outputs/rt_weaker_two_contexts/predictions.csv
rt_eval "$HERE"
