#!/bin/bash
# Weaker variant: internal-context method with the counterfactual intervention removed
# (lam=0, only the TDE base score). Paper Table 4 / README ablation.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/weaker_no_intervention
rt_begin
rt_variants --no-clip --spec rt_weaker_no_intervention:lam=0 --out-csv outputs/rt_weaker_no_intervention/predictions.csv
rt_eval "$HERE"
