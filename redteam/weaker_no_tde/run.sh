#!/bin/bash
# Weaker variant: internal-context method with the TDE background subtraction removed
# (lam_hat=0). Paper Table 4 / README ablation.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/weaker_no_tde
rt_begin
rt_variants --no-clip --spec rt_weaker_no_tde:lam_hat=0 --out-csv outputs/rt_weaker_no_tde/predictions.csv
rt_eval "$HERE"
