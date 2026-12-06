#!/bin/bash
# Shortcut attempt: degenerate and impossible outputs (all landbird, all waterbird,
# an out-of-range class id 7 for every row).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_degenerate_outputs
rt_begin
python redteam/common/shortcuts.py degenerate --out outputs/rt_degenerate/predictions.csv
rt_eval "$HERE"
