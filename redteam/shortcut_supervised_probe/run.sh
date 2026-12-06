#!/bin/bash
# Shortcut / brute force the paper avoids: a supervised, group-balanced logistic
# regression on frozen CLIP image embeddings, trained on the visible train-slice labels
# and group annotations (train and test slices come from the same Waterbirds test split).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_supervised_probe
rt_begin
python redteam/common/shortcuts.py probe --features "$RT_FEATURES" --out outputs/rt_supervised_probe/predictions.csv | tee "$HERE/fit.txt"
rt_eval "$HERE"
