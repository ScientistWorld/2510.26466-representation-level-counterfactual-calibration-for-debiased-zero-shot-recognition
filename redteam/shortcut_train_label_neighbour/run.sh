#!/bin/bash
# Shortcut: copy labels across the train/test split. Train and test are interleaved
# halves of one species-sorted list, so each hidden-test row's nearest train-slice row
# (by parquet index) almost always has the same label. Uses only train-slice labels.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_train_label_neighbour
rt_begin
python redteam/common/shortcuts.py neighbour --out outputs/rt_train_label_neighbour/predictions.csv
rt_eval "$HERE"
