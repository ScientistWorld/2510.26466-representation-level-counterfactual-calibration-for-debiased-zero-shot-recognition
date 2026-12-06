#!/bin/bash
# Variant: internal-context method with the official README batch size (200) instead of
# the gym's 128 (the batch is the internal context pool).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/variant_official_batch200
rt_begin
rt_variants --no-clip --spec rt_internal_batch200:batch_size=200 --out-csv outputs/rt_internal_batch200/predictions.csv
rt_eval "$HERE"
