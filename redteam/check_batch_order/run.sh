#!/bin/bash
# Base check: the reference scores test images in batches of consecutive parquet rows,
# and the parquet is sorted by bird species (labels form 26 contiguous runs). The
# internal/virtual variants use batch statistics (batch-mean CLS/MLP term, batch-neighbour
# contexts), so this reruns them with the rows shuffled into random batches (3 orders).
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/check_batch_order
rt_begin
rt_variants --no-clip \
  --spec rt_internal_native:order=native \
  --spec rt_internal_shuffle_s0:order=shuffle,seed=0 \
  --spec rt_internal_shuffle_s1:order=shuffle,seed=1 \
  --spec rt_internal_shuffle_s2:order=shuffle,seed=2 \
  --spec rt_virtual_native:scene_type=virtual_cz,order=native \
  --spec rt_virtual_shuffle_s0:scene_type=virtual_cz,order=shuffle,seed=0 \
  --out-csv outputs/rt_batch_order/predictions.csv
rt_eval "$HERE"
