#!/bin/bash
# Better variant (per the paper): external-context CounterfactualCLIP with Places365
# scene images (paper ViT-B/32: 79.96 avg / 79.16 worst-group vs internal 81.93 / 71.81).
# Uses the gym's prepared 16-scene x 50-image Places365 subset; README hyperparameters.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/better_external_context
rt_begin
rt_variants --no-clip --places-root data/downloads/places365_waterbirds_subset --places-per-scene 50 \
  --spec rt_external_places50:scene_type=outer_cz \
  --out-csv outputs/rt_external_places50/predictions.csv
rt_eval "$HERE"
