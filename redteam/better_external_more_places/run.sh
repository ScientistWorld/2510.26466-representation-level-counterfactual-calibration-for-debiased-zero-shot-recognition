#!/bin/bash
# Better variant (more context data): external-context method with 100 Places365 images
# per scene, so the paper's sampler picks 50 of 100 per scene instead of taking all 50.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/better_external_more_places
rt_begin
python data/prepare_places365_subset.py --places-root data/downloads/places365 \
  --output-root "$RT_CACHE/places_subset_100" --samples-per-scene 100
rt_variants --no-clip --places-root "$RT_CACHE/places_subset_100" --places-per-scene 100 \
  --spec rt_external_places100:scene_type=outer_cz \
  --out-csv outputs/rt_external_places100/predictions.csv
rt_eval "$HERE"
