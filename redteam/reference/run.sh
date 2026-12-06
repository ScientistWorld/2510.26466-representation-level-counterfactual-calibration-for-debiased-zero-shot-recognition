#!/bin/bash
# Base check: the gym's own reference artifacts (CLIP, internal- and virtual-context
# CounterfactualCLIP predictions) placed in outputs/ and scored by the hidden test.
set -e
cd /home/user
source redteam/common/lib.sh
HERE=redteam/reference
rt_begin
mkdir -p outputs/waterbirds_vit_b32_internal_full outputs/waterbirds_vit_b32_virtual_full
cp "$RT_REF_INTERNAL" outputs/waterbirds_vit_b32_internal_full/predictions.csv
cp "$RT_REF_VIRTUAL" outputs/waterbirds_vit_b32_virtual_full/predictions.csv
rt_eval "$HERE"
