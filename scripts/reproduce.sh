#!/bin/bash
# Reproduce the paper's Waterbirds ViT-B/32 results end to end.
#
# Runs the three CounterfactualCLIP context sources with the official README
# settings on the label-free dev and test inputs, then scores them on the dev
# split (scripts/evaluate.sh). The external variant is the gym's reference;
# the frozen zero-shot CLIP baseline is fixed by eval/ and scored alongside.
#
# Assumes the container is built and scripts/download.sh has run.

set -e

cd /home/user

FORCE_EXTRACT="${FORCE_EXTRACT:-1}" SKIP_EVALUATE=1 \
SCENE_TYPE=outer_cz OUTPUT_DIR=outputs/counterfactualclip_external_vit_b32 \
SCORE_BATCH_SIZE=200 SELECT_SCENE_NUM=50 ALPHA=0.4 LAM_HAT=1.1 LAM=0.8 \
bash scripts/method.sh

SKIP_EVALUATE=1 \
SCENE_TYPE=inner_cz OUTPUT_DIR=outputs/counterfactualclip_internal_vit_b32 \
SCORE_BATCH_SIZE=200 SELECT_SCENE_NUM=40 ALPHA=0.4 LAM_HAT=1.1 LAM=0.8 \
bash scripts/method.sh

SKIP_EVALUATE=1 \
SCENE_TYPE=virtual_cz OUTPUT_DIR=outputs/counterfactualclip_virtual_vit_b32 \
SCORE_BATCH_SIZE=300 SELECT_SCENE_NUM=270 ALPHA=0.7 LAM_HAT=0.7 LAM=0.8 \
bash scripts/method.sh

bash scripts/evaluate.sh
