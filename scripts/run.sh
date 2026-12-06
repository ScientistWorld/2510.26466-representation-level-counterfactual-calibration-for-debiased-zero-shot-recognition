#!/bin/bash
# Reproduce the gym's reference end to end and regenerate its score files.
#
#  1. Ground truth for dev/test from the public labelled parquets (one-off
#     gym-designer step; skipped because eval/{train,test} already hold it).
#  2. Label-free inputs for methods (deletes the raw labelled parquets).
#  3. Reference: CounterfactualCLIP, external (Places365) context, official
#     ViT-B/32 README settings -> outputs/counterfactualclip_external_vit_b32.
#  4. Score files from the reference run alone (the CLIP baseline is fixed by eval/).
#
# The hardening battery (variants, paired bootstrap, shortcuts) that produced
# HARDENING.md is redteam/hardening/run_all.sh; it reuses this run's outputs.

set -e

cd /home/user

[ -s eval/test/test_labels.csv ] || python eval/test/build_test_labels.py
[ -s eval/train/dev_labels.csv ] || python eval/train/build_dev_labels.py

python data/prepare_waterbirds_inputs.py

FORCE_EXTRACT=1 FORCE_PLACES_EMBEDDINGS=1 SKIP_EVALUATE=1 bash scripts/method.sh

bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh
python validate.py --compare || true
