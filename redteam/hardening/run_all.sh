#!/bin/bash
# Re-create every number in HARDENING.md (needs the reference run of
# scripts/run.sh first: outputs/counterfactualclip_external_vit_b32 and the
# PRS feature cache in outputs/_cache). GPU recommended; ~5 minutes.
cd /home/user
H=redteam/hardening
mkdir -p "$H/results" tmp/hardening
# 5. the paper's other context sources (README settings)
echo "[run] paper variants $(date)"
SKIP_EVALUATE=1 SCENE_TYPE=inner_cz OUTPUT_DIR=tmp/hardening/paper_outputs/counterfactualclip_internal_vit_b32 \
  SCORE_BATCH_SIZE=200 SELECT_SCENE_NUM=40 ALPHA=0.4 LAM_HAT=1.1 LAM=0.8 bash scripts/method.sh
SKIP_EVALUATE=1 SCENE_TYPE=virtual_cz OUTPUT_DIR=tmp/hardening/paper_outputs/counterfactualclip_virtual_vit_b32 \
  SCORE_BATCH_SIZE=300 SELECT_SCENE_NUM=270 ALPHA=0.7 LAM_HAT=0.7 LAM=0.8 bash scripts/method.sh
rm -rf tmp/hardening/paper_outputs/counterfactualclip_external_vit_b32
cp -r outputs/counterfactualclip_external_vit_b32 tmp/hardening/paper_outputs/
python eval/test/evaluate_waterbirds.py --outputs-root tmp/hardening/paper_outputs \
  --scores "$H/results/paper_variants_test.json" > /dev/null
python eval/train/evaluate_waterbirds.py --outputs-root tmp/hardening/paper_outputs \
  --scores "$H/results/paper_variants_train.json" > /dev/null

# 6. battery, shortcuts, checks
echo "[run] variants $(date)"
python "$H/variants.py" 2>&1 | tee "$H/results/variants.log"
echo "[run] shortcuts $(date)"
python "$H/shortcuts.py" 2>&1 | tee "$H/results/shortcuts.log"
bash "$H/run_checks.sh"

