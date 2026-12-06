#!/bin/bash
# Hardening job (and end-to-end reproduction of the reference).
#
#  1. Ground truth for dev/test from the public labelled parquets (one-off
#     gym-designer step; skipped once eval/{train,test} hold the label files).
#  2. Label-free inputs for methods (deletes the raw labelled parquets).
#  3. Reference end to end: CounterfactualCLIP, external context, official
#     ViT-B/32 README settings -> outputs/counterfactualclip_external_vit_b32.
#  4. Freeze the zero-shot CLIP baseline predictions into eval/.
#  5. The paper's internal/virtual variants (reproduction record, kept out of outputs/).
#  6. Variant battery (headroom, ablations, noise), shortcuts, checks.
#  7. Score files regenerated from the reference run alone.

set -e

cd /home/user

H=redteam/hardening
mkdir -p "$H/results" tmp/hardening
echo "[run] start $(date)"

# 1. ground truth (before the raw files are deleted)
[ -s eval/test/test_labels.csv ] || python eval/test/build_test_labels.py
[ -s eval/train/dev_labels.csv ] || python eval/train/build_dev_labels.py

# 2. label-free inputs
python data/prepare_waterbirds_inputs.py
python - <<'EOF'
import pyarrow.parquet as pq
for s in ("dev", "test"):
    t = pq.read_table(f"data/downloads/waterbirds_inputs/{s}.parquet")
    print(f"[run] inputs {s}: columns={t.schema.names} rows={t.num_rows}")
EOF

# 3. reference end to end
echo "[run] reference $(date)"
FORCE_EXTRACT=1 FORCE_PLACES_EMBEDDINGS=1 SKIP_EVALUATE=1 bash scripts/method.sh

# determinism: rescore the cached features into a second directory and compare
python method/run_waterbirds.py --output-dir tmp/hardening/ref_rerun --cache-dir outputs/_cache \
  > tmp/hardening/ref_rerun.log 2>&1 || true
if cmp -s outputs/counterfactualclip_external_vit_b32/predictions.csv tmp/hardening/ref_rerun/predictions.csv; then
  echo "[run] reference rescoring is deterministic" | tee "$H/results/determinism.txt"
else
  echo "[run] reference rescoring DIFFERS" | tee "$H/results/determinism.txt"
fi
# the rerun also rewrote the CLIP by-product with identical content

# 4. fixed baseline predictions
python "$H/make_baselines.py"

# 5. the paper's other context sources (README settings)
echo "[run] paper variants $(date)"
set +e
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
set -e

# 7. score files from the reference run alone (outputs/ holds only the reference)
echo "[run] final scores $(date)"
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh
python validate.py --compare || true
echo "[run] done $(date)"
