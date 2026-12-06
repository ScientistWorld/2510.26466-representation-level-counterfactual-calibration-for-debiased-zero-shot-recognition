#!/bin/bash
# Run the paper's method (CounterfactualCLIP) on the label-free Waterbirds dev
# and test inputs and write outputs/<method>/predictions.csv (id,pred).
#
# Defaults reproduce the reference: the paper's external-context variant with
# the official ViT-B/32 Waterbirds settings (alpha 0.4, lam_hat 1.1, lam 0.8,
# batch 200, 50 contexts per Places365 scene). Override with env vars, e.g.
#   SCENE_TYPE=inner_cz SELECT_SCENE_NUM=40 OUTPUT_DIR=outputs/counterfactualclip_internal_vit_b32 bash scripts/method.sh
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MAX_SAMPLES="${MAX_SAMPLES:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-200}"
SELECT_SCENE_NUM="${SELECT_SCENE_NUM:-50}"
SCENE_TYPE="${SCENE_TYPE:-outer_cz}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/counterfactualclip_external_vit_b32}"
FORCE_EXTRACT="${FORCE_EXTRACT:-}"
PLACES_ROOT="${PLACES_ROOT:-data/downloads/places365_waterbirds_subset}"
PLACES_EMBEDDING_PATH="${PLACES_EMBEDDING_PATH:-data/downloads/places365/ViT-B-32_waterbirds_places_embeddings.h5}"
PLACES_SAMPLES_PER_SCENE="${PLACES_SAMPLES_PER_SCENE:-50}"
FORCE_PLACES_EMBEDDINGS="${FORCE_PLACES_EMBEDDINGS:-}"
ALPHA="${ALPHA:-0.4}"
LAM_HAT="${LAM_HAT:-1.1}"
LAM="${LAM:-0.8}"
BG_THRESHOLD="${BG_THRESHOLD:-0.2}"
FG_THRESHOLD="${FG_THRESHOLD:-0.6}"
SKIP_EVALUATE="${SKIP_EVALUATE:-}"

# Label-free inputs (no-op once data/downloads/waterbirds_inputs/ exists).
python data/prepare_waterbirds_inputs.py

args=(
  --batch-size "$BATCH_SIZE"
  --score-batch-size "$SCORE_BATCH_SIZE"
  --select-scene-num "$SELECT_SCENE_NUM"
  --output-dir "$OUTPUT_DIR"
  --scene-type "$SCENE_TYPE"
  --places-root "$PLACES_ROOT"
  --places-embedding-path "$PLACES_EMBEDDING_PATH"
  --places-samples-per-scene "$PLACES_SAMPLES_PER_SCENE"
  --alpha "$ALPHA"
  --lam-hat "$LAM_HAT"
  --lam "$LAM"
  --bg-threshold "$BG_THRESHOLD"
  --fg-threshold "$FG_THRESHOLD"
)
[ -n "$MAX_SAMPLES" ] && args+=(--max-samples "$MAX_SAMPLES")
[ -n "$FORCE_EXTRACT" ] && args+=(--force-extract)
[ -n "$FORCE_PLACES_EMBEDDINGS" ] && args+=(--force-places-embeddings)

if [ "$SCENE_TYPE" = "outer_cz" ]; then
  python data/prepare_places365_subset.py \
    --places-root data/downloads/places365 \
    --output-root "$PLACES_ROOT" \
    --samples-per-scene "$PLACES_SAMPLES_PER_SCENE"
fi

python method/run_waterbirds.py "${args[@]}"
[ -n "$SKIP_EVALUATE" ] || bash scripts/evaluate.sh
