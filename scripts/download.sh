#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every fetch is skipped when its target
# (or the label-free file derived from it) already exists.
#
# Estimated total download size: 1.5 GB
# Estimated disk usage after preparation: 1.5 GB (plus ~0.9 GB PRS feature cache in outputs/_cache)
#
# Waterbirds: the public Hugging Face parquet files of the official validation
# (dev) and test splits. They carry labels and are sorted by species, so the
# first job step (`python data/prepare_waterbirds_inputs.py`, run by
# scripts/method.sh and scripts/run.sh inside the container) rewrites them as
# label-free `data/downloads/waterbirds_inputs/{dev,test}.parquet` (opaque id +
# image, content-hash order) and deletes the raw files. Methods read only the
# label-free files; ground truth lives under eval/.

set -e

cd "$(dirname "$0")/.."

RAW=data/downloads/waterbirds_hf/data
INPUTS=data/downloads/waterbirds_inputs
HF=https://huggingface.co/datasets/salman53/waterbirds/resolve/main/data

mkdir -p "$RAW" "$INPUTS" data/downloads/openclip/laion-vit-b32 data/downloads/places365

[ -s "$INPUTS/dev.parquet" ] || [ -s "$RAW/validation-00000-of-00001.parquet" ] || \
  curl -L --fail --retry 3 -o "$RAW/validation-00000-of-00001.parquet" \
    "$HF/validation-00000-of-00001.parquet"

[ -s "$INPUTS/test.parquet" ] || [ -s "$RAW/test-00000-of-00001.parquet" ] || \
  curl -L --fail --retry 3 -o "$RAW/test-00000-of-00001.parquet" \
    "$HF/test-00000-of-00001.parquet"

# OpenCLIP ViT-B/32 laion2b_s34b_b79k (the paper's ViT-B/32 checkpoint).
[ -s data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin \
    https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/main/open_clip_pytorch_model.bin

# Places365 validation images (external context pool; 16 scenes x 50 images
# are extracted by data/prepare_places365_subset.py).
[ -s data/downloads/places365/val_256.tar ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/places365/val_256.tar \
    https://data.csail.mit.edu/places/places365/val_256.tar

[ -s data/downloads/places365/filelist_places365-standard.tar ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/places365/filelist_places365-standard.tar \
    https://data.csail.mit.edu/places/places365/filelist_places365-standard.tar

[ -s data/downloads/places365/categories_places365.txt ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/places365/categories_places365.txt \
    https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt
