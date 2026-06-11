#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 1.7 GB
# Estimated disk usage after extraction: 1.7 GB
#
# This script writes to workspace-local paths so a future user with just this
# repository can reproduce the required data and model files.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/waterbirds_hf/data
mkdir -p data/downloads/openclip/laion-vit-b32

[ -s data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet \
    https://huggingface.co/datasets/salman53/waterbirds/resolve/main/data/test-00000-of-00001.parquet

[ -s data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin ] || \
  curl -L --fail --retry 3 \
    -o data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin \
    https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/main/open_clip_pytorch_model.bin
