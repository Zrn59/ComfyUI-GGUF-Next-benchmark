#!/usr/bin/env bash
# The GitHub repository carries everything except the binary outputs (PNG, .latent, conditioning .pt, MP4: ~6.5 GB).
# They live in the Hugging Face dataset with the same paths. This puts them into ./data so that verify/ works.
#   bash verify/fetch_data.sh            # needs `pip install -U huggingface_hub` (the `hf` command)
set -e
cd "$(dirname "$0")/.."
REPO=${HF_DATASET:-Zrn59/ComfyUI-GGUF-Next-benchmark}
hf download "$REPO" --repo-type dataset --local-dir . --include "data/*.png" "data/*.latent" "data/*.pt" "data/*.mp4" "data/*.webp"
echo "done; now run: bash verify/run_all.sh --checksums"
