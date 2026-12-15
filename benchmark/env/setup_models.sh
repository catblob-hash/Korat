#!/usr/bin/env bash
# Links the benchmark's model files that are not in the usual folders into ComfyUI-style folders under
# $BENCH_ROOT/models, which both ComfyUI (extra_model_paths.yaml) and Korat (--model-dir / absolute paths) read.
. "$(dirname "$0")/common.sh"
M=$BENCH_ROOT/models
mkdir -p "$M/diffusion_models"
ln -sfn "$HOME/MewfyUI-data/models/hf/Ideogram-4.6-dev-Comfy/diffusion_models/ideogram_4.6_int8_convrot.safetensors" \
  "$M/diffusion_models/ideogram_4.6_int8_convrot.safetensors"
ls -la "$M/diffusion_models"
