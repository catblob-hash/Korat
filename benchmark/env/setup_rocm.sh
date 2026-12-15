#!/usr/bin/env bash
# ROCm 10.2 SDK + PyTorch 2.15 (gfx1201): the per-graph baseline (hipBLASLt, MIOpen, AOTriton) and ComfyUI's runtime.
. "$(dirname "$0")/common.sh"
V=$BENCH_ROOT/venv/rocm
mkvenv "$V"
uvi "$V" --index-url "$ROCM_INDEX" \
  \
  "rocm[libraries,devel,device-$GFX]==$ROCM_VERSION" \
  "torch[device-$GFX]==$TORCH_VERSION+rocm$ROCM_VERSION" "torchvision[device-$GFX]==0.29.2+rocm$ROCM_VERSION" \
  "torchaudio==2.11.1+rocm$ROCM_VERSION" numpy pyyaml
"$V/bin/python" -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
