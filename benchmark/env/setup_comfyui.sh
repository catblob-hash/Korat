#!/usr/bin/env bash
# ComfyUI master on the ROCm 10.2 / PyTorch 2.15 venv (setup_rocm.sh), with its pinned comfy_kitchen (the int8 / fp8
# WMMA kernels it runs quantized checkpoints with), plus two GGUF loaders.
. "$(dirname "$0")/common.sh"
C=$BENCH_ROOT/ComfyUI
V=$BENCH_ROOT/venv/rocm
checkout https://github.com/Comfy-Org/ComfyUI "$COMFY_REF" "$C"
grep -vE '^(torch|torchvision|torchaudio)([=<>~ ]|$)' "$C/requirements.txt" > "$BENCH_ROOT/venv/comfy-reqs.txt"
uvi "$V" -r "$BENCH_ROOT/venv/comfy-reqs.txt"
G=$C/custom_nodes/ComfyUI-GGUF
checkout https://github.com/city96/ComfyUI-GGUF "$COMFY_GGUF_REF" "$G"
uvi "$V" -r "$G/requirements.txt"
# calcuis/gguf: hands GGUF tensors to ComfyUI's own model detection, so it also loads files city96's loader cannot
# identify (Qwen-Image 2.1 / MiniMax-H3 GGUFs without metadata, gguf-org "pig" files such as Krea 2)
P=$C/custom_nodes/gguf
checkout https://github.com/calcuis/gguf "$CALCUIS_GGUF_REF" "$P"
cat > "$C/extra_model_paths.yaml" <<EOT
shared:
  base_path: $HOME/ComfyUI-Shared/models
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  loras: loras
data:
  base_path: $HOME/MewfyUI-data/models
  diffusion_models: |
    diffusion_models
    upscale_models
  text_encoders: text_encoders
  vae: vae
  loras: loras
bench:
  base_path: $BENCH_ROOT/models
  diffusion_models: diffusion_models
gguf:
  base_path: $HOME/ggd/dl
  diffusion_models: .
  text_encoders: .
  vae: .
EOT
git -C "$C" log -1 --format='ComfyUI %h %cd'
"$V/bin/python" -c "import comfy_kitchen, importlib.metadata as m; print('comfy_kitchen', m.version('comfy-kitchen'))"
