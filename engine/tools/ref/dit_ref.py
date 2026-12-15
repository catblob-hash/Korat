"""Reference velocity from the official QwenImage21Transformer2DModel (bf16, blocks streamed to the GPU).

usage: dit_ref.py dit_bf16.safetensors config.json dir Lt slot hr wr h w sigma [gen]
With `gen` the random inputs are created first (txt.f32, ref.f32, x.f32).
REF_OUT names the output file (default ref_v.f32). REF_LORA=path (REF_LORA_STRENGTH, default 1) merges a LoRA
into the checkpoint first, the ComfyUI way: W += strength * alpha / rank * B @ A in fp32, rounded once.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from diffusers import QwenImage21Transformer2DModel
from diffusers.loaders.single_file_utils import convert_qwen_image21_transformer_checkpoint_to_diffusers

path, cfg_path, d, Lt, slot, hr, wr, h, w, sigma = sys.argv[1:11]
Lt, slot, hr, wr, h, w, sigma = int(Lt), int(slot), int(hr), int(wr), int(h), int(w), float(sigma)
if len(sys.argv) > 11 and sys.argv[11] == "gen":
    g = np.random.default_rng(0)
    txt = g.standard_normal((Lt, 4096)).astype(np.float32) * 2.0
    txt[:, :8] *= 20  # a few large-magnitude channels like real LLM states
    txt.tofile(f"{d}/txt.f32")
    g.standard_normal((hr * wr, 64)).astype(np.float32).tofile(f"{d}/ref.f32")
    g.standard_normal((h * w, 64)).astype(np.float32).tofile(f"{d}/x.f32")
    sys.exit(0)

cfg = {k: v for k, v in json.load(open(cfg_path)).items() if not k.startswith("_")}
with torch.device("meta"):
    model = QwenImage21Transformer2DModel(**cfg)
raw = load_file(path)
if os.environ.get("REF_LORA"):
    lora, strength = os.environ["REF_LORA"], float(os.environ.get("REF_LORA_STRENGTH", "1"))
    lsd = load_file(lora)
    n = 0
    for k in lsd:
        for a_suf, b_suf in ((".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight")):
            if not k.endswith(a_suf):
                continue
            mod = k[: -len(a_suf)]
            name = mod
            for p in ("diffusion_model.", "transformer.", "model.diffusion_model."):
                if name.startswith(p):
                    name = name[len(p):]
            tgt = next((p + name + ".weight" for p in ("", "model.diffusion_model.", "diffusion_model.")
                        if p + name + ".weight" in raw), None)
            if tgt is None:
                print("lora: no target for", mod)
                continue
            A, B = lsd[k].float(), lsd[mod + b_suf].float()
            alpha = lsd[mod + ".alpha"].item() if mod + ".alpha" in lsd else A.shape[0]
            raw[tgt] = (raw[tgt].float() + strength * alpha / A.shape[0] * (B @ A)).to(raw[tgt].dtype)
            n += 1
    print(f"merged {n} LoRA modules from {lora} (x{strength})")
sd = convert_qwen_image21_transformer_checkpoint_to_diffusers(raw)
del raw
missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
print("missing", missing, "unexpected", unexpected[:5])
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope, QwenImage21TemporalTimesteps
model.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(cfg["axes_dims_rope"]))
model.time_text_embed.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)
model = model.to(torch.bfloat16).eval()
for name, mod in model.named_children():
    if name != "transformer_blocks":
        mod.to("cuda")
for blk in model.transformer_blocks:
    blk.register_forward_pre_hook(lambda m, a, kw: (m.to("cuda"), None)[1], with_kwargs=True)
    blk.register_forward_hook(lambda m, a, o: (m.to("cpu"), None)[1])
model.pos_embed.freqs = [f.to("cuda") for f in model.pos_embed.freqs]

txt = torch.from_numpy(np.fromfile(f"{d}/txt.f32", np.float32).reshape(Lt, 4096))
ref = torch.from_numpy(np.fromfile(f"{d}/ref.f32", np.float32).reshape(hr * wr, 64))
x = torch.from_numpy(np.fromfile(f"{d}/x.f32", np.float32).reshape(h * w, 64))
nslots = hr * wr // 4
enc = torch.cat([txt[:slot], torch.zeros(nslots, 4096), txt[slot:]])[None].to("cuda", torch.bfloat16)
img_mask = torch.cat([torch.zeros(slot, dtype=torch.bool), torch.ones(nslots, dtype=torch.bool),
                      torch.zeros(Lt - slot, dtype=torch.bool), torch.ones(h * w // 4, dtype=torch.bool)])[None].cuda()
hs = torch.cat([ref, x])[None].to("cuda", torch.bfloat16)
t = torch.tensor([sigma * 1000], dtype=torch.float32).to(torch.bfloat16) / 1000
with torch.no_grad():
    out = model(hidden_states=hs, encoder_hidden_states=enc, timestep=t.cuda(), img_shapes=[[(1, hr, wr), (1, h, w)]],
                img_mask=img_mask, return_dict=False)[0]
v = out[0, -h * w:].float().cpu().numpy()
v.tofile(f"{d}/{os.environ.get('REF_OUT', 'ref_v.f32')}")
if not os.path.exists(f"{d}/ours_v.f32"):
    sys.exit(0)
ours = np.fromfile(f"{d}/ours_v.f32", np.float32).reshape(h * w, 64)
diff = ours - v
cos = (ours * v).sum() / np.linalg.norm(ours) / np.linalg.norm(v)
print(f"v: ref std {v.std():.4f} ours std {ours.std():.4f}  rms diff {np.sqrt((diff**2).mean()):.4f}  "
      f"rel {np.sqrt((diff**2).mean())/v.std():.4f}  cos {cos:.6f}")
