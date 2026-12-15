"""Official Moss-Image-Edit sampling (MossEditModel around the official transformer, LoRA merged, Euler, CFG) on
the inputs an engine run dumped (KORAT_DUMP_DIR: moss_cond/uncond.f32, moss_ref0_HxW.f32, moss_noise.f32,
moss_sigmas.f32); decodes with the diffusers FLUX.2 VAE.

usage: moss_edit_e2e_ref.py dit_bf16.safetensors lora.safetensors vae_dir dump_dir h w cfg [skip=22]
"""
import glob
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file

dit, lora, vdir, d, h, w, cfg = sys.argv[1:8]
h, w, cfg = int(h), int(w), float(cfg)
skip = [int(s) for s in (sys.argv[8].split("=")[1] if len(sys.argv) > 8 else "").split(",") if s]
sys.path.insert(0, os.path.expanduser(os.environ.get("MOSS_REF_DIR", "~/korat-ref/moss")))
import pipeline_moss_image as pm
from moss_edit.model import MossEditModel

raw = load_file(dit)
for p in ("model.diffusion_model.", "diffusion_model."):
    if any(k.startswith(p) for k in raw):
        raw = {k[len(p):] if k.startswith(p) else k: v for k, v in raw.items()}
raw.pop("rope.bands", None)
for k in [k for k in raw if k.endswith(".proj.qkv.weight")]:
    q, kk, v = raw.pop(k).chunk(3, 0)
    b = k[: -len(".qkv.weight")]
    raw[b + ".q.weight"], raw[b + ".k.weight"], raw[b + ".v.weight"] = q, kk, v
lsd = load_file(lora)
n = 0
for k in list(lsd):
    for a, b in ((".lora_A.weight", ".lora_B.weight"), (".lora_A", ".lora_B"), (".lora_down.weight", ".lora_up.weight")):
        if k.endswith(a):
            mod = k[: -len(a)]
            t = mod + ".weight"
            A, B = lsd[k].float(), lsd[mod + b].float()
            raw[t] = (raw[t].float() + (B @ A)).to(raw[t].dtype)
            n += 1
print("merged", n)
with torch.device("meta"):
    model = pm.MOSSImageTransformer()
model.load_state_dict(raw, strict=False, assign=True)
model = model.to("cuda", torch.bfloat16).eval()
model.rope.bands = model.rope._default_bands(torch.device("cuda"))
ed = MossEditModel(model).eval()
cond = torch.from_numpy(np.fromfile(f"{d}/moss_cond.f32", np.float32).reshape(1, -1, 4096)).cuda().to(torch.bfloat16)
unc = torch.from_numpy(np.fromfile(f"{d}/moss_uncond.f32", np.float32).reshape(1, -1, 4096)).cuda().to(torch.bfloat16) if cfg != 1 else None
refs = []
for f in sorted(glob.glob(f"{d}/moss_ref*_*.f32")):
    rh, rw = map(int, f.rsplit("_", 1)[1][:-4].split("x"))
    r = torch.from_numpy(np.fromfile(f, np.float32).reshape(rh, rw, 128)).permute(2, 0, 1)[None].cuda().to(torch.bfloat16)
    refs.append(r)
x = torch.from_numpy(np.fromfile(f"{d}/moss_noise.f32", np.float32).reshape(h, w, 128)).permute(2, 0, 1)[None].cuda()
sig = np.fromfile(f"{d}/moss_sigmas.f32", np.float32)
print("refs", [tuple(r.shape) for r in refs], "steps", len(sig) - 1)
with torch.no_grad():
    cache = ed.prepare_cache(refs)
    for i in range(len(sig) - 1):
        s, sn = float(sig[i]), float(sig[i + 1])
        v = ed(x.to(torch.bfloat16), s, cond, reference_latents=refs, cache=cache).float()
        if cfg != 1:
            vu = ed(x.to(torch.bfloat16), s, unc, reference_latents=refs, cache=cache).float()
            v = vu + cfg * (v - vu)
        x = x + (sn - s) * v
    lat = x[0].permute(1, 2, 0).reshape(-1, 128).cpu().numpy()
    lat.tofile(f"{d}/ref_final_latent.f32")
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(vdir, torch_dtype=torch.float32).cuda().eval()
    z = x * (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1) + vae.bn.running_mean.view(1, -1, 1, 1)
    z = z.reshape(1, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * h, 2 * w)
    img = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
from PIL import Image
Image.fromarray(((img[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)).save(f"{d}/ref_edit.png")
if os.path.exists(f"{d}/moss_final_latent.f32"):
    o = np.fromfile(f"{d}/moss_final_latent.f32", np.float32)
    print("final latent cos ours vs official: %.5f" % ((o * lat.reshape(-1)).sum() / np.linalg.norm(o) / np.linalg.norm(lat)))
