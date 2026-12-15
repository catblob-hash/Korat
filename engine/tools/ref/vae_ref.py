"""Reference VAE round trip with the official diffusers AutoencoderKLQwenImage21.

usage: vae_ref.py vae.safetensors config.json in.rgba W H ref_lat.f32 ref.rgba [ours_lat.f32 ours.rgba]
"""
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from diffusers import AutoencoderKLQwenImage21
import re

vae_path, cfg_path, inp, W, H, ref_lat, ref_img = sys.argv[1:8]
W, H = int(W), int(H)
cfg = json.load(open(cfg_path))
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
vae = AutoencoderKLQwenImage21(**cfg)
def convert(ck):
    out = {}
    res = {"residual.0.gamma": "norm1.gamma", "residual.2.weight": "conv1.weight", "residual.2.bias": "conv1.bias",
           "residual.3.gamma": "norm2.gamma", "residual.6.weight": "conv2.weight", "residual.6.bias": "conv2.bias",
           "shortcut.weight": "conv_shortcut.weight", "shortcut.bias": "conv_shortcut.bias"}
    for k, v in ck.items():
        nk = None
        m = re.match(r"(encoder|decoder)\.(downsamples|upsamples)\.(\d+)\.(downsamples|upsamples)\.(\d+)\.(.*)", k)
        if m:
            side, _, i, _, j, rest = m.groups()
            blk = "down_blocks" if side == "encoder" else "up_blocks"
            samp = "downsampler" if side == "encoder" else "upsampler"
            last = 2 if side == "encoder" else 3
            if int(j) == last:
                nk = f"{side}.{blk}.{i}.{samp}.{rest}"
            else:
                nk = f"{side}.{blk}.{i}.resnets.{j}.{res[rest]}"
        else:
            m = re.match(r"(encoder|decoder)\.middle\.(\d)\.(.*)", k)
            if m:
                side, idx, rest = m.groups()
                if idx == "1":
                    nk = f"{side}.mid_block.attentions.0.{rest}"
                else:
                    nk = f"{side}.mid_block.resnets.{0 if idx == '0' else 1}.{res[rest]}"
            else:
                table = {"encoder.conv1": "encoder.conv_in", "decoder.conv1": "decoder.conv_in",
                         "encoder.head.0": "encoder.norm_out", "encoder.head.2": "encoder.conv_out",
                         "decoder.head.0": "decoder.norm_out", "decoder.head.2": "decoder.conv_out",
                         "conv1": "quant_conv", "conv2": "post_quant_conv"}
                base, leaf = k.rsplit(".", 1)
                nk = table[base] + "." + leaf
        out[nk] = v
    return out

sd = convert(load_file(vae_path))
own = vae.state_dict()
fixed = {}
for k, v in sd.items():
    if k in own and own[k].dim() == 4 and v.dim() == 5:
        v = v.squeeze(2)
    fixed[k] = v
for k in list(fixed):
    if k in own and own[k].shape != fixed[k].shape and own[k].numel() == fixed[k].numel():
        fixed[k] = fixed[k].reshape(own[k].shape)
missing, unexpected = vae.load_state_dict(fixed, strict=False)
print("missing", missing[:10], len(missing), "unexpected", unexpected[:10], len(unexpected))
vae = vae.to("cuda", torch.bfloat16).eval()

img = np.fromfile(inp, dtype=np.uint8).reshape(H, W, 4)
x = torch.from_numpy(img).float().div(255).mul(2).sub(1).permute(2, 0, 1)[None, :, None].to("cuda", torch.bfloat16)
with torch.no_grad():
    lat = vae.encode(x).latent_dist.mode()
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1).to(lat)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1).to(lat)
    nl = ((lat - mean) / std).float()
    tok = nl[0, :, 0].permute(1, 2, 0).reshape(-1, 64).cpu().numpy()
    tok.astype(np.float32).tofile(ref_lat)
    dec = vae.decode((nl.to(torch.bfloat16) * std + mean), return_dict=False)[0][:, :, 0]
    out = ((dec.float().clamp(-1, 1) + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
    out.tofile(ref_img)

if len(sys.argv) > 9:
    ours = np.fromfile(sys.argv[8], dtype=np.float32).reshape(-1, 64)
    d = ours - tok
    print(f"latent: ref std {tok.std():.4f}  max|diff| {np.abs(d).max():.4f}  rms diff {np.sqrt((d**2).mean()):.5f}  "
          f"cos {np.sum(ours*tok)/np.linalg.norm(ours)/np.linalg.norm(tok):.6f}")
    oi = np.fromfile(sys.argv[9], dtype=np.uint8).reshape(H, W, 4).astype(np.float32)
    ri = out.astype(np.float32)
    dd = oi - ri
    psnr = 10 * np.log10(255**2 / max((dd**2).mean(), 1e-9))
    print(f"decoded image vs reference: max|diff| {np.abs(dd).max():.0f}  mean|diff| {np.abs(dd).mean():.3f}  PSNR {psnr:.2f} dB")
    src = img.astype(np.float32)
    for name, a in (("ours", oi), ("ref", ri)):
        e = a[..., :3] - src[..., :3]
        print(f"reconstruction PSNR ({name}) {10*np.log10(255**2/max((e**2).mean(),1e-9)):.2f} dB")
