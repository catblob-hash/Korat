"""Reference FLUX.2 VAE (diffusers AutoencoderKLFlux2, fp32) with the MOSS-Image latent packing.

usage: flux2_vae_ref.py <diffusers vae dir> <dir> <W> <H> [image]
  with an image: resizes it to W x H and writes <dir>/in.rgba first
  writes <dir>/ref_lat.f32 [(H/16)*(W/16), 128] (posterior mode, (c, dy, dx) 2x2 pack, batch-norm normalised) and
  <dir>/ref.rgba (decode of ref_lat); compares with ours_lat.f32 / ours.rgba when present (fvae_test).
"""
import os
import sys

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2

vdir, d, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if len(sys.argv) > 5:
    im = Image.open(sys.argv[5]).convert("RGBA").resize((W, H), Image.LANCZOS)
    open(f"{d}/in.rgba", "wb").write(im.tobytes())
rgba = np.frombuffer(open(f"{d}/in.rgba", "rb").read(), np.uint8).reshape(H, W, 4).astype(np.float32)
a = rgba[..., 3:] / 255
rgb = rgba[..., :3] * a + 255 * (1 - a)  # over white, as the engine does
rgb = np.floor(rgb + 0.5)
vae = AutoencoderKLFlux2.from_pretrained(vdir, torch_dtype=torch.float32).cuda().eval()
x = torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None].float().cuda()
with torch.no_grad():
    z = vae.encode(x).latent_dist.mode()
    b, c, hh, ww = z.shape
    z = z.reshape(b, c, hh // 2, 2, ww // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 4 * c, hh // 2, ww // 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    zn = (z - mean) / std
    lat = zn[0].permute(1, 2, 0).reshape(-1, 4 * c).cpu().numpy()
    lat.tofile(f"{d}/ref_lat.f32")
    zd = zn * std + mean
    zd = zd.reshape(b, c, 2, 2, hh // 2, ww // 2).permute(0, 1, 4, 2, 5, 3).reshape(b, c, hh, ww)
    img = vae.decode(zd, return_dict=False)[0].clamp(-1, 1)
    img = ((img[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
out = np.concatenate([img, np.full((H, W, 1), 255, np.uint8)], -1)
open(f"{d}/ref.rgba", "wb").write(out.tobytes())
Image.fromarray(img).save(f"{d}/ref.png")
print("ref latent std", lat.std())
if os.path.exists(f"{d}/ours_lat.f32"):
    o = np.fromfile(f"{d}/ours_lat.f32", np.float32).reshape(lat.shape)
    cos = (o * lat).sum() / np.linalg.norm(o) / np.linalg.norm(lat)
    print(f"latent: cos {cos:.6f} rel {np.linalg.norm(o - lat) / np.linalg.norm(lat):.4f}")
if os.path.exists(f"{d}/ours.rgba"):
    o = np.frombuffer(open(f"{d}/ours.rgba", "rb").read(), np.uint8).reshape(H, W, 4)[..., :3].astype(np.float64)
    mse = ((o - img.astype(np.float64)) ** 2).mean()
    print(f"decode (same latent): PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-12)):.2f} dB")
    src = rgb.astype(np.float64)
    for name, im_ in (("ref", img.astype(np.float64)), ("ours", o)):
        mse = ((im_ - src) ** 2).mean()
        print(f"reconstruction {name}: PSNR {10 * np.log10(255 ** 2 / mse):.2f} dB")
