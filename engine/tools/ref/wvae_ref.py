"""Official Wan2.2 VAE / LightVAE runs (engine/video_vae/wvae, WVAEProcessor as Vidu S3 uses it on one GPU: a one-rank
process group, parallel, bf16) on synthetic frames, for the engine's WanVideoVAE.

  wvae_ref.py enc <Wan2.2_VAE.pth> <out dir> <T> <H> <W> [single=1] [seed=0]
      writes px.f32 [T][H][W][3] (smooth synthetic frames in [-1, 1]) and ref_lat.f32 [Tz][H/16][W/16][48]
  wvae_ref.py dec <Wan2.2_VAE.pth> <lightvae decoder.safetensors> <dir> <h> <w> <chunks, e.g. 2,1,1>
      reads lat.f32 [n][h][w][48] (n = the sum of chunks), writes ref_frames.f32 [m][16h][16w][3] (streaming decode)
"""
import math
import os
import sys
from pathlib import Path

CODE = os.environ.get("VIDU_CODE", os.path.expanduser("~/korat-ref/vidu/code"))
sys.path.insert(0, CODE)
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29511")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import numpy as np
import torch

from engine.video_vae.wvae.wvae_processor import WVAEProcessor


def frames(T, H, W, seed):
    """Smooth moving patterns plus a little noise, in [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    y = torch.linspace(0, 1, H)[:, None]
    x = torch.linspace(0, 1, W)[None, :]
    out = torch.empty(T, H, W, 3)
    ph = torch.rand(3, 4, generator=g) * 6.28
    fr = 1 + torch.rand(3, 4, generator=g) * 6
    for t in range(T):
        for c in range(3):
            v = (torch.sin(fr[c, 0] * 6.28 * x + ph[c, 0] + 0.2 * t) * torch.cos(fr[c, 1] * 6.28 * y + ph[c, 1])
                 + 0.5 * torch.sin(fr[c, 2] * 6.28 * (x + y) + ph[c, 2] - 0.1 * t)
                 + 0.3 * ((x - 0.5 - 0.02 * t) ** 2 + (y - 0.5) ** 2 < 0.05).float())
            out[t, :, :, c] = v / 1.8
    out += 0.03 * torch.randn(out.shape, generator=g)
    return out.clamp(-1, 1)


def main():
    pos = [a for a in sys.argv[1:] if "=" not in a]
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if pos[0] == "enc":
        vae, out = pos[1], Path(pos[2])
        T, H, W = int(pos[3]), int(pos[4]), int(pos[5])
        out.mkdir(parents=True, exist_ok=True)
        px = frames(T, H, W, int(kw.get("seed", 0)))
        px.numpy().astype(np.float32).tofile(out / "px.f32")
        p = WVAEProcessor(vae, encoder_only=True, parallel=True, dtype="bf16")
        p.initialize()
        if "jitter" in kw:  # inputs moved by ~jitter relative (the encoder's sensitivity to rounding-level changes)
            jg = torch.Generator().manual_seed(99)
            px = px + float(kw["jitter"]) * px.abs() * torch.randn(px.shape, generator=jg)
        video = px.permute(3, 0, 1, 2)[None].cuda()  # [1, 3, T, H, W]
        if kw.get("single", "0") == "1":
            lat = p.encode_single_image(video[:, :, 0])  # [1, 1, 48, h, w]
            lat = lat[0].permute(0, 2, 3, 1)  # [1, h, w, 48]
        else:
            lat = p.encode_only(video)  # [1, Tz, 48, h, w]
            lat = lat[0].permute(0, 2, 3, 1)
        lat.float().cpu().numpy().tofile(out / "ref_lat.f32")
        print("latent", tuple(lat.shape))
    elif pos[0] == "dec":
        vae, light, d = pos[1], pos[2], Path(pos[3])
        h, w = int(pos[4]), int(pos[5])
        chunks = [int(c) for c in pos[6].split(",")]
        lat = torch.from_numpy(np.fromfile(d / "lat.f32", np.float32)).reshape(sum(chunks), h, w, 48)
        p = WVAEProcessor(vae, parallel=True, use_light_decoder=True, studentPath=light, pruning_rate=0.75,
                          use_ema=True, decoder_only=False, dtype="bf16")
        p.initialize()
        outs, f0 = [], 0
        for n in chunks:
            z = lat[f0:f0 + n].permute(3, 0, 1, 2).contiguous().cuda()  # [48, n, h, w]
            fr = p.streaming_decode_chunk(z)  # [m, 3, H, W]
            outs.append(fr.permute(0, 2, 3, 1).float().cpu())
            print("chunk", n, "->", tuple(fr.shape))
            f0 += n
        p.streaming_decode_finish()
        torch.cat(outs).numpy().tofile(d / "ref_frames.f32")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
