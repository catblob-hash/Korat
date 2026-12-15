"""Reference MiniMax-H3 audio VAE decode (diffusers 0.43 AutoencoderKLMiniMaxH3Audio, fp32, CPU) and comparison
with the engine (tools/h3_audio_test.cpp).

usage:
  h3_audio_ref.py gen <Minimax_H3_fp32_AudioVae.safetensors> <dir> [Ta=207] [seed=0] [--f64]
      writes <dir>/lat.f32  normalised latents [2 ch][32][Ta] (torch.randn, CPU generator seeded with `seed`)
             <dir>/ref.f32  official fp32 decode, interleaved stereo [Ta*800][2]
             <dir>/ref64.f64 (--f64) the same network in float64, to show how far fp32 itself is from exact
  h3_audio_ref.py cmp <dir> [ours.f32]
      compares <dir>/ours.f32 (default) with ref.f32 (and ref64.f64 when present): max abs error, SNR dB

The checkpoint keeps the original module names (diffusers' conversion is a passthrough) but has weight norm folded
into plain `.weight` tensors, so weight norm is removed from the diffusers modules before loading. latents_mean/std
come from the checkpoint's `minimax_h3_audio_vae` metadata, as in the official config; the de-normalisation is the
pipeline's (MiniMaxH3AudioDecodeStep): z = z_norm * std + mean in fp32.
"""
import json
import os
import sys

import numpy as np
import torch


def build(ckpt):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(ckpt, "pt") as f:
        meta = json.loads(f.metadata()["minimax_h3_audio_vae"])
    kw = meta.get("kwargs", {})
    vae = AutoencoderKLMiniMaxH3Audio(
        encoder_dim=kw.get("encoder_dim", 64), encoder_rates=tuple(kw.get("encoder_rates", (2, 4, 4, 5, 5))),
        latent_dim=kw.get("latent_dim", 2048), latent_channels=meta.get("latent_channels", 32),
        decoder_dim=kw.get("decoder_dim", 1024), decoder_rates=tuple(kw.get("decoder_rates", (5, 5, 2, 2, 2, 2, 2))),
        sampling_rate=meta.get("sample_rate", 32000),
        latents_mean=meta["latents_mean"], latents_std=meta["latents_std"])
    for m in vae.modules():
        if hasattr(m, "weight_g"):
            torch.nn.utils.remove_weight_norm(m)
    sd = load_file(ckpt)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    dec_missing = [k for k in missing if k.startswith(("decoder.", "dec_in_proj."))]
    if dec_missing or unexpected:
        raise SystemExit(f"key mismatch: missing {dec_missing[:8]} unexpected {unexpected[:8]}")
    if missing:
        print(f"note: {len(missing)} non-decoder keys not in the checkpoint: {missing[:4]}")
    return vae.float().eval()


def gen(ckpt, d, Ta, seed, f64):
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    vae = build(ckpt)
    zn = torch.randn(2, vae.config.latent_channels, Ta, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    zn.numpy().tofile(f"{d}/lat.f32")
    # MiniMaxH3AudioDecodeStep: torch.tensor(config.latents_mean) -> fp32
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1)
    z = zn * std + mean
    with torch.no_grad():
        audio = vae.decode(z, return_dict=False)[0]  # [2, 1, Ta*800]
    assert audio.dtype == torch.float32 and audio.shape == (2, 1, Ta * 800), (audio.dtype, audio.shape)
    ref = audio[:, 0, :].T.contiguous().numpy()  # [S, 2] interleaved
    ref.tofile(f"{d}/ref.f32")
    print(f"ref: {ref.shape[0]} stereo samples, rms {np.sqrt((ref ** 2).mean()):.4f}, "
          f"clamped {(np.abs(ref) >= 1).mean() * 100:.2f}%")
    if f64:
        vae = vae.double()
        with torch.no_grad():
            a64 = vae.decode(zn.double() * std.double() + mean.double(), return_dict=False)[0]
        # decode() returns .float() for non-fp32 decoders; the last fp32 rounding is far below the fp32 errors
        a64.double()[:, 0, :].T.contiguous().numpy().tofile(f"{d}/ref64.f64")
        print("ref64 written")


def stats(name, ours, ref):
    err = ours.astype(np.float64) - ref.astype(np.float64)
    snr = 10 * np.log10((ref.astype(np.float64) ** 2).sum() / max((err ** 2).sum(), 1e-300))
    per = [10 * np.log10((ref[:, c].astype(np.float64) ** 2).sum() / max((err[:, c] ** 2).sum(), 1e-300)) for c in range(2)]
    print(f"{name}: max abs err {np.abs(err).max():.3e}, mean abs err {np.abs(err).mean():.3e}, "
          f"SNR {snr:.1f} dB (L {per[0]:.1f}, R {per[1]:.1f})")


def cmp(d, ours_name):
    ref = np.fromfile(f"{d}/ref.f32", np.float32).reshape(-1, 2)
    ours = np.fromfile(f"{d}/{ours_name}", np.float32).reshape(-1, 2)
    if ours.shape != ref.shape:
        raise SystemExit(f"shape mismatch: ours {ours.shape} ref {ref.shape}")
    stats("ours vs official fp32", ours, ref)
    if os.path.exists(f"{d}/ref64.f64"):
        r64 = np.fromfile(f"{d}/ref64.f64", np.float64).reshape(-1, 2)
        stats("ours vs float64      ", ours, r64)
        stats("official fp32 vs f64 ", ref, r64)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if not a or a[0] not in ("gen", "cmp"):
        raise SystemExit(__doc__)
    if a[0] == "gen":
        gen(a[1], a[2], int(a[3]) if len(a) > 3 else 207, int(a[4]) if len(a) > 4 else 0, "--f64" in sys.argv)
    else:
        cmp(a[1], a[2] if len(a) > 2 else "ours.f32")
