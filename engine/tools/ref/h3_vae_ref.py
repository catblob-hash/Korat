"""fp32 reference decode of the MiniMax-H3-Image VAE, compared with the engine's image.

usage: h3_vae_ref.py <vae.safetensors> <dump_dir> [x0=h3_x0.f32] [png=out.png] [out=ref_vae.png]
  Reads the final latent rows <dump_dir>/<x0> ([rows, 96], row-major over the patch grid, column c*4+py*2+px) and the
  canvas size from job.json, unpatchifies them like the official decoders.py, denormalises (z = zn*std + mean with
  the HF vae/config.json latents_mean/std), decodes with the OFFICIAL diffusers AutoencoderKLMiniMaxH3Image in fp32
  with its default tiling (256 px tiles, >= 64 px overlap, raw-neighbour blends), then the pipeline post-processing
  (ImageNet de-normalisation, clamp [0,1], x255, uint8 truncation). Writes <dump_dir>/<out> and compares the pixels
  with <dump_dir>/<png> (PSNR, max / mean abs diff). The release-format checkpoint keys are mapped to diffusers names:
  to_qkv rows per-head interleaved [q k v] x 64 -> to_q/to_k/to_v; ff.w1 [gate; value] -> ff.net.0.proj [value; gate];
  x_embedder -> proj_in; to_out -> to_out.0; ff.w2 -> ff.net.2; mask_token dropped. Only the decoder is loaded.
Run with the korat-ref venv: ~/korat-ref/venv/bin/python -I h3_vae_ref.py ...
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")

LATENTS_MEAN = [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
                -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
                0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
                0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
LATENTS_STD = [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
               2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
               1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
               0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
               3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
NH, HD = 16, 64


def convert(sd):
    out = {}
    for k, v in sd.items():
        v = v.float()
        if not (k.startswith("decoder.") or k.startswith("post_quant_conv.")) or k == "decoder.mask_token":
            continue
        if k.startswith("decoder.x_embedder."):
            out[k.replace("decoder.x_embedder.", "decoder.proj_in.")] = v
        elif ".attn.to_qkv." in k:
            q, kk, vv = v.unflatten(0, (NH, 3, HD)).unbind(dim=1)
            for n, t in (("to_q", q), ("to_k", kk), ("to_v", vv)):
                out[k.replace("to_qkv", n)] = t.flatten(0, 1).contiguous()
        elif ".attn.to_out." in k:
            out[k.replace(".attn.to_out.", ".attn.to_out.0.")] = v
        elif ".ff.w1." in k:
            gate, value = v.chunk(2, dim=0)
            out[k.replace(".ff.w1.", ".ff.net.0.proj.")] = torch.cat([value, gate], dim=0)
        elif ".ff.w2." in k:
            out[k.replace(".ff.w2.", ".ff.net.2.")] = v
        else:
            out[k] = v
    return out


def main():
    ckpt, d = sys.argv[1], sys.argv[2]
    kv = dict(a.split("=", 1) for a in sys.argv[3:])
    job = json.load(open(f"{d}/job.json"))
    lh, lw = job["height"] // 16, job["width"] // 16
    C = 24
    rows = torch.from_numpy(np.fromfile(f"{d}/{kv.get('x0', 'h3_x0.f32')}", np.float32).reshape(-1, C * 4).copy())
    # official MiniMaxH3ImageUnpackLatentsStep
    zn = rows.reshape(-1, lh // 2, lw // 2, C, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(-1, C, lh, lw).contiguous()

    vae = AutoencoderKLMiniMaxH3Image(latents_mean=tuple(LATENTS_MEAN), latents_std=tuple(LATENTS_STD))
    res = vae.load_state_dict(convert(load_file(ckpt)), strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    missing = [k for k in res.missing_keys if not (k.startswith("encoder.") or k.startswith("quant_conv."))]
    assert not missing, missing
    vae = vae.to(dev).float().eval()
    assert vae.use_tiling

    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
        # official MiniMaxH3ImageDecodeStep
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1)
        z = zn.to(dev) * std + mean
        img = vae.decode(z, return_dict=False)[0]
        pm = torch.tensor(PIXEL_MEAN, device=dev).view(1, -1, 1, 1)
        ps = torch.tensor(PIXEL_STD, device=dev).view(1, -1, 1, 1)
        img = (img.float() * ps + pm).clamp(0, 1)
        u8 = (img * 255).clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()

    Image.fromarray(u8).save(f"{d}/{kv.get('out', 'ref_vae.png')}")
    eng = np.array(Image.open(f"{d}/{kv.get('png', 'out.png')}").convert("RGB"))
    diff = np.abs(eng.astype(np.int32) - u8.astype(np.int32))
    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")
    print(f"image {u8.shape[1]}x{u8.shape[0]}: PSNR {psnr:.2f} dB, max|d| {diff.max()}, mean|d| {diff.mean():.4f}, "
          f"pixels with |d|>1: {(diff > 1).mean() * 100:.3f}%, |d|>4: {(diff > 4).mean() * 100:.3f}%")
    # where the largest errors sit (tile seams vs interiors)
    dm = diff.max(axis=2)
    ys, xs = np.unravel_index(np.argsort(dm.ravel())[-5:], dm.shape)
    print("largest |d| at (y, x):", list(zip(ys.tolist(), xs.tolist())))


if __name__ == "__main__":
    main()
