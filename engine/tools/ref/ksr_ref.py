"""Kandinsky ImageSR 2.0 references (official kandinsky_image_sr package + diffusers Kandinsky 5 / AutoencoderKL).

usage:
  ksr_ref.py dit <bf16.safetensors> <dir> <t>
      <dir>/lat.f32 [128*128, 16] (scaled FLUX.1 latent) -> ref_v.f32 (fp32 weights and activations, blocks moved to
      fp32 one at a time) and ref_v_bf16.f32 (the official forward under bf16 autocast, as the pipeline runs it)
  ksr_ref.py vae <vae.safetensors> <dir> <W> <H>
      <dir>/in.f32 [H][W][3] in [-1, 1] (written from <dir>/in.png if missing) -> ref_lat.f32 (posterior mode, bf16
      VAE) and ref_dec.f32 (decode of ref_lat, clamped)
  ksr_ref.py e2e <repo_dir> <in.png> <scale> <creativity|t=0.15> <out.png>
      the official KandinskyImageSRPipeline (bf16) on one image
  ksr_ref.py lat <vae.safetensors> <in.png> <dir>
      lat.f32 for `dit`: the scaled mode latent of the centre 1024 crop of in.png (bf16 VAE)
KSR_SRC: folder holding the kandinsky_image_sr package (default ~/korat-ref/ksr/src113);
KSR_HF: folder with transformer/config.json and vae/config.json (default ~/korat-ref/ksr/hf).
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file

SRC = os.path.expanduser(os.environ.get("KSR_SRC", "~/korat-ref/ksr/src113"))
sys.path.insert(0, SRC)
try:  # this venv's huggingface_hub predates the httpx re-export diffusers' pipeline module imports
    import httpx
    import huggingface_hub.utils as _hu

    if not hasattr(_hu, "httpx"):
        _hu.httpx = httpx
except ImportError:
    pass
HF = os.path.expanduser(os.environ.get("KSR_HF", "~/korat-ref/ksr/hf"))
dev = "cuda"
mode = sys.argv[1]


def load_vae(path):
    from diffusers import AutoencoderKL

    cfg = json.load(open(f"{HF}/vae/config.json"))
    vae = AutoencoderKL.from_config(cfg)
    vae.load_state_dict(load_file(path))
    return vae.to(dev, torch.bfloat16).eval()


if mode == "dit":
    path, d, t = sys.argv[2], sys.argv[3], float(sys.argv[4])
    from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
    import importlib.util

    spec = importlib.util.spec_from_file_location("ksr_baked", f"{SRC}/kandinsky_image_sr/baked_transformer.py")
    _m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_m)  # the module alone: the package __init__ pulls in the pipeline classes
    KandinskyImageSRBakedTransformer3DModel = _m.KandinskyImageSRBakedTransformer3DModel

    cfg = {k: v for k, v in json.load(open(f"{HF}/transformer/config.json")).items() if not k.startswith("_")}
    with torch.device("meta"):
        model = KandinskyImageSRBakedTransformer3DModel(**cfg)
    model.load_state_dict(load_file(path), strict=True, assign=True)
    from diffusers.models.transformers.transformer_kandinsky import Kandinsky5RoPE3D

    model.visual_rope_embeddings = Kandinsky5RoPE3D(cfg["axes_dims"])  # non-persistent buffers (meta after init)
    model = model.to(dev).eval()
    n = cfg["baked_latent_size"]
    lat = torch.from_numpy(np.fromfile(f"{d}/lat.f32", dtype=np.float32).reshape(1, 1, n, n, 16)).to(dev)
    pos = (torch.arange(1, device=dev), torch.arange(n // 2, device=dev), torch.arange(n // 2, device=dev))
    mt = torch.tensor([t * 1000.0], device=dev)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v16 = model(hidden_states=lat.to(torch.bfloat16), encoder_hidden_states=None, timestep=mt, pooled_projections=None,
                        visual_rope_pos=pos, text_rope_pos=None, return_dict=False)
        v16 = v16[0] if isinstance(v16, tuple) else v16
        v16.float().cpu().numpy().astype(np.float32).tofile(f"{d}/ref_v_bf16.f32")
        # fp32: the same forward with every module in fp32 (blocks converted one at a time)
        ti = model._timestep_indices(mt)
        te = model.time_embed_table.index_select(0, ti)
        emb = model.visual_embeddings.float()
        ve = emb(lat)
        shape = ve.shape[:-1]
        rope = model.visual_rope_embeddings(shape, pos, (1.0, 1.0, 1.0))
        ve, rope = fractal_flatten(ve, rope, shape, block_mask=False)
        for blk in model.visual_transformer_blocks:  # each block is used once more: converting it is enough
            blk.float()
            ve = blk(ve, te, rope, None, ti)
            for m in blk.modules():
                if isinstance(m, torch.nn.Linear):
                    m.to(torch.bfloat16)
        ve = fractal_unflatten(ve, shape, block_mask=False)
        model.out_layer.float()
        out = model.out_layer(ve, None, te)
        out.float().cpu().numpy().astype(np.float32).tofile(f"{d}/ref_v.f32")
    a, b = out.float().flatten(), v16.float().flatten()
    print("bf16 official vs fp32: cos %.6f, rel rms %.4f" % (torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
                                                            ((a - b).norm() / a.norm()).item()))

elif mode == "vae":
    path, d, W, H = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    if not os.path.exists(f"{d}/in.f32"):
        from PIL import Image

        im = Image.open(f"{d}/in.png").convert("RGB").resize((W, H), Image.BICUBIC)
        (np.asarray(im, dtype=np.float32) / 255.0 * 2 - 1).astype(np.float32).tofile(f"{d}/in.f32")
    x = torch.from_numpy(np.fromfile(f"{d}/in.f32", dtype=np.float32).reshape(1, H, W, 3)).permute(0, 3, 1, 2).to(dev)
    vae = load_vae(path)
    with torch.no_grad():
        lat = vae.encode(x.to(torch.bfloat16)).latent_dist.mode().float()
        lat.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32).tofile(f"{d}/ref_lat.f32")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dec = vae.decode(lat.to(torch.bfloat16)).sample
        dec.float().clamp(-1, 1).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32).tofile(f"{d}/ref_dec.f32")
    print("ok", tuple(lat.shape))

elif mode == "lat":
    path, img, d = sys.argv[2], sys.argv[3], sys.argv[4]
    from PIL import Image

    im = Image.open(img).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((1024, 1024), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(dev) * 2 - 1
    vae = load_vae(path)
    with torch.no_grad():
        lat = vae.encode(x.to(torch.bfloat16)).latent_dist.mode().float() * vae.config.scaling_factor
    lat.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32).tofile(f"{d}/lat.f32")
    print("lat", tuple(lat.shape), "std %.3f" % lat.std().item())

elif mode == "e2e":
    repo, img, scale, cr, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
    import time

    from kandinsky_image_sr import KandinskyImageSRPipeline

    pipe = KandinskyImageSRPipeline.from_pretrained(repo, dtype=torch.bfloat16).to(dev)
    kw = {"one_step_t": float(cr[2:])} if cr.startswith("t=") else {"creativity": int(cr)}
    t0 = time.time()
    with torch.no_grad():
        im = pipe(img, upscale_factor=scale, **kw).images[0]
    print("pipeline %.1f s" % (time.time() - t0))
    im.save(out)
else:
    sys.exit(__doc__)
