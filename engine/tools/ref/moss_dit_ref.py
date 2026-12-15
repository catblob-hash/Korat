"""Reference velocity of the MOSS-Image DiT (bf16 on the GPU), for moss_test.

usage: moss_dit_ref.py dit.safetensors dir L h w sigma [ref_mode hr wr] [gen]
  ref_mode none (default): official MOSSImageTransformer (pipeline_moss_image.py)
  isolated_text_start:     Moss-Image-Edit wrapper (moss_edit/model.py) around the official transformer
  isolated / in_sequence:  ai-toolkit MossImageTransformer with isolate_refs True / False
With `gen` the random inputs are written first (txt.f32 [L,4096], x.f32 [h*w,128], ref.f32 [hr*wr,128]).
MOSS_REF_DIR: folder with pipeline_moss_image.py, moss_edit/, aitk_transformer.py (default ~/korat-ref/moss).
MOSS_SKIP=22,24 skips blocks. REF_LORA=path (REF_LORA_STRENGTH) merges a LoRA in fp32 first (bare / diffusion_model.
prefixed lora_A/B or kohya lora_down/up keys). REF_OUT names the output (default ref_v.f32).
REF_CTRL=1 widens the input with <dir>/ctrl.f32 [h*w, C-128] (needs a LoRA carrying video_embedder.weight).
REF_BIAS=path: per-text-token additive key bias [L] (ai-toolkit image_strength), applied as an SDPA mask.
"""
import os
import sys

import json
import numpy as np
import torch
from safetensors import safe_open as _so2
from safetensors.torch import load_file

path, d, L, h, w, sigma = sys.argv[1:7]
L, h, w, sigma = int(L), int(h), int(w), float(sigma)
rest = sys.argv[7:]
mode, hr, wr = "none", 0, 0
if len(rest) >= 3 and rest[0] != "gen":
    mode, hr, wr = rest[0], int(rest[1]), int(rest[2])
    rest = rest[3:]
if rest and rest[0] == "gen":
    g = np.random.default_rng(0)
    # final-normed Qwen3.5 states: unit RMS times the norm weight, with a few large channels
    txt = g.standard_normal((L, 4096)).astype(np.float32)
    txt[:, :6] *= 30
    txt.tofile(f"{d}/txt.f32")
    g.standard_normal((h * w, 128)).astype(np.float32).tofile(f"{d}/x.f32")
    if hr:
        g.standard_normal((hr * wr, 128)).astype(np.float32).tofile(f"{d}/ref.f32")
    sys.exit(0)

refdir = os.path.expanduser(os.environ.get("MOSS_REF_DIR", "~/korat-ref/moss"))
sys.path.insert(0, refdir)
skip = [int(s) for s in os.environ.get("MOSS_SKIP", "").split(",") if s]

raw = load_file(path)
for p in ("model.diffusion_model.", "diffusion_model.", "transformer."):
    if any(k.startswith(p) for k in raw):
        raw = {k[len(p):] if k.startswith(p) else k: v for k, v in raw.items()}
raw.pop("rope.bands", None)


def h4(G):
    m = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h_ = m
    while h_.shape[0] < G:
        h_ = torch.kron(h_, m)
    return h_ / G ** 0.5


# quantised checkpoints (ComfyUI int8 convrot / fp8 with scales) are dequantised to bf16: same weights as the engine
import json as _json
from safetensors import safe_open as _so
with _so(path, framework="pt") as _f:
    _meta = _f.metadata() or {}
_qlayers = _json.loads(_meta["_quantization_metadata"]).get("layers", {}) if "_quantization_metadata" in _meta else {}
for k in [k for k in raw if k.endswith(".weight") and raw[k].dtype in (torch.int8, torch.float8_e4m3fn)]:
    base = k[: -len(".weight")]
    qc = _json.loads(bytes(raw.pop(base + ".comfy_quant").tolist()).decode()) if base + ".comfy_quant" in raw else \
        _qlayers.get(base, _qlayers.get("model.diffusion_model." + base, {}))
    sc = raw.pop(base + ".weight_scale", None)
    if sc is None:
        sc = raw.pop(base + ".scale_weight", torch.ones(1))
    wq = raw[k].float().cuda() * sc.float().cuda().reshape(-1, 1)
    G = (qc.get("params", {}).get("convrot_groupsize") or qc.get("convrot_groupsize") or 256) if (
        qc.get("convrot") or qc.get("params", {}).get("convrot")) else 0
    if G:
        N_, K_ = wq.shape
        wq = (wq.reshape(N_, K_ // G, G) @ h4(G).cuda()).reshape(N_, K_)
    raw[k] = wq.to(torch.bfloat16).cpu()
for k in [k for k in raw if k.endswith(".comfy_quant")]:
    raw.pop(k)
# split fused qkv for the official layout
for k in [k for k in raw if k.endswith(".proj.qkv.weight")]:
    q, kk, v = raw.pop(k).chunk(3, 0)
    b = k[: -len(".qkv.weight")]
    raw[b + ".q.weight"], raw[b + ".k.weight"], raw[b + ".v.weight"] = q, kk, v
if os.environ.get("REF_LORA"):
    lora, strength = os.environ["REF_LORA"], float(os.environ.get("REF_LORA_STRENGTH", "1"))
    lsd = load_file(lora)
    with _so2(lora, framework="pt") as _lf:
        _lmeta = _lf.metadata() or {}
    _galpha = float(_lmeta["alpha"]) if "alpha" in _lmeta else None
    _adapter = json.loads(_lmeta["adapter_config"]) if "adapter_config" in _lmeta else {}
    n = 0
    for k in list(lsd):
        for a_suf, b_suf in ((".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight"),
                             (".lora_A", ".lora_B")):
            if not k.endswith(a_suf):
                continue
            mod = k[: -len(a_suf)]
            name = mod
            for p in ("base_model.model.", "diffusion_model.", "transformer.", "model.diffusion_model."):
                if name.startswith(p):
                    name = name[len(p):]
            tgt = name + ".weight"
            if tgt not in raw:
                print("lora: no target for", mod)
                continue
            A, B = lsd[k].float(), lsd[mod + b_suf].float()
            alpha = lsd[mod + ".alpha"].item() if mod + ".alpha" in lsd else (
                _adapter.get("modules", {}).get(name, {}).get("alpha") or _galpha or A.shape[0])
            raw[tgt] = (raw[tgt].float() + strength * alpha / A.shape[0] * (B @ A)).to(raw[tgt].dtype)
            n += 1
    for k in ("video_embedder.weight", "video_embedder.bias"):
        for p in ("", "diffusion_model.", "transformer."):
            if p + k in lsd:
                raw[k] = lsd[p + k].to(torch.bfloat16)
                print("lora: replaced", k, tuple(raw[k].shape))
    print(f"merged {n} LoRA modules from {lora} (x{strength})")

cin = raw["video_embedder.weight"].shape[1]
dev = "cuda"
txt = torch.from_numpy(np.fromfile(f"{d}/txt.f32", np.float32).reshape(1, L, 4096)).to(dev, torch.bfloat16)
x = torch.from_numpy(np.fromfile(f"{d}/x.f32", np.float32).reshape(h, w, 128)).permute(2, 0, 1)[None].to(dev)
if cin > 128:
    if os.environ.get("REF_CTRL"):
        c = torch.from_numpy(np.fromfile(f"{d}/ctrl.f32", np.float32).reshape(h, w, cin - 128)).permute(2, 0, 1)[None].to(dev)
    else:
        c = torch.zeros(1, cin - 128, h, w, device=dev)
    x = torch.cat((x, c), 1)
ref = None
if mode != "none":
    ref = torch.from_numpy(np.fromfile(f"{d}/ref.f32", np.float32).reshape(hr, wr, 128)).permute(2, 0, 1).to(dev)
    if cin > 128:
        ref = torch.cat((ref, torch.zeros(cin - 128, hr, wr, device=dev)), 0)
timestep = torch.tensor([sigma], dtype=torch.float32) * 1000  # scheduler timesteps: float32 sigma * 1000

with torch.no_grad():
    if mode in ("none", "isolated_text_start"):
        import pipeline_moss_image as pm
        with torch.device("meta"):
            model = pm.MOSSImageTransformer(latent_channels=128)
        if cin != 128:
            model.video_embedder = torch.nn.Linear(cin, 3072, device="meta")
        miss, unexp = model.load_state_dict(raw, strict=False, assign=True)
        print("missing", [m for m in miss if m != "rope.bands"], "unexpected", unexp[:5])
        if cin != 128:  # control adapter: wider input, same 128-channel output
            model.register_to_config(latent_channels=cin)
        model.rope.bands = model.rope._default_bands(torch.device("cpu"))
        if os.environ.get("REF_FP32"):
            # fp32 everywhere; blocks stay bf16 on the host and are upcast on the GPU one at a time
            model = model.to(torch.bfloat16).eval()
            for name, mod in model.named_children():
                if name != "layers":
                    mod.to(dev, torch.float32)
            for blk in model.layers:
                blk.register_forward_pre_hook(lambda m, a: (m.to(dev, torch.float32), None)[1])
                blk.register_forward_hook(lambda m, a, o: (m.to("cpu", torch.bfloat16), None)[1])
            txt = txt.float()
        else:
            model = model.to(dev, torch.bfloat16).eval()
        model.rope.bands = model.rope._default_bands(torch.device(dev))
        if os.environ.get("REF_DUMP"):
            dd = os.environ["REF_DUMP"]
            for li, layer in enumerate(model.layers):
                layer.register_forward_hook(lambda m, a, o, li=li: o[0].float().cpu().numpy().tofile(f"{dd}/ref_x_l{li}.f32"))
        if mode == "none":
            if os.environ.get("REF_BIAS"):
                sys.exit("REF_BIAS needs an ai-toolkit mode")
            xin = x if os.environ.get("REF_FP32") else x.to(torch.bfloat16)
            out = model(xin, timestep.to(dev), txt, skip_layers=skip, return_dict=False)[0]
        else:
            from moss_edit.model import MossEditModel
            assert not skip, "skip layers are not supported by the edit wrapper"
            em = MossEditModel(model).eval()
            out = em(x.to(torch.bfloat16), sigma, txt, reference_latents=[ref[None].to(torch.bfloat16)])
    else:
        import aitk_transformer as at
        with torch.device("meta"):
            model = at.MossImageTransformer(at.MossImageParams(latent_channels=cin))
        sd = at.MossImageTransformer.convert_state_dict_on_load(dict(raw))
        miss, unexp = model.load_state_dict(sd, strict=False, assign=True)
        print("missing", miss[:5], "unexpected", unexp[:5])
        model = model.to(dev, torch.bfloat16).eval()
        mask = None
        if os.environ.get("REF_BIAS"):
            sys.exit("REF_BIAS is applied by the ComfyUI reference only")
        out = model(x.to(torch.bfloat16), timestep.to(dev), txt, skip_layers=skip,
                    ref_latents=[[ref.to(torch.bfloat16)]], isolate_refs=(mode == "isolated"))
v = out[0].float().permute(1, 2, 0).reshape(h * w, 128).cpu().numpy()
v.tofile(f"{d}/{os.environ.get('REF_OUT', 'ref_v.f32')}")
print("ref v std", v.std())
if os.path.exists(f"{d}/ours_v.f32"):
    ours = np.fromfile(f"{d}/ours_v.f32", np.float32).reshape(h * w, 128)
    cos = (ours * v).sum() / np.linalg.norm(ours) / np.linalg.norm(v)
    print(f"ours vs ref: cos {cos:.6f}  rel {np.linalg.norm(ours - v) / np.linalg.norm(v):.4f}")
