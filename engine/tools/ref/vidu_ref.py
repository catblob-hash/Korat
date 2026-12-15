#!/usr/bin/env python3
"""Vidu S3 Mini / Pro reference: the official ViduS3DenseBackbone or ViduS3MoEBackbone (code from GensPI/Vidu-S3,
$VIDU_CODE/engine) run on one GPU, with exact attention in place of FlashAttention / SageAttention, and inputs + outputs
dumped for vidu_test (the backbone class follows the checkpoint: num_experts in config.json means Pro).

  vidu_ref.py edit <backbone dir> <out dir> <gh> <gw> <chunks> [refs=1] [lc=64] [seed=0] [ref=h,w[;h,w]]
  vidu_ref.py avatar <backbone dir> <out dir> <gh> <gw> <chunks> [refs=0] [lc=64] [seed=0] [ref=h,w[;...]]
  vidu_ref.py synth editing|avatar <dir> [layers=2] [heads=2] [ffn=640] [bf16=1]   a small random Mini checkpoint
  vidu_ref.py synth-pro editing|avatar <dir> [layers=3] [heads=4] [ffn=640] [cffn=600] [experts=16] [eh=320] [topk=4]
  vidu_ref.py synth-refiner editing|avatar <dir> [layers=2] [heads=2] [ffn=640] [uc=64] [ub=2]
  vidu_ref.py refine <refiner dir> <out dir> <h> <w> <windows> [seed=0] [scale=1]   (LR grid h x w)
  options: jitter=<rel> (inputs moved by ~rel, for the sensitivity), attn=exact|sdpa (fp32 attention, or bf16 SDPA for a second reference), int8=triton|torch (the INT8 linear: the official Triton kernels or an exact torch emulation),
           backend=int8|bf16 (the official gemm_backend; bf16 needs a bf16 export), scale=<input std, default 1>

edit writes caption.f32 [Lc][3584], refs.f32 + ref_grids.txt, source.f32 [chunks][gh*gw][48], noise.f32 (the
official CPU randn draws, [chunks][gh*gw][48]), ref_out.f32 [chunks][gh*gw][48].
avatar writes caption.f32, head.f32 [gh*gw][48], audio.f32 [8 + 25 (chunks - 1)][64 + 768], noise.f32
[chunks - 1][3 gh gw][48], refs.f32 + ref_grids.txt, ref_out.f32 [chunks - 1][3 gh gw][48].
Avatar (and the bf16 Editing Mini) keeps the caption stream on the CPU and moves it per block (x + a + c do not fit
16 GB together).
"""
import json
import math
import os
import sys
import types
from dataclasses import replace
from pathlib import Path

CODE = os.environ.get("VIDU_CODE", os.path.expanduser("~/korat-ref/vidu/code"))
sys.path.insert(0, CODE)

import torch
import torch.nn.functional as F
from torch import nn
import triton.language.extra as _tle
import triton.language.extra.cuda as _tlc
from triton.language.extra import libdevice as _libdevice

# the official kernels name CUDA's libdevice; the dispatching one maps the same calls to ROCm
_tlc.libdevice = _libdevice
sys.modules["triton.language.extra.cuda.libdevice"] = _libdevice
if "sageattention" not in sys.modules:
    sa = types.ModuleType("sageattention")
    sa.sageattn_qk_int8_pv_fp8_cuda = sa.sageattn_qk_int8_pv_fp8_cuda_sm90 = None
    sys.modules["sageattention"] = sa
try:
    import flash_attn  # noqa: F401
except Exception:
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_func = None
    sys.modules["flash_attn"] = fa

from engine.transformer.base import ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest
from engine.transformer.models import dense_backbone as DB
from engine.transformer.models import moe_backbone as MB
from engine.transformer.models import dense_refiner as DR
from engine.transformer.modules import refiner as RM
from engine.transformer.modules import dense as DM
from engine.transformer.modules import moe as MOE
from engine.transformer.modules import quantized as QM

import importlib  # noqa: E402

# the official kernels import CUDA's libdevice by name: point every one at the dispatching module
for _m in ("int8", "rope", "qkv_gather", "refiner_affine", "refiner_swiglu", "w4a8", "moe"):
    try:
        _mod = importlib.import_module(f"engine.transformer.triton_ops.{_m}")
    except Exception as e:  # noqa: BLE001
        print(f"triton_ops.{_m}: {e}", file=sys.stderr)
        continue
    if hasattr(_mod, "libdevice"):
        _mod.libdevice = _libdevice

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


ATTN_BF16 = "attn=sdpa" in sys.argv  # bf16 SDPA (a second, equally valid attention, for the noise floor)


def exact_attention(q, k, v, causal=False, tensor_layout="NHD", **_):
    """softmax(q k^T / sqrt(d)) v in fp32, [1, n, h, d] in and out (as flash_attn_func / sage_attention NHD)."""
    assert not causal and tensor_layout == "NHD"
    out = torch.empty_like(q)
    # query blocks keep the 4 heads' score matrix near 128 MiB (rows are independent: the same result)
    qb = max(256, (1 << 25) // (4 * k.shape[1]))
    for h0 in range(0, q.shape[2], 4):
        ks, vs = (t[0, :, h0:h0 + 4].transpose(0, 1) for t in (k, v))
        if not ATTN_BF16:
            ks, vs = ks.float(), vs.float()
        for r0 in range(0, q.shape[1], qb):
            qs = q[0, r0:r0 + qb, h0:h0 + 4].transpose(0, 1)
            qs = qs if ATTN_BF16 else qs.float()
            with _sdpa_math():  # the plain softmax(q k^T) v (a fused fp32 kernel gave NaN for some block shapes)
                o = F.scaled_dot_product_attention(qs, ks, vs)
            out[0, r0:r0 + qb, h0:h0 + 4] = o.transpose(0, 1).to(q.dtype)
    return out


def _sdpa_math():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


DM.flash_attn_func = exact_attention
DM.sage_attention = exact_attention
MOE.flash_attn_func = exact_attention
MOE.sage_attention = exact_attention


def exact_attention_any(q, k, v, causal=False, tensor_layout="NHD", **kw):
    if tensor_layout == "HND":  # [B, H, N, D]
        return exact_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal).transpose(1, 2)
    return exact_attention(q, k, v, causal, tensor_layout)


RM.sage_attention = exact_attention_any


def int8_linear_torch(x, weight, weight_scale):
    """Exact emulation of triton_ops/int8.py: per row per group s = max(amax, 1e-6) * (1 / 127), q = rint(x / s);
    acc = fma(float(int32 dot of the group), s_x * s_w, acc) over the groups in order; output in x's dtype."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    m, k = x2.shape
    n, kg = weight_scale.shape
    g = k // kg
    xf = x2.float().view(m, kg, g)
    amax = xf.abs().amax(-1)
    amax = torch.where(torch.isnan(xf).any(-1), torch.full_like(amax, float("nan")), amax)
    s = torch.clamp(amax, min=1e-6) * torch.tensor(1.0 / 127.0, dtype=torch.float32)
    q = torch.clamp(torch.round(xf / s[..., None]), -127, 127)
    wf = weight.float().view(n, kg, g)
    acc = torch.zeros(m, n, dtype=torch.float32, device=x.device)
    for j in range(kg):
        dot = q[:, j] @ wf[:, j].T  # integer sums below 2^24: exact in fp32
        sc = s[:, j:j + 1] * weight_scale[:, j][None]
        acc = (dot.double() * sc.double() + acc.double()).float()
    return acc.to(x.dtype).reshape(*shape[:-1], n)


def args_of(argv):
    pos, kw = [], {}
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            kw[k] = v
        else:
            pos.append(a)
    return pos, kw


C_MODULES = ("self_attention.c_qkv", "self_attention.c_proj", "c_mlp")
A_MODULES = ("self_attention.a_qkv", "self_attention.a_proj", "a_mlp")  # streamed too for the bf16 Avatar Mini
OFFLOAD = list(C_MODULES)  # the modules read from the checkpoint per call (prepare_conditions / prefill_editing)


def is_caption_weight(name):
    return any(f".{m}." in "." + name for m in OFFLOAD)


def rss_info():
    """host memory of this process: anonymous / file-backed resident GiB"""
    try:
        st = dict(l.split(":", 1) for l in open("/proc/self/status") if l.startswith(("RssAnon", "RssFile", "RssShmem")))
        return " ".join(f"{k[3:].lower()} {int(v.split()[0]) / 2**20:.1f}G" for k, v in st.items())
    except OSError:
        return ""


def make_loader(offload_caption):
    """load_weights that places tensors as they are read: the AdaLN weights stay on the CPU and are folded into the
    per-step modulations block by block (precompute_adaln, as the constructor would), the rest goes to the GPU."""

    def load_weights(model, path, *, tp_rank=0, tp_size=1, unused_checkpoint_keys=()):
        from safetensors import safe_open
        expected = model.state_dict()
        path = Path(path)
        if path.name.endswith(".safetensors.index.json"):
            weight_map = json.loads(path.read_text())["weight_map"]
        else:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                weight_map = {k: path.name for k in f.keys()}
        files = {}

        def get(name):
            fn = path.parent / weight_map[name]
            if fn not in files:
                files[fn] = safe_open(str(fn), framework="pt", device="cpu")
            return files[fn].get_tensor(name)

        names = [n for n in weight_map if n in expected]
        unknown = [n for n in weight_map if n not in expected and n not in unused_checkpoint_keys]
        if unknown:
            raise ValueError(f"Unexpected weights: {unknown[:4]}")
        missing = [n for n in expected if n not in weight_map]
        if missing:
            raise ValueError(f"Missing weights: {missing[:4]}")

        def assign(module, prefix):
            state = {}
            for n in [n for n in names if n.startswith(prefix)]:
                t = get(n)
                if t.dtype != expected[n].dtype:
                    raise ValueError(f"{n}: expected {expected[n].dtype}, got {t.dtype}")
                cpu = "adamod" in n or "adaln_modulation" in n or n.startswith("timestep_embed.")
                if offload_caption and is_caption_weight(n):
                    # the caption stream stays in the file: read to the GPU when its block runs (caption_streamed)
                    state[n[len(prefix):]] = torch.empty_like(t, device="meta")
                    CAPTION_SRC[n] = (str(path.parent / weight_map[n]), n)
                    continue
                state[n[len(prefix):]] = t if cpu else t.to("cuda")
            module.load_state_dict(state, strict=True, assign=True)
            if offload_caption:
                for name, m in module.named_modules():
                    full = prefix + (name + "." if name else "")
                    src = {k: v for k, v in CAPTION_SRC.items() if k.startswith(full) and "." not in k[len(full):]}
                    if src:
                        m._caption_src = {k[len(full):]: v for k, v in src.items()}

        assign(model.timestep_embed, "timestep_embed.")
        schedule = (*model.timesteps, model.i0_renoise_t) if model.i0_renoise_t else model.timesteps
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(model.timestep_embed(torch.tensor([t], dtype=model.dtype, device="cpu")) for t in schedule)
            for top in ("patch_embed", "a_embed", "c_embed"):
                if hasattr(model, top) and getattr(model, top) is not None:
                    assign(getattr(model, top), top + ".")
            for i, block in enumerate(model.vidu_blocks):
                assign(block, f"vidu_blocks.{i}.")
                ORIG_PRE[type(block)](block, embeddings)
                print(f"\rloaded block {i + 1}/{len(model.vidu_blocks)} {rss_info()}", end="", file=sys.stderr, flush=True)
            assign(model.final_layer, "final_layer.")
            ORIG_PRE[type(model.final_layer)](model.final_layer, embeddings)
        print(file=sys.stderr)
        files.clear()

    return load_weights


ORIG_PRE = {c: c.precompute_adaln for c in (DM.DenseBlock, DM.FinalLayer, MOE.MoEBlock, MOE.FinalLayer)}
# already folded at load
for _c in (DM.DenseBlock, MOE.MoEBlock):
    _c.precompute_adaln = (lambda c: lambda self, e: None if self.x_adamod is None else ORIG_PRE[c](self, e))(_c)
for _c in (DM.FinalLayer, MOE.FinalLayer):
    _c.precompute_adaln = (lambda c: lambda self, e: None if self.adaln_modulation is None else ORIG_PRE[c](self, e))(_c)


def to_except_caption(self, *args, **kwargs):
    """Module.to that leaves the caption stream where it is (on the CPU)."""
    device = kwargs.get("device", args[0] if args else None)
    for mname, mod in self.named_modules():
        if is_caption_weight(mname + "."):
            continue
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.device != torch.device(device):
                mod._parameters[pname] = nn.Parameter(p.data.to(device), requires_grad=False)
        for bname, b in list(mod._buffers.items()):
            if b is not None:
                mod._buffers[bname] = b.to(device)
    return self


CAPTION_SRC = {}  # checkpoint name -> (file, name) of the caption-stream tensors left in the files
_CAPTION_FILES = {}


def _caption_load(m):
    """a caption module's tensors from the checkpoint onto the GPU (its submodules' too)"""
    from safetensors import safe_open
    for sub in m.modules():
        for local, (fn, name) in getattr(sub, "_caption_src", {}).items():
            if fn not in _CAPTION_FILES:
                _CAPTION_FILES[fn] = safe_open(fn, framework="pt", device="cpu")
            t = _CAPTION_FILES[fn].get_tensor(name).to("cuda")
            if local in sub._parameters:
                sub._parameters[local] = nn.Parameter(t, requires_grad=False)
            else:
                sub._buffers[local] = t


def caption_streamed(orig):
    """prepare_conditions with the caption stream's weights read from the checkpoint for the call and dropped after
    (they stay out of host memory: ~9 GiB for the Mini Avatar)"""
    def run(self, *a, **k):
        mods = []
        for name in OFFLOAD:
            try:
                mods.append(self.get_submodule(name))
            except AttributeError:  # None (the last block has no c_mlp)
                pass
        for m in mods:
            _caption_load(m)
        try:
            return orig(self, *a, **k)
        finally:
            for m in mods:
                m.to("meta")
            _CAPTION_FILES.clear()  # an open safe_open keeps what it read in host memory (~0.4 GiB a block in bf16)
    return run


def save(path, t):
    t.detach().float().cpu().contiguous().numpy().tofile(path)


def bf(t):
    return t.to(torch.bfloat16).float()


def synth(out, task, layers=2, heads=2, ffn=640, caption_length=512, seed=7, bf16=False):
    """A small random checkpoint in the official Mini format (INT8 export), for end-to-end checks without the real
    weights: the official module tree on meta gives every name, shape and dtype."""
    from safetensors.torch import save_file
    avatar = task == "avatar"
    hidden, text_dim = 128 * heads, 3584
    with torch.device("meta"):
        mods = {
            "patch_embed": nn.Sequential(nn.Linear(48, hidden, dtype=torch.bfloat16), DM.RMSNorm(hidden, dtype=torch.bfloat16)),
            "c_embed": DB.CaptionEmbedding(text_dim, hidden, caption_length, dtype=torch.bfloat16, buffer_dtype=torch.bfloat16),
            "timestep_embed": DB.TimestepEmbedding(hidden, fp32_silu=avatar, dtype=torch.bfloat16),
            "final_layer": DM.FinalLayer(hidden, 48, dtype=torch.bfloat16),
        }
        if avatar:
            mods["a_embed"] = nn.Sequential(nn.Linear(64 + 768, hidden, dtype=torch.bfloat16),
                                            DM.RMSNorm(hidden, dtype=torch.bfloat16))
        for i in range(layers):
            mods[f"vidu_blocks.{i}"] = DM.DenseBlock(hidden, heads, ffn, avatar=avatar, last=i == layers - 1, quantized=not bf16,
                                                     dtype=torch.bfloat16, reference_embeddings=8 if avatar else 0)
    g = torch.Generator().manual_seed(seed)
    state = {}
    for prefix, m in mods.items():
        for name, t in m.state_dict().items():
            full = f"{prefix}.{name}"
            shape = tuple(t.shape)
            if t.dtype == torch.int8:
                v = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8)
            elif name.endswith("weight_scale"):
                k = mods[prefix].get_submodule(name.rsplit(".", 1)[0]).weight.shape[1]
                v = (1.0 / (73.0 * math.sqrt(k))) * (0.8 + 0.4 * torch.rand(shape, generator=g))
            elif "layernorm" in name or full in ("patch_embed.1.weight", "a_embed.1.weight"):
                v = 1 + 0.2 * torch.randn(shape, generator=g)
            elif name.endswith("bias"):
                v = 0.05 * torch.randn(shape, generator=g)
            elif "r_embed" in name:
                v = 0.3 * torch.randn(shape, generator=g)
            elif "y_embedding" in name:
                v = torch.randn(shape, generator=g)
            elif "adamod" in name or "adaln_modulation" in name:
                v = torch.randn(shape, generator=g) * (0.3 / math.sqrt(shape[1]))
            else:
                v = torch.randn(shape, generator=g) / math.sqrt(shape[1])
            state[full] = v.to(t.dtype).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "model.safetensors"))
    cfg = {"hidden_size": hidden, "video_channels": 48, "num_attention_heads": heads, "num_layers": layers,
           "ffn_hidden_size": ffn, "gemm_backend": "bf16" if bf16 else "int8", "task": "avatar" if avatar else "editing",
           "text_dim": text_dim, "caption_length": caption_length}
    if avatar:
        cfg.update({"dac_channels": 64, "speech_channels": 768, "rope_interpolate_factor": 8.333333333333334,
                    "reference_embeddings": 8})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {out}/model.safetensors: {len(state)} tensors")


def synth_pro(out, task, layers=3, heads=4, ffn=640, cffn=600, experts=16, eh=320, topk=4, caption_length=512, seed=7):
    """A small random checkpoint in the official Pro format (W4A8 export, MoE from block 1)."""
    from safetensors.torch import save_file
    avatar = task == "avatar"
    hidden, text_dim = 128 * heads, 3584
    with torch.device("meta"):
        mods = {
            "patch_embed": nn.Sequential(nn.Linear(48, hidden, dtype=torch.bfloat16), MOE.RMSNorm(hidden)),
            "c_embed": DB.CaptionEmbedding(text_dim, hidden, caption_length, dtype=torch.bfloat16, buffer_dtype=torch.float32),
            "timestep_embed": DB.TimestepEmbedding(hidden, dtype=torch.bfloat16),
            "final_layer": MOE.FinalLayer(hidden, 48),
        }
        if avatar:
            mods["a_embed"] = nn.Sequential(nn.Linear(64 + 768, hidden, dtype=torch.bfloat16), MOE.RMSNorm(hidden))
        for i in range(layers):
            mods[f"vidu_blocks.{i}"] = MOE.MoEBlock(
                hidden, heads, ffn=ffn, condition_ffn=cffn, num_experts=experts, expert_hidden_size=eh, top_k=topk,
                reference_embeddings=4 if avatar else 0, avatar=avatar, first=i == 0, last=i == layers - 1,
                gemm_backend="w4a8")
    g = torch.Generator().manual_seed(seed)
    state = {}
    for prefix, m in mods.items():
        for name, t in m.state_dict().items():
            full = f"{prefix}.{name}"
            shape = tuple(t.shape)
            owner = m.get_submodule(name.rsplit(".", 1)[0]) if "." in name else m
            k_in = getattr(owner, "in_features", None)
            if t.dtype == torch.uint8 and name.endswith("weight"):
                v = torch.randint(0, 256, shape, generator=g, dtype=torch.int32)
            elif name.endswith("group_scale"):
                v = torch.randint(1, 19, shape, generator=g, dtype=torch.int32)
            elif name.endswith("channel_scale"):
                v = (1.0 / (36.0 * math.sqrt(k_in))) * (0.8 + 0.4 * torch.rand(shape, generator=g))
            elif name.endswith("inv_smooth"):
                v = 0.5 + torch.rand(shape, generator=g)
                v[..., k_in:] = 0
            elif name.endswith("expert_bias"):
                v = 0.1 * torch.randn(shape, generator=g)
            elif "layernorm" in name or full in ("patch_embed.1.weight", "a_embed.1.weight"):
                v = 1 + 0.2 * torch.randn(shape, generator=g)
            elif name.endswith("bias"):
                v = 0.05 * torch.randn(shape, generator=g)
            elif "r_embed" in name:
                v = 0.3 * torch.randn(shape, generator=g)
            elif "y_embedding" in name:
                v = torch.randn(shape, generator=g)
            elif "adamod" in name or "adaln_modulation" in name:
                v = torch.randn(shape, generator=g) * (0.3 / math.sqrt(shape[1]))
            else:
                v = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
            state[full] = v.to(t.dtype).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "model.safetensors"))
    cfg = {"hidden_size": hidden, "video_channels": 48, "num_attention_heads": heads, "num_layers": layers,
           "ffn_hidden_size": ffn, "condition_ffn_hidden_size": cffn, "num_experts": experts,
           "expert_hidden_size": eh, "top_k": topk, "gemm_backend": "w4a8", "task": task,
           "text_dim": text_dim, "caption_length": caption_length, "reference_embeddings": 4 if avatar else 0}
    if avatar:
        cfg.update({"dac_channels": 64, "speech_channels": 768, "rope_interpolate_factor": 8.333333333333334})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {out}/model.safetensors: {len(state)} tensors")


def synth_refiner(out, task, layers=2, heads=2, ffn=640, uc=64, ub=2, seed=7):
    """A small random checkpoint in the official Refiner format (INT8 export + fp32 upscaler)."""
    from safetensors.torch import save_file
    avatar = task == "avatar"
    hidden = 128 * heads
    with torch.device("meta"):
        mods = {
            "patch_embed": nn.Sequential(nn.Linear(48, hidden, dtype=torch.bfloat16), RM.RMSNorm(hidden)),
            "timestep_embed": DB.TimestepEmbedding(hidden, dtype=torch.bfloat16),
            "final_layer": RM.FinalLayer(hidden, 48),
            "upscaler": RM.LatentUpscaler(48, uc, ub).float(),
        }
        if avatar:
            mods["a_embed"] = nn.Sequential(nn.Linear(64, hidden, dtype=torch.bfloat16), RM.RMSNorm(hidden))
        for i in range(layers):
            mods[f"vidu_blocks.{i}"] = RM.RefinerBlock(hidden, heads, ffn, avatar=avatar, quantized=True)
    g = torch.Generator().manual_seed(seed)
    state = {}
    for prefix, m in mods.items():
        for name, t in m.state_dict().items():
            full = f"{prefix}.{name}"
            shape = tuple(t.shape)
            if t.dtype == torch.int8:
                v = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8)
            elif name.endswith("weight_scale"):
                k = m.get_submodule(name.rsplit(".", 1)[0]).weight.shape[1]
                v = (1.0 / (73.0 * math.sqrt(k))) * (0.8 + 0.4 * torch.rand(shape, generator=g))
            elif prefix == "upscaler" and ("norm" in name):
                v = (1 + 0.1 * torch.randn(shape, generator=g)) if name.endswith("weight") else 0.05 * torch.randn(shape, generator=g)
            elif prefix == "upscaler" and name.endswith("bias"):
                v = 0.02 * torch.randn(shape, generator=g)
            elif prefix == "upscaler":
                v = torch.randn(shape, generator=g) / math.sqrt(math.prod(shape[1:]))
            elif "layernorm" in name or full in ("patch_embed.1.weight", "a_embed.1.weight"):
                v = 1 + 0.2 * torch.randn(shape, generator=g)
            elif name.endswith("bias"):
                v = 0.05 * torch.randn(shape, generator=g)
            elif "adamod" in name or "adaln_modulation" in name:
                v = torch.randn(shape, generator=g) * (0.3 / math.sqrt(shape[1]))
            else:
                v = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
            state[full] = v.to(t.dtype).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "model.safetensors"))
    cfg = {"hidden_size": hidden, "video_channels": 48, "num_attention_heads": heads, "num_layers": layers,
           "ffn_hidden_size": ffn, "gemm_backend": "int8", "task": task, "upscaler_channels": uc, "upscaler_blocks": ub}
    if avatar:
        cfg.update({"dac_channels": 64, "rope_interpolate_factor": 8.333333333333334})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {out}/model.safetensors: {len(state)} tensors")


def refine(ckpt, out, h, w, nwin, seed=0, scale=1.0, backend="int8", jitter=0.0):
    """Refiner windows: Avatar the head + 3 body frames, then 3 body frames per window; Editing one frame each."""
    from engine.transformer.base import ViduS3AvatarRefinerRequest, ViduS3EditingRefinerRequest
    cfgp = Path(ckpt) / "config.json"
    task = json.loads(cfgp.read_text())["task"]
    avatar = task == "avatar"
    model = DR.ViduS3DenseRefiner(path=ckpt, task=task, gemm_backend=backend, device="cuda")
    g = torch.Generator().manual_seed(4321 + seed)
    wins = [4] + [3] * (nwin - 1) if avatar else [1] * nwin
    frames = sum(wins)
    lr = torch.randn(frames, h, w, 48, generator=g) * scale
    nref = nwin if avatar else nwin - 1
    refs = torch.randn(max(nref, 1), 2 * h, 2 * w, 48, generator=g) * scale
    dac_rows = 25 * nwin
    dac = (torch.randn(dac_rows, 64, generator=g) * scale).to(torch.bfloat16).float()
    save(out / "lr.f32", lr)
    if nref:
        save(out / "refs.f32", refs[:nref])
    if avatar:
        save(out / "dac.f32", dac)
    (out / "windows.txt").write_text(" ".join(map(str, wins)) + "\n")
    if jitter:  # the inputs moved by about jitter relative (the saved files keep the unmoved values)
        jg = torch.Generator().manual_seed(99)
        j = lambda t: t + jitter * t.abs() * torch.randn(t.shape, generator=jg)  # noqa: E731
        lr, refs, dac = j(lr), j(refs), j(dac).to(torch.bfloat16).float()
    captured = []
    orig = torch.randn

    def rec(*a, **k):
        t = orig(*a, **k)
        if k.get("device") is not None and t.dim() == 3 and t.shape[0] == 48:
            captured.append(t.detach().permute(1, 2, 0).float().cpu())
        return t

    torch.randn = rec
    outs, f0, d0, start = [], 0, 0, 0
    try:
        for i, F in enumerate(wins):
            video = lr[f0:f0 + F].permute(3, 0, 1, 2)[None].contiguous()
            ref = None
            if avatar:
                ref = refs[i].permute(2, 0, 1)[:, None][None].contiguous()
            elif i:
                ref = refs[i - 1].permute(2, 0, 1)[:, None][None].contiguous()
            if avatar:
                body = F - (1 if i == 0 else 0)
                A = round(25 * body / 3)
                req = ViduS3AvatarRefinerRequest(video_latent=video, audio_ref=dac[d0:d0 + A].T[None].contiguous(),
                                                 reference_latent=ref, latent_start=start, seed=seed)
                d0 += A
            else:
                req = ViduS3EditingRefinerRequest(video, ref, start, seed)
            o = model.infer(req).video_latent
            outs.append(o[0].permute(1, 2, 3, 0).float().cpu())
            f0 += F
            start += F
            print(f"window {i} done: {tuple(o.shape)}", file=sys.stderr, flush=True)
    finally:
        torch.randn = orig
    save(out / "noise.f32", torch.cat([c.reshape(-1) for c in captured]))
    save(out / "ref_out.f32", torch.cat(outs))
    print(json.dumps({"task": task, "grid": [h, w], "windows": wins, "noise_frames": len(captured)}))


def main():
    pos, kw = args_of(sys.argv[1:])
    if pos and pos[0] == "synth":
        synth(Path(pos[2]), pos[1], layers=int(kw.get("layers", 2)), heads=int(kw.get("heads", 2)),
              ffn=int(kw.get("ffn", 640)), bf16=kw.get("bf16", "0") == "1")
        return
    if pos and pos[0] == "synth-refiner":
        synth_refiner(Path(pos[2]), pos[1], layers=int(kw.get("layers", 2)), heads=int(kw.get("heads", 2)),
                      ffn=int(kw.get("ffn", 640)), uc=int(kw.get("uc", 64)), ub=int(kw.get("ub", 2)))
        return
    if pos and pos[0] == "refine":
        out = Path(pos[2])
        out.mkdir(parents=True, exist_ok=True)
        refine(pos[1], out, int(pos[3]), int(pos[4]), int(pos[5]), seed=int(kw.get("seed", 0)),
               scale=float(kw.get("scale", 1.0)), backend=kw.get("backend", "int8"), jitter=float(kw.get("jitter", 0)))
        return
    if pos and pos[0] == "synth-pro":
        synth_pro(Path(pos[2]), pos[1], layers=int(kw.get("layers", 3)), heads=int(kw.get("heads", 4)),
                  ffn=int(kw.get("ffn", 640)), cffn=int(kw.get("cffn", 600)), experts=int(kw.get("experts", 16)),
                  eh=int(kw.get("eh", 320)), topk=int(kw.get("topk", 4)))
        return
    if len(pos) != 6:
        print(__doc__)
        sys.exit(2)
    task, ckpt, out = pos[0], pos[1], Path(pos[2])
    gh, gw, chunks = int(pos[3]), int(pos[4]), int(pos[5])
    out.mkdir(parents=True, exist_ok=True)
    seed, lc = int(kw.get("seed", 0)), int(kw.get("lc", 64))
    nrefs = int(kw.get("refs", 1 if task == "edit" else 0))
    scale = float(kw.get("scale", 1.0))
    if kw.get("int8", "triton") == "torch":
        import engine.transformer.triton_ops.int8 as I8
        I8.int8_linear = int8_linear_torch
    avatar = task == "avatar"
    cfgp = Path(ckpt) / "config.json" if Path(ckpt).is_dir() else Path(ckpt).with_name("config.json")
    pro = "num_experts" in json.loads(cfgp.read_text())
    if pro:
        MB.load_weights = make_loader(offload_caption=False)
        model = MB.ViduS3MoEBackbone(path=ckpt, task="avatar" if avatar else "editing",
                                     gemm_backend=kw.get("backend", "w4a8"), device="cuda")
    else:
        offload = avatar or kw.get("backend") == "bf16"  # bf16 Editing Mini does not fit with its caption stream either
        if avatar and kw.get("backend") == "bf16":  # nor the bf16 Avatar Mini with its audio stream
            OFFLOAD.extend(A_MODULES)
        DB.load_weights = make_loader(offload_caption=offload)
        if offload:
            DB.ViduS3DenseBackbone.to = to_except_caption
            DM.DenseBlock.prepare_conditions = caption_streamed(DM.DenseBlock.prepare_conditions)
            DM.DenseBlock.prefill_editing = caption_streamed(DM.DenseBlock.prefill_editing)  # Editing's caption pass
        model = DB.ViduS3DenseBackbone(path=ckpt, task="avatar" if avatar else "editing",
                                       gemm_backend=kw.get("backend", "int8"), device="cuda")
    print(f"GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB after load", file=sys.stderr)
    if os.environ.get("CPUSUM"):  # where host-resident parameters / buffers sit after the load
        from collections import Counter
        c = Counter()
        for n, t in list(model.named_parameters()) + list(model.named_buffers()):
            if t.device.type == "cpu":
                c[".".join(n.split(".")[2:4]) if n.startswith("vidu_blocks.") else n.split(".")[0]] += t.numel() * t.element_size()
        print("host tensors:", {k: f"{v / 2**30:.2f}G" for k, v in c.most_common(8)}, rss_info(), file=sys.stderr)
        sys.exit(0)
    if os.environ.get("NANHOOK"):  # stop at the first module whose output is not finite
        def nan_hook(name):
            def h(mod, args, out):
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                        ins = [(tuple(a.shape), a.dtype, bool(torch.isfinite(a).all()), float(a.float().abs().max()))
                               for a in args if torch.is_tensor(a)]
                        ins += [(pn, tuple(p.shape), p.dtype, str(p.device), bool(torch.isfinite(p).all()),
                                 float(p.float().abs().max())) for pn, p in mod.named_parameters(recurse=False)]
                        raise RuntimeError(f"non-finite output of {name} ({type(mod).__name__}), inputs {ins}")
            return h
        for n, m in model.named_modules():
            m.register_forward_hook(nan_hook(n))

    g = torch.Generator().manual_seed(1234 + seed)
    rnd = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    caption = bf(rnd(lc, 3584) * scale)
    save(out / "caption.f32", caption)
    if "ref" in kw:
        grids = [tuple(int(v) for v in p.split(",")) for p in kw["ref"].split(";")]
    else:
        grids = [(gh, gw)] * nrefs
    refs = [bf(rnd(48, h * w) * scale) for h, w in grids]
    if refs:
        save(out / "refs.f32", torch.cat([r.T for r in refs]))
    (out / "ref_grids.txt").write_text("".join(f"{h} {w}\n" for h, w in grids))
    ref5 = tuple(r.reshape(1, 48, 1, h, w) for r, (h, w) in zip(refs, grids))
    T = gh * gw
    noise_gen = torch.Generator().manual_seed(seed)
    outs = []
    if not avatar:
        source = bf(rnd(chunks, T, 48) * scale)
        save(out / "source.f32", source)
        save(out / "noise.f32", torch.stack([torch.randn((T, 48), generator=noise_gen) for _ in range(chunks)]))
        src5 = source.permute(2, 0, 1).reshape(1, 48, chunks, gh, gw)
        jit = float(kw.get("jitter", 0))
        if jit:  # the inputs moved by about jit relative (sensitivity of the model to rounding-level changes)
            jg = torch.Generator().manual_seed(99)
            j = lambda t: bf(t + jit * t.abs() * torch.randn(t.shape, generator=jg))  # noqa: E731
            src5, caption, ref5 = j(src5), j(caption), tuple(j(r) for r in ref5)
        req = ViduS3EditingBackboneRequest(source_latent=src5, prompt=caption[None], reference_latents=ref5, seed=seed,
                                           mode="prefill")
        for c in range(chunks):
            r = req if c == 0 else replace(req, mode="decode", prompt=None, reference_latents=())
            o = model.infer(r).video_latent
            outs.append(o[0, :, 0].flatten(1).T.float().cpu())
            print(f"chunk {c} done", file=sys.stderr, flush=True)
    else:
        A = 8 + 25 * (chunks - 1)
        head = bf(rnd(T, 48) * scale)
        dac, speech = bf(rnd(A, 64) * scale), bf(rnd(A, 768) * scale)
        save(out / "head.f32", head)
        save(out / "audio.f32", torch.cat((dac, speech), -1))
        save(out / "noise.f32", torch.stack([torch.randn((3 * T, 48), generator=noise_gen) for _ in range(chunks - 1)])
             if chunks > 1 else torch.zeros(0))
        jit = float(kw.get("jitter", 0))
        if jit:  # the inputs moved by about jit relative (the saved files keep the unmoved values)
            jg = torch.Generator().manual_seed(99)
            j = lambda t: bf(t + jit * t.abs() * torch.randn(t.shape, generator=jg))  # noqa: E731
            head, caption, dac, speech, ref5 = j(head), j(caption), j(dac), j(speech), tuple(j(r) for r in ref5)
        req = ViduS3AvatarBackboneRequest(
            prompt=caption[None], audio_ref=dac.T[None], speech_cond=speech.T[None], resolution=(gh * 16, gw * 16),
            cond_video_latent=head.T.reshape(1, 48, 1, gh, gw), references=ref5, seed=seed, mode="prefill")
        model.infer(req)
        for c in range(1, chunks):
            o = model.infer(replace(req, mode="decode")).video_latent
            outs.append(o[0].flatten(1).T.float().cpu())
            print(f"chunk {c} done", file=sys.stderr, flush=True)
    if outs:
        save(out / "ref_out.f32", torch.stack(outs))
    print(json.dumps({"task": task, "grid": [gh, gw], "chunks": chunks, "lc": lc, "refs": grids, "seed": seed}))


if __name__ == "__main__":
    main()
