"""Ideogram 4.6 references: the official modules (github ideogram-oss, IDEO_SRC) with blocks streamed to the GPU.

usage:
  ideo_ref.py dit <transformer dir | index.json | .safetensors> <dir> <L> <h> <w> <t>
      <dir>/taps.f32 [L, 13, 4096] (layer outputs, any precision), <dir>/x.f32 [h*w, 128], optional <dir>/refs.f32
      [R, 512] with <dir>/ref_grids.txt ("gh gw" per line) -> <dir>/ref_v.f32 [h*w, 128] fp32 and <dir>/ref_h0.f32
      (the summed input embeddings [L + R + h*w, 4608] in the official order [text ; refs ; image]).
      Official precision: bf16 weights and activations (REF_FP32=1: fp32 everything); the fp8 / nf4 checkpoints'
      weights dequantised as their official forwards do (see dequant).
  ideo_ref.py sched <steps> <H> <W>   -> prints the official t values in sampling order
  ideo_ref.py ids "<prompt>" <dir> [refs]  -> <dir>/ids.i32 (official chat template; refs > 0 drops the assistant
      turn), tokenizer from IDEO_TOK
  ideo_ref.py taps <text_encoder dir> <dir>  -> <dir>/ref_taps.f32 [n, 13, 4096] (official _get_qwen3_vl_embeddings,
      bf16, layers streamed; the fp8 / nf4 text encoders' weights dequantised as their official forwards do)
  ideo_ref.py e2e <transformer> <vae.safetensors> <dir> <h> <w>
      the official Euler loop from the engine's dumps (KORAT_DUMP_DIR: ideo_taps.f32, ideo_noise.f32,
      ideo_sigmas.f32 + ideo_times via sigma, optional ideo_refs.f32 + ref_grids.txt) -> <dir>/ref_final.f32
      (tokens) and <dir>/ref_e2e.png
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SRC = os.path.expanduser(os.environ.get("IDEO_SRC", "~/korat-ref/ideo/src"))
sys.path.insert(0, SRC)
import types  # noqa: E402

_pkg = types.ModuleType("ideogram4")  # skip the package __init__ (magic-prompt imports: peft)
_pkg.__path__ = [os.path.join(SRC, "ideogram4")]
sys.modules["ideogram4"] = _pkg
from ideogram4 import modeling_ideogram4_6 as M  # noqa: E402
from ideogram4.constants import (INPUT_IMAGE_LATENT_INDICATOR, LLM_TOKEN_INDICATOR,  # noqa: E402
                                 OUTPUT_IMAGE_INDICATOR, IMAGE_POSITION_OFFSET)

dev = "cuda"
FP32 = os.environ.get("REF_FP32") == "1"
DT = torch.float32 if FP32 else torch.bfloat16
mode = sys.argv[1]


class Weights:
    """safetensors (single file, folder or index.json); diffusers names mapped to the official ones"""

    def __init__(self, path):
        if os.path.isdir(path):
            idx = [f for f in os.listdir(path) if f.endswith(".index.json")]
            path = os.path.join(path, idx[0]) if idx else os.path.join(
                path, [f for f in os.listdir(path) if f.endswith(".safetensors")][0])
        self.files = {}
        self.where = {}
        if path.endswith(".index.json"):
            wm = json.load(open(path))["weight_map"]
            base = os.path.dirname(path)
            for k, f in wm.items():
                if f not in self.files:
                    self.files[f] = safe_open(os.path.join(base, f), "pt", device="cpu")
                self.where[k] = self.files[f]
        else:
            f = safe_open(path, "pt", device="cpu")
            for k in f.keys():
                self.where[k] = f
        self.prefix = ""
        for p in ("model.diffusion_model.", "diffusion_model.", ""):
            if p + "llm_cond_norm.weight" in self.where:
                self.prefix = p
                break

    def get(self, k):  # fp8 / nf4 weights dequantised as the official forward uses them (see dequant)
        pk = self.prefix + k
        aux = [pk + "_scale", pk + ".absmax", pk + ".quant_map", pk + ".quant_state.bitsandbytes__nf4"]
        sd = {a[len(self.prefix):]: self.where[a].get_tensor(a) for a in [pk] + aux if a in self.where}
        return dequant(sd)[k] if len(sd) > 1 else sd[k]

    def has(self, k):
        return self.prefix + k in self.where

    def module(self, prefix):
        out = {}
        pl = self.prefix + prefix
        for k in self.where:
            if k.startswith(pl):
                out[k[len(pl):]] = self.where[k].get_tensor(k)
        out = dequant(out)
        if "attention.to_q.weight" in out:
            out["attention.qkv.weight"] = torch.cat(
                [out.pop("attention.to_q.weight"), out.pop("attention.to_k.weight"), out.pop("attention.to_v.weight")], 0)
            out["attention.o.weight"] = out.pop("attention.to_out.0.weight")
        return out


def dequant(sd):
    """the published quantised text encoders' weights as their official forwards use them, in bf16:
    fp8 (Ideogram-4.6-dev-fp8, weight-only): bf16(w) * bf16(weight_scale[row]), a bf16 product, each forward;
    nf4 (bitsandbytes Linear4bit, blocksize from quant_state): bf16(quant_map[code] * absmax[block]) (fp32 product),
    codes high nibble first"""
    out = {}
    for k, t in sd.items():
        if k.endswith(".weight") and k + "_scale" in sd:
            sc = sd[k + "_scale"].to(torch.bfloat16)
            out[k] = t.to(torch.bfloat16) * sc.reshape(-1, *([1] * (t.dim() - 1)))
        elif k.endswith(".weight") and k + ".absmax" in sd:
            qs = json.loads(bytes(sd[k + ".quant_state.bitsandbytes__nf4"].flatten().tolist()))
            assert qs.get("quant_type", "nf4") == "nf4" and "nested_blocksize" not in qs, qs
            q = t.flatten().to(torch.int32)
            idx = torch.stack(((q >> 4) & 15, q & 15), 1).flatten().long()
            v = sd[k + ".quant_map"].float()[idx].view(-1, int(qs["blocksize"])) * sd[k + ".absmax"].float()[:, None]
            out[k] = v.reshape(qs["shape"]).to(torch.bfloat16)
        elif k.endswith(("_scale", ".absmax", ".quant_map")) or ".quant_state." in k:
            continue
        else:
            out[k] = t
    return out


def load_mod(mod, sd):
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"missing {missing} unexpected {unexpected}")
    return mod.to(dev, DT)


class Streamed:
    def __init__(self, path):
        self.w = Weights(path)
        n = 0
        while self.w.has(f"layers.{n}.attention_norm1.weight"):
            n += 1
        self.cfg = M.Ideogram4_6Config(num_layers=0)
        self.n = n
        top = M.Ideogram4_6Transformer(self.cfg)
        sd = {}
        for name, _ in top.state_dict().items():
            sd[name] = self.w.get(name)
        top.load_state_dict(sd)
        self.top = top.to(dev, DT)
        self.top.rotary_emb.inv_freq = M.Ideogram4_6MRoPE(4608 // 18, self.cfg.rope_theta, self.cfg.mrope_section).inv_freq.to(dev)

    def forward(self, llm_features, x, ref_latents, t, position_ids, indicator, dump_h0=None):
        tp = self.top
        x = x.to(DT); t = t.to(DT); llm_features = llm_features.to(DT); ref_latents = ref_latents.to(DT)
        llm_m = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
        out_m = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        ref_m = (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(x.dtype).unsqueeze(-1)
        llm_features = llm_features * llm_m
        x = x * out_m
        ref_latents = ref_latents * ref_m
        x = tp.input_proj(x) * out_m
        ref_latents = tp.ref_latent_proj(ref_latents) * ref_m
        t_cond = tp.t_embedding(t).unsqueeze(1)
        adaln_input = F.silu(tp.adaln_proj(t_cond))
        llm_features = tp.llm_cond_proj(tp.llm_cond_norm(llm_features)) * llm_m
        h = x + llm_features + ref_latents
        h = h + tp.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        h = h + tp.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))
        if dump_h0 is not None:
            dump_h0.append(h[0].float().cpu().numpy())
        cos, sin = tp.rotary_emb(position_ids)
        cos = cos.to(h.dtype); sin = sin.to(h.dtype)
        seg = torch.ones(indicator.shape, dtype=torch.long, device=dev)
        for i in range(self.n):
            blk = M.Ideogram4_6TransformerBlock(4608, self.cfg.intermediate_size, 18, self.cfg.norm_eps, self.cfg.adanln_dim)
            blk = load_mod(blk, self.w.module(f"layers.{i}."))
            with torch.no_grad():
                h = blk(h, segment_ids=seg, cos=cos, sin=sin, adaln_input=adaln_input)
            del blk
            if os.environ.get("REF_DUMP_LAYERS"):
                np.asarray(h[0].float().cpu().numpy(), np.float32).tofile(os.path.join(os.environ["REF_DUMP_LAYERS"], f"ref_x_l{i}.f32"))
        return tp.final_layer(h, c=adaln_input).float()


def ref_positions(grids, start):
    blocks = []
    nxt = 0
    for gh, gw in grids:
        off = nxt + 1
        hi = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        wi = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(hi), hi, wi], 1) + off)
        nxt = off + max(gh, gw)
    p = torch.cat(blocks, 0)
    return p - int(p.min()) + start


def inputs(L, h, w, grids):
    R = sum(a * b for a, b in grids)
    N = L + R + h * w
    pos = torch.zeros(1, N, 3, dtype=torch.long)
    ind = torch.zeros(1, N, dtype=torch.long)
    tp = torch.arange(L)
    pos[0, :L] = torch.stack([tp, tp, tp], 1)
    ind[0, :L] = LLM_TOKEN_INDICATOR
    if R:
        pos[0, L:L + R] = ref_positions(grids, L)
        ind[0, L:L + R] = INPUT_IMAGE_LATENT_INDICATOR
    hi = torch.arange(h).view(-1, 1).expand(h, w).reshape(-1)
    wi = torch.arange(w).view(1, -1).expand(h, w).reshape(-1)
    pos[0, L + R:] = torch.stack([torch.zeros_like(hi), hi, wi], 1) + IMAGE_POSITION_OFFSET
    ind[0, L + R:] = OUTPUT_IMAGE_INDICATOR
    return pos.to(dev), ind.to(dev), R


def read_grids(d):
    p = os.path.join(d, "ref_grids.txt")
    if not os.path.exists(p):
        return []
    return [tuple(int(v) for v in ln.split()) for ln in open(p) if ln.strip()]


def schedule(steps, H, W, mu=1.25, std=2.25, alpha=0.25):
    from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
    s = get_schedule_for_resolution((H, W), known_mean=mu, std=std, alpha=alpha)
    u = make_step_intervals(steps)
    return [float(s(u[i + 1].unsqueeze(0)).item()) for i in range(steps - 1, -1, -1)] + [float(s(u[0].unsqueeze(0)).item())]


if mode == "dit":
    path, d = sys.argv[2], sys.argv[3]
    L, h, w, t = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    grids = read_grids(d)
    pos, ind, R = inputs(L, h, w, grids)
    N = L + R + h * w
    taps = torch.from_numpy(np.fromfile(os.path.join(d, "taps.f32"), np.float32).reshape(L, 13, 4096))
    feat = torch.zeros(1, N, 13 * 4096)
    feat[0, :L] = taps.permute(0, 2, 1).reshape(L, -1)  # (h, tap): h * 13 + tap
    x = torch.zeros(1, N, 128)
    x[0, L + R:] = torch.from_numpy(np.fromfile(os.path.join(d, "x.f32"), np.float32).reshape(h * w, 128))
    refs = torch.zeros(1, N, 512)
    if R:
        refs[0, L:L + R] = torch.from_numpy(np.fromfile(os.path.join(d, "refs.f32"), np.float32).reshape(R, 512))
    m = Streamed(path)
    h0 = []
    with torch.no_grad():
        v = m.forward(feat.to(dev), x.to(dev), refs.to(dev), torch.tensor([t], device=dev), pos, ind, h0)
    np.asarray(v[0, L + R:].cpu().numpy(), np.float32).tofile(os.path.join(d, os.environ.get("REF_OUT", "ref_v.f32")))
    np.asarray(h0[0], np.float32).tofile(os.path.join(d, "ref_h0.f32"))
    print("ok", v.shape, float(v[0, L + R:].abs().mean()))
elif mode == "sched":
    print(" ".join("%.9g" % v for v in schedule(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))))
elif mode == "ids":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(os.environ.get("IDEO_TOK", "~/korat-ref/ideo/tokenizer")))
    nref = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    text = f"<|im_start|>user\n{sys.argv[2]}<|im_end|>\n" + ("" if nref else "<|im_start|>assistant\n")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    np.asarray(ids, np.int32).tofile(os.path.join(sys.argv[3], "ids.i32"))
    print(len(ids), ids[:12])
elif mode == "taps":
    from transformers import AutoConfig
    from transformers.models.qwen3_vl import modeling_qwen3_vl as Q
    from transformers.masking_utils import create_causal_mask
    path, d = sys.argv[2], sys.argv[3]
    ids = torch.from_numpy(np.fromfile(os.path.join(d, "ids.i32"), np.int32).astype(np.int64))[None].to(dev)
    cfg = AutoConfig.from_pretrained(path).text_config
    cfg._attn_implementation = "sdpa"
    files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors")]
    where = {}
    for f in files:
        so = safe_open(f, "pt", device="cpu")
        for k in so.keys():
            where[k] = so
    pre = next(p for p in ("model.language_model.", "language_model.model.", "language_model.")
               if p + "embed_tokens.weight" in where)
    get = lambda k: where[pre + k].get_tensor(pre + k)
    emb = get("embed_tokens.weight").to(dev, DT)
    hs = F.embedding(ids, emb)
    del emb
    n = ids.shape[1]
    pos = torch.arange(n, device=dev)[None]
    rot = Q.Qwen3VLTextRotaryEmbedding(cfg).to(dev)
    pe = rot(hs, pos[None].expand(3, 1, n))
    mask = create_causal_mask(config=cfg, inputs_embeds=hs, attention_mask=torch.ones(1, n, dtype=torch.long, device=dev),
                              past_key_values=None, position_ids=pos)
    taps = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
    out = {}
    for i in range(cfg.num_hidden_layers):
        lay = Q.Qwen3VLTextDecoderLayer(cfg, i)
        sd = {k[len(f"layers.{i}."):]: where[pre + k].get_tensor(pre + k) for k in
              [kk[len(pre):] for kk in where if kk.startswith(pre + f"layers.{i}.")]}
        lay.load_state_dict(dequant(sd))
        lay = lay.to(dev, DT)
        with torch.no_grad():
            r = lay(hs, attention_mask=mask, position_ids=pos, past_key_values=None, position_embeddings=pe)
            hs = r[0] if isinstance(r, tuple) else r
        if i in taps:
            out[i] = hs[0].float().cpu()
        del lay
    st = torch.stack([out[i] for i in taps], 1)  # [n, 13, 4096]
    np.asarray(st.numpy(), np.float32).tofile(os.path.join(d, "ref_taps.f32"))
    print("ok", st.shape)
elif mode == "e2e":
    path, vae_path, d = sys.argv[2], sys.argv[3], sys.argv[4]
    h, w = int(sys.argv[5]), int(sys.argv[6])
    taps = torch.from_numpy(np.fromfile(os.path.join(d, "ideo_taps.f32"), np.float32))
    L = taps.numel() // (13 * 4096)
    taps = taps.view(L, 13, 4096)
    grids = read_grids(d)
    pos, ind, R = inputs(L, h, w, grids)
    N = L + R + h * w
    feat = torch.zeros(1, N, 13 * 4096)
    feat[0, :L] = taps.permute(0, 2, 1).reshape(L, -1)
    refs = torch.zeros(1, N, 512)
    if R:
        refs[0, L:L + R] = torch.from_numpy(np.fromfile(os.path.join(d, "ideo_refs.f32"), np.float32).reshape(R, 512))
    sig = np.fromfile(os.path.join(d, "ideo_sigmas.f32"), np.float32)
    times = schedule(len(sig) - 1, h * 16, w * 16)
    z = torch.from_numpy(np.fromfile(os.path.join(d, "ideo_noise.f32"), np.float32).reshape(1, h * w, 128)).to(dev)
    m = Streamed(path)
    feat, refs = feat.to(dev), refs.to(dev)
    for i in range(len(times) - 1):
        tv, sv = times[i], times[i + 1]
        x = torch.zeros(1, N, 128, device=dev)
        x[0, L + R:] = z[0]
        with torch.no_grad():
            v = m.forward(feat, x, refs, torch.tensor([tv], device=dev), pos, ind)[:, L + R:]
        z = z + v * (sv - tv)
        print("step", i, tv, sv, flush=True)
    np.asarray(z[0].cpu().numpy(), np.float32).tofile(os.path.join(d, "ref_final.f32"))
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams
    from ideogram4.autoencoder import convert_diffusers_state_dict
    from ideogram4.latent_norm import get_latent_norm
    from safetensors.torch import load_file
    ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(convert_diffusers_state_dict(load_file(vae_path)))
    ae = ae.to(dev, torch.bfloat16).eval()
    shift, scale = (v.to(dev).float() for v in get_latent_norm())
    zz = z * scale + shift
    zz = zz.view(1, h, w, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).reshape(1, 32, 2 * h, 2 * w).to(torch.bfloat16)
    with torch.no_grad():
        img = ae.decoder(zz).float().clamp(-1, 1)
    img = ((img + 1) * 127.5).round().to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
    from PIL import Image
    Image.fromarray(img).save(os.path.join(d, "ref_e2e.png"))
    print("ok")
