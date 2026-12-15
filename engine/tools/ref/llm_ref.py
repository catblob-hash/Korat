#!/usr/bin/env python3
"""Reference logits of a Qwen3.5 / Qwen3.5-MoE / Qwen4-MoE text model with the official transformers modules
(>= 5.26), one decoder layer on the GPU at a time in fp32 (fits 27B / 35B models on a 16 GB card).

  llm_ref.py <model dir | .safetensors> <ids.json> <out.f32> [--config config.json] [--dump dir] [--layers N]

Writes logits [len(ids), vocab] fp32 for every position (full-sequence causal forward, no cache)."""
import argparse
import json
import math
import os
import sys

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("ids")
ap.add_argument("out")
ap.add_argument("--config")
ap.add_argument("--dump")
ap.add_argument("--layers", type=int, default=0, help="run only the first N layers (debug)")
ap.add_argument("--dtype", default="fp32")
args = ap.parse_args()
dev = "cuda"
dt = torch.float32 if args.dtype == "fp32" else torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---- checkpoint index ----
files = {}
if os.path.isdir(args.model):
    ix = os.path.join(args.model, "model.safetensors.index.json")
    if os.path.exists(ix):
        wm = json.load(open(ix))["weight_map"]
        for k, f in wm.items():
            files[k] = os.path.join(args.model, f)
    else:
        args.model = os.path.join(args.model, "model.safetensors")
if not files:
    with safe_open(args.model, "pt") as f:
        for k in f.keys():
            files[k] = args.model
handles = {}
# Korat store: experts / n-gram parts as x16 files (decoded with korat-llm-convert)
x16 = {}
if os.path.isdir(args.model) and os.path.exists(os.path.join(args.model, "x16.json")):
    for k, v in json.load(open(os.path.join(args.model, "x16.json"))).items():
        x16[k] = os.path.join(args.model, v)
        files[k] = "x16"
CONV = os.environ.get("KORAT_CONVERT", os.path.expanduser("~/Korat/engine/build/korat-llm-convert"))
TMP = os.environ.get("KORAT_REF_TMP", os.path.expanduser("~/llm/tmp"))
os.makedirs(TMP, exist_ok=True)


def x16_shape(path):
    import struct
    with open(path, "rb") as f:
        h = f.read(80)
    ndim = struct.unpack_from("<I", h, 72)[0]
    return list(struct.unpack_from("<4q", h, 40)[:ndim])


def get(name):
    fn = files[name]
    if fn == "x16":
        import subprocess
        import numpy as np
        out = os.path.join(TMP, "dec.bin")
        subprocess.run([CONV, "decode", x16[name], out], check=True)
        a = np.fromfile(out, dtype=np.uint16).reshape(x16_shape(x16[name]))
        os.unlink(out)
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if fn not in handles:
        handles[fn] = safe_open(fn, "pt", device="cpu")
    return handles[fn].get_tensor(name)


PFX = "model.language_model."
cfg_path = args.config or os.path.join(args.model if os.path.isdir(args.model) else os.path.dirname(args.model), "config.json")
from transformers import AutoConfig  # noqa: E402

cfg = AutoConfig.from_pretrained(os.path.dirname(os.path.abspath(cfg_path)))
tc = cfg.get_text_config()
tc._attn_implementation = "eager"
mt = tc.model_type
print("model_type", mt, file=sys.stderr)
if mt == "qwen3_5_text":
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    Layer, Rot, Norm = M.Qwen3_5DecoderLayer, M.Qwen3_5TextRotaryEmbedding, M.Qwen3_5RMSNorm
elif mt == "qwen3_5_moe_text":
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

    Layer, Rot, Norm = M.Qwen3_5MoeDecoderLayer, M.Qwen3_5MoeTextRotaryEmbedding, M.Qwen3_5MoeRMSNorm
elif mt == "qwen4_moe_text":
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    Layer, Rot, Norm = M.Qwen4MoeTextDecoderLayer, M.Qwen4MoeTextRotaryEmbedding, M.Qwen4MoeTextRMSNorm
else:
    sys.exit(f"unsupported {mt}")
from transformers import masking_utils as MU  # noqa: E402

ids = json.load(open(args.ids))
N = len(ids)
tid = torch.tensor([ids], dtype=torch.long)
emb = get(PFX + "embed_tokens.weight")
if emb.dtype == torch.int8:
    emb = emb[tid[0]].float() * get(PFX + "embed_tokens.weight_scale")[tid[0]].float()
else:
    emb = emb[tid[0]].float()
h = emb[None].to(dev, dt)
del emb
pos = torch.arange(N, device=dev)[None, None, :].expand(3, 1, N)
with torch.device(dev):
    rot = Rot(config=tc)
pe = rot(h, pos)
pe = (pe[0].to(dt), pe[1].to(dt))
qwen4 = mt == "qwen4_moe_text"
if qwen4:
    masks = {
        "indexed_attention": MU.create_compression_mask(config=tc, inputs_embeds=h, attention_mask=None, cache=None),
        "linear_attention": None,
    }
    h = h.repeat(1, 1, tc.hc_count)
else:
    masks = {
        "full_attention": MU.create_causal_mask(config=tc, inputs_embeds=h, attention_mask=None, cache=None, position_ids=pos[0]),
        "linear_attention": None,
    }

# n-gram embedding rows of Qwen4's PLE live in 128 checkpoint shards; look rows up instead of materialising 20B params
if qwen4:
    NG = M.Qwen4MoeTextNGramEmbedding

    class Lookup(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            pre = PFX + f"layers.{layer}.ple.ple_embedding.ngram_embedding.shard_"
            names = sorted([k for k in files if k.startswith(pre)], key=lambda k: int(k[len(pre):].split(".")[0]))
            self.names = names
            self.rows = []
            for n in names:
                if files[n] == "x16":
                    self.rows.append(x16_shape(x16[n])[0])
                    continue
                with safe_open(files[n], "pt") as f:
                    self.rows.append(f.get_slice(n).get_shape()[0])
            self.starts = [0]
            for r in self.rows:
                self.starts.append(self.starts[-1] + r)
            self.weight = torch.empty(0, device=dev)

        def forward(self, idx):
            import bisect
            import subprocess
            import numpy as np

            flat = idx.reshape(-1).tolist()
            by = {}
            for j, i in enumerate(flat):
                s = bisect.bisect_right(self.starts, i) - 1
                by.setdefault(s, []).append((j, i - self.starts[s]))
            res = [None] * len(flat)
            for s, lst in by.items():
                n = self.names[s]
                if files[n] == "x16":
                    out = os.path.join(TMP, "rows.bin")
                    subprocess.run([CONV, "rows", x16[n], out] + [str(r) for _, r in lst], check=True)
                    a = torch.from_numpy(np.fromfile(out, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).reshape(len(lst), -1)
                    for k, (j, _) in enumerate(lst):
                        res[j] = a[k:k + 1]
                else:
                    fn = files[n]
                    if fn not in handles:
                        handles[fn] = safe_open(fn, "pt", device="cpu")
                    for j, r in lst:
                        res[j] = handles[fn].get_slice(n)[r:r + 1]
            return torch.cat(res).to(dev, dt).reshape(*idx.shape, -1)

L = tc.num_hidden_layers if not args.layers else args.layers
for l in range(L):
    pre = PFX + f"layers.{l}."
    names = [k for k in files if k.startswith(pre)]
    if qwen4:
        with torch.device("meta"):
            layer = Layer(tc, l)
        if layer.ple is not None:
            emb_mod = layer.ple.ple_embedding
            emb_mod.ngram_embedding = Lookup(l)
        layer = layer.to_empty(device=dev)
        sd = {}
        for k in names:
            if ".ngram_embedding.shard_" in k:
                continue
            sd[k[len(pre):]] = get(k)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Lookup(l)
        missing, unexpected = layer.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=False)
        missing = [m for m in missing if "ngram_embedding" not in m]
        if missing or unexpected:
            sys.exit(f"layer {l}: missing {missing} unexpected {unexpected}")
    else:
        with torch.device(dev):
            layer = Layer(tc, l)
        sd = {k[len(pre):]: get(k) for k in names}
        layer.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True)
    layer = layer.to(dt)
    lt = tc.layer_types[l]
    if args.dump and l == 0 and qwen4:
        def save(n, t):
            os.makedirs(args.dump, exist_ok=True)
            t.float().cpu().numpy().tofile(os.path.join(args.dump, n + ".f32"))
        def hook(names):
            def f(m, i, o):
                outs = o if isinstance(o, tuple) else (o,)
                for n, k in names:
                    save(n, outs[k])
                return None
            return f
        layer.attn_hyper_connection.register_forward_hook(hook([("a_mixed", 0), ("a_inj", 2)]))
        mix = layer.linear_attn if lt == "linear_attention" else layer.self_attn
        mix.register_forward_hook(hook([("a_out", 0)]))
        layer.mlp_hyper_connection.register_forward_hook(hook([("m_mixed", 0), ("m_inj", 2)]))
        layer.mlp.register_forward_hook(hook([("m_out", 0)]))
    with torch.no_grad():
        if qwen4:
            h = layer(h, position_embeddings=pe, attention_mask=masks["indexed_attention"], conv_mask=None, cache=None,
                      ple_input_ids=tid.to(dev))
        else:
            h = layer(h, position_embeddings=pe, attention_mask=masks[lt], position_ids=None, cache=None)
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        h.float().cpu().numpy().tofile(os.path.join(args.dump, f"ref_l{l}.f32"))
    del layer, sd
    torch.cuda.empty_cache()
    print(f"layer {l} done |h| {h.float().abs().mean().item():.4f}", file=sys.stderr)

if args.layers:
    sys.exit(0)
with torch.no_grad():
    if qwen4:
        with torch.device("meta"):
            mix = M.Qwen4MoeTextGatedResidual(tc, use_combine=False)
        mix = mix.to_empty(device=dev)
        p = PFX + "hyper_connection_mixer."
        mix.load_state_dict({k[len(p):]: get(k).to(dev) for k in files if k.startswith(p)}, strict=True)
        h = mix.to(dt)(h)
    if PFX + "norm.weight" in files:  # Qwen4: none (the hyper-connection mixer ends the text model)
        with torch.device(dev):
            norm = Norm(tc.hidden_size, eps=tc.rms_norm_eps)
        norm.load_state_dict({"weight": get(PFX + "norm.weight").to(dev)})
        h = norm.to(dt)(h)
    W = get("lm_head.weight") if "lm_head.weight" in files else get(PFX + "embed_tokens.weight")
    out = torch.empty(N, W.shape[0], dtype=torch.float32)
    for r0 in range(0, W.shape[0], 32768):
        w = W[r0:r0 + 32768].to(dev, dt)
        out[:, r0:r0 + 32768] = (h[0] @ w.T).float().cpu()
out.numpy().tofile(args.out)
print("wrote", args.out, tuple(out.shape), file=sys.stderr)
