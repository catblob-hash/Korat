"""fp32 reference of the MiniMax-H3 text conditioning (Qwen3-VL-32B hidden_states[50]), compared with an engine dump.

usage: h3_te_ref.py <te.safetensors> <dump_dir> [out=ref_txt.f32] [layers=50]
  Token ids come from <dump_dir>/job.json (cond.tokens: raw prompt tokens, no special tokens, text only).
  The output after decoder layer `layers` (no final norm; official encoders.get_qwen3vl_prompt_embeds reads
  outputs.hidden_states[50]) is written to <dump_dir>/<out> and compared with <dump_dir>/h3_txt.f32, overall and per
  token; the engine's per-layer dumps text_in.f32 / text_l<k>.f32 (after layer k), when present, are compared too.
  Weights: ComfyUI int8 + convrot file (or any plain one), dequantised with comfy_kitchen's own eager code, one layer
  at a time on the GPU in fp32. The layers are transformers' Qwen3VLTextDecoderLayer / Qwen3VLTextRotaryEmbedding
  with a hand-made Qwen3-VL-32B text config (RMSNorm eps 1e-6, GQA 64/8 x 128, q/k norm, interleaved MRoPE [24,20,20]
  theta 5e6 with t = h = w = position for text, SwiGLU 25600), eager causal attention.
Run with the korat-ref venv: ~/korat-ref/venv/bin/python -I h3_te_ref.py ...
"""
import json
import os
import struct
import sys
import time

import numpy as np
import torch

from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer, Qwen3VLTextRotaryEmbedding

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")



class ST:
    """Minimal safetensors reader with explicit file reads. Tensors from safetensors' own (mmap-backed) get_tensor leak
    their host pages when copied to the GPU under this ROCm torch build (~1x the bytes moved), which OOMs a streamed
    20-66 GB checkpoint on a 29 GB machine; plain reads into fresh buffers do not."""
    DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8,
          "I32": torch.int32, "I64": torch.int64}

    def __init__(self, path):
        self.fh = open(path, "rb")
        n = struct.unpack("<Q", self.fh.read(8))[0]
        self.hdr = json.loads(self.fh.read(n))
        self.meta = self.hdr.pop("__metadata__", None)
        self.base = 8 + n

    def keys(self):
        return self.hdr.keys()

    def get_tensor(self, k, rows=None):
        m = self.hdr[k]
        a, b = m["data_offsets"]
        shape = list(m["shape"])
        if rows is not None:  # a contiguous range of leading-axis rows
            rb = (b - a) // shape[0]
            a, b, shape[0] = a + rows[0] * rb, a + rows[1] * rb, rows[1] - rows[0]
        buf = torch.empty(b - a, dtype=torch.uint8)
        self.fh.seek(self.base + a)
        assert self.fh.readinto(memoryview(buf.numpy())) == b - a
        return buf.view(self.DT[m["dtype"]]).reshape(shape)


def stats(name, a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"  {name:30s} cos {cos:.6f}  max|d|/max|ref| {d.max() / (np.abs(b).max() + 1e-30):.3e}  "
          f"mean|d|/mean|ref| {d.mean() / (np.abs(b).mean() + 1e-30):.3e}  ||d||/||ref|| "
          f"{np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30):.3e}", flush=True)
    return cos


def per_token(eng, ref):
    c = (eng * ref).sum(1) / (np.linalg.norm(eng, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
    rel = np.linalg.norm(eng - ref, axis=1) / (np.linalg.norm(ref, axis=1) + 1e-30)
    return c, rel


def main():
    ckpt, d = sys.argv[1], sys.argv[2]
    kv = dict(a.split("=", 1) for a in sys.argv[3:])
    n_layers = int(kv.get("layers", 50))
    out_name = kv.get("out", "ref_txt.f32")
    ids = json.load(open(f"{d}/job.json"))["cond"]["tokens"]
    L = len(ids)

    cfg = Qwen3VLTextConfig(
        vocab_size=151936, hidden_size=5120, intermediate_size=25600, num_hidden_layers=64,
        num_attention_heads=64, num_key_value_heads=8, head_dim=128, hidden_act="silu",
        max_position_embeddings=262144, rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [24, 20, 20],
                         "mrope_interleaved": True},
    )
    cfg._attn_implementation = "eager"

    f = ST(ckpt)
    keys = set(f.keys())

    def w32(k):
        if k + "_scale" in keys:
            qc = f.get_tensor(k.rsplit(".", 1)[0] + ".comfy_quant")
            meta = json.loads(bytes(qc.tolist()).decode())
            assert meta["format"] == "int8_tensorwise", meta
            q, s = f.get_tensor(k).to(dev), f.get_tensor(k + "_scale").to(dev).float()
            if meta.get("convrot"):
                return dequantize_int8_convrot_weight(q, s, int(meta.get("convrot_groupsize", 256))).float()
            return q.float() * s
        return f.get_tensor(k).to(dev).float()

    h = torch.cat([f.get_tensor("model.embed_tokens.weight", rows=(i, i + 1)) for i in ids]).float().to(dev)[None]

    rot = Qwen3VLTextRotaryEmbedding(cfg).to(dev)
    # text only: get_rope_index gives the same arange for the t, h and w components
    pos3 = torch.arange(L, device=dev)[None, None, :].expand(3, 1, L)
    cos, sin = rot(h, pos3)
    mask = torch.full((L, L), torch.finfo(torch.float32).min, device=dev).triu(1)[None, None]

    def eng_dump(name):
        p = f"{d}/{name}"
        return np.fromfile(p, np.float32).reshape(L, 5120) if os.path.exists(p) else None

    e = eng_dump("text_in.f32")
    if e is not None:
        stats("embeddings (text_in)", e, h[0].cpu().numpy())

    t0 = time.time()
    with torch.no_grad():
        for l in range(n_layers):
            p = f"model.layers.{l}."
            sd = {k: w32(p + k) for k in (
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")}
            with torch.device("meta"):
                layer = Qwen3VLTextDecoderLayer(cfg, l)
            layer.load_state_dict(sd, strict=True, assign=True)
            del sd
            h = layer(h, position_embeddings=(cos, sin), attention_mask=mask, position_ids=pos3[0])
            if isinstance(h, tuple):
                h = h[0]
            del layer
            torch.cuda.empty_cache()
            e = eng_dump(f"text_l{l}.f32")
            if e is not None:
                r = h[0].cpu().numpy()
                c, _ = per_token(e, r)
                print(f"layer {l:2d} ({time.time() - t0:.0f}s): token0 cos {c[0]:.5f}, tokens 1.. min cos {c[1:].min():.6f}")
                stats("all tokens", e, r)
                stats("tokens 1..", e[1:], r[1:])

    ref = h[0].cpu().numpy().astype(np.float32)
    ref.tofile(f"{d}/{out_name}")
    print(f"wrote {d}/{out_name} [{L}, 5120] after layer {n_layers}")
    eng = np.fromfile(f"{d}/h3_txt.f32", np.float32).reshape(L, 5120)
    print("h3_txt.f32 (engine) vs reference:")
    stats("all tokens", eng, ref)
    stats("tokens 1..", eng[1:], ref[1:])
    c, rel = per_token(eng.astype(np.float64), ref.astype(np.float64))
    nrm = np.linalg.norm(ref, axis=1)
    print("  per token: idx  id      |ref|      cos       ||d||/||ref||")
    for i in range(L):
        print(f"            {i:3d} {ids[i]:6d} {nrm[i]:10.2f}  {c[i]:.6f}  {rel[i]:.3e}")


if __name__ == "__main__":
    main()
