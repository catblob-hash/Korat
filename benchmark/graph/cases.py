#!/usr/bin/env python3
"""Per-graph benchmark cases: real shapes of the models the engine serves.

Writes a JSON list consumed by korat_graph (engine kernels) and rocm_graph.py (ROCm 10.2 stack).
Usage: cases.py [--set quick|full] > cases.json
"""
import argparse
import json

# (name, hidden, heads, kv_heads, head_dim, ffn, ffn_kind) of the image / video DiTs (attention width = heads x
# head_dim, which is the hidden size except on H3)
DITS = [
    ("qwen-image-2.1", 4096, 32, 32, 128, 12288, "gelu"),
    ("krea-2", 6144, 48, 12, 128, 16384, "swiglu"),
    ("kandinsky-imagesr-2", 2560, 20, 20, 128, 10240, "gelu"),
    ("ideogram-4.6", 4608, 18, 18, 256, 12288, "swiglu"),
    ("moss-image", 3072, 24, 24, 128, 8192, "swiglu"),
    ("minimax-h3", 5376, 56, 56, 128, 14336, "swiglu"),
]
# LLM linears: (model, name, N, K); decode runs them at M = 1..8 (GEMV), prefill at M = 2048
LLMS = {
    "qwen3.5-9b": dict(hidden=4096, heads=16, kv_heads=4, head_dim=256, gdn=(16, 32, 128, 128),
                       linears=[("gdn.in_proj_qkvz", 12288, 4096), ("gdn.out_proj", 4096, 4096),
                                ("attn.qkv", 10240, 4096), ("mlp.gate_up", 24576, 4096), ("mlp.down", 4096, 12288),
                                ("lm_head", 248320, 4096)]),
    "qwen3.8-27b": dict(hidden=5120, heads=24, kv_heads=4, head_dim=256, gdn=(16, 48, 128, 128),
                        linears=[("gdn.in_proj_qkvz", 16384, 5120), ("gdn.out_proj", 5120, 6144),
                                 ("attn.qkv", 14336, 5120), ("mlp.gate_up", 34816, 5120), ("mlp.down", 5120, 17408)]),
    "qwen4-35b-a3b": dict(hidden=2048, heads=16, kv_heads=2, head_dim=256, gdn=(16, 32, 128, 128),
                          moe=dict(E=256, k=8, I=512),
                          linears=[("gdn.in_proj_qkvz", 12288, 2048), ("gdn.out_proj", 2048, 4096),
                                   ("attn.qkv", 9216, 2048), ("shared.gate_up", 1024, 2048)]),
}
# VAE decoder 3x3 convolutions at a 1024 x 1024 output: (model, H, W, Cin, Cout, upsample-before)
CONVS = [
    ("qwen-image-vae", 128, 128, 384, 384, 0), ("qwen-image-vae", 256, 256, 384, 384, 1),
    ("qwen-image-vae", 512, 512, 192, 192, 1), ("qwen-image-vae", 1024, 1024, 96, 96, 1),
    ("flux-vae", 128, 128, 512, 512, 0), ("flux-vae", 256, 256, 512, 512, 1),
    ("flux-vae", 512, 512, 256, 256, 1), ("flux-vae", 1024, 1024, 128, 128, 1),
]


def build(full):
    cases = []

    def add(**kw):
        kw["id"] = "%s/%s/%s" % (kw["kind"], kw["model"], kw.pop("tag"))
        cases.append(kw)

    # DiT linears at 1024^2 (4096 image tokens + 256 text tokens) and 512^2 (1024 + 256)
    for name, d, h, hk, hd, ffn, fk in DITS:
        qkv = (h + 2 * hk) * hd
        shapes = [("qkv", qkv, d), ("out", d, h * hd), ("ffn.up", 2 * ffn if fk == "swiglu" else ffn, d), ("ffn.down", d, ffn)]
        for M in ([4352, 1280] if full else [4352]):
            for lname, N, K in shapes:
                for xt, wt in [("bf16", "bf16"), ("i8", "i8"), ("fp8", "fp8")]:
                    add(kind="gemm", model=name, tag="%s.M%d.%s%s" % (lname, M, xt, wt), M=M, N=N, K=K, xt=xt, wt=wt)
        # full self-attention over image + text tokens; V transposed per head where the engine does that (head dim
        # up to 128; wider heads run the plain-layout kernel)
        for S in ([4352, 16640] if full else [4352]):
            add(kind="attn", model=name, tag="S%d" % S, Mq=S, Nk=S, H=h, Hkv=hk, D=hd, causal=0, vt=int(hd <= 128))

    for name, c in LLMS.items():
        for lname, N, K in c["linears"]:
            # decode: weight-only formats at small M (GEMV; batched decode steps up to 64 rows), bf16 activations
            for M in ([1, 4, 8, 16, 32, 64] if full else [1, 8, 32]):
                for wt in ["bf16", "i8", "fp8", "i4"]:
                    if lname == "lm_head" and wt == "i4":
                        continue
                    add(kind="gemv", model=name, tag="%s.M%d.w%s" % (lname, M, wt), M=M, N=N, K=K, xt="bf16", wt=wt)
            # batched decode steps with 8-bit activations (W8A8)
            for M in ([16, 32, 64] if full else [32]):
                for xt, wt in [("i8", "i8"), ("fp8", "fp8")]:
                    add(kind="gemv", model=name, tag="%s.M%d.%s%s" % (lname, M, xt, wt), M=M, N=N, K=K, xt=xt, wt=wt)
            # prefill chunk
            if lname != "lm_head":
                for xt, wt in [("bf16", "bf16"), ("bf16", "i8"), ("i8", "i8"), ("fp8", "fp8")]:
                    add(kind="gemm", model=name, tag="%s.M2048.%s%s" % (lname, xt, wt), M=2048, N=N, K=K, xt=xt, wt=wt)
        # causal prefill attention (GQA, head dim 256), K/V of the whole prompt
        for S in ([2048, 8192, 32768] if full else [2048, 8192]):
            add(kind="attn", model=name, tag="prefill.S%d" % S, Mq=S, Nk=S, H=c["heads"], Hkv=c["kv_heads"],
                D=c["head_dim"], causal=1, vt=0)
        # decode attention over a KV cache
        for items, ctx in ([(1, 4096), (1, 32768), (1, 131072), (8, 4096), (8, 32768), (32, 8192)] if full
                           else [(1, 4096), (1, 32768), (8, 8192)]):
            add(kind="attn_dec", model=name, tag="b%d.ctx%d" % (items, ctx), items=items, ctx=ctx, H=c["heads"],
                Hkv=c["kv_heads"], D=c["head_dim"])
        nk, nv, dk, dv = c["gdn"]
        for M in ([512, 2048, 8192] if full else [2048]):
            add(kind="gdn", model=name, tag="prefill.T%d" % M, mode="prefill", M=M, nk=nk, nv=nv, dk=dk, dv=dv)
        for M in ([1, 8, 32] if full else [1, 8]):
            add(kind="gdn", model=name, tag="decode.b%d" % M, mode="decode", M=M, nk=nk, nv=nv, dk=dk, dv=dv)
        if "moe" in c:
            m = c["moe"]
            # xt: expert activations (bf16, or quantised per token as vLLM's int8_w8a8 / fp8_w8a8 configs); fp8 runs
            # W8A8 on both sides, int8 both as W8A16 and W8A8
            for T in ([1, 8, 64, 512, 2048] if full else [1, 64, 2048]):
                for wt, xt in [("bf16", "bf16"), ("i8", "bf16"), ("i8", "i8"), ("fp8", "fp8")]:
                    add(kind="moe", model=name, tag="T%d.w%s%s" % (T, wt, "" if xt == "bf16" else ".a" + xt), T=T,
                        E=m["E"], k=m["k"], H=c["hidden"], I=m["I"], wt=wt, xt=xt)

    for name, H, W, ci, co, ups in (CONVS if full else CONVS[::2]):
        Hi, Wi = (H // 2, W // 2) if ups else (H, W)
        add(kind="conv", model=name, tag="%dx%d.c%d.up%d" % (H, W, co, ups), H=Hi, W=Wi, Cin=ci, Cout=co, k=3,
            stride=1, pad=1, ups=ups)
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="full", choices=["quick", "full"])
    a = ap.parse_args()
    print(json.dumps(build(a.set == "full"), indent=0))


if __name__ == "__main__":
    main()
