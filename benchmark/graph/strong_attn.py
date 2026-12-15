#!/usr/bin/env python3
"""Attention cases against the strongest gfx1201 implementations found outside PyTorch's SDPA.

Runs in the vLLM venv (which carries aiter, FlyDSL, flash_attn's Triton backend and vLLM's kernels):
  . ~/bench/venv/vllm/env.sh; PATH=~/bench/venv/vllm/bin:$PATH python strong_attn.py cases.json [--only S] [--impl P]
Prints one JSON line per (case, impl). Same timing as rocm_graph.py (HIP graph, rotated inputs, median of 7).
Every impl is checked against SDPA on the first rotation set: rel = max|o - ref| / max|ref|.
"""
import argparse
import json
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("cases")
ap.add_argument("--only", default=None)
ap.add_argument("--impl", default=None, help="comma list of impl-name prefixes")
ap.add_argument("--no-graph", action="store_true")
args = ap.parse_args()
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)


def want(n):
    return not args.impl or any(n.startswith(p) for p in args.impl.split(","))


def rot_count(nb):
    return int(max(1, min(32, (256 << 20) // max(nb, 1) + 1)))


def time_fn(f, nrot):
    for r in range(nrot):
        f(r)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for r in range(nrot):
        f(r)
    b.record()
    b.synchronize()
    one = max(a.elapsed_time(b) / nrot, 1e-4)
    n = max(nrot, math.ceil(25.0 / one))
    n = (n + nrot - 1) // nrot * nrot
    graph = None
    if not args.no_graph:
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for r in range(nrot):
                    f(r)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for i in range(n):
                    f(i % nrot)
            graph = g
        except Exception:
            graph = None
            torch.cuda.synchronize()

    def batch():
        if graph is not None:
            graph.replay()
        else:
            for i in range(n):
                f(i % nrot)

    for _ in range(max(1, int(300.0 / (one * n)))):
        batch()
    ts = []
    for _ in range(7):
        a.record()
        batch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / n)
    ts.sort()
    return ts[3], ts[0], graph is not None


def rel_err(o, ref):
    o = o.float()
    return float((o - ref).abs().max() / ref.abs().max().clamp_min(1e-6))


def main():
    cases = json.load(open(args.cases))
    for c in cases:
        if c["kind"] != "attn" or (args.only and args.only not in c["id"]):
            continue
        Mq, Nk, H, Hkv, D, causal = c["Mq"], c["Nk"], c["H"], c["Hkv"], c["D"], bool(c["causal"])
        flop = 4.0 * Mq * Nk * H * D * (0.5 if causal else 1.0)
        g = H // Hkv
        nb = (Mq * H + 2 * Nk * Hkv) * D * 2
        nrot = rot_count(nb)
        # BSHD sets (the layout flash-attn / aiter / FlyDSL take); BHSD views for SDPA.
        sets = [(torch.randn(1, Mq, H, D, device=dev).bfloat16(), torch.randn(1, Nk, Hkv, D, device=dev).bfloat16(),
                 torch.randn(1, Nk, Hkv, D, device=dev).bfloat16()) for _ in range(nrot)]
        q0, k0, v0 = sets[0]
        ref = F.scaled_dot_product_attention(q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2),
                                             is_causal=causal, enable_gqa=g > 1).transpose(1, 2).float()

        def emit(name, call, extra=None, sets_=None):
            if not want(name):
                return
            ss = sets_ or sets
            try:
                o = call(*ss[0])
                torch.cuda.synchronize()
                err = rel_err(o.view(ref.shape), ref)
                ms, mn, graphed = time_fn(lambda r: call(*ss[r]), len(ss))
                d = {"id": c["id"], "impl": name, "ms": ms, "min_ms": mn, "tflops": flop / ms / 1e9, "rel_err": err,
                     "graphed": graphed}
                if extra:
                    d.update(extra)
            except Exception as e:
                d = {"id": c["id"], "impl": name, "error": (str(e).splitlines() or [repr(e)])[0][:240]}
            print(json.dumps(d), flush=True)
            torch.cuda.empty_cache()

        # 1. SDPA (AOTriton) as the cross-check against the earlier tables
        emit("sdpa-flash(aotriton)", lambda q, k, v: F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
            enable_gqa=g > 1).transpose(1, 2))

        # 2. aiter FlyDSL gfx1201 flash attention (self-attention only, no GQA: K/V heads expanded outside the timing)
        if want("aiter-flydsl"):
            try:
                from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_func
                import flydsl
                # STRONG_ATTN_OVL=1: aiter main + FlyDSL 0.5.x from the overlay (~/strong/ovl), else the venv's aiter
                tag = "main@fly" + flydsl.__version__ if os.environ.get("STRONG_ATTN_OVL") else "0.1.24"
                xs = [(q, k.repeat_interleave(g, dim=2).contiguous(), v.repeat_interleave(g, dim=2).contiguous())
                      for q, k, v in sets] if g > 1 else sets
                kvx = "+kv-expanded" if g > 1 else ""
                for wpe in (1, 2):
                    emit("aiter-flydsl-fa(%s,wpe%d)%s" % (tag, wpe, kvx),
                         lambda q, k, v, wpe=wpe: flydsl_flash_attn_func(q, k, v, causal=causal, waves_per_eu=wpe),
                         sets_=xs)
                if os.environ.get("STRONG_ATTN_OVL"):
                    # FP8 e4m3 Q/K/V, per-tensor descales, pre-quantised outside the timing (a lower-precision
                    # path: compare with korat's 8-bit DiT attention, not with the bf16 rows)
                    one = torch.ones(1, device=dev, dtype=torch.float32)
                    f8 = torch.float8_e4m3fn
                    x8 = [(q.to(f8), k.to(f8), v.to(f8)) for q, k, v in xs]
                    emit("aiter-flydsl-fa-fp8(%s,wpe2)%s" % (tag, kvx),
                         lambda q, k, v: flydsl_flash_attn_func(q, k, v, causal=causal, q_descale=one, k_descale=one,
                                                                v_descale=one), sets_=x8)
                    del x8
                del xs
            except Exception as e:
                print(json.dumps({"id": c["id"], "impl": "aiter-flydsl-fa", "error": str(e).splitlines()[0][:240]}))

        # 3. aiter Triton MHA (GQA native)
        if want("aiter-triton"):
            try:
                from aiter.ops.triton.attention.mha import flash_attn_func as aiter_fa
                pfx = "aiter-main-triton-mha" if os.environ.get("STRONG_ATTN_OVL") else "aiter-triton-mha"
                # aiter main ships a gfx1201 DEFAULT.json; 0.1.24 has none (that call errors out)
                emit(pfx + "[default]", lambda q, k, v: aiter_fa(q, k, v, causal=causal))
                # Also sweep a grid (RDNA-sized tiles) and report each point; the report takes the fastest.
                for bm, bn, nw, ns, pv in [(64, 32, 4, 1, False), (64, 64, 4, 1, False), (128, 32, 4, 1, False),
                                           (128, 64, 4, 1, False), (128, 64, 8, 1, False), (128, 32, 8, 1, True),
                                           (64, 64, 4, 2, False), (128, 64, 4, 2, False), (256, 32, 8, 1, False),
                                           (256, 64, 8, 1, True), (64, 32, 2, 1, False), (128, 128, 8, 1, False)]:
                    if D >= 256 and bm * bn > 128 * 64:
                        continue
                    cfg = {"BLOCK_M": bm, "BLOCK_N": bn, "PRELOAD_V": pv, "waves_per_eu": 1, "num_warps": nw,
                           "num_ctas": 1, "num_stages": ns}
                    emit(pfx + "[%d.%d.w%d.s%d%s]" % (bm, bn, nw, ns, ".pv" if pv else ""),
                         lambda q, k, v, cfg=cfg: aiter_fa(q, k, v, causal=causal, config=dict(cfg)))
            except Exception as e:
                print(json.dumps({"id": c["id"], "impl": "aiter-triton-mha", "error": str(e).splitlines()[0][:240]}))

        # 4. flash_attn 2.8.3 Triton AMD backend (FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE)
        if want("flash-attn"):
            try:
                from flash_attn import flash_attn_func
                tag = "+autotune" if os.environ.get("FLASH_ATTENTION_TRITON_AMD_AUTOTUNE") == "TRUE" else ""
                emit("flash-attn(triton-amd%s)" % tag, lambda q, k, v: flash_attn_func(q, k, v, causal=causal))
            except Exception as e:
                print(json.dumps({"id": c["id"], "impl": "flash-attn(triton-amd)", "error": str(e).splitlines()[0][:240]}))

        # 5. vLLM Triton prefill / encoder attention (context_attention_fwd, varlen [T, H, D])
        if want("vllm-triton-prefill"):
            try:
                from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
                i32 = dict(device=dev, dtype=torch.int32)
                st, sl = torch.zeros(1, **i32), torch.full((1,), Mq, **i32)
                outs = [torch.empty(Mq, H, D, device=dev, dtype=torch.bfloat16) for _ in sets]
                if Mq == Nk:
                    emit("vllm-triton-prefill", lambda q, k, v: (context_attention_fwd(
                        q.view(Mq, H, D), k.view(Nk, Hkv, D), v.view(Nk, Hkv, D), outs[0], st, sl, Mq,
                        is_causal=causal), outs[0])[1])
            except Exception as e:
                print(json.dumps({"id": c["id"], "impl": "vllm-triton-prefill", "error": str(e).splitlines()[0][:240]}))
        del sets, ref
        torch.cuda.empty_cache()


main()
