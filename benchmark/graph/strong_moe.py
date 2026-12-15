#!/usr/bin/env python3
"""MoE cases: vLLM fused_experts (Triton) tuned on this GPU. vLLM ships no RX 9070 XT config for these shapes, so
the earlier row ran its default config. Here every case sweeps a config grid (as vLLM's benchmark_moe --tune does) with
override_config, quick-times each point, then times the best 3 with the full method and reports the fastest.

Run in the vLLM venv: strong_moe.py cases.json [--only S]
"""
import argparse
import itertools
import json
import os
import math

ap = argparse.ArgumentParser()
ap.add_argument("cases")
ap.add_argument("--only", default=None)
args = ap.parse_args()

import torch  # noqa: E402

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
FP8 = torch.float8_e4m3fn

from vllm.model_executor.layers.fused_moe import fused_experts, override_config  # noqa: E402


def randn(shape, dtype=torch.bfloat16, sigma=1.0):
    t = torch.randn(shape, device=dev) * sigma
    return t.clamp(-448, 448).to(FP8) if dtype == FP8 else t.to(dtype)


def time_fn(f, nrot, quick=False):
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
    n = max(nrot, math.ceil((5.0 if quick else 25.0) / one))
    n = (n + nrot - 1) // nrot * nrot
    graph = None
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

    for _ in range(1 if quick else max(1, int(300.0 / (one * n)))):
        batch()
    ts = []
    for _ in range(3 if quick else 7):
        a.record()
        batch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / n)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def grid(T):
    bms = [16, 32] if T <= 32 else [16, 32, 64] if T <= 256 else [64, 128]
    for bm, bn, bk, gm, nw, ns in itertools.product(bms, [32, 64, 128], [32, 64, 128], [1, 8], [4, 8], [1, 2]):
        if bm * bn > 128 * 128 or (bn == 32 and nw == 8):
            continue
        yield {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": nw,
               "num_stages": ns}


def main():
    for c in json.load(open(args.cases)):
        if c["kind"] != "moe" or (args.only and args.only not in c["id"]):
            continue
        T, E, k, H, I, wt = c["T"], c["E"], c["k"], c["H"], c["I"], c["wt"]
        xt = c.get("xt", "bf16")
        # bf16, int8 W8A16 / W8A8, fp8 W8A8 (vLLM's fp8 path always quantises activations); no int4 (its int4_w4a16
        # takes GPTQ-packed group-quantised weights)
        if wt not in ("bf16", "i8", "fp8") or xt not in ("bf16", wt):
            print(json.dumps({"id": c["id"], "impl": "vllm-fused_moe", "error": "unsupported: w %s a %s" % (wt, xt)}),
                  flush=True)
            continue
        g = torch.Generator(device="cpu").manual_seed(1234)
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(dev, torch.int32)
        tw = torch.full((T, k), 1.0 / k, device=dev, dtype=torch.float32)
        kw = {}
        from vllm.model_executor.layers.fused_moe import config as mc
        if wt == "bf16":
            w1, w2 = randn((E, 2 * I, H), sigma=0.02), randn((E, H, I), sigma=0.02)
        elif wt == "fp8":
            w1, w2 = randn((E, 2 * I, H), FP8, 8), randn((E, H, I), FP8, 8)
            kw = {"quant_config": mc.fp8_w8a8_moe_quant_config(w1_scale=torch.full((E,), 1e-3, device=dev),
                                                               w2_scale=torch.full((E,), 1e-3, device=dev))}
        elif xt == "i8":  # int8 W8A8: per-channel weight scales, per-token dynamic activation scales (as Korat's)
            w1 = torch.randint(-128, 128, (E, 2 * I, H), device=dev, dtype=torch.int8)
            w2 = torch.randint(-128, 128, (E, H, I), device=dev, dtype=torch.int8)
            kw = {"quant_config": mc.int8_w8a8_moe_quant_config(
                w1_scale=torch.full((E, 2 * I, 1), 1e-3, device=dev), w2_scale=torch.full((E, H, 1), 1e-3, device=dev),
                a1_scale=None, a2_scale=None, per_act_token_quant=True, per_out_ch_quant=True)}
        else:
            w1 = torch.randint(-128, 128, (E, 2 * I, H), device=dev, dtype=torch.int8)
            w2 = torch.randint(-128, 128, (E, H, I), device=dev, dtype=torch.int8)
            kw = {"quant_config": mc.int8_w8a16_moe_quant_config(w1_scale=torch.full((E, 2 * I), 1e-3, device=dev),
                                                                 w2_scale=torch.full((E, H), 1e-3, device=dev))}
        xs = [randn((T, H)) for _ in range(2)]
        # as korat_graph: call r routes through permutation r % nws of the experts, so the routed weights are cold in
        # MALL / L2 as in a model, where each layer reads other experts; by default enough permutations that the
        # rotation's routed weights pass 256 MiB (at most 32; 2026-12-15, before: one routing, T1's 8 experts stayed
        # resident across calls); KORAT_MOE_WSETS=N forces N (1 = warm)
        used = int(torch.unique(ids).numel())
        rbytes = used * 3 * I * H * (2 if wt == "bf16" else 1)
        nws = max(1, min(32, math.ceil((256 << 20) / rbytes)))
        if os.environ.get("KORAT_MOE_WSETS"):
            nws = max(1, int(os.environ["KORAT_MOE_WSETS"]))
        idl = [ids] + [torch.randperm(E, generator=g).to(dev)[ids.long()].to(torch.int32) for _ in range(nws - 1)]
        nrot = max(2, nws)
        f = lambda r: fused_experts(xs[r % 2], w1, w2, tw, idl[r % nws], **kw)  # noqa: E731
        flop = 2.0 * T * k * 3 * I * H
        res = []
        try:
            res.append((time_fn(f, nrot)[0], "default", None))
        except Exception as e:
            print(json.dumps({"id": c["id"], "impl": "vllm-fused_moe(default)", "error": str(e)[:200]}), flush=True)
        quick = []
        for cfg in grid(T):
            try:
                with override_config(cfg):
                    quick.append((time_fn(f, nrot, quick=True)[0], cfg))
            except Exception:
                torch.cuda.synchronize()
        quick.sort(key=lambda x: x[0])
        for _, cfg in quick[:3]:
            with override_config(cfg):
                res.append((time_fn(f, nrot)[0], "tuned", cfg))
        for ms, tag, cfg in res:
            d = {"id": c["id"], "impl": "vllm-fused_moe(triton,%s)" % tag, "ms": ms, "tflops": flop / ms / 1e9,
                 "points": len(quick), "wsets": nws}
            if cfg:
                d["config"] = cfg
            print(json.dumps(d), flush=True)
        del w1, w2
        torch.cuda.empty_cache()


main()
