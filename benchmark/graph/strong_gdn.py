#!/usr/bin/env python3
"""GatedDeltaNet layer core (conv1d + SiLU, gating, delta rule, gated RMSNorm) with the kernels vLLM's Qwen3.5 layer
runs on ROCm, replacing rocm_graph.py's torch-op graph (whose F.conv1d / torch gating / repeat_interleave made the old
baseline weak). Same scope as korat_graph's gdn case: from the in_proj outputs (mixed qkv|z, a|b) to the gated-norm
output; projections excluded.

prefill: causal_conv1d_fn -> fused_post_conv_prep (split, l2norm, g, beta) -> chunk_gated_delta_rule -> rmsnorm_fn(z)
decode:  causal_conv1d_update -> fused_sigmoid_gating_delta_rule_update -> rmsnorm_fn(z)

Run in the vLLM venv: strong_gdn.py cases.json [--only S]
"""
import argparse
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
i32 = dict(device=dev, dtype=torch.int32)

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: E402
from vllm.third_party.flash_linear_attention.ops import (chunk_gated_delta_rule,  # noqa: E402
                                                         fused_sigmoid_gating_delta_rule_update)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn  # noqa: E402


def rot_count(nb):
    if os.environ.get("KORAT_GRAPH_ROT"):  # as korat_graph: forces n input copies
        return max(1, int(os.environ["KORAT_GRAPH_ROT"]))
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


def rn(shape, dtype=torch.bfloat16, sigma=1.0, mean=0.0):
    return (torch.randn(shape, device=dev) * sigma + mean).to(dtype)


def main():
    for c in json.load(open(args.cases)):
        if c["kind"] != "gdn" or (args.only and args.only not in c["id"]):
            continue
        M, nk, nv, dk, dv, mode = c["M"], c["nk"], c["nv"], c["dk"], c["dv"], c["mode"]
        C, VD = 2 * nk * dk + nv * dv, nv * dv
        decode = mode == "decode"
        B, T = (M, 1) if decode else (1, M)
        conv_w = rn((C, 4), sigma=0.3)
        A_log, dt_bias = rn((nv,), torch.float32, 0.5), rn((nv,), torch.float32, 0.5)
        norm_w = rn((dv,), torch.bfloat16, 0.1, 1.0)
        # state slots 1..B: vLLM's kernels skip slot 0 (NULL_BLOCK_ID, padding), which its cache never hands to a
        # sequence; until 2026-12-15 this used arange(B), so decode b1 skipped the conv and the state update entirely
        # (and b8 / b32 one sequence) and prefill skipped the conv
        idx = torch.arange(1, B + 1, **i32)
        qsl = torch.arange(B + 1, **i32) * T
        has_init = torch.ones(B, device=dev, dtype=torch.bool)

        def mk():  # mixed qkv|z, a|b, recurrent state, conv state (dim-first, width-1); slot 0 unused
            return (rn((B * T, C + VD)), rn((B * T, 2 * nv)), rn((B + 1, nv, dk, dv), torch.float32, 0.01),
                    rn((B + 1, C, 3), torch.bfloat16, 0.1))

        nb = sum(t.numel() * t.element_size() for t in mk())
        nrot = rot_count(nb)
        sets = [mk() for _ in range(nrot)]

        def layer(r):
            mz, ab, state, cst = sets[r]
            mixed, z = mz[:, :C], mz[:, C:]
            a, b = ab[:, :nv], ab[:, nv:]
            if decode:
                y = causal_conv1d_update(mixed, cst, conv_w, None, "silu", conv_state_indices=idx)
                q, k, v = y.split([nk * dk, nk * dk, VD], dim=-1)
                o, _ = fused_sigmoid_gating_delta_rule_update(
                    A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q.reshape(1, B, nk, dk), k=k.reshape(1, B, nk, dk),
                    v=v.reshape(1, B, nv, dv), initial_state=state, inplace_final_state=True, cu_seqlens=qsl,
                    ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)
            else:
                y = causal_conv1d_fn(mixed.transpose(0, 1), conv_w, None, conv_states=cst, query_start_loc=qsl,
                                     cache_indices=idx, has_initial_state=has_init, activation="silu").transpose(0, 1)
                q, k, v, g, beta = fused_post_conv_prep(conv_output=y.contiguous(), a=a, b=b, A_log=A_log,
                                                        dt_bias=dt_bias, num_k_heads=nk, head_k_dim=dk,
                                                        head_v_dim=dv, apply_l2norm=True, output_g_exp=False)
                o, _ = chunk_gated_delta_rule(q=q.unsqueeze(0), k=k.unsqueeze(0), v=v.unsqueeze(0),
                                              g=g.unsqueeze(0), beta=beta.unsqueeze(0), initial_state=state[1:],
                                              output_final_state=True, cu_seqlens=qsl, use_qk_l2norm_in_kernel=False)
            return rmsnorm_fn(o.reshape(-1, dv), norm_w, None, z=z.reshape(-1, dv), eps=1e-6, group_size=None,
                              norm_before_gate=True, activation="silu")

        try:
            ms, mn, gr = time_fn(layer, nrot)
            d = {"id": c["id"], "impl": "vllm-gdn-layer(triton,fused)", "ms": ms, "min_ms": mn,
                 "tok_per_s": M / ms * 1e3, "graphed": gr, "rot": nrot}
        except Exception as e:
            d = {"id": c["id"], "impl": "vllm-gdn-layer(triton,fused)",
                 "error": (str(e).splitlines() or [repr(e)])[0][:240]}
        print(json.dumps(d), flush=True)
        sets = None
        torch.cuda.empty_cache()


main()
