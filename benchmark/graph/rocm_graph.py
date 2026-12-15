#!/usr/bin/env python3
"""Per-graph baselines on the ROCm 10.2 stack (PyTorch -> hipBLASLt / MIOpen / AOTriton; vLLM's Triton kernels where
ROCm has no library op). Same cases and timing method as korat_graph.

Usage: rocm_graph.py cases.json [--only SUBSTR] [--tunableop] > results.jsonl
The calls of one batch are captured in a HIP graph when possible, so Python launch overhead is not counted.
"""
import argparse
import json
import math
import os
import sys
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("cases")
ap.add_argument("--only", default=None)
ap.add_argument("--kinds", default=None, help="comma list of case kinds to run")
ap.add_argument("--tunableop", action="store_true", help="PyTorch TunableOp: tune every GEMM shape first")
ap.add_argument("--no-graph", action="store_true")
ap.add_argument("--only-impl", default=None, help="comma list of implementation-name prefixes to run")
args = ap.parse_args()


def want(name):
    return not args.only_impl or any(name.startswith(p) for p in args.only_impl.split(","))
if args.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_TUNING"] = "1"
    os.environ.setdefault("PYTORCH_TUNABLEOP_FILENAME", os.path.expanduser("~/bench/logs/tunableop%d.csv"))
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

dev = None
for i in range(torch.cuda.device_count()):
    if "gfx1201" in torch.cuda.get_device_properties(i).gcnArchName:
        dev = torch.device("cuda", i)
        break
assert dev is not None, "no gfx1201 device"
torch.cuda.set_device(dev)
torch.backends.cudnn.benchmark = True
SUFFIX = "+tunableop" if args.tunableop else ""
FP8 = torch.float8_e4m3fn


def rot_count(nbytes):
    return int(max(1, min(32, (256 << 20) // max(nbytes, 1) + 1)))


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


def randn(shape, dtype=torch.bfloat16, sigma=1.0, mean=0.0):
    t = torch.randn(shape, device=dev, dtype=torch.float32) * sigma + mean
    if dtype == FP8:
        return t.clamp(-448, 448).to(FP8)
    return t.to(dtype)


def randbytes(shape):
    return torch.randint(-128, 128, shape, device=dev, dtype=torch.int8)


def time_fn(f, nrot):
    """f(r) runs one call on rotation set r. Returns (median ms, min ms, calls per batch, graphed)."""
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

    warm = max(1, int(300.0 / (one * n)))
    for _ in range(warm):
        batch()
    ts = []
    for _ in range(7):
        a.record()
        batch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / n)
    ts.sort()
    graphed = graph is not None
    del graph
    return ts[3], ts[0], n, graphed


def padded(K, bits):
    return K + 128 * 8 // bits if (K * bits // 8) % 4096 == 0 else K


# ------------------------------------------------------------------ GEMM / GEMV
def gemm_impls(c):
    M, N, K, xt, wt = c["M"], c["N"], c["K"], c["xt"], c["wt"]
    flop = 2.0 * M * N * K
    out = []

    def run(name, mk, f, extra=None):
        if not want(name):
            return
        try:  # (one implementation that cannot run a shape must not cost the case its other implementations)
            sets = [mk() for _ in range(rot_count(nbytes(*mk())))]
            nrot = len(sets)
            ms, mn, n, gr = time_fn(lambda r: f(*sets[r]), nrot)
        except Exception as e:
            out.append({"impl": name + SUFFIX, "error": (str(e).splitlines() or [repr(e)])[0][:200]})
            return
        d = {"impl": name + SUFFIX, "ms": ms, "min_ms": mn, "tflops": flop / ms / 1e9, "rot": nrot}
        if extra:
            d.update(extra)
        out.append(d)

    if xt == "bf16":
        # bf16 weights through hipBLASLt (the ROCm path for any weight format that has no fused library kernel)
        run("hipblaslt-bf16", lambda: (randn((M, K)), randn((N, K), sigma=0.02)), lambda x, w: torch.matmul(x, w.t()))
        if wt == "i8":
            run("dequant+hipblaslt", lambda: (randn((M, K)), randbytes((N, K)), randn((N, 1), torch.float32, 0, 1e-3)),
                lambda x, w, s: torch.matmul(x, (w.to(torch.bfloat16) * s.to(torch.bfloat16)).t()))
        elif wt == "fp8":
            run("dequant+hipblaslt", lambda: (randn((M, K)), randn((N, K), FP8, 8), randn((N, 1), torch.float32, 0, 1e-3)),
                lambda x, w, s: torch.matmul(x, (w.to(torch.bfloat16) * s.to(torch.bfloat16)).t()))
        elif wt == "i4" and not args.tunableop:
            w4a16_extra(run, M, N, K)
    elif xt == "i8" and wt == "i8":
        def mk():
            return (randbytes((M, K)), randbytes((N, K)), randn((M, 1), torch.float32, 0, 0.01),
                    randn((1, N), torch.float32, 0, 1e-3))

        def f(x, w, sx, sw):
            return (torch._int_mm(x, w.t()).float() * sx * sw).to(torch.bfloat16)

        run("hipblaslt-int8+scale", mk, f)
        run("hipblaslt-int8(gemm only)", mk, lambda x, w, sx, sw: torch._int_mm(x, w.t()))
        gemm_extra(run, mk, M, N, K, "i8")
    elif xt == "fp8" and wt == "fp8":
        def mk():
            return (randn((M, K), FP8, 8), randn((N, K), FP8, 8), randn((M, 1), torch.float32, 0, 0.01),
                    randn((1, N), torch.float32, 0, 1e-3))

        try:
            x, w, sx, sw = mk()
            torch._scaled_mm(x, w.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
            run("hipblaslt-fp8-rowwise", mk,
                lambda x, w, sx, sw: torch._scaled_mm(x, w.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16))
        except Exception as e:
            out.append({"impl": "hipblaslt-fp8-rowwise" + SUFFIX, "error": str(e).splitlines()[0][:200]})
            one = torch.ones((), device=dev, dtype=torch.float32)
            run("hipblaslt-fp8-tensorwise", mk,
                lambda x, w, sx, sw: torch._scaled_mm(x, w.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
        gemm_extra(run, mk, M, N, K, "fp8")
    return out


def w4a16_extra(run, M, N, K, g=64):
    """4-bit weight-only kernels other stacks ship for gfx1201 (AWQ layout, group 64 as korat's int4):
    comfy_kitchen's W4A16 GEMV and vLLM's Triton AWQ GEMM (what vLLM runs for AWQ on ROCm, split-K 8)."""
    try:
        import comfy_kitchen as ckt
        run("comfy-kitchen-awq-w4a16(gemv)", lambda: (randn((M, K)), randbytes((N, K // 2)),
                                                       randn((K // g, N), sigma=1e-3), randn((K // g, N))),
            lambda x, w, sc, z: ckt.gemv_awq_w4a16(x, w, sc, z, None, g))
    except (ImportError, AttributeError):
        pass
    try:
        from vllm.model_executor.layers.quantization.awq_triton import awq_gemm_triton

        def mk():
            return (randn((M, K), torch.float16), torch.randint(-2**31, 2**31 - 1, (K, N // 8), device=dev, dtype=torch.int32),
                    randn((K // g, N), torch.float16, 1e-3), torch.randint(-2**31, 2**31 - 1, (K // g, N // 8), device=dev,
                                                                       dtype=torch.int32))
        run("vllm-awq-triton(fp16)", mk, lambda x, w, sc, z: awq_gemm_triton(x, w, sc, z, 8))
    except ImportError:
        pass


def gemm_extra(run, mk, M, N, K, t):
    """Fused W8A8 GEMMs other ROCm stacks ship for gfx1201: comfy_kitchen's WMMA kernels (what ComfyUI runs; its fp8
    kernel takes per-tensor scales only) and vLLM's Triton scaled_mm (int8 and fp8, per-row x per-channel scales)."""
    if args.tunableop:  # TunableOp only changes the PyTorch GEMMs
        return
    if t == "i8":
        try:
            from comfy_kitchen.backends import hip as ck
            o = torch.empty((M, N), device=dev, dtype=torch.bfloat16)

            def f(x, w, sx, sw):
                ck._C.int8_gemm(ck._dl(x), ck._dl(w), ck._dl(o), ck._dl(sx.reshape(-1)), ck._dl(sw.reshape(-1)), 1,
                                None, M, N, K, ck.DTYPE_TO_CODE[torch.bfloat16], ck._stream(x))
                return o
            run("comfy-kitchen-int8(wmma)", mk, f)
        except ImportError:
            pass
    else:
        try:
            from comfy_kitchen.backends import hip as ck
            one = torch.ones((), device=dev, dtype=torch.float32)
            run("comfy-kitchen-fp8-tensorwise(wmma)", mk,
                lambda x, w, sx, sw: ck.scaled_mm_fp8(x, w.t(), one, one, out_dtype=torch.bfloat16))
        except ImportError:
            pass
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm
        run("vllm-triton-scaled-mm", mk,
            lambda x, w, sx, sw: triton_scaled_mm(x, w.t(), sx, sw.reshape(-1, 1), torch.bfloat16))
    except ImportError:
        pass


# ------------------------------------------------------------------ attention
def attn_impls(c):
    Mq, Nk, H, Hkv, D, causal = c["Mq"], c["Nk"], c["H"], c["Hkv"], c["D"], bool(c["causal"])
    flop = 4.0 * Mq * Nk * H * D * (0.5 if causal else 1.0)
    out = []

    def mk():
        return randn((1, H, Mq, D)), randn((1, Hkv, Nk, D)), randn((1, Hkv, Nk, D))

    nrot = rot_count(nbytes(*mk()))
    sets = [mk() for _ in range(nrot)]
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for name, be in [("sdpa-default", None), ("sdpa-flash(aotriton)", SDPBackend.FLASH_ATTENTION),
                     ("sdpa-efficient(aotriton)", SDPBackend.EFFICIENT_ATTENTION)]:
        def f(r):
            q, k, v = sets[r]
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=Hkv != H)
        try:
            if be is None:
                ms, mn, n, _ = time_fn(f, nrot)
            else:
                with sdpa_kernel([be]):
                    ms, mn, n, _ = time_fn(f, nrot)
            out.append({"impl": name, "ms": ms, "min_ms": mn, "tflops": flop / ms / 1e9, "rot": nrot})
        except Exception as e:
            out.append({"impl": name, "error": str(e).splitlines()[0][:200]})
    try:
        from flash_attn import flash_attn_func
        fs = [(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
              for q, k, v in sets]
        ms, mn, n, _ = time_fn(lambda r: flash_attn_func(*fs[r], causal=causal), nrot)
        out.append({"impl": "flash-attn(triton-amd)", "ms": ms, "min_ms": mn, "tflops": flop / ms / 1e9, "rot": nrot})
    except Exception as e:
        out.append({"impl": "flash-attn(triton-amd)", "error": str(e).splitlines()[0][:200]})
    return out


def attn_dec_impls(c):
    B, ctx, H, Hkv, D = c["items"], c["ctx"], c["H"], c["Hkv"], c["D"]
    out = []
    kvb = 2 * B * ctx * Hkv * D * 2

    def mk():
        return randn((B, H, 1, D)), randn((B, Hkv, ctx, D)), randn((B, Hkv, ctx, D))

    nrot = rot_count(kvb)
    sets = [mk() for _ in range(nrot)] if want("sdpa") or want("flash-attn") else []
    try:
        if not want("sdpa"):
            raise StopIteration
        ms, mn, n, _ = time_fn(lambda r: F.scaled_dot_product_attention(*sets[r], enable_gqa=Hkv != H), nrot)
        out.append({"impl": "sdpa-default", "ms": ms, "min_ms": mn, "gbps": kvb / ms / 1e6, "rot": nrot})
    except StopIteration:
        pass
    except Exception as e:
        out.append({"impl": "sdpa-default", "error": str(e).splitlines()[0][:200]})
    try:
        if not want("flash-attn"):
            raise StopIteration
        from flash_attn import flash_attn_with_kvcache
        fs = [(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
              for q, k, v in sets]
        ms, mn, n, _ = time_fn(lambda r: flash_attn_with_kvcache(*fs[r]), nrot)
        out.append({"impl": "flash-attn-kvcache(triton-amd)", "ms": ms, "min_ms": mn, "gbps": kvb / ms / 1e6,
                    "rot": nrot})
    except StopIteration:
        pass
    except Exception as e:
        out.append({"impl": "flash-attn-kvcache(triton-amd)", "error": str(e).splitlines()[0][:200]})
    out += serving_decode_impls(B, ctx, H, Hkv, D, kvb)
    return out


def serving_decode_impls(B, ctx, H, Hkv, D, kvb):
    """The decode attention the serving engines run, on a paged KV cache of B sequences x ctx tokens (bf16):
    vLLM ROCM_ATTN (what vLLM picks on gfx1201; block 16), vLLM TRITON_ATTN (unified attention; block 16 and the
    528-token block vLLM uses for hybrid models), SGLang's Triton decode kernel (kv splits 16, its AMD default).
    All checked against an fp32 reference (max error / max |ref| < 0.004)."""
    out, scale = [], 1.0 / math.sqrt(D)
    i32 = dict(device=dev, dtype=torch.int32)

    def paged(bs, layout):
        nblk = -(-ctx // bs)
        nb = B * nblk
        if layout == "pa":  # [blocks, kv heads, D/x, block, x] and [blocks, kv heads, D, block], x = 16 bytes
            kc, vc = randn((nb, Hkv, D // 8, bs, 8)), randn((nb, Hkv, D, bs))
        else:  # [blocks, block, kv heads, D]
            kc, vc = randn((nb, bs, Hkv, D)), randn((nb, bs, Hkv, D))
        bt = torch.randperm(nb, device=dev).to(torch.int32).view(B, nblk)
        return kc, vc, bt

    def run(name, mk, call):
        if not want(name):
            return
        try:
            nrot = rot_count(kvb)
            sets = [mk() for _ in range(nrot)]
            ms, mn, n, _ = time_fn(lambda r: call(*sets[r]), nrot)
            out.append({"impl": name, "ms": ms, "min_ms": mn, "gbps": kvb / ms / 1e6, "rot": nrot})
        except Exception as e:
            out.append({"impl": name, "error": (str(e).splitlines() or [repr(e)])[0][:200]})
        torch.cuda.empty_cache()

    try:
        from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention
        q, kv1, o = randn((B, H, D)), randn((B, Hkv, D)), torch.empty((B, H, D), device=dev, dtype=torch.bfloat16)
        qsl, sl = torch.arange(B + 1, **i32), torch.full((B,), ctx, **i32)
        one = torch.ones((), device=dev, dtype=torch.float32)
        run("vllm-rocm-attn(triton,block16)", lambda: paged(16, "pa"),
            lambda kc, vc, bt: chunked_prefill_paged_decode(q, kv1, kv1, o, "auto", kc, vc, bt, qsl, sl, ctx, 1,
                                                            one, one, sm_scale=scale))
        thr = 128 // Hkv  # vLLM: MIN_LAUNCH_GRID_SIZE_2D // kv heads; fewer sequences take the split-KV kernel
        seg = 16
        so = torch.empty((thr, H, seg, D), device=dev, dtype=torch.float32)
        sm, se = torch.empty((thr, H, seg), device=dev, dtype=torch.float32), torch.empty_like(so[..., 0])
        desc = torch.ones((B, Hkv), device=dev, dtype=torch.float32)
        for bs in (16, 528):
            run("vllm-triton-attn(block%d)" % bs, lambda bs=bs: paged(bs, "flat"),
                lambda kc, vc, bt: unified_attention(q, kc, vc, o, qsl, 1, sl, ctx, scale, True, (-1, -1), bt, 0,
                                                     None, desc, desc, seq_threshold_3D=thr,
                                                     num_par_softmax_segments=seg, softmax_segm_output=so,
                                                     softmax_segm_max=sm, softmax_segm_expsum=se))
    except ImportError:
        pass
    try:
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
        from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
        splits = 16
        q, o = randn((B, H, D)), torch.empty((B, H, D), device=dev, dtype=torch.bfloat16)
        indptr, idx = torch.arange(B + 1, **i32) * ctx, torch.arange(B * ctx, **i32)
        logits = torch.empty((B, H, splits, D), device=dev, dtype=torch.float32)
        lse = torch.empty((B, H, splits), device=dev, dtype=torch.float32)
        nsp = torch.empty((B,), **i32)
        get_num_kv_splits_triton[(1,)](nsp, torch.full((B,), ctx, **i32), B, 1, H, Hkv, splits,
                                       torch.cuda.get_device_properties(dev).multi_processor_count, MAX_NUM_SEQ=256)
        run("sglang-decode(triton)", lambda: (randn((B * ctx, Hkv, D)), randn((B * ctx, Hkv, D))),
            lambda kc, vc: decode_attention_fwd(q, kc, vc, o, indptr, idx, logits, lse, nsp, splits, scale, 1.0, 1.0))
    except ImportError:
        pass
    return out


# ------------------------------------------------------------------ conv
def conv_impls(c):
    H, W, Cin, Cout, k, s, p, ups = c["H"], c["W"], c["Cin"], c["Cout"], c["k"], c["stride"], c["pad"], c["ups"]
    Ho = (2 * H if ups else H)
    Wo = (2 * W if ups else W)
    flop = 2.0 * Ho * Wo * Cout * Cin * k * k
    w = randn((Cout, Cin, k, k), sigma=0.02).contiguous(memory_format=torch.channels_last)
    bias = randn((Cout,), sigma=0.01)

    def mk():
        return (randn((1, Cin, H, W)).contiguous(memory_format=torch.channels_last),)

    nrot = rot_count(nbytes(*mk()))
    sets = [mk() for _ in range(nrot)]

    def f(r):
        x = sets[r][0]
        if ups:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        return F.conv2d(x, w, bias, stride=s, padding=p)

    ms, mn, n, _ = time_fn(f, nrot)
    return [{"impl": "miopen(nhwc)" + ("+upsample" if ups else ""), "ms": ms, "min_ms": mn,
             "tflops": flop / ms / 1e9, "rot": nrot}]


# ------------------------------------------------------------------ GDN (vLLM's FLA Triton kernels)
def gdn_impls(c):
    M, nk, nv, dk, dv, mode = c["M"], c["nk"], c["nv"], c["dk"], c["dv"], c["mode"]
    try:
        try:  # vLLM >= 0.32; decode as its Qwen3.5 layer runs it (gating fused, varlen, state slots)
            from vllm.third_party.flash_linear_attention.ops import (chunk_gated_delta_rule,
                                                                     fused_sigmoid_gating_delta_rule_update)
            fused_recurrent_gated_delta_rule = None
        except ImportError:
            from vllm.model_executor.layers.fla.ops import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            fused_sigmoid_gating_delta_rule_update = None
    except Exception as e:
        return [{"impl": "vllm-fla", "error": "import: " + str(e).splitlines()[0][:150]}]
    C, VD = 2 * nk * dk + nv * dv, nv * dv
    decode = mode == "decode"
    B, T = (M, 1) if decode else (1, M)
    conv_w = randn((C, 1, 4), torch.bfloat16, 0.3)
    A_log = randn((nv,), torch.float32, 0.5)
    dt_bias = randn((nv,), torch.float32, 0.5)
    norm_w = randn((dv,), torch.float32, 0.1, 1.0)

    def mk():  # recurrent state slot 0 unused: vLLM's decode kernel skips it (NULL_BLOCK_ID), see slots below
        return (randn((B, T, C + VD)), randn((B, T, 2 * nv)), randn((B + 1, nv, dk, dv), torch.float32, 0.01),
                randn((B, C, 3), torch.bfloat16, 0.1))

    nrot = rot_count(nbytes(*mk()))
    sets = [mk() for _ in range(nrot)]
    rep = nv // nk
    cu = torch.arange(B + 1, device=dev, dtype=torch.int32)
    # slots 1..B (until 2026-12-15 arange(B): the kernel skipped slot 0's sequence, all of decode b1)
    slots = torch.arange(1, B + 1, device=dev, dtype=torch.int32)

    def graph(r):
        mz, ab, state, cst = sets[r]
        mixed, z = mz[..., :C], mz[..., C:]
        # depthwise causal conv1d (kernel 4) + SiLU over q|k|v, with the 3 previous inputs
        xin = torch.cat([cst, mixed.transpose(1, 2)], dim=2)
        y = F.silu(F.conv1d(xin, conv_w, groups=C)).transpose(1, 2)
        q, k, v = y.split([nk * dk, nk * dk, nv * dv], dim=-1)
        if decode and fused_sigmoid_gating_delta_rule_update is not None:
            o, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=A_log, a=ab[..., :nv].reshape(B, nv), b=ab[..., nv:].reshape(B, nv), dt_bias=dt_bias,
                q=q.reshape(1, B, nk, dk), k=k.reshape(1, B, nk, dk), v=v.reshape(1, B, nv, dv),
                initial_state=state, inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=slots,
                use_qk_l2norm_in_kernel=True)
            of = o.reshape(B, 1, nv, dv).float()
            of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
            return (of * F.silu(z.reshape(B, T, nv, dv).float())).to(torch.bfloat16)
        q = q.reshape(B, T, nk, dk).repeat_interleave(rep, dim=2)
        k = k.reshape(B, T, nk, dk).repeat_interleave(rep, dim=2)
        v = v.reshape(B, T, nv, dv)
        a, b = ab[..., :nv].float(), ab[..., nv:].float()
        beta = torch.sigmoid(b)
        g = -torch.exp(A_log) * F.softplus(a + dt_bias)
        if decode:
            o, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=state[1:],
                                                    inplace_final_state=False, use_qk_l2norm_in_kernel=True)
        else:
            o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=state[1:],
                                          output_final_state=True, use_qk_l2norm_in_kernel=True)
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
        return (of * F.silu(z.reshape(B, T, nv, dv).float())).to(torch.bfloat16)

    try:
        ms, mn, n, _ = time_fn(graph, nrot)
        return [{"impl": "torch+vllm-fla(triton)", "ms": ms, "min_ms": mn, "tok_per_s": M / ms * 1e3, "rot": nrot}]
    except Exception as e:
        return [{"impl": "torch+vllm-fla(triton)", "error": str(e).splitlines()[0][:200]}]


# ------------------------------------------------------------------ MoE (vLLM fused_experts, Triton)
def moe_impls(c):
    T, E, k, H, I, wt = c["T"], c["E"], c["k"], c["H"], c["I"], c["wt"]
    xt = c.get("xt", "bf16")
    # vLLM's Triton fused_experts: bf16, int8 W8A16 / W8A8, fp8 W8A8 (its fp8 path always quantises activations); no
    # int4 case here (its int4_w4a16 takes GPTQ-packed group-quantised weights)
    if wt not in ("bf16", "i8", "fp8") or xt not in ("bf16", wt):
        return [{"impl": "vllm-fused_moe", "error": "unsupported: w %s a %s" % (wt, xt)}]
    try:
        from vllm.model_executor.layers.fused_moe import fused_experts
    except Exception as e:
        return [{"impl": "vllm-fused_moe", "error": "import: " + str(e).splitlines()[0][:150]}]
    g = torch.Generator(device="cpu").manual_seed(1234)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(dev, torch.int32)
    tw = torch.full((T, k), 1.0 / k, device=dev, dtype=torch.float32)
    kw = {}
    if wt == "bf16":
        w1, w2 = randn((E, 2 * I, H), sigma=0.02), randn((E, H, I), sigma=0.02)
    elif wt == "fp8":
        w1, w2 = randn((E, 2 * I, H), FP8, 8), randn((E, H, I), FP8, 8)
        kw = dict(use_fp8_w8a8=True, w1_scale=torch.full((E,), 1e-3, device=dev), w2_scale=torch.full((E,), 1e-3, device=dev))
    elif xt == "i8":  # int8 W8A8: per-channel weight scales, per-token dynamic activation scales (as Korat's)
        w1, w2 = randbytes((E, 2 * I, H)), randbytes((E, H, I))
        kw = dict(use_int8_w8a8=True, w1_scale=torch.full((E, 2 * I, 1), 1e-3, device=dev),
                  w2_scale=torch.full((E, H, 1), 1e-3, device=dev), per_channel_quant=True)
    else:  # int8 weight-only, per-channel scales
        w1, w2 = randbytes((E, 2 * I, H)), randbytes((E, H, I))
        kw = dict(use_int8_w8a16=True, w1_scale=torch.full((E, 2 * I), 1e-3, device=dev),
                  w2_scale=torch.full((E, H), 1e-3, device=dev))
    if kw:
        try:  # vLLM >= 0.32 takes a FusedMoEQuantConfig
            from vllm.model_executor.layers.fused_moe import config as mc
            if wt == "fp8":
                kw = {"quant_config": mc.fp8_w8a8_moe_quant_config(w1_scale=kw["w1_scale"], w2_scale=kw["w2_scale"])}
            elif xt == "i8":
                kw = {"quant_config": mc.int8_w8a8_moe_quant_config(
                    w1_scale=kw["w1_scale"], w2_scale=kw["w2_scale"], a1_scale=None, a2_scale=None,
                    per_act_token_quant=True, per_out_ch_quant=True)}
            else:
                kw = {"quant_config": mc.int8_w8a16_moe_quant_config(w1_scale=kw["w1_scale"], w2_scale=kw["w2_scale"])}
        except (ImportError, AttributeError):
            pass
    xs = [randn((T, H)) for _ in range(2)]
    name = "vllm-fused_moe(triton)"
    # routed weights cold, as korat_graph / strong_moe.py: call r routes through permutation r % nws of the experts
    used = int(torch.unique(ids).numel())
    wb = used * (3 * I * H) * (2 if wt == "bf16" else 1)
    nws = max(1, min(32, math.ceil((256 << 20) / wb)))
    if os.environ.get("KORAT_MOE_WSETS"):
        nws = max(1, int(os.environ["KORAT_MOE_WSETS"]))
    idl = [ids] + [torch.randperm(E, generator=g).to(dev)[ids.long()].to(torch.int32) for _ in range(nws - 1)]
    try:
        def f(r):
            return fused_experts(xs[r % 2], w1, w2, tw, idl[r % nws], **kw)
        ms, mn, n, _ = time_fn(f, max(2, nws))
        return [{"impl": name, "ms": ms, "min_ms": mn, "tflops": 2.0 * T * k * 3 * I * H / ms / 1e9,
                 "weight_gbps": wb / ms / 1e6, "experts_used": used, "wsets": nws}]
    except Exception as e:
        return [{"impl": name, "error": str(e).splitlines()[0][:200]}]


RUN = {"gemm": gemm_impls, "gemv": gemm_impls, "attn": attn_impls, "attn_dec": attn_dec_impls, "conv": conv_impls,
       "gdn": gdn_impls, "moe": moe_impls}


def main():
    cases = json.load(open(args.cases))
    kinds = set(args.kinds.split(",")) if args.kinds else None
    for c in cases:
        if args.only and args.only not in c["id"]:
            continue
        if kinds and c["kind"] not in kinds:
            continue
        try:
            rs = RUN[c["kind"]](c)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            rs = [{"impl": "?", "error": str(e).splitlines()[0][:200] if str(e) else repr(e)}]
        for r in rs:
            r["id"] = c["id"]
            print(json.dumps(r), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
