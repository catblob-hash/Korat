"""Builds the result tables: report.py <results dir> [out dir = results dir]
<results dir>/env.start.json, graph/*.jsonl, e2e/e2e.jsonl, llm/llm.jsonl -> env.md, graph.md, graph.csv, e2e.md,
llm.md"""
import collections
import csv
import json
import math
import os
import sys


def load(path):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            ln = ln.strip()
            if ln.startswith("{"):
                out.append(json.loads(ln))
    return out


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def f(x, d=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        if abs(x) >= 100:
            return "%.0f" % x
        if abs(x) >= 10:
            return "%.1f" % x
        return ("%." + str(d) + "f") % x
    return str(x)


ENV = {}


def short(c, n=9):
    return (c or "-")[:n]


def versions():
    """One line per implementation, from env/versions.sh's record."""
    e = ENV
    k, m, r, v, g = e.get("korat", {}), e.get("korat_module", {}), e.get("rocm_venv", {}), e.get("vllm", {}), e.get("sglang", {})
    c = e.get("comfyui", {})
    return {
        "korat": "Korat %s (commit %s, release packages: trunk + GPU module \"%s\")" % (k.get("version"), k.get("commit"), m.get("label")),
        "rocm": "PyTorch %s on ROCm %s (AMD's wheels: hipBLASLt, MIOpen, AOTriton)" % (r.get("torch"), r.get("rocm")),
        "comfyui": "ComfyUI master %s (%s), comfy_kitchen %s, same PyTorch" % (short(c.get("commit")), (c.get("date") or "")[:10], r.get("comfy-kitchen")),
        "vllm": "vLLM main %s (%s, built from source for gfx1201), PyTorch %s, Triton %s, aiter %s, flash-attn %s" % (
            short(v.get("commit")), (v.get("date") or "")[:10], v.get("venv", {}).get("torch"), v.get("venv", {}).get("triton"),
            v.get("venv", {}).get("amd-aiter"), v.get("venv", {}).get("flash_attn")),
        "sglang": "SGLang main %s (%s, built from source for gfx1201), PyTorch %s" % (
            short(g.get("commit")), (g.get("date") or "")[:10], g.get("venv", {}).get("torch")),
    }


def env_report(rdir, odir):
    e, V = ENV, versions()
    mc = e.get("machine", {})
    gb = lambda b: "%.1f GiB" % (b / 2 ** 30) if b else "-"
    end = {}
    if os.path.exists(os.path.join(rdir, "env.end.json")):
        end = json.load(open(os.path.join(rdir, "env.end.json"))).get("machine", {})
    gpu = mc.get("gpu") or ""
    if "VGA" in gpu and end.get("gpu") and "VGA" not in end["gpu"]:
        gpu = end["gpu"]  # (an earlier recorder took lspci's line)
    pcie = (mc.get("pcie") or "").replace("32.0 GT/s PCIe", "5.0 (32 GT/s)").replace("16.0 GT/s PCIe", "4.0 (16 GT/s)")
    L = ["# Test conditions", "",
         "Recorded by `env/versions.sh` before the run (`env.start.json`) and after it (`env.end.json`).", "",
         "## Machine", "",
         "| | |", "|---|---|",
         "| GPU | %s, %s VRAM, PCIe %s |" % (gpu, gb(mc.get("vram_bytes")), pcie),
         "| GPU power cap | %s W (default %s W) |" % (f(mc.get("power_cap_w"), 0), f(mc.get("power_cap_default_w"), 0)),
         "| GPU clocks | performance level `%s` (driver default; no clock pinning) |" % mc.get("perf_level"),
         "| CPU | %s, %s threads |" % (mc.get("cpu"), mc.get("cpus")),
         "| RAM | %s |" % gb(mc.get("ram_bytes")),
         "| disk | %s (NVMe) |" % mc.get("disk"),
         "| OS | %s, kernel %s, in-tree amdgpu |" % (mc.get("os"), mc.get("kernel")),
         "", "## Implementations", "", "| | version |", "|---|---|"]
    L += ["| %s | %s |" % (k, v) for k, v in V.items()]
    c = e.get("comfyui", {})
    L += ["", "Pins (the setup scripts check out exactly these):", "",
          "- ComfyUI `%s`, ComfyUI-GGUF `%s`, calcuis/gguf `%s`" % (c.get("commit"), (c.get("ComfyUI-GGUF") or {}).get("commit"),
                                                             (c.get("calcuis-gguf") or {}).get("commit")),
          "- vLLM `%s`" % e.get("vllm", {}).get("commit"), "- SGLang `%s`" % e.get("sglang", {}).get("commit"),
          "- Python %s (uv-managed CPython) for every venv" % e.get("python"),
          "", "Packages per venv:", ""]
    for name, d in (("rocm (PyTorch, ComfyUI)", e.get("rocm_venv")), ("vllm-main", e.get("vllm", {}).get("venv")),
                    ("sglang-main", e.get("sglang", {}).get("venv"))):
        L.append("- %s: %s" % (name, ", ".join("%s %s" % kv for kv in sorted((d or {}).items()))))
    if end and (end.get("perf_level"), end.get("power_cap_w")) != (mc.get("perf_level"), mc.get("power_cap_w")):
        L += ["", "Note: GPU settings changed during the run: end %s / %s W." % (end.get("perf_level"), end.get("power_cap_w"))]
    open(os.path.join(odir, "env.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- per graph
# kernel-only reference rows (no dequant scale): shown, never the baseline
REF_ONLY = ("gemm only",)


GRAPH_NOTES = [
    "flash-attn 2.8.3's Triton AMD kv-cache kernel faults on the 27B decode shape (24 heads of 256) on gfx1201: a GPU "
    "page fault, after which its process hangs. It ran in its own process (one per decode kernel), was ended (`run.log`), "
    "and has no rows there; vLLM's ROCM_ATTN and TRITON_ATTN kernels do.",
    "Rows with an `error` field in the raw files are implementations that cannot run a shape (no kernel for the head "
    "dim, shared memory over the limit, a config file aiter does not ship for gfx1201, torch._int_mm below M = 17); "
    "the baseline is the fastest of the rest.",
    "GatedDeltaNet: vLLM's kernels treat state slot 0 as a null block and skip it, so its sequences use slots 1 .. B "
    "(with slots 0 .. B - 1 its batch-1 decode would do no conv or state work).",
    "MoE: calls rotate the routing over permutations of the experts until the routed weights pass 256 MiB, like "
    "every other input, so no side keeps one set of experts in the cache (`KORAT_MOE_WSETS=1` gives the warm case).",
    "Weakest Korat cases: batched GEMVs at M = 32-64 (down to 0.83x: 16-bit weights against hipBLASLt with TunableOp, "
    "8-bit ones against Triton scaled_mm and comfy_kitchen), MoE at 2048 tokens with bf16 experts or 8-bit "
    "activations (0.90-0.92x vLLM's tuned fused_moe) and a few GEMMs (0.90-0.95x). 27 of the 729 cases are below "
    "0.95x.",
    "Not in the table: vLLM's fp8 MoE path always quantises activations, so there is no fp8 W8A16 MoE case; Korat's "
    "int4 experts with 8-bit or 4-bit activations have no vLLM counterpart.",
]


def graph_report(rdir, odir):
    g = os.path.join(rdir, "graph")
    mew = {r["id"]: r for r in load(os.path.join(g, "korat.jsonl")) if "ms" in r}
    base = collections.defaultdict(list)
    for fn in sorted(os.listdir(g)) if os.path.isdir(g) else []:
        if not fn.endswith(".jsonl") or fn == "korat.jsonl":
            continue
        for r in load(os.path.join(g, fn)):
            if "ms" in r:
                base[r["id"]].append(r)
    cases = {c["id"]: c for c in json.load(open(os.path.join(g, "cases.json")))} \
        if os.path.exists(os.path.join(g, "cases.json")) else {}
    rows, by_kind = [], collections.defaultdict(list)
    for cid in sorted(set(mew) | set(base), key=lambda k: (k.split("/")[0], k)):
        m = mew.get(cid)
        cand = [r for r in base.get(cid, []) if not any(s in r["impl"] for s in REF_ONLY)]
        ref = [r for r in base.get(cid, []) if any(s in r["impl"] for s in REF_ONLY)]
        b = min(cand, key=lambda r: r["ms"]) if cand else None
        rf = min(ref, key=lambda r: r["ms"]) if ref else None
        sp = b["ms"] / m["ms"] if (m and b) else None
        kind = cid.split("/")[0]
        if sp:
            by_kind[kind].append(sp)
        rows.append({"case": cid, "korat_ms": m and m["ms"], "korat_path": m and m.get("path"),
                     "rocm_ms": b and b["ms"], "rocm_impl": b and b["impl"], "speedup": sp,
                     "kernel_only_ms": rf and rf["ms"]})
    with open(os.path.join(odir, "graph.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["case"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    V = versions()
    L = ["# Per graph: Korat vs ROCm 10.2, ComfyUI, vLLM and SGLang kernels", "",
         "Median time per call (ms), each implementation run back to back on the same chunk of cases. Baseline = the "
         "fastest of: " + V["rocm"] + ", GEMMs also with TunableOp; comfy_kitchen's kernels (ComfyUI's ROCm path: "
         "WMMA int8 / fp8 GEMMs, AWQ W4A16 GEMV); the kernels of " + V["vllm"] + " (Triton scaled_mm, AWQ GEMM, "
         "flash-attn, aiter / FlyDSL and Triton attention, ROCM_ATTN and TRITON_ATTN decode attention, FLA "
         "GatedDeltaNet, fused_moe default and tuned on this GPU); the decode attention of " + V["sglang"] + ". Same "
         "shapes and data types on every side; a kernel that needs its own layout runs in it (AWQ int4 with group 64, "
         "per-tensor fp8 scales for comfy_kitchen, fp16 activations for vLLM's AWQ). Weight-only formats with no fused "
         "kernel are compared against bf16 weights. MoE experts run at the same precision on both sides: bf16, int8 "
         "weights with 16-bit activations (vLLM's int8_w8a16), and int8 or fp8 weights with 8-bit activations "
         "quantised per token (int8_w8a8, fp8_w8a8). "
         "Korat: " + V["korat"] + ". speedup = baseline / Korat.", "",
         "Case names (shapes in graph/cases.json): gemm `layer.M<tokens>.<x type><w type>`; gemv "
         "`layer.M<batch>.w<weight type>` with bf16 activations or `layer.M<batch>.<x type><w type>` with 8-bit ones; attn `S<tokens>` (DiT, full) or `prefill.S<tokens>` "
         "(LLM, causal, GQA, head dim 256); attn_dec `b<batch>.ctx<context>`; gdn GatedDeltaNet `prefill.T<tokens>` / "
         "`decode.b<batch>`; moe `T<tokens>.w<expert weight type>[.a<8-bit activation type>]`; conv `<H>x<W>.c<channels>.up<1 = 2x upsample first>`.",
         "",
         "| kind | cases | geomean speedup | min | max |", "|---|---|---|---|---|"]
    for k in sorted(by_kind):
        v = by_kind[k]
        L.append("| %s | %d | %.2fx | %.2fx | %.2fx |" % (k, len(v), gmean(v), min(v), max(v)))
    L.append("")
    kind = None
    for r in rows:
        k = r["case"].split("/")[0]
        if k != kind:
            kind = k
            L += ["", "## " + k, "", "| case | Korat | baseline | baseline impl | speedup |", "|---|---|---|---|---|"]
        L.append("| %s | %s | %s | %s | %s |" % ("/".join(r["case"].split("/")[1:]), f(r["korat_ms"], 4),
                                                f(r["rocm_ms"], 4), r["rocm_impl"] or "-",
                                                ("%.2fx" % r["speedup"]) if r["speedup"] else "-"))
    L += ["", "## Notes", ""] + ["- " + n for n in GRAPH_NOTES]
    open(os.path.join(odir, "graph.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- end to end
E2E_CASES = [  # family: what runs (files and settings in e2e/cases.py)
    "qwen: Qwen-Image 2.1, 1024x1024, 25 steps, text encoder Qwen3-VL 8B int8",
    "moss: MOSS-Image SFT, 1024x1024, 25 steps, CFG 2.5 with a negative prompt, text encoder Qwen3.5 9B W4A8",
    "krea: Krea 2 Turbo, 1024x1024, 8 steps, text encoder Qwen3-VL 4B",
    "h3: MiniMax H3 image, 1024x1024 or 2048x2048, 6 steps, text encoder Qwen3-VL 32B int8",
    "h3v: MiniMax H3 text-to-video with audio (a pruned turbo community merge, int8), 832x480, 124 frames (5.2 s "
    "at 24 fps), 8 steps",
    "ideogram: Ideogram 4.6 dev, 1024x1024, 12 steps, its own schedule (mu 1.25, std 2.25, alpha 0.25), text encoder "
    "Qwen3-VL 8B int8 (ComfyUI's official template, magic-prompt LoRA bypassed)",
    "ksr: Kandinsky ImageSR 2.0, 1024x1024 to x2 / x4",
    "Suffix: DiT checkpoint format (int8 / int4 = ComfyUI convrot int8 / int4 files, bf16, GGUF quant type).",
]
E2E_NOTES = [
    "Precision per stage (ComfyUI's, matched on Korat with the request's `precision` field): int8 convrot DiTs W8A8, "
    "int4 convrot W4A4, bf16 W16A16, GGUF dequantised to 16-bit activations; text encoders W8A8 for int8 files, "
    "W4A8 for the MOSS GPTQ file, bf16 for Krea's; VAE fp16; attention bf16 on both.",
    "The H3 int8 image checkpoint asks ComfyUI for comfy_kitchen int8 attention in every block; comfy_kitchen has "
    "no int8 attention kernel for gfx1201, so ComfyUI runs PyTorch SDPA in bf16 there, like Korat.",
    "Outputs: `e2e/outputs.jpg` puts the first picture of every case side by side (videos: the middle frame). Same "
    "prompt and seed; the pictures differ where the two implementations draw their initial noise differently.",
    "ksr (Kandinsky ImageSR 2.0 super-resolution, input = the krea/int8 output): no ComfyUI implementation, Korat only.",
    "h3/gguf: ComfyUI reads the H3 image model's PDD sigma grid from the safetensors config metadata, which a GGUF "
    "file does not carry, so it cannot build the model.",
    "VRAM is device memory in use, caches included (ComfyUI keeps loaded models resident while VRAM allows), not "
    "the minimum a job needs.",
]


def e2e_report(rdir, odir):
    recs = load(os.path.join(rdir, "e2e", "e2e.jsonl"))
    by = collections.OrderedDict()
    for r in recs:
        by.setdefault(r["id"], {})[r["impl"]] = r
    V = versions()
    L = ["# End to end: Korat vs ComfyUI", "",
         V["korat"] + ", `korat-serve serve <model>` with its OpenAI images / videos API; " + V["comfyui"] + ", "
         "its API with the workflow of each case (`e2e/cases.py`). Both with default flags. Same model files, size, "
         "steps, CFG, sampler and seed; matched per-stage precision. A fresh server per case with the model files "
         "dropped from the page cache. start = server launch to the first result (process start, model load from "
         "NVMe, first job); cold = that first request alone; warm = median of 3 further requests (new prompt and "
         "seed each). Seconds, wall clock at the client. VRAM = peak device memory in use.", "",
         ] + ["- " + c for c in E2E_CASES] + ["",
         "| case | ComfyUI start | Korat start | ComfyUI warm | Korat warm | warm speedup | ComfyUI VRAM | Korat VRAM |",
         "|---|---|---|---|---|---|---|---|"]
    for cid, d in by.items():
        c, m = d.get("comfyui"), d.get("korat")

        def val(r, k):
            if r is None:
                return "n/a"
            if not r.get("ok"):
                return "failed"
            return f(r.get(k), 2)
        sp = (c["warm_s"] / m["warm_s"]) if (c and m and c.get("ok") and m.get("ok") and c.get("warm_s") and m.get("warm_s")) else None
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cid, val(c, "start_s"), val(m, "start_s"), val(c, "warm_s"), val(m, "warm_s"),
            ("%.2fx" % sp) if sp else "-", (f(c.get("vram_peak_mb") / 1024, 1) + " GB") if c and c.get("vram_peak_mb") else "-",
            (f(m.get("vram_peak_mb") / 1024, 1) + " GB") if m and m.get("vram_peak_mb") else "-"))
    L += ["", "Cold request alone (s, model files not in the page cache):", "",
          "| case | ComfyUI | Korat |", "|---|---|---|"]
    for cid, d in by.items():
        c, m = d.get("comfyui"), d.get("korat")
        L.append("| %s | %s | %s |" % (cid, f(c.get("cold_s"), 2) if c and c.get("ok") else "-",
                                       f(m.get("cold_s"), 2) if m and m.get("ok") else "-"))
    errs = [(cid, i, r.get("error", "")[:300]) for cid, d in by.items() for i, r in d.items() if not r.get("ok")]
    if errs:
        L += ["", "Failures:", ""] + ["- %s (%s): %s" % e for e in errs]
    L += ["", "Notes:", ""] + ["- " + n for n in E2E_NOTES]
    open(os.path.join(odir, "e2e.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- LLM serving
def cfg_str(c):
    if not isinstance(c, dict):
        return "-"
    if "slots" in c:
        return "%d slots x %d" % (c["slots"], c["ctx"])
    if "util" in c:
        return "max len %d, %d seqs" % (c["len"], c["seqs"])
    return "ctx %d, %d reqs, radix %s" % (c["len"], c["seqs"], "on" if c.get("radix") else "off")


def _ms(r, k):
    return f(r[k] * 1000, 1) if r.get(k) is not None else "-"


def _s(r, k):
    return f(r[k], 2) if r.get(k) is not None else "-"


# scenario: (what the summary cell shows, how)
SUMMARY = collections.OrderedDict([
    ("latency", ("TTFT ms / ITL p50 ms", lambda r: "%s / %s" % (_ms(r, "ttft_p50"), _ms(r, "itl_p50")))),
    ("sweep", ("out tok/s / ITL p99 ms", lambda r: "%s / %s" % (f(r.get("out_tok_s"), 1), _ms(r, "itl_p99")))),
    ("mixed", ("TTFT p50 s / TTFT p99 s / ITL p99 ms",
               lambda r: "%s / %s / %s" % (_s(r, "ttft_p50"), _s(r, "ttft_p99"), _ms(r, "itl_p99")))),
    ("long1", ("TTFT s / ITL p50 ms", lambda r: "%s / %s" % (_s(r, "ttft_p50"), _ms(r, "itl_p50")))),
    ("long4", ("TTFT p50 s / TTFT p99 s / out tok/s",
               lambda r: "%s / %s / %s" % (_s(r, "ttft_p50"), _s(r, "ttft_p99"), f(r.get("out_tok_s"), 1)))),
    ("agent", ("TTFT p50 s / TTFT p99 s / out tok/s",
               lambda r: "%s / %s / %s" % (_s(r, "ttft_p50"), _s(r, "ttft_p99"), f(r.get("out_tok_s"), 1)))),
])
SCENARIO_DOC = {
    "latency": "one request at a time, 256 output tokens; level = input tokens",
    "sweep": "closed loop, 1024 in / 256 out; level = concurrent clients",
    "mixed": "Poisson arrivals for 120 s, lognormal lengths (input median 1500, output median 256); level = requests / s",
    "long1": "one request, 128 output tokens; level = input tokens",
    "long4": "4 concurrent requests of 32000 input tokens, 128 output tokens",
    "agent": "multi-turn tool-use sessions, 8 turns, shared 4000-token system prefix, tool results of median 1000 "
             "tokens; level = concurrent sessions",
}


LLM_NOTES = [
    "Korat: paged KV (64-token pages, one pool = the VRAM left after the weights and the recurrent state of `slots` "
    "sequences; config column = sequences in flight x longest sequence), decode-first continuous batching (a pass "
    "with decoding sequences carries about 512 prompt tokens, prefill-only passes 2048) that preempts the newest "
    "sequence (recompute) when pages run out, and a prefix cache (KV pages shared by reference plus DeltaNet state "
    "snapshots in pinned RAM). K / V pool: 84,224 tokens at 64 sequences of up to 34,816 tokens, 135,680 at 32. Its "
    "share of cached prompt tokens is from usage.prompt_tokens_details.",
    "vLLM: GPU memory utilization left at its default (its extensible KV cache takes the memory measured free after "
    "warm-up and CUDA graph capture; its docs say a value below 1.0 only takes memory from the KV cache), prefix "
    "caching on (its default), chunked prefill 2048. On ROCm it keeps a 2 GiB margin free (ROCr maps kernel scratch "
    "outside PyTorch's allocator) plus its measured activation peak, which leaves 1.4-1.7 GiB of KV on this card: "
    "40,784 tokens with 64 sequences of up to 34,816 (sweep, mixed, agent), so 9-13 sequences run at once and the "
    "rest queue; 49,152 tokens is the longest context it starts with (latency, long1, long4).",
    "SGLang: --mem-fraction-static 0.90 (0.87 if that fails to start; its own default on this card is about 0.77, "
    "which would leave less for KV), --attention-backend triton (AMD's guidance for Radeon), chunked prefill 2048. It sizes its "
    "recurrent-state pool by --max-running-requests and gives the rest to KV, so it runs 4 requests for the long "
    "scenarios (57,380 KV tokens), 32 for sweep / mixed (54,236) and 16 for agent; with the radix cache on (agent) "
    "it reserves 5 state slots per request, which caps agent serving at 6 running requests. Longer inputs than its KV "
    "pool are rejected.",
    "vLLM's latency, long1 and long4 rows are from a second pass with vLLM alone (`run.log`). In the main pass, "
    "straight after Korat's runs, its first server decoded 35% slower per token (22.6 ms instead of 16.7 ms at 128 "
    "input tokens) for a reason not found; those rows are in `llm/vllm.first-pass.jsonl`. Its other scenarios ran on "
    "its second server, which was not affected (16.7 ms per token with one client).",
]


def sglang_cached(rdir, model, c):
    """(new, cached) prompt tokens over a whole SGLang server run, from its prefill log lines"""
    import re
    if not c:
        return None, None
    p = os.path.join(rdir, "llm", "logs", "sglang.%s.len%d_mem%s_radix%s_seqs%d.log" % (model, c["len"], c["mem"], c["radix"], c["seqs"]))
    if not os.path.exists(p):
        return None, None
    new = cached = 0
    for ln in open(p, errors="replace"):
        m = re.search(r"#new-token: (\d+), #cached-token: (\d+)", ln)
        if m:
            new, cached = new + int(m.group(1)), cached + int(m.group(2))
    return new, cached


def llm_report(rdir, odir):
    recs = load(os.path.join(rdir, "llm", "llm.jsonl"))
    by = collections.OrderedDict()
    for r in recs:
        by.setdefault((r["model"], r["scenario"], r.get("level", "")), {})[r["impl"]] = r
    impls = ["korat", "korat-w8a16", "vllm", "sglang"]
    present = [i for i in impls if any(i in d for d in by.values())]
    V = versions()
    L = ["# LLM serving: Korat vs vLLM vs SGLang", "",
         "- " + V["korat"] + ": `korat-serve serve <model folder>`.", "- " + V["vllm"] + ": `vllm serve`.",
         "- " + V["sglang"] + ": `python -m sglang.launch_server`.", "",
         "OpenAI streaming chat API, greedy, fixed output lengths (ignore_eos). TTFT and inter-token latency (ITL) in "
         "ms unless marked s; throughput = output tokens / s over the whole run. stall = share of inter-token gaps "
         "over max(200 ms, 5x median). `korat` = W8A8 fp8 like the baselines' online fp8 (weights and activations "
         "fp8, lm_head bf16; Korat scales per weight row and per token, vLLM / SGLang per tensor with dynamic "
         "activation scales); `korat-w8a16` = Korat's default (int8 weights, 16-bit activations), run on the "
         "first three scenarios only.", ""] + ["- " + n for n in LLM_NOTES] + ["", "## Summary", ""]
    for model in sorted({k[0] for k in by}):
        for sc, (what, cell) in SUMMARY.items():
            lv = [(k[2], d) for k, d in by.items() if k[0] == model and k[1] == sc]
            if not lv:
                continue
            L += ["**%s / %s** (%s): %s" % (model, sc, SCENARIO_DOC.get(sc, ""), what), "",
                  "| level | " + " | ".join(present) + " |", "|---" * (len(present) + 1) + "|"]
            for lvl, d in lv:
                cells = []
                for i in present:
                    r = d.get(i)
                    cells.append("n/a" if r is None else ("failed" if not r.get("ok") else cell(r)))
                L.append("| %s | %s |" % (lvl, " | ".join(cells)))
            L.append("")
        ag = [(k[2], d) for k, d in by.items() if k[0] == model and k[1] == "agent"]
        if ag:
            L += ["**%s / agent, TTFT by turn** (s, p50 / p99): the history grows every turn" % model, "",
                  "| sessions | impl | turn 1 | turn 4 | turn 8 | prompt tokens from prefix cache |",
                  "|---|---|---|---|---|---|"]
            for lvl, d in ag:
                for i in present:
                    r = d.get(i)
                    if r and r.get("ok"):
                        m = r.get("server_metrics_delta") or {}
                        msum = lambda n: sum(v for k, v in m.items() if k == n or k.startswith(n + "{")) or None
                        q, h = msum("vllm:prefix_cache_queries_total"), msum("vllm:prefix_cache_hits_total")
                        cf = r.get("cached_frac")  # korat: usage.prompt_tokens_details.cached_tokens
                        if i == "sglang" and not q:  # its /metrics hit rate is a gauge: the server log's prefill lines
                            q, h = sglang_cached(rdir, model, r.get("server_cfg"))
                            q = q and q + h
                        hit = ("%.0f%%" % (100.0 * h / q)) if q else ("%.0f%%" % (100.0 * cf)) if cf is not None else (
                            "none" if i.startswith("korat") else "-")
                        if i == "sglang" and q:
                            hit += " (all levels)"
                        L.append("| %s | %s | %s | %s |" % (lvl, i, " | ".join(
                            "%s / %s" % (_s(r, "ttft_p50_turn%d" % t), _s(r, "ttft_p99_turn%d" % t)) for t in (0, 3, 7)),
                            hit))
            L.append("")
    L += ["## Details"]
    cur = None
    for (model, sc, lvl), d in by.items():
        if (model, sc) != cur:
            cur = (model, sc)
            L += ["", "### %s / %s" % (model, sc), "",
                  "| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i in impls:
            r = d.get(i)
            if r is None:
                continue
            if not r.get("ok"):
                L.append("| %s | %s | failed: %s |  |  |  |  |  |  |  |  |" % (lvl, i, (r.get("error") or "")[:120]))
                continue
            L.append("| %s | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                lvl, i, r["n_ok"], r["n"], f(r.get("out_tok_s"), 1), _ms(r, "ttft_p50"), _ms(r, "ttft_p99"),
                _ms(r, "itl_p50"), _ms(r, "itl_p99"), _ms(r, "itl_max"), f(r.get("stall_frac"), 3),
                cfg_str(r.get("server_cfg"))))
    open(os.path.join(odir, "llm.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    rdir = sys.argv[1]
    odir = sys.argv[2] if len(sys.argv) > 2 else rdir
    os.makedirs(odir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "env.start.json")):
        ENV.update(json.load(open(os.path.join(rdir, "env.start.json"))))
    env_report(rdir, odir)
    graph_report(rdir, odir)
    e2e_report(rdir, odir)
    llm_report(rdir, odir)
