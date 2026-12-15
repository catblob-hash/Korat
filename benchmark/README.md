# Benchmark

Korat 1.0.0 compared with the newest AMD Linux stack on one consumer GPU (Radeon RX 9070 XT, 16 GB), at three
levels: whole image / video jobs, LLM serving, and single compute graphs.

| level | Korat | compared with |
|---|---|---|
| end to end (image, video) | `korat-serve serve <model>` | ComfyUI master |
| LLM serving | `korat-serve serve <model folder>` | vLLM main and SGLang main, both built from source for gfx1201 |
| per compute graph | the engine's kernels | ROCm 10.2 (PyTorch 2.15: hipBLASLt, MIOpen, AOTriton), plus the kernels ComfyUI, vLLM and SGLang ship for this GPU |

Measured on 2026-12-14 with Korat 1.0.0's release packages (commit 9dc7c32), ComfyUI master `893424f`, vLLM main
`2a67510` and SGLang main `c160755` (both built from source for gfx1201), PyTorch 2.15 on ROCm 10.2. Every number
below comes from [`results/`](results/); the index at the end lists what is where.

## Results

### End to end: Korat vs ComfyUI

Seconds on the client's clock. *Start* is the time from server launch to the first finished image, with the model
files not in the page cache. *Warm* is the median of three more requests, each with a new prompt and seed.

| case | ComfyUI start | Korat start | ComfyUI warm | Korat warm | warm speedup |
|---|---|---|---|---|---|
| Qwen-Image 2.1, int8, 1024², 25 steps | 23.1 | 12.9 | 13.2 | 9.89 | 1.34x |
| MOSS-Image, int4, 1024², 25 steps, CFG 2.5 | 32.3 | 15.0 | 23.4 | 10.9 | 2.15x |
| Krea 2 Turbo, int8, 1024², 8 steps | 17.6 | 8.16 | 9.14 | 5.48 | 1.67x |
| MiniMax H3 image, int8, 1024², 6 steps | 28.1 | 9.33 | 13.9 | 3.99 | 3.48x |
| MiniMax H3 video + audio, int8, 832x480, 124 frames | 87.7 | 65.0 | 79.0 | 59.7 | 1.32x |
| Ideogram 4.6, int8, 1024², 12 steps | 16.6 | 11.7 | 7.80 | 9.19 | **0.85x** |

Over the 14 cases both sides run (every image and video family in int8, int4, bf16 and GGUF), Korat's warm
speedup has a geometric mean of 1.62x (range 0.85x to 3.48x) and its start-to-first-image speedup 1.82x
(1.35x to 3.01x). ComfyUI cannot load the H3 GGUF file. Kandinsky ImageSR has no ComfyUI implementation, so those
cases are Korat only.

Ideogram 4.6 is the one loss. Its DiT uses 256-wide attention heads, and Korat runs those with a plain kernel at
0.42x the speed of PyTorch's AOTriton SDPA. That costs about 2.3 s per job, while its int8 GEMMs are 1.16x to 1.33x
faster than the best baseline. The kernel for 128-wide heads (every other DiT here) is 1.07x to 1.31x faster than
the best baseline (aiter / FlyDSL).

### LLM serving: Qwen3.5-9B, fp8 weights and activations on all three

| scenario | Korat | vLLM | SGLang |
|---|---|---|---|
| one request, 1k input: time to first token / per output token | 104 ms / 16.4 ms | 114 ms / 16.7 ms | 136 ms / 23.2 ms |
| one request, 32k input: time to first token | 3.31 s | 4.68 s | 6.80 s |
| 64 concurrent clients (1k in, 256 out): output tokens/s | 1115 | 361 | 642 |
| Poisson load, 2 requests/s: TTFT p50 / p99 | 0.33 s / 2.77 s | 59.4 s / 121 s | 21.8 s / 47.7 s |
| 16 concurrent agent sessions, 8 turns: TTFT p50 / output tokens/s | 0.27 s / 300 | 21.7 s / 109 | 17.9 s / 113 |
| one request, 127k input | 21.3 s TTFT | rejected | rejected |

Decode on a single sequence is on par with vLLM. The gaps under load come from memory and scheduling. On this
card, vLLM main keeps 2 GiB free on ROCm plus its activation peak, which leaves it 40,784 KV tokens, so it runs 9 to
13 sequences at once. SGLang reserves recurrent-state slots per request. Korat's paged pool holds 84,224 tokens for
64 sequences, and it schedules decode first. All three run with chunked prefill of 2048 and prefix caching. The
longest context vLLM starts with here is 49,152 tokens, and SGLang's is 57,374.

### Per compute graph: Korat's kernels vs the fastest baseline

The baseline for each case is the fastest of PyTorch / hipBLASLt (with and without TunableOp), MIOpen, AOTriton,
comfy_kitchen, and vLLM's and SGLang's kernels (aiter, FlyDSL, flash-attn, Triton; MoE also tuned on this GPU),
at the same shapes and data types.

| kind | cases | geomean | min | max |
|---|---|---|---|---|
| GEMM (DiT linears, LLM prefill) | 200 | 1.13x | 0.90x | 1.43x |
| GEMV / small-batch GEMM (LLM decode) | 444 | 1.51x | 0.80x | 2.76x |
| DiT and LLM-prefill attention | 21 | 1.10x | 0.42x | 1.45x |
| decode attention | 18 | 1.01x | 0.99x | 1.07x |
| GatedDeltaNet | 18 | 1.12x | 0.42x | 1.93x |
| MoE experts | 15 | 1.01x | 0.71x | 1.19x |
| VAE 3x3 convolution | 8 | 2.56x | 1.58x | 4.76x |

Korat's weakest cases are:

- 256-wide DiT attention (above).
- GatedDeltaNet decode at batch 1: 0.42x to 0.54x of vLLM's fused layer.
- MoE at one token: 0.71x to 0.78x of vLLM's fused_moe.
- Some batched GEMVs at M = 64: 0.80x to 0.84x.

Harness changes since this run (2026-12-15; the tables above are not re-run yet):

- GatedDeltaNet: vLLM's kernels treat state slot 0 as a null block and skip it. `strong_gdn.py` and `rocm_graph.py`
  passed slots 0 .. B - 1, so vLLM's batch-1 decode did no conv or state work, and its larger batches skipped one
  sequence. They now pass slots 1 .. B. The batch-1 loss above came from this.
- MoE: both sides routed every call to the same experts, so those weights stayed in the 64 MB cache, which favours
  a kernel that does not stream past the cache. Calls now rotate the routing over permutations of the experts until
  the routed weights pass 256 MiB (`KORAT_MOE_WSETS=N` sets the count; 1 = the old warm case). The one-token loss
  above came from this.
- MoE cases now also have quantised activations (`xt` in `graph/cases.py`): int8 W8A8 against vLLM's `int8_w8a8`
  (per-token activation and per-channel weight scales, as Korat's), fp8 against `fp8_w8a8`. vLLM's fp8 path always
  quantises activations, so its fp8 W8A16 rows are W8A8. Korat's int4 experts with 8 / 4-bit activations have no
  vLLM counterpart here.

### Index

| file | what |
|---|---|
| [`results/env.md`](results/env.md) | machine, GPU settings, every implementation's version and commit pin; raw: `env.start.json`, `env.end.json` |
| [`results/e2e.md`](results/e2e.md) | every image / video case: start, cold, warm, peak VRAM, failures, precision notes |
| [`results/e2e/outputs.jpg`](results/e2e/outputs.jpg) | the first output of every case, ComfyUI and Korat side by side |
| `results/e2e/` | `e2e.jsonl` (every run), `logs/` (server logs) |
| [`results/llm.md`](results/llm.md) | every scenario and level (latency, sweep, mixed, long1, long4, agent), with server configurations |
| `results/llm/` | `llm.jsonl` (aggregates), `raw/*.jsonl.gz` (every request), `logs/` (server logs) |
| [`results/graph.md`](results/graph.md) | all 724 cases with the baseline implementation that won; `graph.csv` |
| `results/graph/` | `cases.json` (shapes), one `.jsonl` per implementation (every result and error), `.err` logs |
| [`results/run.log`](results/run.log) | the run's timeline, including the parts re-run and why |

### Coverage

- End to end covers every image and video family that ComfyUI also runs (Qwen-Image 2.1, MOSS-Image, Krea 2,
  Ideogram 4.6, MiniMax H3 image and video), in each checkpoint format available for it, plus Kandinsky ImageSR
  (Korat only). Vidu S3 is not in this round.
- LLM serving covers Qwen3.5-9B, the one supported model that all three run on this card at 8 bits. The 27B and
  35B-A3B checkpoints do not fit 16 GB at 8 bits, and offloading them in vLLM / SGLang needs more pinned host memory
  than a 32 GB machine can spare.
- Per graph covers the shapes of every DiT above and of the LLMs Korat serves (Qwen3.5-9B, Qwen3.8-27B,
  Qwen4-35B-A3B), at the precisions those models run.

## Equal conditions

- **Same machine and state.** One GPU job at a time under a lock (`gpu.sh`), nothing else loading the GPU or CPU, the
  driver's default clocks and power cap (no pinning, recorded before and after in `results/env.*.json`).
- **Released builds, default flags.** Korat runs from its 1.0.0 release packages, installed the way the app
  installs them (`env/setup_korat.sh`). ComfyUI, vLLM and SGLang run at pinned commits of their main branches on
  ROCm 10.2 wheels (`env/common.sh`) with their default options. A flag is set only where the model or card needs
  it, or where it gives a baseline more than its default (for example SGLang's memory fraction). Every flag is
  listed in the results.
- **Same work.** Same model files, prompts, image size, steps, CFG, sampler, seed; same input shapes and data types
  per graph; same requests and output lengths for LLMs.
- **Same precision.** Korat's precision is set per stage to what the other side runs (for example the int8 convrot
  DiTs as W8A8, a 4-bit file as W4A4, GGUF dequantised to 16-bit activations, LLM weights and activations fp8). Where
  one side cannot match, the table says so (in this run the 1.0.0 release's MoE experts had no 8-bit activation path;
  later builds have one).
- **Same timing.** End to end: a fresh server per case with the model files dropped from the page cache, wall clock
  at the client, the first request and the median of three more. Per graph: the same method on every side
  (inputs rotated over more than 256 MiB, HIP graphs, 7 batches of at least 25 ms, median), each implementation
  right after the other on the same chunk of cases. LLM: one client (`llm/client.py`) for all three servers.
- **Best baseline.** Per graph, the baseline is the fastest of every implementation tried (default and tuned
  configurations), not one chosen library.

## Reproduce

On the GPU machine (Ubuntu, ROCm-capable amdgpu driver, `uv`), with the model files listed in `e2e/cases.py` and
`llm/run.py`:

```sh
env/setup_rocm.sh && env/setup_comfyui.sh && env/setup_vllm.sh && env/setup_sglang.sh
env/setup_korat.sh 1.0.0          # Korat's release packages from the release index
env/setup_models.sh
graph/build.sh                    # the per-graph harness, against the same commit's engine tree
./run_all.sh results              # e2e, llm, graph; then:
python3 report.py results
```

`PYPI_INDEX` points the setups at a PyPI mirror where pypi.org is slow (the same files; uv checks hashes).

## Layout

- `env/`: setup of every implementation under `$BENCH_ROOT` (default `~/bench`), version pins (`common.sh`), the
  conditions recorder (`versions.sh`), SGLang's launch notes.
- `e2e/`: the cases (ComfyUI workflows and Korat requests for the same jobs), the runner, `run_all.sh`.
- `llm/`: streaming load generator (`client.py`), serving scenarios (`run.py`), `run_all.sh`.
- `graph/`: per-graph cases (`cases.py`: shapes of the models Korat serves), the Korat harness
  (`korat_graph.cpp`), the PyTorch / ComfyUI / vLLM / SGLang harnesses, `run_all.sh`.
- `report.py`: builds the tables in `results/`.
- `gpu.sh`: the GPU lock every job takes.
