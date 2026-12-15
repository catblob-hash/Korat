# LLM serving: Korat vs vLLM vs SGLang

- Korat 1.0.0 (commit c4663fa, release packages: trunk + GPU module "RDNA 4 Korat1.0+HIP7.1.0"): `korat-serve serve <model folder>`.
- vLLM main 2a675107f (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0, Triton 3.8.0+git669b31ac, aiter 0.1.24.post1, flash-attn 2.8.3+rocm10.1.0: `vllm serve`.
- SGLang main c160755a3 (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0: `python -m sglang.launch_server`.

OpenAI streaming chat API, greedy, fixed output lengths (ignore_eos). TTFT and inter-token latency (ITL) in ms unless marked s; throughput = output tokens / s over the whole run. stall = share of inter-token gaps over max(200 ms, 5x median). `korat` = W8A8 fp8 like the baselines' online fp8 (weights and activations fp8, lm_head bf16; Korat scales per weight row and per token, vLLM / SGLang per tensor with dynamic activation scales); `korat-w8a16` = Korat's default (int8 weights, 16-bit activations), run on the first three scenarios only.

- Korat: paged KV (64-token pages, one pool = the VRAM left after the weights and the recurrent state of `slots` sequences; config column = sequences in flight x longest sequence), decode-first continuous batching (a pass with decoding sequences carries about 512 prompt tokens, prefill-only passes 2048) that preempts the newest sequence (recompute) when pages run out, and a prefix cache (KV pages shared by reference plus DeltaNet state snapshots in pinned RAM). K / V pool: 84,224 tokens at 64 sequences of up to 34,816 tokens, 135,680 at 32. Its share of cached prompt tokens is from usage.prompt_tokens_details.
- vLLM: GPU memory utilization left at its default (its extensible KV cache takes the memory measured free after warm-up and CUDA graph capture; its docs say a value below 1.0 only takes memory from the KV cache), prefix caching on (its default), chunked prefill 2048. On ROCm it keeps a 2 GiB margin free (ROCr maps kernel scratch outside PyTorch's allocator) plus its measured activation peak, which leaves 1.4-1.7 GiB of KV on this card: 40,784 tokens with 64 sequences of up to 34,816 (sweep, mixed, agent), so 9-13 sequences run at once and the rest queue; 49,152 tokens is the longest context it starts with (latency, long1, long4).
- SGLang: --mem-fraction-static 0.90 (0.87 if that fails to start; its own default on this card is about 0.77, which would leave less for KV), --attention-backend triton (AMD's guidance for Radeon), chunked prefill 2048. It sizes its recurrent-state pool by --max-running-requests and gives the rest to KV, so it runs 4 requests for the long scenarios (57,380 KV tokens), 32 for sweep / mixed (54,236) and 16 for agent; with the radix cache on (agent) it reserves 5 state slots per request, which caps agent serving at 6 running requests. Longer inputs than its KV pool are rejected.
- vLLM's latency, long1 and long4 rows are from a second pass with vLLM alone (`run.log`). In the main pass, straight after Korat's runs, its first server decoded 35% slower per token (22.6 ms instead of 16.7 ms at 128 input tokens) for a reason not found; those rows are in `llm/vllm.first-pass.jsonl`. Its other scenarios ran on its second server, which was not affected (16.7 ms per token with one client).

## Summary

**qwen3.5-9b / latency** (one request at a time, 256 output tokens; level = input tokens): TTFT ms / ITL p50 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| in128 | 41.3 / 16.3 | 41.5 / 16.3 | 44.8 / 16.6 | 49.2 / 23.2 |
| in1024 | 104 / 16.4 | 167 / 16.4 | 113 / 16.7 | 136 / 23.3 |
| in4096 | 371 / 16.5 | 583 / 16.5 | 429 / 16.9 | 552 / 23.5 |
| in16384 | 1511 / 17.2 | 2377 / 17.2 | 1961 / 17.6 | 2619 / 24.2 |
| in32768 | 3312 / 18.0 | 5101 / 18.0 | 4680 / 18.5 | 6802 / 25.2 |

**qwen3.5-9b / sweep** (closed loop, 1024 in / 256 out; level = concurrent clients): out tok/s / ITL p99 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| c1 | 59.8 / 16.6 | 58.9 / 16.6 | 58.5 / 33.5 | 42.6 / 46.1 |
| c4 | 212 / 56.2 | 194 / 80.3 | 203 / 36.8 | 151 / 49.5 |
| c8 | 366 / 72.2 | 339 / 112 | 313 / 112 | 266 / 53.1 |
| c16 | 585 / 75.4 | 521 / 114 | 340 / 147 | 433 / 59.5 |
| c32 | 872 / 79.7 | 728 / 118 | 355 / 149 | 642 / 71.1 |
| c64 | 1110 / 87.3 | 894 / 125 | 364 / 147 | 642 / 71.2 |

**qwen3.5-9b / mixed** (Poisson arrivals for 120 s, lognormal lengths (input median 1500, output median 256); level = requests / s): TTFT p50 s / TTFT p99 s / ITL p99 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| r0.5 | 0.20 / 1.76 / 76.3 | 0.33 / 2.94 / 116 | 0.28 / 7.12 / 165 | 0.32 / 3.02 / 125 |
| r1.0 | 0.19 / 1.19 / 77.5 | 0.38 / 1.78 / 118 | 8.73 / 16.2 / 180 | 0.32 / 1.60 / 309 |
| r2.0 | 0.34 / 2.77 / 86.0 | 5.39 / 13.8 / 127 | 59.2 / 121 / 176 | 21.8 / 47.8 / 469 |

**qwen3.5-9b / long1** (one request, 128 output tokens; level = input tokens): TTFT s / ITL p50 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| in32768 | 3.40 / 18.0 | n/a | 4.69 / 18.6 | 6.80 / 25.2 |
| in65536 | 8.16 / 19.7 | n/a | failed | failed |
| in126976 | 21.3 / 22.9 | n/a | failed | failed |

**qwen3.5-9b / long4** (4 concurrent requests of 32000 input tokens, 128 output tokens): TTFT p50 s / TTFT p99 s / out tok/s

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| 4x32k | 8.95 / 14.6 / 50.4 | n/a | 18.3 / 31.8 / 27.8 | 25.8 / 44.8 / 19.9 |

**qwen3.5-9b / agent** (multi-turn tool-use sessions, 8 turns, shared 4000-token system prefix, tool results of median 1000 tokens; level = concurrent sessions): TTFT p50 s / TTFT p99 s / out tok/s

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| s4 | 0.26 / 0.74 / 128 | n/a | 1.61 / 11.2 / 82.9 | 0.88 / 1.52 / 82.7 |
| s16 | 0.30 / 3.15 / 300 | n/a | 21.6 / 39.7 / 109 | 17.7 / 30.9 / 114 |
| s32 | 4.51 / 22.3 / 282 | n/a | 48.6 / 105 / 111 | 43.5 / 85.4 / 114 |

**qwen3.5-9b / agent, TTFT by turn** (s, p50 / p99): the history grows every turn

| sessions | impl | turn 1 | turn 4 | turn 8 | prompt tokens from prefix cache |
|---|---|---|---|---|---|
| s4 | korat | 0.38 / 0.76 | 0.39 / 0.56 | 0.25 / 0.40 | 82% |
| s4 | vllm | 0.35 / 0.87 | 1.36 / 1.71 | 5.60 / 11.6 | 19% |
| s4 | sglang | 0.89 / 1.09 | 0.55 / 1.06 | 1.00 / 1.54 | 44% (all levels) |
| s16 | korat | 0.08 / 0.24 | 0.26 / 0.75 | 1.49 / 3.38 | 71% |
| s16 | vllm | 0.30 / 4.04 | 21.6 / 23.6 | 36.8 / 42.7 | 25% |
| s16 | sglang | 4.30 / 12.3 | 18.4 / 21.8 | 27.0 / 31.1 | 44% (all levels) |
| s32 | korat | 0.12 / 0.18 | 2.04 / 10.6 | 18.0 / 22.8 | 47% |
| s32 | vllm | 3.23 / 10.3 | 44.9 / 49.3 | 99.8 / 105 | 27% |
| s32 | sglang | 9.08 / 26.6 | 40.5 / 44.0 | 79.8 / 86.0 | 44% (all levels) |

## Details

### qwen3.5-9b / latency

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| in128 | korat | 3/3 | 60.9 | 41.3 | 42.2 | 16.3 | 32.7 | 32.8 | 0.000 | 1 slots x 34816 |
| in128 | korat-w8a16 | 3/3 | 60.9 | 41.5 | 41.8 | 16.3 | 16.6 | 32.7 | 0.000 | 1 slots x 34816 |
| in128 | vllm | 3/3 | 59.8 | 44.8 | 45.1 | 16.6 | 33.3 | 49.9 | 0.000 | max len 49152, 4 seqs |
| in128 | sglang | 3/3 | 42.9 | 49.2 | 49.9 | 23.2 | 46.4 | 69.7 | 0.000 | ctx 131072, 4 reqs, radix on |
| in1024 | korat | 3/3 | 59.8 | 104 | 106 | 16.4 | 16.6 | 33.0 | 0.000 | 1 slots x 34816 |
| in1024 | korat-w8a16 | 3/3 | 59.1 | 167 | 168 | 16.4 | 16.6 | 32.7 | 0.000 | 1 slots x 34816 |
| in1024 | vllm | 3/3 | 58.6 | 113 | 120 | 16.7 | 33.4 | 50.1 | 0.000 | max len 49152, 4 seqs |
| in1024 | sglang | 3/3 | 42.2 | 136 | 137 | 23.3 | 23.4 | 69.8 | 0.000 | ctx 131072, 4 reqs, radix on |
| in4096 | korat | 3/3 | 55.7 | 371 | 388 | 16.5 | 16.8 | 17.8 | 0.000 | 1 slots x 34816 |
| in4096 | korat-w8a16 | 3/3 | 53.3 | 583 | 600 | 16.5 | 16.7 | 17.9 | 0.000 | 1 slots x 34816 |
| in4096 | vllm | 3/3 | 54.0 | 429 | 430 | 16.9 | 17.3 | 17.3 | 0.000 | max len 49152, 4 seqs |
| in4096 | sglang | 3/3 | 39.2 | 552 | 555 | 23.5 | 23.6 | 70.3 | 0.000 | ctx 131072, 4 reqs, radix on |
| in16384 | korat | 3/3 | 43.4 | 1511 | 1513 | 17.2 | 17.4 | 34.4 | 0.000 | 1 slots x 34816 |
| in16384 | korat-w8a16 | 3/3 | 37.9 | 2377 | 2383 | 17.2 | 34.3 | 34.4 | 0.000 | 1 slots x 34816 |
| in16384 | vllm | 3/3 | 39.7 | 1961 | 1964 | 17.6 | 35.4 | 53.0 | 0.000 | max len 49152, 4 seqs |
| in16384 | sglang | 3/3 | 28.9 | 2619 | 2820 | 24.2 | 35.4 | 72.8 | 0.000 | ctx 131072, 4 reqs, radix on |
| in32768 | korat | 3/3 | 32.4 | 3312 | 3321 | 18.0 | 18.3 | 36.1 | 0.000 | 1 slots x 34816 |
| in32768 | korat-w8a16 | 3/3 | 26.4 | 5101 | 5103 | 18.0 | 36.0 | 36.2 | 0.000 | 1 slots x 34816 |
| in32768 | vllm | 3/3 | 27.2 | 4680 | 4680 | 18.5 | 37.3 | 55.8 | 0.000 | max len 49152, 4 seqs |
| in32768 | sglang | 3/3 | 19.3 | 6802 | 6806 | 25.2 | 50.3 | 75.6 | 0.000 | ctx 131072, 4 reqs, radix on |

### qwen3.5-9b / sweep

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| c1 | korat | 16/16 | 59.8 | 99.4 | 105 | 16.4 | 16.6 | 32.9 | 0.000 | 64 slots x 34816 |
| c1 | korat-w8a16 | 16/16 | 58.9 | 162 | 166 | 16.4 | 16.6 | 33.0 | 0.000 | 64 slots x 34816 |
| c1 | vllm | 16/16 | 58.5 | 114 | 116 | 16.7 | 33.5 | 50.3 | 0.000 | max len 34816, 64 seqs |
| c1 | sglang | 16/16 | 42.6 | 133 | 138 | 23.0 | 46.1 | 69.2 | 0.000 | ctx 131072, 32 reqs, radix off |
| c4 | korat | 16/16 | 212 | 184 | 406 | 17.5 | 56.2 | 73.3 | 0.000 | 64 slots x 34816 |
| c4 | korat-w8a16 | 16/16 | 194 | 280 | 616 | 18.3 | 80.3 | 170 | 0.000 | 64 slots x 34816 |
| c4 | vllm | 16/16 | 203 | 287 | 417 | 18.1 | 36.8 | 156 | 0.000 | max len 34816, 64 seqs |
| c4 | sglang | 16/16 | 151 | 444 | 489 | 24.7 | 49.5 | 339 | 0.001 | ctx 131072, 32 reqs, radix off |
| c8 | korat | 24/24 | 366 | 212 | 782 | 19.2 | 72.2 | 144 | 0.000 | 64 slots x 34816 |
| c8 | korat-w8a16 | 24/24 | 339 | 331 | 1225 | 19.2 | 112 | 223 | 0.001 | 64 slots x 34816 |
| c8 | vllm | 24/24 | 313 | 419 | 808 | 22.6 | 112 | 199 | 0.000 | max len 34816, 64 seqs |
| c8 | sglang | 24/24 | 266 | 744 | 945 | 26.5 | 53.1 | 796 | 0.002 | ctx 131072, 32 reqs, radix off |
| c16 | korat | 48/48 | 585 | 225 | 1582 | 22.2 | 75.4 | 136 | 0.000 | 64 slots x 34816 |
| c16 | korat-w8a16 | 48/48 | 521 | 342 | 2443 | 22.1 | 114 | 228 | 0.001 | 64 slots x 34816 |
| c16 | vllm | 48/48 | 340 | 1564 | 7512 | 24.2 | 147 | 4464 | 0.002 | max len 34816, 64 seqs |
| c16 | sglang | 48/48 | 433 | 1207 | 1878 | 29.7 | 59.5 | 1723 | 0.003 | ctx 131072, 32 reqs, radix off |
| c32 | korat | 96/96 | 872 | 315 | 3244 | 26.4 | 79.7 | 159 | 0.000 | 64 slots x 34816 |
| c32 | korat-w8a16 | 96/96 | 728 | 468 | 4953 | 26.9 | 118 | 236 | 0.001 | 64 slots x 34816 |
| c32 | vllm | 96/96 | 355 | 12748 | 19090 | 24.3 | 149 | 4135 | 0.002 | max len 34816, 64 seqs |
| c32 | sglang | 96/96 | 642 | 2123 | 3735 | 35.4 | 71.1 | 3580 | 0.004 | ctx 131072, 32 reqs, radix off |
| c64 | korat | 192/192 | 1110 | 598 | 6894 | 37.3 | 87.3 | 175 | 0.000 | 64 slots x 34816 |
| c64 | korat-w8a16 | 192/192 | 894 | 864 | 10278 | 37.4 | 125 | 250 | 0.004 | 64 slots x 34816 |
| c64 | vllm | 192/192 | 364 | 34836 | 38951 | 24.3 | 147 | 5790 | 0.002 | max len 34816, 64 seqs |
| c64 | sglang | 192/192 | 642 | 14431 | 16469 | 35.4 | 71.2 | 3581 | 0.004 | ctx 131072, 32 reqs, radix off |

### qwen3.5-9b / mixed

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| r0.5 | korat | 60/60 | 161 | 203 | 1765 | 17.7 | 76.3 | 144 | 0.000 | 32 slots x 34816 |
| r0.5 | korat-w8a16 | 60/60 | 160 | 329 | 2939 | 18.6 | 116 | 226 | 0.000 | 32 slots x 34816 |
| r0.5 | vllm | 60/60 | 161 | 282 | 7121 | 18.9 | 165 | 397 | 0.004 | max len 34816, 64 seqs |
| r0.5 | sglang | 60/60 | 153 | 320 | 3018 | 26.2 | 125 | 4975 | 0.006 | ctx 131072, 32 reqs, radix off |
| r1.0 | korat | 120/120 | 282 | 194 | 1188 | 20.7 | 77.5 | 157 | 0.000 | 32 slots x 34816 |
| r1.0 | korat-w8a16 | 120/120 | 280 | 377 | 1776 | 21.8 | 118 | 244 | 0.003 | 32 slots x 34816 |
| r1.0 | vllm | 120/120 | 258 | 8729 | 16194 | 24.2 | 180 | 2532 | 0.003 | max len 34816, 64 seqs |
| r1.0 | sglang | 120/120 | 271 | 317 | 1602 | 30.0 | 309 | 2080 | 0.014 | ctx 131072, 32 reqs, radix off |
| r2.0 | korat | 240/240 | 541 | 339 | 2769 | 28.4 | 86.0 | 174 | 0.000 | 32 slots x 34816 |
| r2.0 | korat-w8a16 | 240/240 | 499 | 5388 | 13762 | 31.9 | 127 | 358 | 0.006 | 32 slots x 34816 |
| r2.0 | vllm | 240/240 | 281 | 59204 | 120786 | 24.2 | 176 | 2864 | 0.003 | max len 34816, 64 seqs |
| r2.0 | sglang | 240/240 | 389 | 21850 | 47775 | 33.6 | 469 | 2623 | 0.038 | ctx 131072, 32 reqs, radix off |

### qwen3.5-9b / agent

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| s4 | korat | 32/32 | 128 | 263 | 741 | 18.3 | 82.1 | 94.8 | 0.000 | 32 slots x 34816 |
| s4 | vllm | 32/32 | 82.9 | 1605 | 11214 | 19.2 | 209 | 3179 | 0.014 | max len 34816, 64 seqs |
| s4 | sglang | 32/32 | 82.7 | 876 | 1520 | 25.8 | 69.6 | 2174 | 0.007 | ctx 131072, 16 reqs, radix on |
| s16 | korat | 128/128 | 300 | 304 | 3152 | 25.6 | 96.2 | 229 | 0.000 | 32 slots x 34816 |
| s16 | vllm | 128/128 | 109 | 21626 | 39712 | 22.7 | 202 | 654 | 0.015 | max len 34816, 64 seqs |
| s16 | sglang | 128/128 | 114 | 17734 | 30921 | 27.5 | 798 | 4023 | 0.017 | ctx 131072, 16 reqs, radix on |
| s32 | korat | 256/256 | 282 | 4507 | 22316 | 35.3 | 97.0 | 273 | 0.001 | 32 slots x 34816 |
| s32 | vllm | 256/256 | 111 | 48647 | 104734 | 19.8 | 202 | 1031 | 0.013 | max len 34816, 64 seqs |
| s32 | sglang | 256/256 | 114 | 43531 | 85376 | 27.6 | 681 | 4207 | 0.016 | ctx 131072, 16 reqs, radix on |

### qwen3.5-9b / long1

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| in32768 | korat | 1/1 | 22.5 | 3402 | 3402 | 18.0 | 18.2 | 18.2 | 0.000 | 1 slots x 131328 |
| in32768 | vllm | 1/1 | 18.2 | 4691 | 4691 | 18.6 | 18.9 | 18.9 | 0.000 | max len 49152, 4 seqs |
| in32768 | sglang | 1/1 | 12.8 | 6804 | 6804 | 25.2 | 25.4 | 25.5 | 0.000 | ctx 131072, 4 reqs, radix on |
| in65536 | korat | 1/1 | 12.0 | 8162 | 8162 | 19.7 | 19.9 | 19.9 | 0.000 | 1 slots x 131328 |
| in65536 | vllm | failed: HTTP 400: {"error":{"message":"This model's maximum context length is 49152 tokens. However, your prompt contains at lea |  |  |  |  |  |  |  |  |
| in65536 | sglang | failed: HTTP 400: {"object":"error","message":"Input length (65593 tokens) exceeds the maximum allowed length (57374 tokens). Th |  |  |  |  |  |  |  |  |
| in126976 | korat | 1/1 | 5.3 | 21291 | 21291 | 22.9 | 23.2 | 23.2 | 0.000 | 1 slots x 131328 |
| in126976 | vllm | failed: HTTP 400: {"error":{"message":"This model's maximum context length is 49152 tokens. However, your prompt contains at lea |  |  |  |  |  |  |  |  |
| in126976 | sglang | failed: HTTP 400: {"object":"error","message":"Input length (127080 tokens) exceeds the maximum allowed length (57374 tokens). T |  |  |  |  |  |  |  |  |

### qwen3.5-9b / long4

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| 4x32k | korat | 4/4 | 50.4 | 8950 | 14591 | 24.0 | 107 | 111 | 0.000 | 4 slots x 33792 |
| 4x32k | vllm | 4/4 | 27.8 | 18340 | 31822 | 18.5 | 37.0 | 55.7 | 0.000 | max len 49152, 4 seqs |
| 4x32k | sglang | 4/4 | 19.9 | 25827 | 44763 | 25.2 | 50.4 | 75.9 | 0.000 | ctx 131072, 4 reqs, radix on |
