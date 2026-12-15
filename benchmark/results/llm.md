# LLM serving: Korat vs vLLM vs SGLang

- Korat 1.0.0 (commit 9dc7c32, release packages: trunk + GPU module "RDNA 4 Korat1.0+HIP7.1.0"): `korat-serve serve <model folder>`.
- vLLM main 2a675107f (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0, Triton 3.8.0+git669b31ac, aiter 0.1.24.post1, flash-attn 2.8.3+rocm10.1.0: `vllm serve`.
- SGLang main c160755a3 (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0: `python -m sglang.launch_server`.

OpenAI streaming chat API, greedy, fixed output lengths (ignore_eos). TTFT and inter-token latency (ITL) in ms unless marked s; throughput = output tokens / s over the whole run. stall = share of inter-token gaps over max(200 ms, 5x median). `korat` = W8A8 fp8 like the baselines' online fp8 (weights and activations fp8, lm_head bf16; Korat scales per weight row and per token, vLLM / SGLang per tensor with dynamic activation scales); `korat-w8a16` = Korat's default (int8 weights, 16-bit activations), run on the first three scenarios only.

- Korat: paged KV (64-token pages, one pool = the VRAM left after the weights and the recurrent state of `slots` sequences; config column = sequences in flight x longest sequence), decode-first continuous batching (a pass with decoding sequences carries about 512 prompt tokens, prefill-only passes 2048) that preempts the newest sequence (recompute) when pages run out, and a prefix cache (KV pages shared by reference plus DeltaNet state snapshots in pinned RAM). K / V pool: 84,224 tokens at 64 sequences of up to 34,816 tokens, 135,680 at 32. Its share of cached prompt tokens is from usage.prompt_tokens_details.
- vLLM: GPU memory utilization left at its default (its extensible KV cache takes the memory measured free after warm-up and CUDA graph capture; its docs say a value below 1.0 only takes memory from the KV cache), prefix caching on (its default), chunked prefill 2048. On ROCm it keeps a 2 GiB margin free (ROCr maps kernel scratch outside PyTorch's allocator) plus its measured activation peak, which leaves 1.4-1.7 GiB of KV on this card: 40,784 tokens with 64 sequences of up to 34,816 (sweep, mixed, agent), so 9-13 sequences run at once and the rest queue; 49,152 tokens is the longest context it starts with (latency, long1, long4).
- SGLang: --mem-fraction-static 0.90 (0.87 if that fails to start; its own default on this card is about 0.77, which would leave less for KV), --attention-backend triton (AMD's guidance for Radeon), chunked prefill 2048. It sizes its recurrent-state pool by --max-running-requests and gives the rest to KV, so it runs 4 requests for the long scenarios (57,380 KV tokens), 32 for sweep / mixed (54,236) and 16 for agent; with the radix cache on (agent) it reserves 5 state slots per request, which caps agent serving at 6 running requests. Longer inputs than its KV pool are rejected.

## Summary

**qwen3.5-9b / latency** (one request at a time, 256 output tokens; level = input tokens): TTFT ms / ITL p50 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| in128 | 41.7 / 16.4 | 41.3 / 16.4 | 43.9 / 16.7 | 48.9 / 23.2 |
| in1024 | 104 / 16.4 | 166 / 16.4 | 114 / 16.7 | 136 / 23.2 |
| in4096 | 370 / 16.6 | 584 / 16.6 | 429 / 16.9 | 552 / 23.4 |
| in16384 | 1502 / 17.2 | 2374 / 17.3 | 1964 / 17.6 | 2616 / 24.2 |
| in32768 | 3314 / 18.1 | 5098 / 18.1 | 4681 / 18.5 | 6801 / 25.2 |

**qwen3.5-9b / sweep** (closed loop, 1024 in / 256 out; level = concurrent clients): out tok/s / ITL p99 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| c1 | 59.6 / 16.7 | 58.7 / 16.7 | 58.5 / 33.5 | 42.4 / 46.3 |
| c4 | 212 / 56.3 | 194 / 81.0 | 203 / 43.8 | 141 / 49.5 |
| c8 | 365 / 72.2 | 339 / 112 | 313 / 87.0 | 266 / 53.0 |
| c16 | 586 / 75.4 | 521 / 115 | 362 / 156 | 433 / 59.7 |
| c32 | 873 / 79.7 | 727 / 118 | 356 / 149 | 642 / 71.2 |
| c64 | 1115 / 87.7 | 890 / 126 | 361 / 148 | 642 / 71.2 |

**qwen3.5-9b / mixed** (Poisson arrivals for 120 s, lognormal lengths (input median 1500, output median 256); level = requests / s): TTFT p50 s / TTFT p99 s / ITL p99 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| r0.5 | 0.21 / 1.78 / 76.6 | 0.33 / 2.95 / 117 | 0.28 / 7.13 / 156 | 0.33 / 3.00 / 122 |
| r1.0 | 0.19 / 1.19 / 77.4 | 0.39 / 1.79 / 119 | 8.86 / 16.3 / 179 | 0.35 / 2.03 / 306 |
| r2.0 | 0.33 / 2.77 / 85.9 | 5.50 / 14.0 / 126 | 59.4 / 121 / 177 | 21.8 / 47.7 / 469 |

**qwen3.5-9b / long1** (one request, 128 output tokens; level = input tokens): TTFT s / ITL p50 ms

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| in32768 | 3.39 / 18.1 | n/a | 4.69 / 18.6 | 6.80 / 25.2 |
| in65536 | 8.15 / 19.8 | n/a | failed | failed |
| in126976 | 21.3 / 23.0 | n/a | failed | failed |

**qwen3.5-9b / long4** (4 concurrent requests of 32000 input tokens, 128 output tokens): TTFT p50 s / TTFT p99 s / out tok/s

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| 4x32k | 8.95 / 14.6 / 50.3 | n/a | 18.3 / 31.8 / 27.8 | 25.8 / 44.8 / 19.9 |

**qwen3.5-9b / agent** (multi-turn tool-use sessions, 8 turns, shared 4000-token system prefix, tool results of median 1000 tokens; level = concurrent sessions): TTFT p50 s / TTFT p99 s / out tok/s

| level | korat | korat-w8a16 | vllm | sglang |
|---|---|---|---|---|
| s4 | 0.24 / 0.74 / 127 | n/a | 1.61 / 11.2 / 85.6 | 0.90 / 1.60 / 82.7 |
| s16 | 0.27 / 4.38 / 300 | n/a | 21.7 / 39.7 / 109 | 17.9 / 32.6 / 113 |
| s32 | 4.04 / 22.0 / 282 | n/a | 48.7 / 102 / 113 | 43.4 / 85.2 / 115 |

**qwen3.5-9b / agent, TTFT by turn** (s, p50 / p99): the history grows every turn

| sessions | impl | turn 1 | turn 4 | turn 8 | prompt tokens from prefix cache |
|---|---|---|---|---|---|
| s4 | korat | 0.38 / 0.76 | 0.38 / 0.53 | 0.25 / 0.39 | 82% |
| s4 | vllm | 0.35 / 0.87 | 1.37 / 1.71 | 4.22 / 11.5 | 20% |
| s4 | sglang | 0.99 / 1.16 | 0.95 / 1.39 | 1.01 / 1.55 | 44% (all levels) |
| s16 | korat | 0.09 / 0.25 | 0.30 / 0.70 | 2.10 / 4.54 | 71% |
| s16 | vllm | 0.30 / 4.06 | 21.7 / 23.7 | 36.8 / 42.7 | 25% |
| s16 | sglang | 4.26 / 12.1 | 18.5 / 22.0 | 29.3 / 32.0 | 44% (all levels) |
| s32 | korat | 0.13 / 0.18 | 1.97 / 10.4 | 18.2 / 22.0 | 47% |
| s32 | vllm | 3.23 / 10.4 | 45.0 / 49.4 | 94.1 / 103 | 27% |
| s32 | sglang | 8.99 / 26.4 | 40.4 / 43.6 | 80.5 / 87.6 | 44% (all levels) |

## Details

### qwen3.5-9b / latency

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| in128 | korat | 3/3 | 60.7 | 41.7 | 42.9 | 16.4 | 32.8 | 32.9 | 0.000 | 1 slots x 34816 |
| in128 | korat-w8a16 | 3/3 | 60.5 | 41.3 | 41.5 | 16.4 | 16.7 | 32.9 | 0.000 | 1 slots x 34816 |
| in128 | vllm | 3/3 | 59.6 | 43.9 | 44.8 | 16.7 | 33.3 | 50.3 | 0.000 | max len 49152, 4 seqs |
| in128 | sglang | 3/3 | 43.0 | 48.9 | 51.1 | 23.2 | 46.3 | 69.6 | 0.000 | ctx 131072, 4 reqs, radix on |
| in1024 | korat | 3/3 | 59.6 | 104 | 107 | 16.4 | 16.7 | 32.9 | 0.000 | 1 slots x 34816 |
| in1024 | korat-w8a16 | 3/3 | 58.7 | 166 | 169 | 16.4 | 16.7 | 32.9 | 0.000 | 1 slots x 34816 |
| in1024 | vllm | 3/3 | 58.4 | 114 | 121 | 16.7 | 33.6 | 50.3 | 0.000 | max len 49152, 4 seqs |
| in1024 | sglang | 3/3 | 42.2 | 136 | 137 | 23.2 | 23.3 | 69.7 | 0.000 | ctx 131072, 4 reqs, radix on |
| in4096 | korat | 3/3 | 55.5 | 370 | 379 | 16.6 | 16.8 | 18.1 | 0.000 | 1 slots x 34816 |
| in4096 | korat-w8a16 | 3/3 | 53.1 | 584 | 593 | 16.6 | 16.8 | 18.1 | 0.000 | 1 slots x 34816 |
| in4096 | vllm | 3/3 | 53.9 | 429 | 430 | 16.9 | 17.3 | 17.3 | 0.000 | max len 49152, 4 seqs |
| in4096 | sglang | 3/3 | 39.2 | 552 | 555 | 23.4 | 23.6 | 70.4 | 0.000 | ctx 131072, 4 reqs, radix on |
| in16384 | korat | 3/3 | 43.4 | 1502 | 1509 | 17.2 | 17.4 | 34.5 | 0.000 | 1 slots x 34816 |
| in16384 | korat-w8a16 | 3/3 | 37.8 | 2374 | 2376 | 17.3 | 34.5 | 34.7 | 0.000 | 1 slots x 34816 |
| in16384 | vllm | 3/3 | 39.6 | 1964 | 1967 | 17.6 | 35.3 | 53.0 | 0.000 | max len 49152, 4 seqs |
| in16384 | sglang | 3/3 | 28.9 | 2616 | 2820 | 24.2 | 35.4 | 72.7 | 0.000 | ctx 131072, 4 reqs, radix on |
| in32768 | korat | 3/3 | 32.3 | 3314 | 3317 | 18.1 | 18.4 | 36.3 | 0.000 | 1 slots x 34816 |
| in32768 | korat-w8a16 | 3/3 | 26.4 | 5098 | 5099 | 18.1 | 36.3 | 36.4 | 0.000 | 1 slots x 34816 |
| in32768 | vllm | 3/3 | 27.2 | 4681 | 4685 | 18.5 | 37.3 | 55.7 | 0.000 | max len 49152, 4 seqs |
| in32768 | sglang | 3/3 | 19.4 | 6801 | 6803 | 25.2 | 50.3 | 75.6 | 0.000 | ctx 131072, 4 reqs, radix on |

### qwen3.5-9b / sweep

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| c1 | korat | 16/16 | 59.6 | 99.4 | 105 | 16.4 | 16.7 | 33.1 | 0.000 | 64 slots x 34816 |
| c1 | korat-w8a16 | 16/16 | 58.7 | 162 | 166 | 16.4 | 16.7 | 33.0 | 0.000 | 64 slots x 34816 |
| c1 | vllm | 16/16 | 58.5 | 114 | 117 | 16.7 | 33.5 | 50.3 | 0.000 | max len 34816, 64 seqs |
| c1 | sglang | 16/16 | 42.4 | 133 | 185 | 23.1 | 46.3 | 69.5 | 0.000 | ctx 131072, 32 reqs, radix off |
| c4 | korat | 16/16 | 212 | 183 | 398 | 17.5 | 56.3 | 72.9 | 0.000 | 64 slots x 34816 |
| c4 | korat-w8a16 | 16/16 | 194 | 281 | 611 | 18.3 | 81.0 | 171 | 0.000 | 64 slots x 34816 |
| c4 | vllm | 16/16 | 203 | 287 | 417 | 18.1 | 43.8 | 156 | 0.000 | max len 34816, 64 seqs |
| c4 | sglang | 16/16 | 141 | 488 | 2395 | 24.7 | 49.5 | 338 | 0.001 | ctx 131072, 32 reqs, radix off |
| c8 | korat | 24/24 | 365 | 212 | 787 | 19.3 | 72.2 | 143 | 0.000 | 64 slots x 34816 |
| c8 | korat-w8a16 | 24/24 | 339 | 332 | 1228 | 19.2 | 112 | 224 | 0.000 | 64 slots x 34816 |
| c8 | vllm | 24/24 | 313 | 420 | 809 | 22.6 | 87.0 | 157 | 0.000 | max len 34816, 64 seqs |
| c8 | sglang | 24/24 | 266 | 742 | 946 | 26.5 | 53.0 | 794 | 0.002 | ctx 131072, 32 reqs, radix off |
| c16 | korat | 48/48 | 586 | 225 | 1580 | 22.2 | 75.4 | 150 | 0.000 | 64 slots x 34816 |
| c16 | korat-w8a16 | 48/48 | 521 | 344 | 2450 | 22.1 | 115 | 229 | 0.001 | 64 slots x 34816 |
| c16 | vllm | 48/48 | 362 | 1227 | 7815 | 24.1 | 156 | 4108 | 0.002 | max len 34816, 64 seqs |
| c16 | sglang | 48/48 | 433 | 1210 | 1885 | 29.8 | 59.7 | 1722 | 0.003 | ctx 131072, 32 reqs, radix off |
| c32 | korat | 96/96 | 873 | 315 | 3258 | 26.3 | 79.7 | 159 | 0.000 | 64 slots x 34816 |
| c32 | korat-w8a16 | 96/96 | 727 | 469 | 4974 | 26.9 | 118 | 236 | 0.002 | 64 slots x 34816 |
| c32 | vllm | 96/96 | 356 | 12851 | 16417 | 24.3 | 149 | 4586 | 0.002 | max len 34816, 64 seqs |
| c32 | sglang | 96/96 | 642 | 2120 | 3732 | 35.4 | 71.2 | 3576 | 0.004 | ctx 131072, 32 reqs, radix off |
| c64 | korat | 192/192 | 1115 | 602 | 6910 | 36.8 | 87.7 | 175 | 0.000 | 64 slots x 34816 |
| c64 | korat-w8a16 | 192/192 | 890 | 869 | 10330 | 37.5 | 126 | 252 | 0.004 | 64 slots x 34816 |
| c64 | vllm | 192/192 | 361 | 35137 | 42171 | 24.3 | 148 | 5765 | 0.002 | max len 34816, 64 seqs |
| c64 | sglang | 192/192 | 642 | 14433 | 16477 | 35.4 | 71.2 | 3577 | 0.004 | ctx 131072, 32 reqs, radix off |

### qwen3.5-9b / mixed

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| r0.5 | korat | 60/60 | 161 | 207 | 1777 | 17.8 | 76.6 | 152 | 0.000 | 32 slots x 34816 |
| r0.5 | korat-w8a16 | 60/60 | 160 | 328 | 2949 | 18.6 | 117 | 230 | 0.000 | 32 slots x 34816 |
| r0.5 | vllm | 60/60 | 161 | 278 | 7127 | 18.7 | 156 | 324 | 0.004 | max len 34816, 64 seqs |
| r0.5 | sglang | 60/60 | 153 | 333 | 3000 | 26.2 | 122 | 5009 | 0.006 | ctx 131072, 32 reqs, radix off |
| r1.0 | korat | 120/120 | 282 | 195 | 1185 | 20.7 | 77.4 | 164 | 0.000 | 32 slots x 34816 |
| r1.0 | korat-w8a16 | 120/120 | 280 | 386 | 1786 | 21.8 | 119 | 247 | 0.003 | 32 slots x 34816 |
| r1.0 | vllm | 120/120 | 257 | 8857 | 16316 | 24.2 | 179 | 2535 | 0.002 | max len 34816, 64 seqs |
| r1.0 | sglang | 120/120 | 271 | 347 | 2032 | 30.1 | 306 | 4222 | 0.013 | ctx 131072, 32 reqs, radix off |
| r2.0 | korat | 240/240 | 540 | 332 | 2767 | 28.4 | 85.9 | 174 | 0.000 | 32 slots x 34816 |
| r2.0 | korat-w8a16 | 240/240 | 498 | 5504 | 13953 | 31.9 | 126 | 359 | 0.005 | 32 slots x 34816 |
| r2.0 | vllm | 240/240 | 281 | 59389 | 121145 | 24.2 | 177 | 2823 | 0.003 | max len 34816, 64 seqs |
| r2.0 | sglang | 240/240 | 389 | 21835 | 47738 | 33.6 | 469 | 2621 | 0.039 | ctx 131072, 32 reqs, radix off |

### qwen3.5-9b / agent

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| s4 | korat | 32/32 | 127 | 242 | 741 | 18.3 | 81.9 | 129 | 0.000 | 32 slots x 34816 |
| s4 | vllm | 32/32 | 85.6 | 1607 | 11223 | 19.2 | 205 | 3177 | 0.013 | max len 34816, 64 seqs |
| s4 | sglang | 32/32 | 82.7 | 897 | 1596 | 25.6 | 68.2 | 2174 | 0.007 | ctx 131072, 16 reqs, radix on |
| s16 | korat | 128/128 | 300 | 270 | 4383 | 25.7 | 95.1 | 258 | 0.000 | 32 slots x 34816 |
| s16 | vllm | 128/128 | 109 | 21675 | 39697 | 22.7 | 202 | 656 | 0.015 | max len 34816, 64 seqs |
| s16 | sglang | 128/128 | 113 | 17863 | 32648 | 27.2 | 796 | 4016 | 0.017 | ctx 131072, 16 reqs, radix on |
| s32 | korat | 256/256 | 282 | 4043 | 22034 | 36.0 | 97.1 | 268 | 0.000 | 32 slots x 34816 |
| s32 | vllm | 256/256 | 113 | 48698 | 102003 | 19.8 | 202 | 1033 | 0.013 | max len 34816, 64 seqs |
| s32 | sglang | 256/256 | 115 | 43367 | 85221 | 27.4 | 702 | 3331 | 0.016 | ctx 131072, 16 reqs, radix on |

### qwen3.5-9b / long1

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| in32768 | korat | 1/1 | 22.5 | 3390 | 3390 | 18.1 | 18.2 | 18.3 | 0.000 | 1 slots x 131328 |
| in32768 | vllm | 1/1 | 18.2 | 4688 | 4688 | 18.6 | 19.0 | 19.0 | 0.000 | max len 49152, 4 seqs |
| in32768 | sglang | 1/1 | 12.8 | 6805 | 6805 | 25.2 | 25.4 | 25.4 | 0.000 | ctx 131072, 4 reqs, radix on |
| in65536 | korat | 1/1 | 12.0 | 8155 | 8155 | 19.8 | 19.9 | 19.9 | 0.000 | 1 slots x 131328 |
| in65536 | vllm | failed: HTTP 400: {"error":{"message":"This model's maximum context length is 49152 tokens. However, your prompt contains at lea |  |  |  |  |  |  |  |  |
| in65536 | sglang | failed: HTTP 400: {"object":"error","message":"Input length (65593 tokens) exceeds the maximum allowed length (57374 tokens). Th |  |  |  |  |  |  |  |  |
| in126976 | korat | 1/1 | 5.3 | 21312 | 21312 | 23.0 | 23.2 | 23.3 | 0.000 | 1 slots x 131328 |
| in126976 | vllm | failed: HTTP 400: {"error":{"message":"This model's maximum context length is 49152 tokens. However, your prompt contains at lea |  |  |  |  |  |  |  |  |
| in126976 | sglang | failed: HTTP 400: {"object":"error","message":"Input length (127080 tokens) exceeds the maximum allowed length (57374 tokens). T |  |  |  |  |  |  |  |  |

### qwen3.5-9b / long4

| level | impl | ok | out tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | ITL max | stall | config |
|---|---|---|---|---|---|---|---|---|---|---|
| 4x32k | korat | 4/4 | 50.3 | 8950 | 14611 | 24.0 | 108 | 110 | 0.000 | 4 slots x 33792 |
| 4x32k | vllm | 4/4 | 27.8 | 18337 | 31836 | 18.5 | 37.0 | 55.5 | 0.000 | max len 49152, 4 seqs |
| 4x32k | sglang | 4/4 | 19.9 | 25830 | 44751 | 25.2 | 50.3 | 75.7 | 0.000 | ctx 131072, 4 reqs, radix on |
