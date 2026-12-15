# datapath: branching by data path

This layer handles how bytes move between storage, RAM and VRAM: NVMe → RAM, H2D, D2H, D2D. It holds the branching logic for "where the bytes are and which path they take". It does not keep a table of link parameters: each constant (number of read threads, request size, PCIe fixed cost per copy, ...) sits next to the branch that uses it, with a comment that names the measured source (pcie-and-nvme and dram-stream-rates in kforge hwdb `boards/7550-148c-2435.yaml`).

This layer touches the GPU only through HIP runtime calls (copies, events, streams) and the codecs' decode kernels. It does not touch how operators compute. Numerically lossless compression (encode, decode) lives here; fused operators that decode and then keep computing belong to `arch/`. It is the data path half of the runtime layer (the other half is operator scheduling, `runtime/sched/`). It uses the streams and VRAM allocation of `runtime/runtime.h` and the per-GPU LDS size from `device/`.

| File | Contents |
| --- | --- |
| `copy.{h,cpp}` | Small synchronous copies on the main stream: `h2d`, `d2h`, `upload<T>`, `download<T>` (indices, tables, results) |
| `pinned.{h,cpp}` | Pinned memory: `mmap` + `hipHostRegister` (allocation about 4x faster than `hipHostMalloc`, release about 40x faster), transparent huge pages when there are enough free 2 MB blocks (see below), background preallocation `PinnedPrealloc`, `PinnedBuf` / `PinnedStage` (staging: only grows while in use; after 30 s idle it is given back to the system when RAM is tight; it is a `HostClient`) |
| `offload.{h,cpp}` | `Offload`: device buffers moved out when VRAM is short (K / V of old Vidu blocks): first into pinned memory, into the spill file when RAM is tight, read through `Offload::Read`; it is a `HostClient` |
| `spill.{h,cpp}` | `SpillFile`: the spill file (an anonymous file on NVMe, O_DIRECT, parallel 4 MB reads). `WeightStream` writes it in its own layout; `Offload` allocates it by extents |
| `uploader.{h,cpp}` | NVMe → pinned staging → VRAM |
| `io.{h,cpp}` | `IoPool`: background threads for blocking IO (NVMe reads of MoE experts, n-gram table rows, the spill file), first in, first out; `read_full`, `RangeReads` (reads a batch of file byte ranges in parallel into one buffer: the compressed blocks of the n-gram table) |
| `hostmem.{h,cpp}` | The RAM scheduler `HostMem`: one per process; divides RAM among the reclaimable pinned memory users (`HostClient`) according to the system's MemAvailable |
| `rates.{h,cpp}` | Measured link rates (NVMe, H2D), used by the value estimates of each layer |
| `stream.{h,cpp}` | `WeightStream`: weight units that take turns in VRAM (DiT blocks, LLM dense layers, text encoder layers, Vidu units) |
| `stack.{h,cpp}` | `UnitStack`: placement of one model's unit stack (which units are resident and which are streamed, one policy) and loading (each unit goes straight into its place: VRAM / RAM mirror / metadata only, read from the model file), then hands off to `WeightStream`. The model only provides a `UnitSource` (unit sizes, where the weights are, how to load and reread them) |
| `vram.{h,cpp}` | `VramGov`: VRAM scheduling among several models in one process (drop caches first, then demote other models' units to RAM, park / unload encoders, and only last unload models; the placement of loaded models follows each job's working memory) |
| `slots.{h,cpp}` | `SlotPool`: a RAM tier made of equal-size pinned slots (state snapshots of the LLM prefix cache); grows and shrinks with system RAM through `HostMem` |
| `moe/cache.{h,cpp}` | MoE scheduling `ExpertCache` (two-level cache, shared by the LLM engine and the DeepSeek-V4.1 engine) |
| `codec/x16.{h,cpp}`, `codec/x16_gpu.{h,hip}` | x16: lossless compression of bf16 weights (offline encode, about 66.6% of bf16), GPU decode kernel (about 125 GB/s). The LLM engine's NVMe experts and PLE tables use it |
| `codec/mx4v2/` | mx4v2: lossless compression of DeepSeek-V4.1 MXFP4 experts (about 88%), GPU decode at 170–200 GB/s raw-byte equivalent; the format and verification are in the README there. The decode kernel template is in `mx4v2_dec.inc`; the fused decode + GEMV is in `arch/mx4v2_gemv.hip` |

## Uploader branches

- File ranges: pages already in the page cache are copied out with `preadv2(RWF_NOWAIT)`, the rest are read with O_DIRECT (plain reads when the file system does not allow O_DIRECT). 8 read threads × 8 MB requests saturate the NVMe (13 GB/s for the first 6 GB, 12 GB/s for the whole file). Each thread has two staging buffers (one being read, one being copied out).
- RAM uploads of at most 1 MiB use their own 16 staging slots and do not queue behind large read requests.
- Target in VRAM: SDMA 2D copies place rows directly at their final location by a row map. Target in RAM: memcpy.
- While an `UploadBatch` is current, uploads are asynchronous (the whole model's read requests are queued at once); otherwise they are synchronous.
- `UploadBatch::after`: this batch's copies to VRAM wait for this event (weight stream slots: the compute of the previous unit that held the slot). Reads still run ahead; the read threads wait for the event before copying.

Pinned memory pages (the box, one 0.87 GB block): `hipHostRegister` faults the pages in. Transparent huge pages are fastest when there are enough free 2 MB blocks (75 ms). When the page cache fills RAM, huge pages need synchronous memory compaction: 0.7–1.2 s, against 0.16 s for 4 KB pages. H2D / D2H run at 55 GB/s with either page type (PCIe 5.0 x16). So `pinned_alloc` uses `MADV_HUGEPAGE` only when the free blocks of order ≥ 9 in `/proc/buddyinfo` exceed the request by 1 GB. Because of this, Krea bf16 loading (16 blocks, 13.9 GB pinned in total) went from 8.6 s → 5.0–5.5 s.

## One dynamic data path (2026-12-11)

The engine has only one scheduler: each piece of bytes branches on where it is now (VRAM / RAM / NVMe). Locations change with VRAM and system RAM at run time; no budget is fixed at load time.
Results do not depend on where the bytes are: whichever tier the same bytes sit in, the computed output is bit-identical.

### RAM: `HostMem`

The system cannot reclaim or swap out pinned memory, so the engine does not take a fixed block of RAM at load time. Every reclaimable pinned memory user is a `HostClient`
(the RAM tier of the MoE expert cache, `WeightStream` host mirrors, state snapshots of the LLM prefix cache, K / V moved out of VRAM, idle staging areas). A background thread (one round every 50 ms, plus PSI triggers)
keeps the system's MemAvailable between two watermarks:

- Below low: clients give back RAM in order of "value per byte", lowest first, until MemAvailable is back at high;
- Above high: clients that want more grow, highest value first;
- In between: RAM of the cheapest holder moves to a client of clearly higher value (> 2x), 512 MB at a time.

Watermarks: low = max(3 GiB, total / 16), high = low + max(1 GiB, total / 32) (`KORAT_RAM_LOW_GB` / `KORAT_RAM_HIGH_GB`). Value is comparable
across clients: transfer seconds saved per second / byte (how often these bytes are used × how long fetching them again from the next tier takes / size). Other processes (another deployment, the desktop, the page cache)
take part through MemAvailable: when they grow, the engine shrinks. On 64 GB and 128 GB machines the same logic naturally uses more RAM, with no parameter changes.

### MoE experts: `ExpertCache`

Shared by both engines (`llm/moe.cpp` and `ds4/experts.cpp` only compute). A two-level cache of VRAM slots (compute layout) and RAM blocks (compute layout, or source format: mx4v2 / x16),
keyed by (layer, expert). The RAM tier grows and shrinks through `HostMem` in 256 MB blocks. Each expert branches on its location:

| Location | Path |
| --- | --- |
| VRAM hit | No move |
| RAM hit | H2D on the copy stream; compressed blocks go into the staging area, and one GPU decode per batch writes them into VRAM slots |
| Being read | Wait for the read to finish, then handle it as a RAM hit |
| Miss | Pages in the page cache are copied out directly (`RWF_NOWAIT`); the rest is read from NVMe with O_DIRECT, in parallel by block; each block goes H2D into the staging area as soon as it is read. The source is storage (x16 / mx4v2 / raw) or a checkpoint read callback provided by the model |

Replacement is LRFU in time-invariant form (K = log S − t·log λ, λ = 0.97, one step per forward pass or per token position). Entering VRAM has a threshold: the new expert's score, not counting this step,
must be higher than that of the expert it evicts (plus a margin of one use when the evicted expert has no RAM copy); otherwise the new expert uses a temporary slot this time. When an expert evicted from VRAM has no RAM copy, it is written back
to the RAM tier (D2H on the write-back stream, before the slot is reused). The RAM tier is shadow-first, but does not evict the few experts that are about to be evicted from VRAM. A batch takes at most half of the temporary ring and half of the staging area;
copies overlap with compute. CPU experts are off by default (`KORAT_MOE_CPU=1` turns them on).

### Weights that take turns in VRAM: `WeightStream`

A unit (the linear layers of one DiT block, one LLM dense layer, one text encoder layer, one Vidu unit) is a few byte ranges at fixed offsets in one mirror. Each unit:

| State | Path |
| --- | --- |
| Resident | The bytes sit in the model's own VRAM buffer; no move |
| Streamed | The mirror is in pinned memory and is copied ahead of time, in execution order, into one of two VRAM slots (while one unit is being computed, the next is on its way) |
| Spilled | The mirror is in this stream's spill file (NVMe, `KORAT_SPILL_DIR`, default `~/.cache/korat/spill`, not on tmpfs; unlinked right after opening); IO threads read it into a bounce buffer, then copy |
| File | Streams with a reread source (text encoders, DiT block stacks): two in flight. Units whose bytes in the model file are the bytes used for compute (direct formats: bf16, fp8, int8 pre-quantized, the GGUF fused path) are read straight into the slot (placed by row, as in loading; the slot copy waits until the compute of the previous unit that held the slot is done). The rest are read into a new buffer by the model's own loader. A DiT's direct units "read through" when RAM is above the high watermark: they are read into a new RAM mirror (kept, and handled as "streamed" afterwards), then copied from there into the slot. They are read only once, with no separate fill that would compete with this pass for NVMe. The model file is the stream's NVMe tier; its RAM tier is the system page cache: a prefix of the reread units that fits in free RAM uses buffered reads (into the page cache) and comes from RAM next time; the system drops it when it needs RAM. Units converted at load time (bf16 read in and then quantized to int8: the loader is synchronous, and each pass rereads twice the bytes and converts again) write the converted mirror into the spill file in the background after the second read, and are then handled as "spilled" (asynchronous, half the bytes, no more conversion). The criterion is that the loader's synchronous time exceeds 1.25x the time to read the mirror back at the measured NVMe rate |

- RAM: host mirrors are `HostClient`s. When the system needs RAM, the units that will be used last are given back first: units that exist as-is in the model file are dropped (not written); units converted at load time or
  changed by LoRA are written to the spill file. When RAM comes back they are read back (direct units from the model file). DiT streams (`keep_ram`) are used every pass: on demotion they keep the RAM mirror if there is enough RAM,
  and fall back to the file only if there is not. Text encoders run only once per job; their RAM tier is the page cache.
- Loading: streamed DiT block mirrors pin only RAM above the high watermark (`PinnedPrealloc`, no waiting); blocks that get no RAM are read from the model file (see "DiT rereads from the model file").
- VRAM: `demote()` moves resident units down to RAM (spread evenly over the execution order, so each copy overlaps with the compute of the resident units before it; when RAM is short they go straight to the spill file or are dropped back to the model file).
  `promote()` brings them back when there is enough VRAM. `VramGov::make_room` first demotes other models' units, and only then considers unloading models. Text encoders are first `park()`ed (all layers back to RAM / file,
  slots and the vision tower freed); later encodes stream directly from there, without reloading. When a loaded DiT meets a job with larger working memory, `VramGov::fit` demotes a few blocks and promotes them back when VRAM is free again
  (previously the whole model was reloaded).
- LoRA merging changes the mirror: `edit(u)` gets a writable VRAM copy in slot 0; `edit_end()` writes it back to the RAM mirror and invalidates the spill copy.
- `KORAT_WS_STATS=1`: one line per stream per pass (how many units came from file / spill / RAM, how long the main thread waited, how much was written to spill).

### Prefix cache

The state snapshots of the LLM prefix cache live in a `SlotPool` (a `HostClient`). It starts with an amount based on current free RAM (at most 1 GB) and asks for more when a save has to evict entries for lack of slots.
When the system needs RAM, it gives back empty slots first, then the snapshots of the least recently used entries (`llm/prefix.cpp` owns the slots: it reports which entries hold slots and their value per byte, and it drops the entries whose slots are taken;
the KV pages are reclaimed later by the serving thread). `--prefix-ram-gb` is the upper limit.

## Verification (2026-12-08)

Before and after the scheduling moved in here (on the box, old tree `~/MewfyUI-split` vs new tree `~/MewfyUI-dp`, script `~/dp-probe/ab.sh`), output is byte-identical:

- Qwen3.5-9B int8; Qwen4-35B-A3B experts i8 / bf16 (PCIe only), i4 with CPU experts, i4 512 tokens, i8 with `KORAT_MOE_STREAM_MIN=4`. The placement in the logs (how many experts in VRAM / RAM / NVMe) and the CPU / PCIe split point are also the same.
- DeepSeek-V4.1 first 3 layers (per-layer residuals from `--dump`): fully cached, 14 GB RAM, mostly misses (1 GB VRAM / 1.2 GB RAM, with `KORAT_DS4_TIMELINE=1`), checkpoint shard reads.
- Image engine, 4 jobs (Qwen edit, MOSS, Krea bf16, ImageSR ×2). GPU machine code is identical function by function (the scheduler is host code only).

The move turned up two places that were already wrong. After the fixes their behaviour changed:

- Decode on arrival (`KORAT_DS4_EARLY=1`, off by default): the w2 start used the mx4v2 v1 chunk number `2·R13/32`. After v2 added column segments, it pointed into the middle of w1, so w1 / w3 started decoding before all their bytes had arrived, and every run gave a different result (the old tree too). Now it is taken from `mat[2].chunk0` in the blob header: on and off are byte-identical, and repeated runs are too.
- LLM engine `--experts f16`: the expert quantizer has no fp16 target, so resident experts got the bf16 bits as-is and the results were wrong. Now loading reports it as unsupported.

## Verification (2026-12-11, one dynamic data path)

On the box (32 GB RAM, 16 GB VRAM), old tree `~/MewfyUI-dyn-base` vs new tree `~/MewfyUI-dyn`, scripts in `~/dyn` (`final.sh`, `followup.sh`, `pressure*.sh`), CPU experts off on both sides.

Output is byte-identical:

- Qwen4-35B-A3B experts i8 / i4 / bf16, default and tight budget (2 GB VRAM, 3 GB RAM), short prompt and 2700-token long context;
- Qwen3.5-9B int8, fully resident and `--stream-layers 12`; prefix cache serve (8 requests sharing a 400-token prefix; `cached_tokens` is also the same);
- 9 image jobs (Qwen edit, MOSS int8 / bf16 / int4 / LoRA, Krea bf16, H3, Qwen fp8, ImageSR ×2);
- Consecutive jobs with changing prompts: 5 H3, 5 Krea bf16, 4 MOSS (text encoder parking, the spill cache and DiT demote / promote were all exercised).

Speed (new vs old):

| Scenario | Old | New |
| --- | --- | --- |
| 35B-A3B i8 default, decode | 415 ms/token | 42 ms/token |
| 35B-A3B tight budget (i8 / i4 / bf16), decode | 245 / 415 / 243 ms/token | 94 / 93 / 96 ms/token |
| Krea bf16 consecutive jobs, each job from the 3rd on | 3.0 s (encode 1.09 s) | 2.19 s (encode 0.28 s; the 1st job takes 1.5 s more to write the spill cache) |
| H3 consecutive jobs, each job once stable | 4.0 s | 3.6 s (encode 1.9 s, sampling 1443 ms vs 1535 ms) |
| MOSS int8 consecutive jobs | 2.46 s | 2.47 s (2nd job 2.50 s vs 3.04 s: the encoder is no longer unloaded and reloaded) |

RAM pressure (35B-A3B long context; another process takes 16 GB partway through):

- Taken while running: the engine gives RAM back (MemAvailable lowest 1.9 GB); output is the same. Prefill 7.3 s → 13.6 s, decode 29 → 96 ms/token: the experts now come from NVMe.
- Taken during loading: the RAM tier stops at 10.7 GB and prefilling stops early; output is the same, no OOM. The old logic (pin once, based on the free amount at the start) was killed by the OOM killer in the same situation.
- 14 GB taken while Krea loads: (in this round it first failed with "not enough host memory"; DiT rereads from the model file were added after that, see the next section.)

Two 35B-A3B processes running at the same time: each one's output is the same as when it runs alone; no OOM. RAM is first come, first served: the later process gets almost no RAM tier (decode 346 ms/token vs 78 alone), because both sides only look at MemAvailable and processes do not trade RAM by value.

An instance has only one process, and its jobs queue and run one at a time, so RAM is not divided by value across processes. With several processes, the only requirements are that none of them fights the system (each watches MemAvailable
and gives back below the low watermark), nothing leaks, and nothing triggers OOM.

### DiT rereads from the model file (2026-12-11)

DiT block stacks (Qwen-Image, MOSS, Krea, Ideogram, H3) now also have a reread source (`LinearBlockSource` in `models/layers`, through `UnitStack`):

- Loading: the RAM mirrors of streamed blocks pin only the part above the high watermark; the remaining blocks are "file" units (read once at load to get metadata and scales; the weights are dropped). Previously, failing to get RAM was an error.
- Blocks in direct formats are read from the model file by row straight into the slot (`read_placed_rows`, the same row placement as loading); blocks converted at load time go through the model's loader.
- When RAM comes back: the blocks read in this pass read through into RAM, and the scheduler also reads the rest back from the model file into RAM (asynchronous queue, behind this pass's prefetches).
- When the system needs RAM: direct blocks are simply dropped (the model file has them); converted and LoRA-changed blocks are written to the spill file. On VRAM demotion, when RAM is short, blocks also go straight back to the file.
- `KORAT_TEST_NO_PIN=1` (for testing): no streamed block gets RAM at load; all of them start from the file.

Verified on the box (`~/dyn`: `imgseq.sh`, `imgfile.sh`, `fileseq.sh`, `kfile.sh`, `pressure3.sh`); output is byte-identical to the old tree:

- Default: 9 image jobs, H3 / Krea / MOSS consecutive jobs;
- `KORAT_TEST_NO_PIN=1`: the same 9 jobs and 3 sets of consecutive jobs (H3 21 blocks and Krea 16 blocks start from the file);
- Krea + LoRA (263 modules merged into streamed blocks), 3 consecutive jobs, default and starting from the file (when merging, file units are first read into a RAM mirror); load plus merge 16.5 s → 5.8 s / 7.1 s;
- Qwen4-35B-A3B long-context logits (`pinned_alloc` changed, and the expert RAM tier uses it too): prefill 7.27 s, decode 28.4 ms/token, same as before;
- Another process takes 14 GB / 20 GB while Krea loads (it actually reached 16 GB; MemAvailable lowest 2.1 GB): loading succeeds (12–13 of the 16 blocks get RAM).
  After that the scheduler drops the blocks back to the file one by one, and each pass reads all 16 blocks from NVMe; sampling 2.0 s vs 1.83 s with everything in RAM; 0 OOMs.

| Krea bf16, page cache full (model file read once first) | Old | New |
| --- | --- | --- |
| Default load | 8.6 s | 5.0–5.5 s (huge page compaction, see above) |
| Starting from the file: load / 1st job sampling / sampling of each later job | — | 3.1 s / 5.7 s (1st pass 4.6 s, reads through into RAM) / 1.81 s |
| Total time for 5 jobs | 24.6 s | 20.3 s default, 23.8 s starting from the file |

H3 starting from the file: 1st job sampling 3.1 s (1st pass 1.5 s); after that the same as default.

### The data path inside models moved into the scheduler (2026-12-11)

Data path logic that used to be scattered across models and pipelines, tied to specific models, has all moved into this layer. Models only describe themselves (how big the units are, where the weights are, how to load and reread them):

| Where it was | Now |
| --- | --- |
| Each of the 5 DiTs' own `Stream`, `plan_streamed`, use of `PinnedPrealloc`, `stream_setup` / `attach_block_file` | `UnitStack` + `LinearBlockSource` in `models/layers` |
| Text encoder (`qwen3vl`) first-come, first-served placement by budget, file units, `add_unit` | `UnitStack` (`Qwen3VL::LayerSource`) |
| LLM dense layers placed in layer order, `--stream-layers` fixed to the last N layers | `UnitStack` (`Model::DenseSource`, layer sizes estimated from tensor headers) |
| Vidu Mini's own planning (audio units from back to front, video units evenly) | `UnitStack::plan_group` |
| Pipeline `make_room` / `demote_others` / `fit_weights` / encoder promote-back / `release_streamed_te` / dropping caches and unloading encoders at admission | `VramGov`; the engine only registers models and caches in eviction order in `register_vram()` |
| Moving the K / V of old blocks to pinned memory in Vidu `make_room` | `Offload` (see below) |
| The n-gram table's pread loop and pinned staging | `RangeReads`, `read_full`, `PinnedStage` |
| The LLM prefix cache's pinned buffer pool and its `HostClient` | `SlotPool` (the prefix cache only provides entry values and LRU) |

Placement has only one policy (`UnitStack::plan`): the fewest units, spread evenly over the execution order, so that resident units + two slots of the largest streamed unit + working memory fit.
When it is over by only one or two units, everything stays resident (the two slots would take as much). When nothing fits, everything streams, with a warning. When a model has several kinds of units (Vidu's x / a), `plan_group` is used:
the kind each job uses least streams first, and the next kind is touched only once the whole kind is streamed. Unit sizes can be estimates (tensor headers); placement does not affect results. Loading also has only one path: resident units go into VRAM;
streamed units are read straight into a pinned mirror when the mirror layout is known and RAM is above the high watermark. Otherwise, units with a reread source keep only metadata (read from the model file), and units without one (LLM dense layers, Vidu)
go into VRAM first and are then demoted to RAM or the spill file.

Where placement changed (results unchanged): LLM dense layers streamed by budget or by `--stream-layers N` are now evenly spread layers (previously the last few layers); Vidu audio units are spread evenly
(previously from back to front); text encoders are also spread under intermediate budgets (the engine only uses two budgets, 0 and unlimited, as before).

`VramGov` uses the same order as the old `make_room`: first drop caches (the Krea / Ideogram conditioning caches manage themselves by key, and H3's text rows go with the DiT; they do not take part); then demote other models' units to RAM
in registration order; then models that "run only once per job" (text encoders) are parked first and then unloaded; if another job is running, it stops there, otherwise it unloads models in order.
`fit` demotes encoder layers first, then this model's own blocks; encoder layers are promoted back only when there is no stack streamed per step.

Verification (box, `~/dyn/final3.sh`: old tree `~/MewfyUI-dyn-base` vs new tree `~/MewfyUI-dyn`), output byte-identical:

- Qwen4-35B-A3B (with n-gram table, through `RangeReads`) experts i8 / i4 / bf16, default and tight budget, short prompt and 2700 tokens;
- Qwen3.5-9B int8: fully resident, `--stream-layers 12`, `--dense-vram-gb 5`; prefix cache serve (`SlotPool`);
- 9 image jobs and H3 / Krea / MOSS consecutive jobs, one pass each with default and with `KORAT_TEST_NO_PIN=1`; Krea + LoRA default and starting from the file;
- Vidu Avatar Mini bf16 (two stacks, x / a, 17/48 units streamed), with `KORAT_VIDU_KV=host` (K / V moved to pinned memory twice); Editing Mini bf16 with
  `KORAT_VIDU_WEIGHTS_MB=4000` (16/24 units streamed).

Speed: 9B `--dense-vram-gb 5` (10 of 32 layers streamed) decode 53.7 → 45.0 ms/token, prefill 795 → 672 ms (the streamed layers are spread out, so each copy overlaps with the compute of the resident
layers before it); the rest is the same as the old tree (image sampling, Vidu 670 / 578 ms per block vs 674 / 582 ms).

Not done:

- Dividing VRAM between the text encoder and the DiT by value: currently the DiT has priority. For Krea, keeping the encoder resident and streaming a few more DiT blocks gives 2.3 s vs 2.9 s per job once stable, but there are two slow jobs at the switch.
- When spilled and file units are mixed in one stream, slots and file buffers can take VRAM for up to 4 units at once.
- DS4 was only compiled (the weights on the box were deleted).

### Remaining pinned memory also registered with `HostMem` (2026-12-11)

All pinned memory in the engine now goes through this layer; everything reclaimable is a `HostClient`:

- K / V moved out of VRAM (Vidu): `Offload`. When moving, it goes into pinned memory if RAM is above the high watermark; otherwise it goes straight to the spill file through the staging area. When RAM is tight, the most recently read data
  is written to the spill file first (each step reads in a fixed layer order, so the most recently read is the last to be used again); when RAM comes back and it is worth it, data is read back (what is needed earliest comes back first). Value uses the same
  unit as the other clients: reads per byte per second × time to read one byte back from NVMe. While the model assembles attention K / V it opens an `Offload::Read`: nothing moves during it; spilled blocks are read into
  temporary staging, which is released only after this batch of copies finishes.
- Staging areas (compressed blocks of the n-gram table, DS4 embedding / engram rows and routing readback, DS4 expert row indices): `PinnedStage`, in use between `reserve()` and `done()`.
  When idle for more than 30 s and RAM is tight, they are given back to the system and pinned again on next use. These are only a few MB to a few tens of MB.
- The spill file has only one implementation, `SpillFile`: `WeightStream` writes by unit number × stride; `Offload` writes by extents (first fit, merged on release).

Small fixed buffers (uploader slots, rate measurement buffers) are not registered: they are always in use.

Along the way, an old problem that made values incomparable was fixed. `WeightStream` estimated passes per second as "1 / interval between the starts of two adjacent passes", but that time was taken on the main thread, and the main thread
runs ahead of the GPU in batches (a block's several passes are queued all at once). So the estimate was ~20x too high (Vidu Editing measured 310 passes/s, actually ~20), and when RAM was tight its mirrors
always looked more valuable than other clients. Now both sides use `EventRate` (`rates.h`): each event adds its amount (one pass, bytes read), with a 30 s moving average that decays when idle;
batched events average out the same. In the same squeeze, the values of the two sides went from 1.1e-10 (K / V) vs 9.7e-8 (weight mirrors) to 5.6e-10 vs 1.3e-9: K / V is read only during the target's
few steps, while the weight mirrors are also read in each block's source-frame pass, so a difference of a bit more than 2x is right.

Verification (box, `~/dyn/final4.sh`, `final5.sh`, old tree vs new tree), output byte-identical:

- Qwen4-35B-A3B experts i8 / i4 / bf16, default and tight budget, short prompt and 2700 tokens (the n-gram table is read from x16 storage, through `PinnedStage`);
- Vidu Avatar Mini bf16 with `KORAT_VIDU_KV=host`: K / V into pinned memory (twice, 0.16 and 0.49 GiB);
- Same, with the watermark set above the machine's RAM (`KORAT_RAM_LOW_GB=40`, always "RAM tight"): K / V goes straight to the spill file, the streamed units are all in the spill file too,
  and each K / V assembly reads back from NVMe (716 → 1141 ms per block); Editing Mini bf16 (9 blocks, 4 GB weight budget) both ways as well;
- Halfway through an Editing run, another process eats RAM down to 2 GB left (`hog.py`, twice, at +4 s and +6 s): the scheduler first writes K / V to the spill file (0.54 GB),
  then gives back the streamed units' mirrors (7 GB in total); the K / V of the following blocks are read from the spill file; no OOM;
- Krea + LoRA: default, starting from the file, and always "RAM tight" (each pass reads the 16 changed blocks from the spill file, 6–9 GB/s).

The DS4 staging was only compiled (no weights on the box).


## Windows (2026-12-12)

The same branches. OS-specific calls are all in `core/os.{h,cpp}` (the Linux half is the original calls). The places that keep the data path from fighting the system on Windows:

| Where | Linux | Windows |
| --- | --- | --- |
| Available RAM | MemAvailable | min(available physical memory, remaining commit limit): pinned memory also counts against the commit limit, and when the limit is full the system starts paging |
| RAM-tight signal | PSI triggers (`/proc/pressure/memory`) | The system's low-memory notification (`CreateMemoryResourceNotification`); while it stays on, one round every 10 ms |
| Pinned memory limit | None (MemAvailable governs) | The GPU-reachable system memory budget that WDDM gives the process (DXGI non-local, about half of physical memory): `HostMem` treats the remaining budget as RAM above low, and gives back the overage when over budget |
| VRAM | `hipMemGetInfo` | Also take the min with the VRAM budget that WDDM gives the process (DXGI local, GPU identified by LUID): over budget, the system reports no error but quietly moves allocations to system memory, and kernels read them over PCIe |
| File reads | O_DIRECT + `preadv2(RWF_NOWAIT)` takes the pages in the page cache first | `FILE_FLAG_NO_BUFFERING` + overlapped IO (one event per thread); there is no "read only what is cached" kind of read, so it reads directly; a read that starts at or after the end of the file (an unaligned offset after a short read at the tail, which NTFS rejects) is treated as end of file, as with O_DIRECT |
| Pinned memory pages | mmap, transparent huge pages when there are enough free huge page blocks | `VirtualAlloc` (64 KB aligned) + `hipHostRegister`; `KORAT_PIN=malloc` switches to `hipHostMalloc` |
| Spill file | `~/.cache/korat/spill`, O_DIRECT, unlinked on open | `%LOCALAPPDATA%\korat\spill`, `DELETE_ON_CLOSE` + `TEMPORARY` + sparse (NTFS does not zero-fill first on out-of-order writes) |
| GPU selection | The backend sets `HIP_VISIBLE_DEVICES` | The backend sets `KORAT_DEVICE` (the index among the GPUs the module supports): on Windows `HIP_VISIBLE_DEVICES` also counts the CPU's integrated GPU |
| H2D rate | Event timing | Host clock: on Windows, events recorded before and after an SDMA copy do not bracket the copy (a 1 GB copy that takes 18 ms reports 0.1 ms by events; the synchronization itself is correct, and event timing of kernels is correct too) |
| LLM expert VRAM | Free − minimum K/V − reserve | Another 256 MB on top: VRAM that the runtime itself uses (code objects, scratch, GPU page tables for the pinned RAM tier) is counted by WDDM in the process budget |

Measured (RX 9070 XT, 33.3 GB RAM, Windows 11 + TheRock HIP 7.15):
- Budgets: VRAM 15.1 GiB (`hipMemGetInfo` 15.9), GPU-reachable system memory 15.9 GB. Pinned memory is counted exactly in non-local usage, and `hipHostRegister` beyond the budget is refused (`pinned_try_alloc` returns null, `pinned_alloc` reports "cannot page-lock x GB more").
  Pinning takes 84–130 ms/GB; releasing 16 GB takes about 1 s.
- Pinned H2D 55.4 GB/s, D2H 56.4 (Linux 55.7); pageable H2D 14.7–20.7, D2H 14.2–17.2.
- NVMe unbuffered reads: 8–16 threads × 1–32 MB 11.5–12.4 GB/s, 64 threads × 512 KB 10.8. Uploader (`load_test`) 8.2–8.7 GB/s, every row correct.
  The process's first batch takes a fixed ~1.7 s extra (independent of the amount read, and absent in engine loading: TE 6.46 GiB 872 ms, DiT 5.06 GiB 691 ms); the cause was not investigated.
- MOSS end to end (int8 DiT + Qwen3.5-9B int8 TE + FLUX.2 VAE, 4 requests): sampling 2253 / 1582 / 2253 ms (Linux 2259 / 1590 / 2258).
  The build cross-compiled on Linux (`scripts/build_win_cross.sh`, GPU code the same as on Linux) gives output bit-identical to Linux: the pixel hashes of all 4 images match,
  all 98304 TE output values are equal, and all 64 greedy LLM tokens are the same. The build compiled natively on Windows with TheRock clang 23 differs (image PSNR 16–36 dB, 0 TE values equal).
- Qwen4-35B-A3B (`--experts i8`): decode 74 ms/step (Linux 47), 2k prefill best 3290 ms (Linux 2009), decode b1 62.8 ms (50.1).
  The gap is in the experts: the RAM tier is capped at about 14 GB by the pinned budget and keeps evicting / writing back (Linux does not evict), and the wait per GB of on-demand NVMe reads is about 1.4x.

Found on Windows, present on both: after `WeightStream::quiesce()` dropped in-flight prefetches (buffers read by the loader, direct reads), it did not make the next
`acquire` reissue them. After a `promote()` that moved nothing, the next pass got an empty slot (Windows: the slot was already freed, a null pointer) or the weights of an old layer in the slot (Linux:
silently wrong results). Now `quiesce()` marks the stream dirty when it drops prefetches; the `TE_SEQ` sequence in `te_test` reproduces it (before the fix it failed after the "promote that moved nothing").
