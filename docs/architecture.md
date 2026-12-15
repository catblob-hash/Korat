# Architecture

Korat is an inference engine, backend and desktop app (macOS / Windows) for Qwen-Image 2.1, MOSS-Image, Krea 2, MiniMax H3 (image / audio-video) and Kandinsky ImageSR 2.0 (super-resolution). It is written for RDNA4 and tuned on the RX 9070 XT (gfx1201). All RDNA4 cards run the same set of kernels.

- **Engine** `engine/`: C++ / HIP, with its own WMMA kernels (GEMM for every combination of bf16 / fp16 / int8 / fp8 / int4, FlashAttention (bf16 or int8 Q·K), implicit-GEMM convolution, rotation quantization, and more). It depends only on the HIP runtime. It does not use PyTorch / MIOpen / hipBLASLt.
- **Backend** `backend/` (`korat-serve`): Rust (axum), **one instance (one process) per GPU**. Requests come in two layers that **share one ordered queue**:
  - **Local layer** (`/studio`, the instance file's `studio`; it listens only on the loopback address and is reached through an ssh tunnel; there is also a local control socket, `korat-serve ctl`): **switches models**. A "switch" (task type + model + LoRA + prompt-enhancement model) is queued as one item. Every task queued after it runs on it.
  - **Inference layer** (`/v1`, the instance file's `listen`, optional; the same calls are also available on the loopback address): generation and prompt enhancement. These run on the model of the last switch in the queue. The request chooses everything else (sampler, scheduler or custom sigmas, steps, seed, per-stage W/A, each LoRA's on/off and strength, the task's inputs). The inference layer cannot switch models.

  There are no "deployments". The instance file does not name a model. What is loaded is only runtime state: it depends on how far the queue has run. Nothing is loaded when an instance starts. To run on another model, a front end queues "switch + task" together as one batch, and no other request is inserted between them. Models are read from the instance's model folders (given when the instance is created; there can be several; the default is `~/.korat/models`). Each folder is scanned whole, including subfolders. Models are recognised by file header, and unrecognised files are ignored.

  The backend manages the engine subprocess, tokenization, image preprocessing, request queueing and concurrency.
- **Desktop app** `app/` (`korat`): a native UI (Rust, Mewrk's fluent toolkit, wgpu), used like ComfyUI: one window, the instance list or the instance open in its place, connected directly to korat-serve through the studio interface. See [Desktop app](desktop-app.md).

Currently implemented: Qwen-Image 2.1 image editing (multiple reference images) and text-to-image; MOSS-Image text-to-image, edit-LoRA reference images (three formats), color / depth control and Layout (see [MOSS-Image](models.md#moss-image)); Krea 2 text-to-image / image-to-image / inpainting (Turbo and Raw, see [Krea 2](models.md#krea-2)); Kandinsky ImageSR 2.0 same-size enhancement and 2× / 4× upscaling (see [Kandinsky ImageSR 2.0](models.md#kandinsky-imagesr-20-super-resolution)); Ideogram 4.6 text-to-image and editing; MiniMax H3 image and audio-video; Vidu S3 Mini avatars and video editing; Qwen3.5 / Qwen3.6 / Qwen4 language models on `korat-llm` (see [Serving](serving.md)). DiTs support every precision combination: W16A16 (bf16 / fp16), W8A16, W8A8 (int8 / fp8), W4A16, W4A8 (int8 / fp8 activations) and W4A4 (see [Precision](precision.md)). The engine reads ComfyUI int8 / int4 convrot, fp8, torchao (unsloth) and other quantized formats, and can also convert bf16 weights to any of these formats at load time. bf16 / fp16 blocks that do not fit in VRAM are streamed from RAM. Also: LoRA, CFG, multiple samplers / schedulers, and a switchable PE (built-in Qwen3-VL / Qwen3.5, or any OpenAI-compatible API). The PE model, sampling parameters and system prompt are all configurable. The PE output (including the thinking process) is visible live in the UI and can be edited.

## Overview

```
desktop app ══ ssh tunnel ══► korat-serve /studio (127.0.0.1:8300, one instance) ──► korat-engine (one GPU)
other programs ────────────────────────────────────────────► korat-serve /v1 API
ssh to the machine ── korat-serve ctl <name> … ──► local control socket (Unix socket, 0600)
```

- **Instance file** (`~/.korat/instances/<name>.toml`, or `~/.config/korat/serve/<name>.toml` for install.sh): it only controls how the process runs: two addresses (`listen` for the inference API, `studio` for the local interface; empty = off), GPU, engine, mode. It does not name models. It only lists model folders, `model_paths` (`[task]` / `[models]` / `[pe]` / `[defaults]` / `[model_dirs]` in old files are ignored, with one line in the log). Instances created by `korat-serve new` only open the local interface. The task type in a switch decides which inputs a request can carry:

  | Task | Inputs | Model families |
  | --- | --- | --- |
  | `text-to-image` | prompt, negative_prompt | Qwen-Image, MOSS-Image, Krea 2, MiniMax-H3-Image |
  | `image-edit` | prompt, negative_prompt, images (1…max_images) | Qwen-Image, MOSS-Image (with an edit LoRA) |
  | `control` | prompt, negative_prompt, color_map / depth_map | MOSS-Image (the model folder must contain the color/depth control LoRA; it is added automatically on switch) |
  | `layout` | prompt, negative_prompt, layout boxes, layout_meta | MOSS-Image |
  | `text-to-video` | prompt, seconds | MiniMax H3 audio-video |
  | `upscale` | image (family parameters scale 1 / 2 / 4, creativity 0…8) | Kandinsky ImageSR 2.0 (no text encoder) |

  For Qwen-Image, MOSS-Image and Krea 2, `text-to-image` / `image-edit` / `control` / `layout` also accept `init_image` (the start image for image-to-image and inpainting) and `mask` (the inpainting mask). See [Backend API](backend-api.md).

  Models are checked by file header. The DiT's family must support the task, and the text encoder / VAE / LoRA must be the same family as the DiT. Otherwise the switch is rejected.
- **Two modes** (`mode`):
  - `single` (for single concurrency): runs one request at a time. LoRAs are merged into 16-bit weights when possible (toggling a LoRA reloads the DiT). Lowest latency.
  - `concurrent` (for high concurrency): up to `max_active` requests sample at the same time. The engine stacks the current step's evaluations of all requests (including each request's cond / uncond / SLG) into one DiT forward (GEMMs are concatenated by rows; attention and modulation stay separate per request). LoRAs always stay as runtime branches, with a per-request strength (0 = off). Requests with different LoRA choices are still batched together, without a reload. Each request's result in a batch is **byte-identical** to running it alone (see [Concurrency and batching](backend-api.md#concurrency-and-batching)).
- **Queue**: all requests run in arrival order. A switch takes effect after every task before it has finished. If a switch fails, the tasks queued after it fail directly (they do not run on the previous model). In `concurrent` mode, adjacent generations after the same switch run together (up to `max_active`). In `single` mode they run one at a time. A task that has not started is removed from the queue when it is cancelled. `ctl set mode=… max_active=…` changes process settings, and it is queued too.
