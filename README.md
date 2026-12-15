<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Korat-Profile/marks/korat-wordmark-on-dark.svg">
    <img src="Korat-Profile/marks/korat-wordmark-on-light.svg" alt="Korat" width="300">
  </picture>
</h1>

**Fast local AI on AMD Radeon graphics cards.** Korat runs today's leading open image, video and language models on a single consumer GPU, with its own GPU kernels instead of PyTorch. You can use it two ways:

- **A desktop app** (macOS, Windows) with a node canvas in the style of ComfyUI. Point it at the computer with the graphics card, over SSH or on the same Windows PC, and it installs and starts everything there for you. Build workflows from loaders, encoders, samplers and decoders, plus local nodes for masks, resizing, text and numbers.
- **A server**, used the way you would use vLLM or SGLang. `korat-serve serve <model>` puts one model behind the OpenAI API (chat, completions, images, videos) and Anthropic's Messages API. Put a domain and a reverse proxy in front and it serves the public. See [Serving](docs/serving.md).

The app's interface is in English and Chinese, and it follows the system language unless you pick one.

Korat is made with AI (by Claude Fable 5.2 and Claude Opus 5.5).

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/X5L4284056) [![Join the Korat Discord](https://img.shields.io/badge/Discord-Join%20the%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/2geCAahrgM)

## What it runs

| Kind | Models |
| --- | --- |
| Text to image, image editing | Qwen-Image 2.1 (multi-reference editing), MOSS-Image (editing, colour / depth control, layout), Krea 2 (image to image, inpainting), Ideogram 4.6, MiniMax H3 |
| Video | MiniMax H3 (video with audio from text), Vidu S3 Mini (talking avatars, video editing) |
| Super-resolution | Kandinsky ImageSR 2.0 (2× / 4×, or enhance at the same size) |
| Language models | Qwen3.5, Qwen3.6 and Qwen4, dense and mixture-of-experts, with thinking; Qwen3-VL and Qwen3.5 also read pictures and expand prompts |

It reads the checkpoints people already have: official bf16 / fp16 files, ComfyUI's int8 / int4 / fp8 files, torchao, GGUF, and LoRAs. Precision is chosen per stage, from 16-bit down to 4-bit weights and activations. Models larger than video memory stream from RAM and NVMe.

### Which models are supported, and why so few

Korat does not try to load everything. It supports a small, chosen set: models that **run well on a single consumer GPU** and that are **among the best at what they do**, whether that is photorealism, typography, editing, video, upscaling or reasoning. Each one is implemented from scratch for Korat's engine, checked against its official implementation, and tuned kernel by kernel, which is why the list stays short. When a better model of this kind comes out, it is added and a weaker one may be retired. Models that need a data-centre GPU to be useful are out of scope.

## Hardware

- **GPU**: an AMD Radeon RDNA 4 card (RX 9060 / 9060 XT, RX 9070 / 9070 XT / 9070 GRE, Radeon AI PRO R9700). Every RDNA 4 card runs the same kernels. They are tuned on an RX 9070 XT with 16 GB; the other cards have so far been checked by emulating them on it.
- **The machine with the GPU**: Ubuntu (or another recent Linux) or Windows, with the AMD graphics driver. Nothing else needs installing: the backend brings its own trimmed GPU runtime.
- **The app**: macOS (Apple silicon) or Windows. It can run on the GPU machine itself (Windows) or on another computer that reaches it over SSH.

## How fast

These numbers are from one RX 9070 XT, comparing Korat 1.0.0 with the newest AMD Linux stack. Model files, settings and precision are the same on both sides. Full conditions, data and method are in [benchmark/](benchmark/README.md).

- **Image and video vs ComfyUI master:** 1.66x faster per job (geometric mean over 14 cases, warm), with a range of 1.16x to 3.48x. From launch to the first image, Korat is 1.85x sooner. Examples: Qwen-Image 2.1 int8 9.9 s vs 13.1 s; MiniMax H3 image 4.0 s vs 13.9 s; H3 video with audio 59.3 s vs 79.0 s; Ideogram 4.6 6.5 s vs 7.6 s.
- **LLM serving vs vLLM and SGLang main (Qwen3.5-9B fp8):** single-request decode is on par with vLLM (16.4 vs 16.7 ms per token). With 64 concurrent clients Korat produces 1110 output tokens/s, against 364 for vLLM and 642 for SGLang. Over 16 concurrent agent sessions, the median time to first token is 0.30 s, against 21.6 s and 17.7 s.
- **Single compute graphs vs the fastest of ROCm 10.2, ComfyUI's, vLLM's and SGLang's kernels:** GEMM 1.12x, decode GEMV 1.52x, attention 1.22x, GatedDeltaNet 1.39x, MoE 1.07x, VAE convolution 2.57x (geometric means). The weakest cases are listed in the benchmark.

## Getting started

1. Download the app from the [latest release](https://github.com/catblob-hash/Korat/releases/latest): `Korat-<version>-macos-aarch64.dmg` for macOS, `Korat-<version>-windows-x86_64-setup.exe` (an installer) for Windows. The same files are on the release index at `https://korat.mewrk.dev` (see [Versions and releases](docs/releases.md)). Or [build it](docs/building.md).
2. Click **New instance**, choose the machine (an SSH host, or this computer on Windows) and a backend version. The app installs the backend into `~/.korat` on that machine. It needs no sudo and changes nothing else.
3. Put model files in the instance's model folder on the GPU machine (by default `~/.korat/models`, laid out as ComfyUI's: `diffusion_models`, `text_encoders`, `vae`, `loras`, …). Open the instance, pick a model in **Load Model**, and press **Run**.

To serve a model without the app, see [Serving](docs/serving.md).

## Community

Questions, feedback and chat are on the [Korat Discord](https://discord.gg/2geCAahrgM): `#frontend` for the app, `#backend` for the server and the engine, and general chat in English (`#chat`) and Chinese (`#chat-zh`).

## Support the project

Korat is an independent project. Sponsorship goes toward **buying consumer GPUs to test and tune on**: everything today is tuned on a single RX 9070 XT, and every additional card makes Korat faster and more reliable on that card. It also keeps the project **maintained for the long term**. Sponsors get the Sponsor role and a channel of their own on the Discord.

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/X5L4284056)

**Commissions.** I take on inference-performance work of any kind: GPU kernels, model ports, data paths and serving, on AMD or other hardware. It is done with AI, the way Korat is. Write to [catblob.hash@gmail.com](mailto:catblob.hash@gmail.com).

## How it works (index for developers)

| Document | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | The engine, the backend and the app; instances, tasks, modes and the request queue |
| [Building and installing](docs/building.md) | Building on Ubuntu, installing the backend as a server, cross-compiling the Windows build on Linux |
| [Serving](docs/serving.md) | `korat-serve serve`: the OpenAI / Anthropic-compatible API, reverse proxies, running as a service |
| [Backend API](docs/backend-api.md) | The `/v1` and `/studio` endpoints, concurrency and batching, the engine protocol |
| [Backend home](docs/backend-home.md) | The `~/.korat` layout, model folders, per-instance backends, trunk and device modules |
| [Versions and releases](docs/releases.md) | Version numbers, device module versions, the release index, packaging |
| [Desktop app](docs/desktop-app.md) | Instances, workflows and nodes, updates, Windows notes, self-test flags |
| [Precision](docs/precision.md) | Per-stage weight / activation precision, defaults, the speed of each combination |
| [Lossy acceleration](docs/lossy-acceleration.md) | Step cache and CFG interval: settings, presets, measurements |
| [Models](docs/models.md) | Each image / video model: implementation details, alignment with the official code |
| [Benchmark](benchmark/README.md) | Korat vs ComfyUI, vLLM, SGLang and ROCm 10.2: method, conditions, every result |
| [Engine](docs/engine.md) | Engine layers, Korat's kernels vs ROCm libraries, NVMe → RAM → VRAM weight loading, known limitations |
| [Brand visuals](Korat-Profile/README.md) | The icon, the marks and the wordmark; rebuilding the pictures and the app's icon files |

Engine internals, next to the code:

- [Device layer](engine/src/device/README.md): GPU modules, the HIP runtime boundary
- [Architecture layer](engine/src/arch/README.md): the kernels, by computation
- [Runtime](engine/src/runtime/README.md): scheduling and ops; [data path](engine/src/runtime/datapath/README.md): VRAM / RAM / NVMe tiers
- Lossless weight codecs: [wz](engine/src/runtime/datapath/codec/wz/README.md), [ggz](engine/src/runtime/datapath/codec/ggz/README.md), [mx4v2](engine/src/runtime/datapath/codec/mx4v2/README.md)
- [LLM engine](engine/src/llm/README.md) (Qwen3.5 / Qwen4, continuous batching, MoE expert streaming) and [DeepSeek V4.1 engine](engine/src/ds4/README.md)

Source layout: `engine/` (C++ / HIP: `korat-engine`, `korat-llm`, the GPU module), `backend/` (Rust: `korat-serve`), `app/` (Rust: the desktop app), `scripts/` (build, package, release), `benchmark/` (the comparison harness and its results).

## License

Korat is released under the [GPL-3.0-or-later](LICENSE). Third-party components and their licenses are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md); all three files ship with every package.

```
Korat
Copyright (C) 2026 The Korat Authors

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
```
