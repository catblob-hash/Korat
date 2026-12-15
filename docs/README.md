# Korat documentation

- [Architecture](architecture.md): what the engine, backend and desktop app are; instances, tasks, modes and the request queue.
- [Building and installing](building.md): building on Ubuntu, installing the backend as a server, cross-compiling the Windows build on Linux.
- [Backend home](backend-home.md): the `~/.korat` layout, model folders, per-instance backend versions, trunk and device modules, `korat-serve` commands.
- [Versions and releases](releases.md): version numbers, the R2 release index, channels, release and packaging scripts.
- [Desktop app](desktop-app.md): creating and managing instances, models on the backend machine, the app's own updates, Windows notes, workflows, self-test flags.
- [Serving](serving.md): `korat-serve serve <model>`, the OpenAI / Anthropic-compatible API like vLLM / SGLang, reverse proxies, running as a service.
- [Backend API](backend-api.md): the `/v1` and `/studio` endpoints, request and response format, concurrency and batching, the engine protocol.
- [Precision](precision.md): per-stage W / A choices and defaults, the fallback table, the speed of each combination, Qwen-Image quantized checkpoints.
- [Lossy acceleration](lossy-acceleration.md): step cache and CFG interval: settings, presets, UI nodes, measurements.
- [Models](models.md): MOSS-Image, Krea 2, Kandinsky ImageSR 2.0, MiniMax H3 and Qwen-Image 2.1: implementation details, alignment with the official code, corrected ComfyUI deviations.
- [Engine](engine.md): engine layers, Korat's kernels vs ROCm libraries, weight loading NVMe → RAM → VRAM, known limitations.
