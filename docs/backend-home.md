# Backend home (`~/.korat`) and commands for front ends

The desktop app only knows "which machine, which instance". It asks the backend for everything else. The backend keeps all its files in `$KORAT_HOME` (default `~/.korat`). Apart from the control socket (`$XDG_RUNTIME_DIR/korat`), it writes nowhere else:

```
~/.korat/
  current -> versions/<version>          the korat-serve that front ends run (the latest installed version; korat-serve link can point it at a build in a source tree)
  versions/<version>/                    installed versions, side by side: trunk (korat-serve, korat-engine, lib/, data/ (tokenizers), manifest.json)
  versions/<version>/modules/<module>/   this version's device modules (installed per GPU): module.json, lib/ (libkorat-gpu.so and the runtime libraries it needs)
  instances/<name>.toml                  instances created by korat-serve new (one studio port, no inference API)
  instances/<name>.version               the backend version this instance uses (no such file: follows current)
  logs/<name>.log, <name>.pid            instances started by korat-serve start
  models/                                instances without model folders read from here (ComfyUI layout: a folder per kind)
```

**Model folders**: found as ComfyUI finds them. Each model folder an instance is given (`korat-serve new <name> --model-dir <dir> --model-dir <dir>…`; none: `~/.korat/models`) is a ComfyUI `models` folder with a folder per kind: `diffusion_models` (and the legacy `unet`), `text_encoders` (and `clip`), `vae`, `loras`, `upscale_models`, `audio_encoders`, `llm`. `extra_model_paths.yaml` in the home adds folders in ComfyUI's format. Paths are interpreted on the backend's machine: `~` and environment variables are expanded, relative paths are relative to `~/.korat`. They are stored in the instance file's `model_paths`; a running instance can change them with `ctl <name> set model_paths=<dir>,<dir>`. A loader lists every model file of its kind's folders (subfolders included) by the path relative to that folder, as ComfyUI's `get_filename_list` does. What a file is (role, model family, block count, weight format, LoRA kind) is read from its header when it is loaded, so a file the engine does not run is listed and fails when used. Defaults (a loader left on Auto) are the first fitting file in folder order. The old `deploy/` folder is moved to `instances/` on first run.

**Each instance pins one backend version**: `new` records which version the instance uses, and `start` launches it with that version's korat-serve. When a new version is installed on the machine, existing instances keep their version. Switch them with `use` (optionally restarting at the same time). The version is stored in a separate `.version` file next to the instance file, so it is not lost when a backend of another version rewrites the instance file (`ctl set`). `gc` deletes unused versions: a version is kept if it is current, if an instance pins it, or if a program is running from it. Versions installed in the last ten minutes are also kept.

**Trunk and device modules**: a backend version is split into a trunk and device modules. The trunk is the GPU-independent host code: korat-serve, the engine program (data path, models, pipelines, formats), the tokenizers, plus libstdc++ / libgcc_s (the target system may be older than the packaging machine). The trunk deals with the operating system, so there is one per OS (Linux, Windows). A device module is all the GPU code built for one class of GPUs (`libkorat-gpu.so`: device, arch kernels, scheduling, the GPU part of the codecs). **The runtime libraries are bundled into the module**, so users do not install ROCm / CUDA separately. There is currently one module, `rdna4`, for all RDNA4 cards (gfx1200: RX 9060 XT / 9060; gfx1201: RX 9070 XT / 9070 / 9070 GRE, AI PRO R9700 / R9600D): Korat's own kernels (gfx12-generic code; one code object runs on both processors) + HIP 7.1.0. Only the 9070 XT has actually been run. The other cards were emulated on the 9070 XT by masking WGPs (`KORAT_EMU_GPU`, see [engine/src/device/README.md](../engine/src/device/README.md)). For the four tiers 9070, GRE, 9060 XT and 9060, the kernels and the whole-pipeline outputs are byte-identical to the 9070 XT, and the GEMM large-tile thresholds were re-measured under emulation. L2 and MALL capacity and bandwidth cannot be emulated, so the speed of these cards still needs to be confirmed on real cards. The module carries only the parts of the runtime it uses: the HIP runtime, HSA, plus comgr (HIP needs it to read kernel code objects), and everything they depend on (comgr needs LLVM, about 140 MB), except glibc. No rocBLAS / MIOpen / hipBLASLt. The package is 100 MB, 311 MB installed. The target machine's glibc must not be older than the packaging machine's (currently 2.43). Later, NVIDIA cards will get a module with some CUDA version, and AMD cards that Korat has not written kernels for will get a module with ROCm. Modules are not split by the host's data-path topology.
  - **Which module is chosen**: the backend (`pick_module` in `home.rs`) and the app use the same rule. First an AMD module that lists the gfx of one of this machine's AMD cards, then an AMD module with no gfx restriction, then an NVIDIA module (when the machine has an NVIDIA card). The app recommends a module by this rule and installs it together with the version. If the backend finds no suitable module when it starts an instance, it fails with an error that says what is missing.
  - **Only one module at run time, so modularisation has no runtime cost**: when the engine starts, the dynamic linker loads exactly one `libkorat-gpu.so`. The server process puts the chosen module's `lib/` and the trunk's `lib/` at the front of the engine's `LD_LIBRARY_PATH`. The module is linked with `-Wl,-Bsymbolic-functions`, so calls inside the module do not go through the PLT. Calls from the trunk into the module are ordinary cross-library calls: kernels are HIP launches, which crossed libraries anyway. Measured the same as before the split: the .text of the kernel code objects is byte-identical; MOSS output pixels are byte-identical, and total time after warm-up differs by less than 0.1%; Qwen3.5-9B decode is 46.5 ms/step, and prefill is the same (within noise).
  - **How the trunk is linked**: trunk code is compiled with `-x hip --cuda-host-only` (no device code) and linked with `-no-hip-rt` against an "interface library", `iface/libkorat-gpu.so`. The interface library is built from the same object files as the module, but it does not link the HIP runtime. Instead it carries empty stubs for every function that libamdhip64 exports (generated by `cmake/hip_stubs.sh`). At run time, the hip* symbols bind to the libamdhip64 that the real module loads. Every trunk program runs `cmake/check_trunk.sh` after linking. The build fails if any of these is found: GPU code (a hip_fatbin section); a GPU runtime library in NEEDED; libkorat-gpu.so is not loaded; R_X86_64_NONE relocations in the PLT; undefined symbols in `ldd -r`.
  - **Module versions**: besides the backend version it ships with, each module has its own version: the Korat kernel version (`korat` in `engine/src/device/modules.json`, now 1.0) and the version of the GPU runtime it bundles (HIP 7.1.0). Its label reads `RDNA 4 Korat1.0+HIP7.1.0`. When the kernels change, the Korat number goes up; when the bundled runtime changes, the HIP number does. The app counts a module newer by (Korat version, runtime version). The packaging scripts (`package.sh`, `package_win.py`) and `release.py` read the number from `modules.json` and write it into the module's `module.json` and the release index.
  - Only a trunk and a module with the same version number can be paired. The trunk's `manifest.json` says `gpu_modules: true`. Versions before 0.5.0 do not have this entry: back then the engine carried its own kernels and needed no module. No module is needed either if the instance file names an engine, or if there is a `libkorat-gpu.so` next to the engine (a source-tree build).

When the instance file's `engine` / `data_dir` are not set, they are found relative to korat-serve's own location. In an installed package they are next to it. In a source tree the engine is `engine/build/korat-engine`. Tokenizers are looked up in the package's `data/`, then `~/.korat/data`, then `~/Korat-data`.

```bash
korat-serve ls                 # JSON: version, API version, installed versions, instances (running or not, version, local interface port)
```

```bash
korat-serve new moss --version 0.5.0   # new instance: a free local interface port, backend version
```

```bash
korat-serve use moss 0.5.0 --restart   # instance moss uses 0.5.0 from now on (current: follow current); restart now if it is running
```

```bash
korat-serve gc                 # delete versions nobody uses (with their device modules)
```

```bash
korat-serve start moss         # an instance file path also works; uses the systemd unit if install.sh installed one
```

```bash
korat-serve stop moss          # stop --all stops every instance on this machine
```

```bash
korat-serve rm moss            # stop and delete this instance (models are not touched)
```

```bash
korat-serve log moss 200
```

```bash
target/release/korat-serve link   # point ~/.korat/current at this source tree's build (for development)
```

`ls` also lists the instances in `~/.config/korat/serve/` (from `scripts/install.sh`) and any running instance (wherever its instance file is).
