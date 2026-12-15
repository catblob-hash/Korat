# Building and installing

## Ubuntu

```bash
sudo apt install hipcc libamdhip64-dev nlohmann-json3-dev cmake ninja-build ffmpeg
```

```bash
scripts/build.sh
```

```bash
scripts/install.sh moss
```

`install.sh <name>` installs the backend to run as a server, without the desktop app. It downloads two tokenizers to `~/Korat-data/`. If the instance file does not exist, it copies `deploy/instance.toml` (every key has a comment) to `~/.config/korat/serve/<name>.toml`. It installs a systemd user service `korat-serve@<name>.service` (one per instance file). The old single-process `mewfy.service` may hold the same port. If the script finds it still running, the script stops, and you decide when to switch over. User services only run while you are logged in. To keep them running from boot, run `sudo loginctl enable-linger $USER`.

## Windows (cross-compiled on Linux)

The Windows build is compiled on Linux, with the Linux build's own compiler (Ubuntu's clang 21 + the HIP headers and device libraries from ROCm 7.1). So the GPU code in `korat-gpu.dll` is the same as in `libkorat-gpu.so`: the machine code of the 31 code objects is byte-identical. The only difference is the PC-relative offsets of the constant tables. The symbol tables have different lengths on the two sides, so the tables move. Measured on a 9070 XT, the Windows build's output is bit-identical to Linux: 4 MOSS images, the TE outputs and 64 tokens of LLM greedy decoding all match. Versions installed from the two zips were also tested, with the same identical results.

One-time setup: copy a sysroot from a Windows system disk. A read-only mount is enough, and nothing is downloaded. The disk must have VS 2022 Build Tools (C++ workload), the Windows SDK and the Windows HIP runtime (TheRock's `_rocm_sdk_core`) installed.

```bash
scripts/win_sysroot.py /mnt/win ~/winsysroot
```

```bash
rustup target add x86_64-pc-windows-msvc
```

Build and package:

```bash
scripts/build_win_cross.sh ~/winsysroot
```

```bash
scripts/package_win.py
```

For a release, use `scripts/release-backend.sh --windows`. It cross-compiles and packages on the same machine, and the Windows and Linux packages are published together as one version.

Device-side compilation is kept identical to Linux. Two settings must be made explicitly, otherwise the GPU code changes:

- Force strict aliasing on (`-fstrict-aliasing`). When clang compiles for an MSVC target, it turns strict aliasing off by default, because MSVC does not have this optimisation. With it off, loads and stores in the kernels cannot be merged into vector instructions.
- Keep wchar_t at 4 bytes. The Linux device libraries are built with 4 bytes.

The module ships the Windows HIP runtime (amdhip64_7.dll). It only loads and runs code; it does not generate code. A native Windows build (`scripts\build_win.py`, using the clang bundled with the HIP SDK) is still kept, but the GPU code it produces differs from the Linux build.
