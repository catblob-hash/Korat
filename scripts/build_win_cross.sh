#!/usr/bin/env bash
# Cross-builds the Windows backend on Linux. The engine and GPU module are built with the Linux build's own compiler
# (engine/cmake/win-cross.cmake), so korat-gpu.dll carries the same GPU code objects as libkorat-gpu.so; korat-serve is
# built with cargo for x86_64-pc-windows-msvc, linked by lld-link.
#   scripts/build_win_cross.sh <sysroot> [engine|serve|all (default)] [engine build dir (default engine/build-win)]
# <sysroot>: made once by scripts/win_sysroot.py from a Windows install. GPU_ARCH (default gfx12-generic) and LLVM_BIN
# (default /usr/lib/llvm-21/bin) as for the Linux build. korat-serve needs the Rust target:
#   rustup target add x86_64-pc-windows-msvc
# Then scripts/package_win.py packs engine/build-win and target/x86_64-pc-windows-msvc/release/korat-serve.exe.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SYS=$(realpath "${1:?usage: build_win_cross.sh <sysroot from win_sysroot.py> [engine|serve|all] [build dir]}")
WHAT=${2:-all}
B=${3:-$ROOT/engine/build-win}
GPU_ARCH=${GPU_ARCH:-gfx12-generic}
LLVM_BIN=${LLVM_BIN:-/usr/lib/llvm-21/bin}
# (rustup and cargo: a non-interactive ssh shell, as scripts/release-backend.sh runs this, has no ~/.cargo/bin)
export PATH="$HOME/.cargo/bin:$PATH"
[ -d "$SYS/VC/Tools/MSVC" ] || { echo "build_win_cross.sh: $SYS is no Windows sysroot (scripts/win_sysroot.py)" >&2; exit 1; }
case "$WHAT" in engine|serve|all) ;; *) echo "build_win_cross.sh: engine, serve or all, not $WHAT" >&2; exit 1 ;; esac

if [ "$WHAT" != serve ]; then
  # nlohmann/json: the system's, in a folder of its own (the rest of /usr/include must not reach a Windows build)
  JSON=/usr/include/nlohmann/json.hpp
  [ -f "$JSON" ] || { echo "build_win_cross.sh: no $JSON (apt install nlohmann-json3-dev)" >&2; exit 1; }
  mkdir -p "$B/_deps/json"
  ln -sfn "$(dirname "$JSON")" "$B/_deps/json/nlohmann"
  cmake -S "$ROOT/engine" -B "$B" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$ROOT/engine/cmake/win-cross.cmake" \
    -DCMAKE_BUILD_TYPE=Release -DWIN_SYSROOT="$SYS" -DLLVM_BIN="$LLVM_BIN" -DJSON_INCLUDE="$B/_deps/json" -DGPU_ARCH="$GPU_ARCH"
  cmake --build "$B"
  # the build tree runs like a package: the Visual C++ runtime next to the programs
  for f in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do cp -u "$SYS/redist/$f" "$B/"; done
fi

if [ "$WHAT" != engine ]; then
  T=x86_64-pc-windows-msvc
  rustup target list --installed 2>/dev/null | grep -qx $T || { echo "build_win_cross.sh: rustup target add $T" >&2; exit 1; }
  # C parts of crates (onig): clang-cl against the sysroot; the server links its C runtime statically (it starts
  # before any engine; its package carries none for it)
  export CC_x86_64_pc_windows_msvc="$LLVM_BIN/clang-cl" CXX_x86_64_pc_windows_msvc="$LLVM_BIN/clang-cl"
  export AR_x86_64_pc_windows_msvc="$LLVM_BIN/llvm-lib"
  export CFLAGS_x86_64_pc_windows_msvc="/winsysroot $SYS" CXXFLAGS_x86_64_pc_windows_msvc="/winsysroot $SYS"
  export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$LLVM_BIN/lld-link"
  export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-C target-feature=+crt-static -C link-arg=/winsysroot:$SYS"
  (cd "$ROOT" && cargo build --release --target $T -p korat-serve)
fi
echo "build ok"
