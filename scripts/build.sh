#!/usr/bin/env bash
# Build the backend on the Ubuntu box: the C++/HIP engine (korat-engine, korat-llm, the GPU module) and the Rust
# backend (korat-serve).
#   scripts/build.sh            # both
#   scripts/build.sh engine     # only the engine (and kernel tests)
#   scripts/build.sh rust       # only the Rust side
# The desktop app (app/) is built on the machine it runs on: see docs/desktop-app.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
what="${1:-all}"

if [[ "$what" == all || "$what" == engine ]]; then
  command -v hipcc >/dev/null || { echo "hipcc missing: sudo apt install hipcc libamdhip64-dev nlohmann-json3-dev"; exit 1; }
  cmake -S "$ROOT/engine" -B "$ROOT/engine/build" -G Ninja -DCMAKE_CXX_COMPILER=hipcc -DGPU_ARCH="${GPU_ARCH:-gfx12-generic}"
  ninja -C "$ROOT/engine/build"
fi
if [[ "$what" == all || "$what" == rust || "$what" == server ]]; then
  (cd "$ROOT" && cargo build --release -p korat-serve)
fi
echo "build ok"
