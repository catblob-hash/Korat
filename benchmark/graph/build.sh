#!/usr/bin/env bash
# Builds korat_graph against an engine build tree: build.sh <Korat root> [out dir]. Needs the runtime layer
# (engine/src/runtime: rt:: entry points, sched plans; Korat after 2026-12-10); rt::attention allocates the DiT
# ring's tiled scratch (DBuf, libkorat_runtime) since 2026-12-10.
set -euo pipefail
ROOT=${1:?Korat root}; OUT=${2:-$(dirname "$0")}
E=$ROOT/engine
# the engine libraries first: a header change (an argument struct) with stale libraries links two layouts of one
# struct, and the kernels read garbage (2026-12-09: a decode launch hung that way)
nice cmake --build "$E/build" -j16 --target korat_arch korat_sched korat_device korat_runtime korat_common >/dev/null
hipcc -x hip --offload-arch=gfx1201 -O3 -std=c++20 -Wno-unused-result -I"$E/src" \
  -c "$(dirname "$0")/korat_graph.cpp" -o "$OUT/korat_graph.o"
hipcc --offload-arch=gfx1201 "$OUT/korat_graph.o" "$E/build/libkorat_runtime.a" "$E/build/libkorat_arch.a" "$E/build/libkorat_sched.a" \
  "$E/build/libkorat_device.a" "$E/build/libkorat_common.a" -lpthread \
  -o "$OUT/korat_graph"
