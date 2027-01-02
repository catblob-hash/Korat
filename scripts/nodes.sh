#!/usr/bin/env bash
# Builds the backend without an engine that comes with the desktop app (its nodes for instances with no engine, docs/node-protocol.md)
# and puts it, as `korat-nodes`, beside the app's program:
#
#   scripts/nodes.sh                     app/target/{release,debug,dev-opt}/korat-nodes, for the builds that are there
#   scripts/nodes.sh DIR                 DIR/korat-nodes
#   scripts/nodes.sh --target T DIR      the same for another system (cargo-xwin for Windows)
#
# On a Mac it is signed, with $APPLE_SIGNING_IDENTITY where there is one; SIGN_FLAGS says how (a release: --timestamp --options runtime).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target=""
if [[ "${1:-}" == --target ]]; then
  target="$2"
  shift 2
fi
# (a folder of its own: built with the engine's crates beside it, cargo would build either anew each time)
out="$ROOT/target/nodes"
build=(build --release -p korat-serve --no-default-features --target-dir "$out")
exe=korat-serve
name=korat-nodes
if [[ "$target" == *windows* ]]; then
  build=(xwin "${build[@]}")
  exe+=.exe
  name+=.exe
fi
[[ -n "$target" ]] && build+=(--target "$target")
(cd "$ROOT" && cargo "${build[@]}")
made="$out/${target:+$target/}release/$exe"

dirs=("$@")
if [[ ${#dirs[@]} == 0 ]]; then
  for d in release debug dev-opt; do
    [[ -d "$ROOT/app/target/$d" ]] && dirs+=("$ROOT/app/target/$d")
  done
fi
for d in "${dirs[@]}"; do
  # (a new file: a running one keeps its own, and macOS its signature)
  cp "$made" "$d/.$name"
  if [[ "$(uname)" == Darwin && "$exe" == korat-serve ]]; then
    read -r -a flags <<< "${SIGN_FLAGS:---timestamp=none}"
    codesign --force "${flags[@]}" --identifier dev.mewrk.korat.nodes --sign "${APPLE_SIGNING_IDENTITY:--}" "$d/.$name"
  fi
  mv -f "$d/.$name" "$d/$name"
  echo "$d/$name"
done
