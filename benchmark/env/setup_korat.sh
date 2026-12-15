#!/usr/bin/env bash
# Korat as it ships: a release's Linux trunk and RDNA 4 module, unpacked the way the desktop app installs them (the
# trunk's folder, the module under modules/<id>), into $BENCH_ROOT/korat.
#
#   setup_korat.sh [VERSION]           downloads the release from the release index (https://korat.mewrk.dev)
#   setup_korat.sh TRUNK.tar.gz MODULE.tar.gz
. "$(dirname "$0")/common.sh"
K=$BENCH_ROOT/korat
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
if [ $# -eq 2 ]; then
  trunk=$1 module=$2
else
  v=${1:-1.0.0}
  python3 - "$v" > "$T/urls" <<'PY'
import json, sys, urllib.request
v = sys.argv[1]
idx = json.load(urllib.request.urlopen("https://korat.mewrk.dev/index.json"))
rel = next(r for r in idx["backend"] if r["version"] == v)
for f in rel["files"]:
    if f["os"] == "linux" and (f["kind"] == "trunk" or f.get("module", {}).get("id") == "rdna4"):
        print(f["kind"], f"{idx['origin']}/{f['path']}", f["sha256"])
PY
  while read -r kind url sum; do
    curl -fsSL -o "$T/$kind.tar.gz" "$url"
    echo "$sum  $T/$kind.tar.gz" | sha256sum -c -
  done < "$T/urls"
  trunk=$T/trunk.tar.gz module=$T/module.tar.gz
fi
rm -rf "$K"
mkdir -p "$T/t" "$T/m"
tar -xzf "$trunk" -C "$T/t"
tar -xzf "$module" -C "$T/m"
mv "$T"/t/korat-backend-* "$K"
mkdir -p "$K/modules"
mv "$T"/m/korat-module-* "$K/modules/rdna4"
cat "$K/manifest.json"; echo
"$K/korat-serve" --version 2>/dev/null || true
