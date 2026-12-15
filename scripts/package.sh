#!/usr/bin/env bash
# Pack a backend version into the files the desktop app installs on a machine, after scripts/build.sh engine &&
# scripts/build.sh rust:
#
#   korat-backend-<version>-linux-<arch>.tar.gz        the trunk: the same for every GPU, one per OS
#     korat-backend-<version>/
#       korat-serve  korat-engine  korat-llm  manifest.json  data/<tokenizers>  lib/ (its C++ runtime: libstdc++,
#       libgcc_s)
#   korat-module-<id>-<version>-linux-<arch>.tar.gz    a GPU module: one per GPU family (this build's: GPU_ARCH)
#     korat-module-<id>-<version>/
#       module.json  lib/ (libkorat-gpu.so and the GPU runtime it was built against)
# Both also hold LICENSE (GPL-3.0), THIRD-PARTY-NOTICES.md, THIRD-PARTY-LICENSES.md and licenses/: the Debian copyright
# file of every package a bundled library comes from, and SOURCES.txt naming each one's source package and version.
#
# The trunk is host code only: the data path, models, pipelines and formats. A module is everything built for one GPU
# family (kernels, launch plans, the device branches) with all it needs that the trunk and glibc do not give, so a
# machine needs nothing installed but its GPU driver. For RDNA4 (module rdna4: gfx1200 + gfx1201, Korat's own kernels)
# that is a thin HIP runtime: HIP, HSA, comgr (HIP reads the kernels' code objects with it) and the LLVM comgr is
# linked against; no rocBLAS, MIOpen or hipBLASLt. Later: a module on CUDA for NVIDIA GPUs, one on ROCm for AMD GPUs without
# Korat kernels. The app installs the trunk into ~/.korat/versions/<version> and the modules for the machine's GPUs into
# its modules/<id>; an engine loads the one for its GPU, so the others cost disk only. Trunk and modules need a glibc
# at least as new as this machine's.
#
#   scripts/package.sh [out dir (default: dist/)]
# scripts/release.py publishes them to the release index the app installs from (scripts/release-backend.sh does build,
# package and publish in one go); a package file can still be installed by hand from the app's Advanced page.
# KORAT_COMMIT names the source in the manifests (default: git describe of this tree).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$ROOT/dist"
for a in "$@"; do
  case "$a" in
    -*) echo "unknown option $a"; exit 2 ;;
    *) out="$a" ;;
  esac
done
build="$ROOT/engine/build"
serve="$ROOT/target/release/korat-serve"
engine="$build/korat-engine"
llm="$build/korat-llm"
module="$build/libkorat-gpu.so"
for f in "$serve" "$engine" "$llm" "$module"; do [[ -f "$f" ]] || { echo "missing $f: run scripts/build.sh first"; exit 1; }; done
version="$("$serve" version | sed -n 's/.*"version": *"\([^"]*\)".*/\1/p')"
api="$("$serve" version | sed -n 's/.*"api": *\([0-9]*\).*/\1/p')"
gfx="$(sed -n 's/^GPU_ARCH:STRING=//p' "$build/CMakeCache.txt" 2>/dev/null || true)"
gfx="${gfx:-gfx12-generic}"
# the module is named after its targets and lists the processors it runs on (what the machine probes report): a
# generic target counts for every processor of its family (gfx12-generic: all RDNA4)
id="${gfx//;/-}"
id="${id//gfx12-generic/rdna4}"
gfx="${gfx//gfx12-generic/gfx1200;gfx1201}"
gfx_json="$(tr ';' '\n' <<<"$gfx" | sed 's/.*/"&"/' | paste -sd, -)"
# what the app calls the module: its device (the architecture it is built for) and the version of Korat's code for it
# (engine/src/device/modules.json), then the GPU runtime it runs on
modinfo() { python3 -c 'import json,sys; m=json.load(open(sys.argv[1])).get(sys.argv[2], {}); print(m.get(sys.argv[3], sys.argv[4]))' "$ROOT/engine/src/device/modules.json" "$id" "$1" "$2"; }
device="$(modinfo device "$id")"
korat="$(modinfo korat 1.0)"
arch="$(uname -m)"
commit="${KORAT_COMMIT:-$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)}"
built="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$out"
glibc='/(libc|libm|libmvec|libpthread|libdl|librt|libresolv|libutil|ld-linux[^/]*)\.so'
for f in LICENSE THIRD-PARTY-NOTICES.md THIRD-PARTY-LICENSES.md; do
  [[ -f "$ROOT/$f" ]] || { echo "missing $ROOT/$f (scripts/third-party-licenses.py writes THIRD-PARTY-LICENSES.md)"; exit 1; }
done
# legal DIR FILE...: Korat's license and notices into DIR, and into DIR/licenses the Debian copyright file of the package
# each FILE (a bundled library, or a header compiled in) comes from, with its source package in SOURCES.txt
legal() {
  local dir="$1"; shift
  cp "$ROOT/LICENSE" "$ROOT/THIRD-PARTY-NOTICES.md" "$ROOT/THIRD-PARTY-LICENSES.md" "$dir/"
  mkdir -p "$dir/licenses"
  printf '%s\n' "# file  binary package  source package  source version (https://launchpad.net/ubuntu/+source/<source package>/<version>)" > "$dir/licenses/SOURCES.txt"
  local f pkg src
  for f in $(for f in "$@"; do readlink -f "$f"; done | sort -u); do
    pkg="$(dpkg-query -S "$(readlink -f "$f")" 2>/dev/null | head -n 1 | cut -d: -f1 || true)"
    [[ -n "$pkg" ]] || { echo "$f: not from a Debian package, its license is not known"; exit 1; }
    [[ -f "/usr/share/doc/$pkg/copyright" ]] || { echo "$f: package $pkg has no /usr/share/doc/$pkg/copyright"; exit 1; }
    cp "/usr/share/doc/$pkg/copyright" "$dir/licenses/$pkg.copyright"
    src="$(dpkg-query -W -f='${source:Package} ${source:Version}' "$pkg")"
    printf '%s  %s  %s\n' "$(basename "$f")" "$pkg" "$src" >> "$dir/licenses/SOURCES.txt"
  done
}
# the trunk's C++ runtime (the HIP runtime needs it as well): in the trunk, not in any module
cxx='/(libstdc\+\+|libgcc_s)\.so'

# ---- trunk
name="korat-backend-$version"
d="$stage/$name"
mkdir -p "$d/data" "$d/lib"
cp "$serve" "$engine" "$llm" "$d/"
cxxlibs="$({ ldd "$engine"; ldd "$llm"; } | awk '/=> \//{print $3}' | grep -E "$cxx" | sort -u)"
for l in $cxxlibs; do cp -L "$l" "$d/lib/"; done
# tokenizers (as scripts/install.sh fetches them)
for t in qwen3vl_tokenizer.json qwen35_tokenizer.json; do
  if [[ -f "$HOME/Korat-data/$t" ]]; then cp "$HOME/Korat-data/$t" "$d/data/"; fi
done
[[ -f "$d/data/qwen3vl_tokenizer.json" ]] || curl -fsSL -o "$d/data/qwen3vl_tokenizer.json" "https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/main/processor/tokenizer.json"
[[ -f "$d/data/qwen35_tokenizer.json" ]] || curl -fsSL -o "$d/data/qwen35_tokenizer.json" "https://huggingface.co/unsloth/MOSS-Image-SFT-FP8/resolve/main/tokenizer/tokenizer.json"
nlohmann="$(echo '#include <nlohmann/json.hpp>' | c++ -x c++ -M - 2>/dev/null | tr ' \\' '\n\n' | grep -m1 '/nlohmann/json.hpp$' || echo /usr/include/nlohmann/json.hpp)"
legal "$d" $cxxlibs "$nlohmann"
cat > "$d/manifest.json" <<JSON
{"name": "korat-backend", "version": "$version", "api": $api, "os": "linux", "arch": "$arch", "gpu_modules": true, "modules": ["$id"],
 "commit": "$commit", "built": "$built"}
JSON
trunk="$out/$name-linux-$arch.tar.gz"
tar -czf "$trunk" -C "$stage" "$name"
echo "$trunk ($(du -h "$trunk" | cut -f1), trunk)"

# ---- GPU module: libkorat-gpu.so and everything it loads, transitively, but glibc and the trunk's C++ runtime;
# comgr too, which HIP opens by itself to read code objects
hip="$(ldd "$module" | awk '$1 ~ /^libamdhip64\.so\./ {print $3; exit}')"
[[ -n "$hip" ]] || { echo "$module does not link the HIP runtime"; exit 1; }
comgr=""
for c in libamd_comgr.so.3 libamd_comgr.so.2; do
  comgr="$(ldconfig -p | awk -v n="$c" '$1 == n {print $NF; exit}')"
  [[ -n "$comgr" ]] && break
done
[[ -n "$comgr" ]] || { echo "no libamd_comgr on this machine (HIP needs it to load code objects)"; exit 1; }
# the HIP runtime's version: its package's (Debian / Ubuntu), else the file's own (libamdhip64.so.7.1.52801 -> 7.1)
hipver=""
if command -v dpkg-query >/dev/null 2>&1; then
  pkg="$(dpkg-query -S "$(readlink -f "$hip")" 2>/dev/null | head -n 1 | cut -d: -f1 || true)"
  [[ -n "$pkg" ]] && hipver="$(dpkg-query -W -f='${Version}' "$pkg" 2>/dev/null | sed 's/[-+~].*//' || true)"
fi
[[ -n "$hipver" ]] || hipver="$(basename "$(readlink -f "$hip")" | sed -n 's/^libamdhip64\.so\.\([0-9]*\.[0-9]*\).*/\1/p')"
mname="korat-module-$id-$version"
m="$stage/$mname"
mkdir -p "$m/lib"
cp "$module" "$comgr" "$m/lib/"
modlibs="$({ ldd "$module"; ldd "$comgr"; } | awk '/=> \//{print $3}' | sort -u | grep -Ev "$glibc|$cxx|/libkorat-gpu\.so")"
for l in $modlibs; do cp -L "$l" "$m/lib/"; done
libs="$(cd "$m/lib" && ls | sed 's/.*/"&"/' | paste -sd, -)"
legal "$m" "$comgr" $modlibs
label="$device Korat$korat+HIP$hipver"
cat > "$m/module.json" <<JSON
{"name": "korat-module", "id": "$id", "version": "$version", "os": "linux", "arch": "$arch", "vendor": "amd", "gfx": [$gfx_json],
 "device": "$device", "label": "$label", "kernels": "korat", "korat": "$korat", "runtime": "HIP $hipver", "libs": [$libs],
 "about": "$label", "commit": "$commit", "built": "$built"}
JSON
mfile="$out/$mname-linux-$arch.tar.gz"
tar -czf "$mfile" -C "$stage" "$mname"
echo "$mfile ($(du -h "$mfile" | cut -f1), GPU module $id: $(cd "$m/lib" && ls | wc -l) libraries, HIP $hipver)"
