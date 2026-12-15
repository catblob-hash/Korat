#!/usr/bin/env bash
# A trunk program (CMakeLists.txt korat_trunk_program) must not carry GPU code, must not name a GPU runtime itself (the
# GPU module brings it) and must load: every symbol it leaves undefined is the module's or its runtime's.
set -euo pipefail
exe="$1"
if readelf -S -W "$exe" | grep -q 'hip_fatbin'; then echo "$exe: carries GPU code (it belongs in the GPU module)"; exit 1; fi
needed="$(readelf -d -W "$exe" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
if grep -Eq '^(libamdhip64|libhsa-runtime64|libcudart|libcuda)\.' <<<"$needed"; then
  echo "$exe: names a GPU runtime ($(tr '\n' ' ' <<<"$needed"))"; exit 1
fi
grep -qx 'libkorat-gpu.so' <<<"$needed" || { echo "$exe: does not load the GPU module"; exit 1; }
if readelf -r -W "$exe" | awk '/^Relocation section/ {plt = ($3 == "'"'"'.rela.plt'"'"'")} plt && /R_X86_64_NONE/ {bad = 1} END {exit !bad}'; then
  echo "$exe: empty PLT relocations (a call the linker could not bind)"; exit 1
fi
undef="$(ldd -r "$exe" 2>&1 | grep -i 'undefined symbol' || true)"
if [[ -n "$undef" ]]; then echo "$exe: unresolved symbols"; head -20 <<<"$undef"; exit 1; fi
