#!/bin/bash
# Whole-file round trip: pack -> verify (CPU + GPU) -> unpack -> byte compare (exact) / zdiff (value) -> delete.
#   roundtrip.sh WZ_BIN OUT_DIR exact|value FILE...
W=$1; O=$2; M=$3; shift 3
PY=${PY:-python3}
here=$(cd "$(dirname "$0")" && pwd)
for f in "$@"; do
  n=$(basename "$f")
  echo "=== $n $M $(date +%T)"
  x=""; [ "$M" = exact ] && x="--exact"
  t0=$(date +%s%N)
  choom -n 1000 -- $W pack "$f" "$O/$n.wz" $x --quiet || { echo PACK_FAIL; continue; }
  echo "pack $(( ($(date +%s%N) - t0) / 1000000 )) ms"
  ls -l "$f" "$O/$n.wz" | awk '{print $5, $9}'
  $W stats "$O/$n.wz" | tail -n 25
  choom -n 1000 -- ~/kforge/scripts/gpu.sh -t 1200 $W verify "$O/$n.wz" "$f" --gpu 2>&1 | tail -n 4
  t0=$(date +%s%N)
  $W unpack "$O/$n.wz" "$O/$n.out" || echo UNPACK_FAIL
  echo "unpack $(( ($(date +%s%N) - t0) / 1000000 )) ms"
  if [ "$M" = exact ]; then cmp "$f" "$O/$n.out" && echo "CMP_IDENTICAL"; else $PY -I "$here/zdiff.py" "$f" "$O/$n.out"; fi
  rm -f "$O/$n.wz" "$O/$n.out"
done
