#!/usr/bin/env bash
# Every end-to-end case, one GPU-lock hold per case: run_all.sh <out dir> [runs] [case ...]
set -uo pipefail
OUT=${1:?out dir}; RUNS=${2:-3}; shift 2 2>/dev/null || shift $#
E=$(cd "$(dirname "$0")" && pwd)
PY=${BENCH_ROOT:-$HOME/bench}/venv/rocm/bin/python
mkdir -p "$OUT"
ids=${*:-$("$PY" -c "import sys; sys.path.insert(0, '$E'); import cases; print(' '.join(cases.all_ids(False)))")}
for id in $ids; do
  echo "$(date +%T) $id" >> "$OUT/run.log"
  "$(cd "$(dirname "$0")/.." && pwd)/gpu.sh" -t 5400 "$PY" "$E/run.py" "$id" "$OUT" --runs "$RUNS" 2>> "$OUT/run.log"
done
echo "$(date +%T) done" >> "$OUT/run.log"
