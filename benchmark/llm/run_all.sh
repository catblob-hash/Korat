#!/usr/bin/env bash
# Every LLM scenario on every implementation, one GPU-lock hold per implementation:
# run_all.sh <out dir> [model] [impl ...]
set -uo pipefail
OUT=${1:?out dir}; M=${2:-qwen3.5-9b}; shift 2 2>/dev/null || shift $#
L=$(cd "$(dirname "$0")" && pwd)
PY=${BENCH_ROOT:-$HOME/bench}/venv/vllm-main/bin/python   # client: aiohttp + tokenizers
mkdir -p "$OUT"
for impl in ${*:-korat korat-w8a16 vllm sglang}; do
  echo "$(date +%T) $impl $M" >> "$OUT/run.log"
  "$(cd "$(dirname "$0")/.." && pwd)/gpu.sh" -t 14400 "$PY" "$L/run.py" "$impl" "$M" "$OUT" 2>> "$OUT/run.log"
done
echo "$(date +%T) done" >> "$OUT/run.log"
