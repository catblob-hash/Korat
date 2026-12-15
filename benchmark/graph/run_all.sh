#!/usr/bin/env bash
# Every per-graph case on every implementation, chunk by chunk (one kind of one model), each implementation right
# after the other on the same chunk so they meet the same GPU state:
#
#   run_all.sh <out dir> [cases.json]
#
# korat        engine kernels (korat_graph, built by build.sh against the release's engine tree)
# rocm         PyTorch 2.15 / ROCm 10.2: hipBLASLt, MIOpen, AOTriton (rocm_graph.py); GEMMs also with TunableOp
# comfy        comfy_kitchen's int8 / fp8 GEMMs (ComfyUI master's pinned version; rocm_graph.py, rocm venv)
# vllm         vLLM main's kernels (Triton scaled_mm, attention, decode attention, fused_moe; rocm_graph.py) and the
#              stronger ones a vLLM install carries: aiter / FlyDSL / flash-attn attention (strong_attn.py), its FLA
#              GatedDeltaNet layer core (strong_gdn.py), fused_moe tuned on this GPU (strong_moe.py)
# sglang       SGLang main's decode attention (rocm_graph.py)
set -uo pipefail
OUT=${1:?out dir}
B=${BENCH_ROOT:-$HOME/bench}
G=$(cd "$(dirname "$0")" && pwd)
LOCK="$G/../gpu.sh"
CASES=${2:-$OUT/cases.json}
mkdir -p "$OUT"
[ -f "$CASES" ] || python3 "$G/cases.py" > "$CASES"
vram() { cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1; }
vllm() { ( . "$B/venv/vllm-main/env.sh"; "$LOCK" -t "$1" "$B/venv/vllm-main/bin/python" "${@:2}" ); }
chunks=$(python3 -c "
import json; seen=[]
for c in json.load(open('$CASES')):
    k=c['kind']+'/'+c['model']+'/'
    if k not in seen: seen.append(k)
print(' '.join(seen))")
for ch in $chunks; do
  kind=${ch%%/*}
  echo "$(date +%T) $ch vram_used=$(vram)" >> "$OUT/run.log"
  "$LOCK" -t 1800 "$B/korat-graph/korat_graph" "$CASES" "$ch" >> "$OUT/korat.jsonl" 2>> "$OUT/korat.err"
  "$LOCK" -t 3600 "$B/venv/rocm/bin/python" "$G/rocm_graph.py" "$CASES" --only "$ch" >> "$OUT/rocm.jsonl" 2>> "$OUT/rocm.err"
  case $kind in
    gemm|gemv)
      "$LOCK" -t 7200 "$B/venv/rocm/bin/python" "$G/rocm_graph.py" "$CASES" --only "$ch" --tunableop \
        >> "$OUT/rocm_tunableop.jsonl" 2>> "$OUT/rocm_tunableop.err"
      vllm 3600 "$G/rocm_graph.py" "$CASES" --only "$ch" --only-impl vllm- >> "$OUT/vllm.jsonl" 2>> "$OUT/vllm.err" ;;
    attn|gdn|moe)
      vllm 3600 "$G/rocm_graph.py" "$CASES" --only "$ch" >> "$OUT/vllm.jsonl" 2>> "$OUT/vllm.err" ;;
    attn_dec)  # one process per kernel: a GPU fault in one must not lose the others' results
      for p in sdpa flash-attn vllm-rocm-attn "vllm-triton-attn(block16)" "vllm-triton-attn(block528)"; do
        vllm 1800 "$G/rocm_graph.py" "$CASES" --only "$ch" --only-impl "$p" >> "$OUT/vllm.jsonl" 2>> "$OUT/vllm.err"
      done ;;
  esac
  case $kind in
    attn) vllm 3600 "$G/strong_attn.py" "$CASES" --only "$ch" >> "$OUT/vllm_strong.jsonl" 2>> "$OUT/vllm_strong.err" ;;
    gdn) vllm 3600 "$G/strong_gdn.py" "$CASES" --only "$ch" >> "$OUT/vllm_strong.jsonl" 2>> "$OUT/vllm_strong.err" ;;
    moe) vllm 7200 "$G/strong_moe.py" "$CASES" --only "$ch" >> "$OUT/vllm_strong.jsonl" 2>> "$OUT/vllm_strong.err" ;;
    attn_dec)  # SGLang's decode kernel (its own venv)
      ( . "$B/venv/sglang-main/env.sh"; "$LOCK" -t 1800 "$B/venv/sglang-main/bin/python" "$G/rocm_graph.py" "$CASES" \
        --only "$ch" --only-impl sglang- >> "$OUT/sglang.jsonl" 2>> "$OUT/sglang.err" ) ;;
  esac
done
echo "$(date +%T) done" >> "$OUT/run.log"
