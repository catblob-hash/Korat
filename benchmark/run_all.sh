#!/usr/bin/env bash
# The whole benchmark on the GPU machine, one level after another, into one results folder:
#
#   run_all.sh <results dir> [e2e] [llm] [graph]      (default: all three)
#
# Before: env/setup_*.sh (rivals, Korat's release packages, model links); nothing else using the GPU or loading the
# CPU. Every GPU job takes gpu.sh's lock. The conditions (env/versions.sh) are recorded at the start and the end.
set -uo pipefail
R=$(mkdir -p "${1:?results dir}" && cd "$1" && pwd); shift
H=$(cd "$(dirname "$0")" && pwd)
parts=${*:-e2e llm graph}
"$H/env/versions.sh" > "$R/env.start.json"
for p in $parts; do
  echo "$(date +%T) $p" >> "$R/run.log"
  case $p in
    e2e) "$H/e2e/run_all.sh" "$R/e2e" 3 ;;
    llm) "$H/llm/run_all.sh" "$R/llm" qwen3.5-9b ;;
    graph) "$H/graph/run_all.sh" "$R/graph" ;;
  esac
done
"$H/env/versions.sh" > "$R/env.end.json"
echo "$(date +%T) done" >> "$R/run.log"
