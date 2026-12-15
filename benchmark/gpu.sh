#!/bin/sh
# One GPU job at a time on the measurement machine.
#   gpu.sh [-t SECS] cmd args...
# Holds an exclusive lock while cmd runs (so two measurements never overlap), kills it after the timeout (default
# 300 s, the wait for the lock not counted) and makes it the preferred OOM victim. Never build under the lock.
# GPU_LOCK: the lock file (default ~/.kf-gpu.lock, which the box's other tools take too).
T=${GPU_TIMEOUT:-300}
if [ "$1" = "-t" ]; then T=$2; shift 2; fi
exec flock "${GPU_LOCK:-$HOME/.kf-gpu.lock}" timeout -k 5 "$T" choom -n 1000 -- "$@"
