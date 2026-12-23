#!/bin/bash
# Launch a long-running job with nohup + setsid so it survives SSH disconnect.
# Usage: tools/launch_detached.sh <log_file> <command...>
set -u
LOG="$1"; shift
mkdir -p "$(dirname "$LOG")"
nohup setsid "$@" >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "detached pid=$PID log=$LOG"
