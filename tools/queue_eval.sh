#!/bin/bash
# Queue an evaluation and retry it automatically whenever the GPU is free.
#
# The job waits for enough free GPU memory, picks the emptiest GPU and runs
# tools/eval_3scene.py.  If the run fails (e.g. CUDA OOM from another job
# grabbing memory mid-run) it re-queues and retries, so a busy shared host
# needs no babysitting.  Run it detached to survive terminal close:
#
#   setsid -f tools/queue_eval.sh \
#     --models voteonly_canonical_ft=output/lerf/figurines_voteonly_canonical_ft:40000 \
#     --object-path object_mask \
#     --out logs/3scene/matched_voteonly_canonical_ft_rawgt.json > /dev/null 2>&1 < /dev/null
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/data/conda_envs/gaussian_grouping/bin/python
NEED_MIB=${NEED_MIB:-9000}        # free MiB required before starting
POLL=${POLL:-120}                # seconds between GPU checks
MAX_RETRIES=${MAX_RETRIES:-0}     # 0 = retry forever
LOG_NAME=${LOG_NAME:-queued_eval}
OUT=""
ARGS=( "$@" )
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --out) OUT="${ARGS[$((i + 1))]}" ;;
    --out=*) OUT="${ARGS[$i]#--out=}" ;;
  esac
done
if [ -n "$OUT" ]; then
  LOG_NAME=$(basename "$OUT" .json)
fi
LOG=logs/3scene/${LOG_NAME}.log
mkdir -p logs/3scene

free_mib() {
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1 - $2}' | sort -nr | head -1
}

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1, $2 - $3}' | sort -k2 -nr | head -1 | cut -d' ' -f1
}

retry=0
while :; do
  echo "[$(date '+%F %T')] waiting for >= ${NEED_MIB} MiB free GPU memory" >> "$LOG"
  while :; do
    f=$(free_mib)
    if [ "${f:-0}" -ge "$NEED_MIB" ]; then
      echo "[$(date '+%F %T')] ${f} MiB free" >> "$LOG"
      break
    fi
    sleep "$POLL"
  done
  GPU=$(pick_gpu)
  echo "[$(date '+%F %T')] using GPU ${GPU}" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u tools/eval_3scene.py "${ARGS[@]}" >> "$LOG" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    echo "[$(date '+%F %T')] evaluation finished" >> "$LOG"
    break
  fi
  retry=$((retry + 1))
  echo "[$(date '+%F %T')] evaluation exited with ${code} (retry ${retry})" >> "$LOG"
  if [ "$MAX_RETRIES" -gt 0 ] && [ "$retry" -ge "$MAX_RETRIES" ]; then
    echo "[$(date '+%F %T')] giving up after ${retry} retries" >> "$LOG"
    break
  fi
  sleep 30
done
