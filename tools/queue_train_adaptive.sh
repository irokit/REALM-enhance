#!/bin/bash
# Detached, SSH-safe training queue with adaptive GPU-memory budget.
#
# Starts with a small CUDA_VISIBLE_DEVICES budget (--min-free-mib) while other
# jobs occupy the GPUs, and raises the budget (--max-free-mib) as memory frees
# up: on each restart from the latest checkpoint it waits for at least the
# requested free memory, so a freed GPU is picked automatically and larger
# chunks/batch sizes become affordable.  Runs under setsid/nohup so SSH
# disconnection never interrupts it.
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/data/conda_envs/gaussian_grouping/bin/python
NAME=adaptive_train
MIN_FREE=${MIN_FREE:-9000}         # MiB required to start a run
MAX_FREE=${MAX_FREE:-9000}         # MiB ceiling; raised by --grow-to when GPU frees
GROW_TO=${GROW_TO:-0}              # MiB target free threshold to "expand" (0=off)
POLL=${POLL:-120}
CKPT_EVERY=${CKPT_EVERY:-2000}
MAX_RETRIES=${MAX_RETRIES:-0}

RAW=( "$@" )
ARGS=()
MODEL_PATH=""
ITERATIONS=30000
SKIP_NEXT=0
for ((i = 0; i < ${#RAW[@]}; i++)); do
  if [ "$SKIP_NEXT" = 1 ]; then SKIP_NEXT=0; continue; fi
  item="${RAW[$i]}"
  case "$item" in
    -m|--model_path) MODEL_PATH="${RAW[$((i + 1))]}" ; ARGS+=( "$item" "${RAW[$((i + 1))]}" ) ; SKIP_NEXT=1 ;;
    --model_path=*) MODEL_PATH="${item#--model_path=}" ; ARGS+=( "$item" ) ;;
    --iterations) ITERATIONS="${RAW[$((i + 1))]}" ; ARGS+=( "$item" "${RAW[$((i + 1))]}" ) ; SKIP_NEXT=1 ;;
    --iterations=*) ITERATIONS="${item#--iterations=}" ; ARGS+=( "$item" ) ;;
    --min-free-mib) MIN_FREE="${RAW[$((i + 1))]}" ; SKIP_NEXT=1 ;;
    --max-free-mib) MAX_FREE="${RAW[$((i + 1))]}" ; SKIP_NEXT=1 ;;
    --grow-to) GROW_TO="${RAW[$((i + 1))]}" ; SKIP_NEXT=1 ;;
    --poll) POLL="${RAW[$((i + 1))]}" ; SKIP_NEXT=1 ;;
    --ckpt-every) CKPT_EVERY="${RAW[$((i + 1))]}" ; SKIP_NEXT=1 ;;
    *) ARGS+=( "$item" ) ;;
  esac
done
if [ -n "$MODEL_PATH" ]; then
  NAME=$(basename "$MODEL_PATH")
  mkdir -p "$MODEL_PATH"
fi
LOG=logs/3scene/${NAME}_queue.log
mkdir -p logs/3scene

free_mib() {
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1 - $2}' | sort -nr | head -1
}

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1, $2 - $3}' | sort -k2 -nr | head -1 | cut -d' ' -f1
}

wait_for_gpu() {
  local need=$1
  echo "[$(date '+%F %T')] waiting for >= ${need} MiB free GPU memory" >> "$LOG"
  while :; do
    local f
    local f min_needed
    f=$(free_mib)
    min_needed=$(( need > 9000 ? need : 9000 ))
    if [ "${f:-0}" -ge "$min_needed" ]; then
      echo "[$(date '+%F %T')] ${f} MiB free (need ${need}, floor ${min_needed})" >> "$LOG"
      return 0
    fi
    sleep "$POLL"
  done
}

latest_checkpoint() {
  if [ -n "$MODEL_PATH" ] && compgen -G "$MODEL_PATH/chkpnt*.pth" > /dev/null; then
    ls "$MODEL_PATH"/chkpnt*.pth \
      | sed 's/.*chkpnt\([0-9]*\)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-
  fi
}

TRAIN_ARGS=( "${ARGS[@]}" --checkpoint_iterations "$CKPT_EVERY" "$ITERATIONS" )
retry=0
budget=$MIN_FREE
while :; do
  f=$(free_mib)
  # Adaptive expansion: track actually available memory so that each (possibly
  # OOM-resumed) run can use more headroom as other jobs release their GPUs.
  # Leave a 1 GiB safety margin; never exceed GROW_TO.
  if [ "$GROW_TO" -gt 0 ] && [ "${f:-0}" -gt "$budget" ]; then
    new_budget=$(( f - 1024 ))
    [ "$new_budget" -gt "$GROW_TO" ] && new_budget=$GROW_TO
    if [ "$new_budget" -gt "$budget" ]; then
      budget=$new_budget
      echo "[$(date '+%F %T')] memory freed (${f} MiB): raising budget to ${budget} MiB" >> "$LOG"
    fi
  fi
  wait_for_gpu "$budget"
  GPU=$(pick_gpu)
  CKPT=$(latest_checkpoint)
  RUN_ARGS=( "${TRAIN_ARGS[@]}" )
  if [ -n "$CKPT" ]; then
    echo "[$(date '+%F %T')] resuming from ${CKPT}" >> "$LOG"
    RUN_ARGS+=( --start_checkpoint "$CKPT" )
  else
    echo "[$(date '+%F %T')] starting fresh (budget ${budget} MiB)" >> "$LOG"
  fi
  echo "[$(date '+%F %T')] using GPU ${GPU}, budget ${budget} MiB" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}" \
    CAM_DEVICE="${CAM_DEVICE:-cpu}" \
    "$PY" -u train.py "${RUN_ARGS[@]}" >> "$LOG" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    echo "[$(date '+%F %T')] training finished" >> "$LOG"
    break
  fi
  retry=$((retry + 1))
  echo "[$(date '+%F %T')] training exited with ${code} (retry ${retry})" >> "$LOG"
  sleep 30
  if [ "$MAX_RETRIES" -gt 0 ] && [ "$retry" -ge "$MAX_RETRIES" ]; then
    echo "[$(date '+%F %T')] giving up after ${retry} retries" >> "$LOG"
    break
  fi
  # Re-check free memory before retrying: a newly freed GPU may allow growth.
  sleep 30
done
