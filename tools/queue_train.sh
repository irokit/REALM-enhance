#!/bin/bash
# Queue a training run and resume it automatically whenever the GPU is free.
#
# The job waits for enough free GPU memory, trains with periodic optimizer
# checkpoints (chkpnt<N>.pth), and if the process dies (OOM, preemption, manual
# kill) it re-queues: it waits for the GPU again and restarts from the newest
# checkpoint.  Running it detached keeps the job alive after the terminal
# closes:
#
#   setsid -f tools/queue_train.sh \
#     -s data/lerf/figurines -m output/lerf/figurines_voteonly_canonical_ft \
#     --config_file config/gaussian_dataset/train.json \
#     --train_split --eval --object_path object_mask_canonical_tau02 \
#     --iterations 40000 > /dev/null 2>&1 < /dev/null
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/data/conda_envs/gaussian_grouping/bin/python
NAME=queued_train
NEED_MIB=${NEED_MIB:-9000}        # free MiB required before starting
POLL=${POLL:-120}                # seconds between GPU checks
CKPT_EVERY=${CKPT_EVERY:-2000}    # checkpoint interval (iterations)
MAX_RETRIES=${MAX_RETRIES:-0}     # 0 = retry forever

# Model path is needed for the log name; keep the full argument list untouched.
ARGS=( "$@" )
MODEL_PATH=""
ITERATIONS=30000
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    -m|--model_path) MODEL_PATH="${ARGS[$((i + 1))]}" ;;
    --model_path=*) MODEL_PATH="${ARGS[$i]#--model_path=}" ;;
    --iterations) ITERATIONS="${ARGS[$((i + 1))]}" ;;
    --iterations=*) ITERATIONS="${ARGS[$i]#--iterations=}" ;;
  esac
done
if [ -n "$MODEL_PATH" ]; then
  NAME=$(basename "$MODEL_PATH")
  mkdir -p "$MODEL_PATH"
fi
LOG=logs/3scene/${NAME}_queue.log
mkdir -p logs/3scene

free_mib() {
  # Free MiB on the GPU with the most free memory (this host has several).
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1 - $2}' | sort -nr | head -1
}

pick_gpu() {
  # Index of the GPU with the most free memory.
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1, $2 - $3}' | sort -k2 -nr | head -1 | cut -d' ' -f1
}

wait_for_gpu() {
  echo "[$(date '+%F %T')] waiting for >= ${NEED_MIB} MiB free GPU memory" >> "$LOG"
  while :; do
    f=$(free_mib)
    if [ "${f:-0}" -ge "$NEED_MIB" ]; then
      echo "[$(date '+%F %T')] ${f} MiB free" >> "$LOG"
      return 0
    fi
    sleep "$POLL"
  done
}

latest_checkpoint() {
  # Highest-numbered chkpnt<N>.pth in the model folder, empty if none.
  if [ -n "$MODEL_PATH" ] && compgen -G "$MODEL_PATH/chkpnt*.pth" > /dev/null; then
    ls "$MODEL_PATH"/chkpnt*.pth \
      | sed 's/.*chkpnt\([0-9]*\)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-
  fi
}

TRAIN_ARGS=( "${ARGS[@]}" --checkpoint_iterations "$CKPT_EVERY" "$ITERATIONS" )
retry=0
while :; do
  wait_for_gpu
  GPU=$(pick_gpu)
  CKPT=$(latest_checkpoint)
  RUN_ARGS=( "${TRAIN_ARGS[@]}" )
  if [ -n "$CKPT" ]; then
    echo "[$(date '+%F %T')] resuming from ${CKPT}" >> "$LOG"
    RUN_ARGS+=( --start_checkpoint "$CKPT" )
  else
    echo "[$(date '+%F %T')] starting fresh" >> "$LOG"
  fi
  echo "[$(date '+%F %T')] using GPU ${GPU}" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u train.py "${RUN_ARGS[@]}" >> "$LOG" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    echo "[$(date '+%F %T')] training finished" >> "$LOG"
    break
  fi
  retry=$((retry + 1))
  echo "[$(date '+%F %T')] training exited with ${code} (retry ${retry})" >> "$LOG"
  if [ "$MAX_RETRIES" -gt 0 ] && [ "$retry" -ge "$MAX_RETRIES" ]; then
    echo "[$(date '+%F %T')] giving up after ${retry} retries" >> "$LOG"
    break
  fi
  sleep 30
done
