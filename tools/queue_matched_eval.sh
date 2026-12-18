#!/bin/bash
# Queue a full Hungarian-matched re-evaluation of every figurines checkpoint.
# Waits until the GPU has enough free memory (other jobs may be running), then
# runs tools/eval_3scene.py, which now reports both the legacy fixed-id mIoU and
# the ID-invariant matched mIoU.
set -u
cd /data/jqg/REALM-Code || exit 1

PY=/data/conda_envs/gaussian_grouping/bin/python
OUT=logs/3scene/scores_figurines_matched.json
LOG=logs/3scene/eval_figurines_matched.log
NEED_MIB=${NEED_MIB:-9000}        # free MiB required before starting
POLL=${POLL:-120}                 # seconds between checks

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

echo "[$(date '+%F %T')] waiting for >= ${NEED_MIB} MiB free GPU memory" >> "$LOG"
while :; do
  f=$(free_mib)
  if [ "${f:-0}" -ge "$NEED_MIB" ]; then
    echo "[$(date '+%F %T')] ${f} MiB free, starting" >> "$LOG"
    break
  fi
  sleep "$POLL"
done

MODELS="orig=output/lerf/figurines:30000
voteonly=output/lerf/figurines_voteonly:30000
VS=output/lerf/figurines_vs:30000
D2=output/lerf/figurines_d2:30000
DG=output/lerf/figurines_dg:30000
VSDG=output/lerf/figurines_vsdg:30000
orig_scale=output/postprocess/figurines_orig/scale:30000
orig_adaptive=output/postprocess/figurines_orig/adaptive:30000
orig_bridge=output/postprocess/figurines_orig/bridge:30000
voteonly_scale=output/postprocess/figurines_voteonly/scale:30000
voteonly_adaptive=output/postprocess/figurines_voteonly/adaptive:30000
voteonly_bridge=output/postprocess/figurines_voteonly/bridge:30000"

# One checkpoint per invocation: GPU memory is released between runs, so the
# queue survives a busy machine and partial results are kept.
ARGS=()
while IFS= read -r line; do ARGS+=( "$line" ); done <<< "$MODELS"
for entry in "${ARGS[@]}"; do
  name=${entry%%=*}
  echo "[$(date '+%F %T')] evaluating ${name}" >> "$LOG"
  # wait again in case another job grabbed memory meanwhile
  while [ "$(free_mib)" -lt "$NEED_MIB" ]; do sleep "$POLL"; done
  GPU=$(pick_gpu)
  echo "[$(date '+%F %T')] using GPU ${GPU}" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u tools/eval_3scene.py --models "$entry" --out "logs/3scene/matched_${name}.json" \
    >> "$LOG" 2>&1 || echo "[$(date '+%F %T')] ${name} FAILED" >> "$LOG"
done

# merge partial results
"$PY" - <<'PY' >> "$LOG" 2>&1
import glob, json, os
merged = {}
for p in sorted(glob.glob("logs/3scene/matched_*.json")):
    name = os.path.basename(p)[len("matched_"):-len(".json")]
    if name == "":
        continue
    try:
        merged.update(json.load(open(p)))
    except Exception as e:
        print("skip", p, e)
json.dump(merged, open("logs/3scene/scores_figurines_matched.json", "w"), indent=2)
print("merged", len(merged), "models")
PY
echo "[$(date '+%F %T')] done" >> "$LOG"
