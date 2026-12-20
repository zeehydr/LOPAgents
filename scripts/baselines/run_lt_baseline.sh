#!/usr/bin/env bash
# Run a long-tail baseline on our splits: all seeds / folds of the given datasets, on the given GPUs.
# Safe to start on SEVERAL NODES at once (shared filesystem): every GPU worker walks the same job list and claims a
# job with an atomic lock directory (runs/locks/<dataset>_<run>), so each run is trained by exactly one process.
# Finished runs (test_metrics.json present) are skipped; a failed run releases its lock so it can be retried.
# Usage: bash scripts/baselines/run_lt_baseline.sh METHOD "GPU_IDS" DATASET [DATASET ...]
#   METHOD = ecl | bcl | ride | explicd | b4la
#   e.g. on both nodes: bash scripts/baselines/run_lt_baseline.sh ride "0 1" isic2019 isic2018 milk10k derm7pt
# Env: M (manifests dir, default manifests), R (runs dir, default runs_r1)
# If you kill a run by hand, delete its lock: rm -r runs_r1/locks/<dataset>_<run>
# Runs whose log changed in the last 15 min are treated as still training and skipped; start the script again later
# to pick up anything skipped.
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
METHOD=$1; GPUS=($2); shift 2; DATASETS=("$@")
M=${M:-manifests}; R=${R:-runs_r1}
SCRIPT="$SRC/baselines/train_$METHOD.py"
[ -f "$SCRIPT" ] || { echo "MISSING SCRIPT: $SCRIPT"; exit 1; }
mkdir -p "$R/logs" "$R/locks"
HOST=$(hostname)
jobs=()
for ds in "${DATASETS[@]}"; do
  if [ "$ds" = milk10k ]; then for f in 0 1 2 3 4; do jobs+=("$ds --fold $f --seed 0|${METHOD}_fold${f}_seed0"); done
  else for s in 0 1 2; do jobs+=("$ds --seed $s|${METHOD}_seed$s"); done; fi
done
for gpu in "${GPUS[@]}"; do
  ( for job in "${jobs[@]}"; do
      spec=${job%%|*}; name=${job##*|}; ds=${spec%% *}; args=${spec#* }
      [ -f "$R/$ds/$name/test_metrics.json" ] && continue
      # a log written in the last 15 min without a result = a run still training (e.g. started by the old runner)
      [ -n "$(find "$R/logs/${ds}_${name}.log" -mmin -15 2>/dev/null)" ] && { echo "$HOST: $ds/$name looks active, skipped"; continue; }
      lock="$R/locks/${ds}_${name}"
      mkdir "$lock" 2>/dev/null || continue            # someone else (this or another node) has it
      echo "$HOST GPU $gpu $(date '+%F %T')" > "$lock/owner"
      if [ -f "$R/$ds/$name/test_metrics.json" ]; then rm -r "$lock"; continue; fi   # finished meanwhile
      echo "$HOST GPU $gpu: $ds/$name"
      if CUDA_VISIBLE_DEVICES=$gpu python "$SCRIPT" --manifest "$M/$ds.csv" --out "$R" $args \
           > "$R/logs/${ds}_${name}.log" 2>&1; then
        echo "$HOST GPU $gpu: finished $ds/$name"
      else
        echo "FAILED $ds/$name on $HOST GPU $gpu (see $R/logs/${ds}_${name}.log):"
        grep -v -i "warn" "$R/logs/${ds}_${name}.log" | tail -n 6 | sed 's/^/    /'
      fi
      rm -r "$lock"
    done ) &
done
wait
echo "$HOST done: $METHOD on ${DATASETS[*]}"
