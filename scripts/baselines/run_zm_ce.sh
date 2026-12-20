#!/usr/bin/env bash
# CE baseline with the same MLP head as the final triage (image-only, metadata zeroed) -> fair "CE" row.
# Start it when run_head.sh has finished its GPU part. Skips runs that already exist.
# Usage: bash scripts/baselines/run_zm_ce.sh [manifest_dir] [runs_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}; R=${2:-runs_r1}
mkdir -p "$R/logs"
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4 --loss ce --fusion concat --zero-meta"
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }
run() {  # gpu dataset run_suffix args...
  [ -f "$R/$2/concat-zerometa_ce$3/test_metrics.json" ] && return
  CUDA_VISIBLE_DEVICES=$1 python "$SRC/agents/train_metablock.py" --manifest "$M/$2.csv" --out "$R" $RECIPE $(extra_for $2) "${@:4}" \
    > "$R/logs/zmce_$2$3.log" 2>&1
}
( for s in 0 1 2; do run 0 isic2019 _seed$s --seed $s; done
  for s in 0 1 2; do run 0 derm7pt _seed$s --seed $s; done ) &
( for s in 0 1 2; do run 1 isic2018 _seed$s --seed $s; done
  for f in 0 1 2 3 4; do run 1 milk10k _fold${f}_seed0 --fold $f --seed 0; done ) &
wait
python "$SRC/evaluation/summarize_runs.py" --runs "$R" > "$R/summary_zm_ce.txt" 2>&1
echo "done: $R/summary_zm_ce.txt"
