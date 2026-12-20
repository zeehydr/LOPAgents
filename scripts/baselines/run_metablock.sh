#!/usr/bin/env bash
# MetaBlock baseline (image + metadata, end to end) with recipe R1, CE and LA, on two GPUs.
# GPU 0: ISIC 2019 + Derm7pt; GPU 1: ISIC 2018 + MILK10k folds. Writes into runs_r1 next to the other runs.
# Usage: bash scripts/baselines/run_metablock.sh [manifest_dir] [runs_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}
OUT=${2:-runs_r1}
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4"
mkdir -p "$OUT/logs"
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }

queue0() {
  for ds in isic2019 derm7pt; do for loss in ce la; do for seed in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python "$SRC/agents/train_metablock.py" --manifest "$M/$ds.csv" --loss $loss --seed $seed \
      --out "$OUT" $RECIPE $(extra_for $ds) > "$OUT/logs/metablock_${ds}_${loss}_s${seed}.log" 2>&1
  done; done; done
}
queue1() {
  for loss in ce la; do
    for seed in 0 1 2; do
      CUDA_VISIBLE_DEVICES=1 python "$SRC/agents/train_metablock.py" --manifest "$M/isic2018.csv" --loss $loss --seed $seed \
        --out "$OUT" $RECIPE > "$OUT/logs/metablock_isic2018_${loss}_s${seed}.log" 2>&1
    done
    for fold in 0 1 2 3 4; do
      CUDA_VISIBLE_DEVICES=1 python "$SRC/agents/train_metablock.py" --manifest "$M/milk10k.csv" --fold $fold --loss $loss \
        --seed 0 --out "$OUT" $RECIPE $(extra_for milk10k) > "$OUT/logs/metablock_milk10k_${loss}_f${fold}.log" 2>&1
    done
  done
}
queue0 & queue1 & wait
python "$SRC/evaluation/summarize_runs.py" --runs "$OUT" | tee "$OUT/summary_with_metablock.txt"
