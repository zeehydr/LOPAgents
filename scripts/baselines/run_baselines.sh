#!/usr/bin/env bash
# Queue the image-only baselines (CE and logit adjustment) on two GPUs.
# GPU 0: ISIC 2019 + Derm7pt; GPU 1: ISIC 2018 + MILK10k (5 folds). Runs inside a queue are sequential.
# Usage: bash scripts/baselines/run_baselines.sh [manifest_dir] [out_dir]
# If huggingface.co is blocked, export HF_ENDPOINT=https://hf-mirror.com before running.
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
# After the first download the weights are cached; HF_HUB_OFFLINE=1 then keeps all runs offline.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}
OUT=${2:-runs_r1}
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4"   # recipe R1, chosen by the validation-only sweep
EXTRA=${EXTRA:-}          # e.g. EXTRA="--pretrained-file /path/efficientnet_b0.safetensors"
mkdir -p "$OUT/logs"

queue0() {
  for ds in isic2019 derm7pt; do
    for loss in ce la; do
      for seed in 0 1 2; do
        CUDA_VISIBLE_DEVICES=0 python "$SRC/agents/train_baseline.py" --manifest "$M/$ds.csv" --loss $loss \
          --seed $seed --out "$OUT" $RECIPE $EXTRA > "$OUT/logs/${ds}_${loss}_s${seed}.log" 2>&1
      done
    done
  done
}

queue1() {
  for loss in ce la; do
    for seed in 0 1 2; do
      CUDA_VISIBLE_DEVICES=1 python "$SRC/agents/train_baseline.py" --manifest "$M/isic2018.csv" --loss $loss \
        --seed $seed --out "$OUT" $RECIPE $EXTRA > "$OUT/logs/isic2018_${loss}_s${seed}.log" 2>&1
    done
    for fold in 0 1 2 3 4; do
      CUDA_VISIBLE_DEVICES=1 python "$SRC/agents/train_baseline.py" --manifest "$M/milk10k.csv" --fold $fold \
        --loss $loss --seed 0 --out "$OUT" $RECIPE $EXTRA > "$OUT/logs/milk10k_${loss}_f${fold}.log" 2>&1
    done
  done
}

queue0 &
queue1 &
wait
python "$SRC/evaluation/summarize_runs.py" --runs "$OUT" | tee "$OUT/summary.txt"
