#!/usr/bin/env bash
# Recipe check for the shared training recipe. Validation only: --no-test, so the test sets are never seen.
# Cross-entropy, seed 0. Compared against the current recipe (R0 = your existing runs/).
#   R1: lr 3e-4, 30 epochs, no early stop, EMA
#   R2: lr 1e-4, 30 epochs, no early stop, EMA
#   R3: R1 + label smoothing 0.1 + stochastic depth 0.2
# Usage: bash scripts/analysis/sweep_recipe.sh [manifest_dir] [out_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}
OUT=${2:-runs_sweep}
mkdir -p "$OUT/logs"
COMMON="--loss ce --seed 0 --epochs 30 --patience 0 --ema --no-test --out $OUT"
declare -A R=(
  [R1]="--lr 3e-4"
  [R2]="--lr 1e-4"
  [R3]="--lr 3e-4 --label-smoothing 0.1 --drop-path 0.2"
)

run() {  # gpu dataset recipe [extra]
  local gpu=$1 ds=$2 r=$3 extra=${4:-}
  CUDA_VISIBLE_DEVICES=$gpu python "$SRC/agents/train_baseline.py" --manifest "$M/$ds.csv" $COMMON ${R[$r]} $extra \
    --run-name "${r}_ce_seed0" > "$OUT/logs/${ds}_${r}.log" 2>&1
}

( for r in R1 R2 R3; do run 0 isic2019 $r; done ) &
( for r in R1 R2 R3; do run 1 isic2018 $r; run 1 derm7pt $r; run 1 milk10k $r "--fold 0"; done ) &
wait
python "$SRC/checks/sweep_summary.py" runs "$OUT" | tee "$OUT/sweep_summary.txt"
