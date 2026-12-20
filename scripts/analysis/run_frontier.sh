#!/usr/bin/env bash
# Re-fit the stage-1 coordinator at 5 operating points (alpha = 0 ... 1) to trace BACC-vs-macro-F1 frontiers.
# Reuses the existing triage and metadata runs; nothing is retrained. CPU only, a few minutes.
# Usage: bash scripts/analysis/run_frontier.sh [runs_dir] [out_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
R=${1:-runs_r1}
FU=${2:-fusion_frontier}
export CUDA_VISIBLE_DEVICES=""
A="--alphas 0 0.25 0.5 0.75 1"

for loss in ce la; do
  for ds in isic2018 isic2019 derm7pt; do
    for seed in 0 1 2; do
      python "$SRC/coordinator/fuse_agents.py" --agents "$R/$ds/efficientnet_b0_${loss}_seed$seed" "$R/$ds/meta_mlp_seed$seed" \
        --names triage meta --out "$FU/$ds/${loss}_seed$seed" $A > /dev/null
    done
  done
  for fold in 0 1 2 3 4; do
    python "$SRC/coordinator/fuse_agents.py" --agents "$R/milk10k/efficientnet_b0_${loss}_fold${fold}_seed0" \
      "$R/milk10k/meta_mlp_fold${fold}_seed0" --names triage meta --out "$FU/milk10k/${loss}_fold$fold" $A > /dev/null
  done
done

{
for ds in isic2019 isic2018 milk10k derm7pt; do
  for loss in ce la; do
    echo; echo "=================== $ds | triage trained with $loss"
    python "$SRC/coordinator/fuse_agents.py" --aggregate "$FU/$ds/${loss}"_*
  done
done
} | tee "$FU/frontier_summary.txt"
