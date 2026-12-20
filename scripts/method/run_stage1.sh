#!/usr/bin/env bash
# Stage 1 of our method: triage agent (image) + metadata agent, fused by coordinator v1.
# Needs the R1 baseline runs first (bash scripts/baselines/run_baselines.sh manifests runs_r1).
# Metadata agents and fusion run on CPU in minutes.
# Usage: bash scripts/method/run_stage1.sh [manifest_dir] [runs_dir] [fusion_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
M=${1:-manifests}
R=${2:-runs_r1}
FU=${3:-fusion}
export CUDA_VISIBLE_DEVICES=""   # CPU only

extra_for() {
  case $1 in
    derm7pt) echo "--extra-cat elevation" ;;
    milk10k) echo "--extra-cat skin_tone" ;;
    *) echo "" ;;
  esac
}

# 1) metadata agents
for ds in isic2018 isic2019 derm7pt; do
  for seed in 0 1 2; do
    python "$SRC/agents/train_metadata_agent.py" --manifest "$M/$ds.csv" --seed $seed --out "$R" $(extra_for $ds)
  done
done
for fold in 0 1 2 3 4; do
  python "$SRC/agents/train_metadata_agent.py" --manifest "$M/milk10k.csv" --fold $fold --seed 0 --out "$R" $(extra_for milk10k)
done

# 2) fusion: triage (CE or LA) + metadata, paired by seed / fold
for loss in ce la; do
  for ds in isic2018 isic2019 derm7pt; do
    for seed in 0 1 2; do
      python "$SRC/coordinator/fuse_agents.py" --agents "$R/$ds/efficientnet_b0_${loss}_seed$seed" "$R/$ds/meta_mlp_seed$seed" \
        --names triage meta --out "$FU/$ds/${loss}_seed$seed" > /dev/null
    done
  done
  for fold in 0 1 2 3 4; do
    python "$SRC/coordinator/fuse_agents.py" --agents "$R/milk10k/efficientnet_b0_${loss}_fold${fold}_seed0" \
      "$R/milk10k/meta_mlp_fold${fold}_seed0" --names triage meta --out "$FU/milk10k/${loss}_fold$fold" > /dev/null
  done
done

# 3) summary
{
for ds in isic2019 isic2018 milk10k derm7pt; do
  for loss in ce la; do
    echo; echo "=================== $ds | triage trained with $loss"
    python "$SRC/coordinator/fuse_agents.py" --aggregate "$FU/$ds/${loss}"_*
  done
done
} | tee "$FU/stage1_summary.txt"
