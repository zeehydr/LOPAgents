#!/usr/bin/env bash
# End-to-end smoke test on synthetic toy data, CPU only, a few minutes. Checks that the whole LOPAgents pipeline runs:
# image agent -> metadata agent (field dropout) -> shape and colour features and agents -> coordinator (logarithmic
# opinion pool) -> tiered decision -> paired bootstrap. Backbones start from random weights (no download needed).
# The numbers it prints mean nothing; only the exit status matters.
# Usage: bash tests/smoke_test.sh [work_dir]          (default: a new temporary folder)
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../src" && pwd)"
W=${1:-$(mktemp -d -t lopagents_smoke_XXXX)}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
M="$W/manifests/derm7pt.csv"; R="$W/runs"; S="$W/stage2"
step() { echo; echo "== $*"; }
quiet() { "$@" > "$W/last.log" 2>&1 || { cat "$W/last.log"; echo "FAILED: $*"; exit 1; }; }

step "toy data -> $W"
python "$(dirname "${BASH_SOURCE[0]}")/make_toy_data.py" --out "$W"

for s in 0 1 2; do
  step "seed $s: image agent (EfficientNet-B0 + MLP head, logit adjustment, image only)"
  quiet python "$SRC/agents/train_metablock.py" --manifest "$M" --out "$R" --fusion concat --zero-meta --loss la \
    --no-pretrained --img-size 64 --epochs 2 --bs 16 --workers 0 --seed $s
  step "seed $s: metadata agent (field dropout 0.3)"
  quiet python "$SRC/agents/train_metadata_agent.py" --manifest "$M" --out "$R" --field-dropout 0.3 --epochs 40 --seed $s
done

step "image-only baseline (train_baseline.py, EfficientNet-B0, cross-entropy)"
quiet python "$SRC/agents/train_baseline.py" --manifest "$M" --out "$R" --loss ce --no-pretrained --img-size 64 \
  --epochs 1 --bs 16 --workers 0 --seed 0

step "shape and colour features from the masks"
python "$SRC/agents/extract_features.py" --manifests "$M" --mask-dir "$W/masks" --out "$W/features" --workers 1

for s in 0 1 2; do
  for agent in shape color; do
    quiet python "$SRC/agents/train_feature_agent.py" --manifest "$M" --features "$W/features/derm7pt.csv" \
      --prefix ${agent}_ --name ${agent}ege --epochs 40 --seed $s --out "$R"
  done
  step "seed $s: coordinator (image agent alone, and all four agents)"
  D="$R/derm7pt"
  quiet python "$SRC/coordinator/fuse_agents.py" --agents "$D/concat-zerometa_la_seed$s" --names triage \
    --out "$S/fusion/ZM/derm7pt/la_seed$s" --alphas 0 0.5 1 --no-v4
  quiet python "$SRC/coordinator/fuse_agents.py" --agents "$D/concat-zerometa_la_seed$s" "$D/metafd_mlp_seed$s" \
    "$D/shapeege_mlp_seed$s" "$D/colorege_mlp_seed$s" --names triage meta shape color \
    --out "$S/fusion/HBfE/derm7pt/la_seed$s" --alphas 0 0.25 0.5 0.75 1 --no-v4
done

step "summary of the coordinator (operating point chosen on validation)"
python "$SRC/coordinator/fuse_agents.py" --aggregate "$S"/fusion/HBfE/derm7pt/la_* | grep -E "variant|V0 |@val|chosen"

step "tiered decision (tier 1 image agent / tier 2 panel / tier 3 referral)"
quiet python "$SRC/coordinator/tiered.py" --stage2 "$S" --out "$S/tiered" --datasets derm7pt --n-boot 200 --workers 1
head -n 12 "$S/tiered/summary.md"

step "paired bootstrap: all agents vs the image agent with its own bias"
python "$SRC/evaluation/bootstrap_compare.py" --names LOPAgents image-agent --metric bacc f1 --n-boot 200 \
  --a "$S"/fusion/HBfE/derm7pt/la_seed{0,1,2}:V3@val --b "$S"/fusion/ZM/derm7pt/la_seed{0,1,2}:V1@val

echo; echo "SMOKE TEST PASSED ($W)"
