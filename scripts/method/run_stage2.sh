#!/usr/bin/env bash
# Stage 2: shape and colour concept agents from a lesion segmentation model, then 4-agent fusion.
# Needs: manifests (incl. seg_isic2018.csv), runs_r1 (triage + metadata agents from stages 0-1).
# Steps 1-2 use GPU 0; steps 3-5 run on CPU.
# Usage: bash scripts/method/run_stage2.sh [manifest_dir] [runs_dir] [out_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}
R=${2:-runs_r1}
S=${3:-stage2}
mkdir -p "$S/logs"
DS="isic2018 isic2019 derm7pt milk10k"

# 1) segmentation model (ISIC 2018 Task 1, held-out classification images excluded)
if [ ! -f "$S/seg/best.pt" ]; then
  CUDA_VISIBLE_DEVICES=0 python "$SRC/segmentation/train_seg.py" train --seg-manifest "$M/seg_isic2018.csv" --out "$S/seg" \
    > "$S/logs/seg_train.log" 2>&1
fi
echo "segmentation test result: $(cat "$S/seg/result.json" | tr -d '\n ')"

# 2) masks for every classification image
CUDA_VISIBLE_DEVICES=0 python "$SRC/segmentation/train_seg.py" predict --ckpt "$S/seg/best.pt" --tta --mask-dir "$S/masks" \
  --manifests $(for d in $DS; do echo "$M/$d.csv"; done) > "$S/logs/seg_predict.log" 2>&1

# 3) shape + colour features
python "$SRC/agents/extract_features.py" --manifests $(for d in $DS; do echo "$M/$d.csv"; done) \
  --mask-dir "$S/masks" --out "$S/features" --workers 16 | tee "$S/logs/features.log"

# 4) feature agents (CPU)
export CUDA_VISIBLE_DEVICES=""
for agent in shape color; do
  for ds in isic2018 isic2019 derm7pt; do
    for seed in 0 1 2; do
      python "$SRC/agents/train_feature_agent.py" --manifest "$M/$ds.csv" --features "$S/features/$ds.csv" \
        --prefix ${agent}_ --name $agent --seed $seed --out "$R"
    done
  done
  for fold in 0 1 2 3 4; do
    python "$SRC/agents/train_feature_agent.py" --manifest "$M/milk10k.csv" --features "$S/features/milk10k.csv" \
      --prefix ${agent}_ --name $agent --fold $fold --seed 0 --out "$R"
  done
done | tee "$S/logs/feature_agents.log"

# 5) fusion: A = triage+meta (stage 1), B = triage+meta+shape+color, C = triage+shape+color
A="--alphas 0 0.25 0.5 0.75 1"
fuse() {  # ds loss tag(seedN|foldN) suffix(_seedN|_foldN_seed0) metasuffix
  local ds=$1 loss=$2 tag=$3 suf=$4
  local T="$R/$ds/efficientnet_b0_${loss}${suf}" ME="$R/$ds/meta_mlp${suf}"
  local SH="$R/$ds/shape_mlp${suf}" CO="$R/$ds/color_mlp${suf}"
  python "$SRC/coordinator/fuse_agents.py" --agents "$T" "$ME" --names triage meta --out "$S/fusion/A/$ds/${loss}_$tag" $A > /dev/null
  python "$SRC/coordinator/fuse_agents.py" --agents "$T" "$ME" "$SH" "$CO" --names triage meta shape color \
    --out "$S/fusion/B/$ds/${loss}_$tag" $A > /dev/null
  python "$SRC/coordinator/fuse_agents.py" --agents "$T" "$SH" "$CO" --names triage shape color \
    --out "$S/fusion/C/$ds/${loss}_$tag" $A > /dev/null
}
for loss in ce la; do
  for ds in isic2018 isic2019 derm7pt; do
    for seed in 0 1 2; do fuse $ds $loss seed$seed _seed$seed; done
  done
  for fold in 0 1 2 3 4; do fuse milk10k $loss fold$fold _fold${fold}_seed0; done
done

# 6) summary (operating point chosen on validation)
{
for ds in isic2019 isic2018 milk10k derm7pt; do
  for loss in ce la; do
    for cfg in A B C; do
      case $cfg in A) d="triage+meta";; B) d="triage+meta+shape+color";; C) d="triage+shape+color";; esac
      echo; echo "== $ds | triage $loss | $cfg: $d"
      python "$SRC/coordinator/fuse_agents.py" --aggregate "$S/fusion/$cfg/$ds/${loss}"_* | grep -E "variant|V0 |@val|chosen"
    done
  done
done
} | tee "$S/stage2_summary.txt"
