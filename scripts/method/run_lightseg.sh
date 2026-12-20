#!/usr/bin/env bash
# Replace the U-Net behind the shape/colour agents by EGE-UNet (0.05 M params, one pass), rebuild the agents and the
# fusion, and apply the pre-declared validation rule (seg_decision.py). Everything else (triage, metadata agent,
# coordinator, operating-point rule) is unchanged.
# Usage: bash scripts/method/run_lightseg.sh [manifest_dir] [runs_dir] [stage2_dir] [gpu]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}; GPU=${4:-0}
mkdir -p "$S/logs"
for f in segmentation/train_egeunet.py segmentation/egeunet.py segmentation/train_seg.py agents/extract_features.py agents/train_feature_agent.py coordinator/fuse_agents.py checks/seg_decision.py; do
  [ -f "$SRC/$f" ] || { echo "MISSING SCRIPT: $SRC/$f"; exit 1; }
done
python -c "import einops" 2>/dev/null || { echo "EGE-UNet needs einops: pip install einops"; exit 1; }
DS="isic2018 isic2019 derm7pt milk10k"

echo "== 1) train EGE-UNet (300 epochs, official recipe)"
[ -f "$S/seg_ege/result.json" ] || CUDA_VISIBLE_DEVICES=$GPU python "$SRC/segmentation/train_egeunet.py" train \
  --seg-manifest "$M/seg_isic2018.csv" --out "$S/seg_ege" > "$S/logs/seg_ege_train.log" 2>&1
python -c "import json; r=json.load(open('$S/seg_ege/result.json')); print('val', {k: round(v,4) for k,v in r['val'].items()}); print('test', {k: round(v,4) for k,v in r['test'].items()})" \
  || { echo "EGE-UNet training failed, see $S/logs/seg_ege_train.log"; exit 1; }

echo "== 2) masks (one pass per image)"
CUDA_VISIBLE_DEVICES=$GPU python "$SRC/segmentation/train_egeunet.py" predict --ckpt "$S/seg_ege/best.pt" --mask-dir "$S/masks_ege" \
  --manifests $(for d in $DS; do echo "$M/$d.csv"; done) 2>&1 | grep -v -i "warn\|was used" | tee "$S/logs/seg_ege_predict.log"

echo "== 3) shape + colour features"
python "$SRC/agents/extract_features.py" --manifests $(for d in $DS; do echo "$M/$d.csv"; done) \
  --mask-dir "$S/masks_ege" --out "$S/features_ege" --workers 16 | tee "$S/logs/features_ege.log"

echo "== 4) shape + colour agents (shapeege_mlp_*, colorege_mlp_*)"
export CUDA_VISIBLE_DEVICES=""
for agent in shape color; do
  for ds in isic2018 isic2019 derm7pt; do for seed in 0 1 2; do
    python "$SRC/agents/train_feature_agent.py" --manifest "$M/$ds.csv" --features "$S/features_ege/$ds.csv" \
      --prefix ${agent}_ --name ${agent}ege --seed $seed --out "$R"
  done; done
  for fold in 0 1 2 3 4; do
    python "$SRC/agents/train_feature_agent.py" --manifest "$M/milk10k.csv" --features "$S/features_ege/milk10k.csv" \
      --prefix ${agent}_ --name ${agent}ege --fold $fold --seed 0 --out "$R"
  done
done > "$S/logs/feature_agents_ege.log" 2>&1

echo "== 5) fusion: HBfE (final candidate), HBE, HCE (ablations)"
A="--alphas 0 0.25 0.5 0.75 1"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; else ids="seed0 seed1 seed2"; fi
  for id in $ids; do
    suf=$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")
    ZM="$R/$ds/concat-zerometa_la$suf"; MF="$R/$ds/metafd_mlp$suf"; ME="$R/$ds/meta_mlp$suf"
    SH="$R/$ds/shapeege_mlp$suf"; CO="$R/$ds/colorege_mlp$suf"
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$MF" "$SH" "$CO" --names triage meta shape color --out "$S/fusion/HBfE/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$ME" "$SH" "$CO" --names triage meta shape color --out "$S/fusion/HBE/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$SH" "$CO" --names triage shape color --out "$S/fusion/HCE/$ds/la_$id" $A > /dev/null
  done
done 2>&1 | tee "$S/logs/fusion_ege.log"

echo "== 6) pre-declared decision (validation only)"
python "$SRC/checks/seg_decision.py" --stage2 "$S" | tee "$S/seg_decision.txt"
