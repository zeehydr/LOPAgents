#!/usr/bin/env bash
# Stronger image-only triage ("B0 + MLP head" = concat model with metadata zeroed in train and test),
# metadata agent trained with field dropout, and our full system rebuilt on the stronger triage.
#   ZM  = image-only B0 + MLP head (LA)              -> new strongest image-only baseline
#   HA  = ZM + meta                HB  = ZM + meta + shape + colour
#   HBf = ZM + meta(field-dropout) + shape + colour
# Usage: bash scripts/method/run_head.sh [manifest_dir] [runs_dir] [stage2_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}
mkdir -p "$R/logs" "$S/logs"
for f in agents/train_metablock.py agents/train_metadata_agent.py coordinator/fuse_agents.py evaluation/bootstrap_compare.py evaluation/missing_meta_analysis.py evaluation/summarize_runs.py agents/train_baseline.py; do
  [ -f "$SRC/$f" ] || { echo "MISSING SCRIPT: $SRC/$f"; exit 1; }
done
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }

# ---- 1) GPU: image-only B0 + MLP head for the two datasets not done yet (Derm7pt / ISIC 2018 exist)
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4 --loss la --fusion concat --zero-meta"
run() { CUDA_VISIBLE_DEVICES=$1 python "$SRC/agents/train_metablock.py" --manifest "$M/$2.csv" --out "$R" $RECIPE $(extra_for $2) "${@:3}"; }
( for seed in 0 1 2; do [ -f "$R/isic2019/concat-zerometa_la_seed$seed/test_metrics.json" ] || \
    run 0 isic2019 --seed $seed > "$R/logs/zm_isic2019_s$seed.log" 2>&1; done ) &
( for fold in 0 1 2 3 4; do [ -f "$R/milk10k/concat-zerometa_la_fold${fold}_seed0/test_metrics.json" ] || \
    run 1 milk10k --fold $fold --seed 0 > "$R/logs/zm_milk10k_f$fold.log" 2>&1; done ) &

# ---- 2) CPU meanwhile: metadata agent with field dropout
export CUDA_VISIBLE_DEVICES=""
{ for ds in isic2018 isic2019 derm7pt; do for seed in 0 1 2; do
    python "$SRC/agents/train_metadata_agent.py" --manifest "$M/$ds.csv" --seed $seed --out "$R" --field-dropout 0.3 $(extra_for $ds)
  done; done
  for fold in 0 1 2 3 4; do
    python "$SRC/agents/train_metadata_agent.py" --manifest "$M/milk10k.csv" --fold $fold --seed 0 --out "$R" --field-dropout 0.3 $(extra_for milk10k)
  done; } 2>&1 | grep -v -i warn | tee "$S/logs/metafd.log"
wait

# ---- 3) fusion on the stronger triage
A="--alphas 0 0.25 0.5 0.75 1"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; else ids="seed0 seed1 seed2"; fi
  for id in $ids; do
    suf=$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")
    ZM="$R/$ds/concat-zerometa_la$suf"; ME="$R/$ds/meta_mlp$suf"; MF="$R/$ds/metafd_mlp$suf"
    SH="$R/$ds/shape_mlp$suf"; CO="$R/$ds/color_mlp$suf"
    [ -d "$ZM" ] || { echo "missing $ZM"; continue; }
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" --names triage --out "$S/fusion/ZM/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$ME" --names triage meta --out "$S/fusion/HA/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$ME" "$SH" "$CO" --names triage meta shape color --out "$S/fusion/HB/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$MF" "$SH" "$CO" --names triage meta shape color --out "$S/fusion/HBf/$ds/la_$id" $A > /dev/null
    python "$SRC/coordinator/fuse_agents.py" --agents "$ZM" "$SH" "$CO" --names triage shape color --out "$S/fusion/HC/$ds/la_$id" $A > /dev/null
  done
done 2>&1 | tee "$S/logs/fusion_head.log"

# ---- 4) significance
OUTF="$S/significance_head.txt"; : > "$OUTF"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; pool="--pool"; else ids="seed0 seed1 seed2"; pool=""; fi
  sp() { for id in $ids; do echo "$S/fusion/$1/$ds/la_$id:$2"; done; }
  raw() { for id in $ids; do echo "$R/$ds/$1$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")"; done; }
  cmp() { python "$SRC/evaluation/bootstrap_compare.py" --a $1 --b $2 --names "$3" "$4" --metric bacc f1 auc $pool 2>&1 | tee -a "$OUTF"; }
  echo; echo "=================== $ds" | tee -a "$OUTF"
  cmp "$(sp HB V3@val)"  "$(raw concat-zerometa_la)" HB  ZM-raw
  cmp "$(sp HB V3@val)"  "$(sp ZM V1@val)"            HB  ZM+bias@val
  cmp "$(sp HBf V3@val)" "$(sp ZM V1@val)"            HBf ZM+bias@val
  cmp "$(sp HBf V3@val)" "$(sp HB V3@val)"            HBf HB
  cmp "$(sp HB V3@val)"  "$(sp HA V3@val)"            HB  HA
  cmp "$(sp HB V3@val)"  "$(raw efficientnet_b0_la)"  HB  B0-LA
  cmp "$(sp HB V3@val)"  "$(raw concat_la)"           HB  concat-LA
done

# ---- 5) per-config means (operating point chosen on validation) + missing-metadata breakdown
{ for ds in isic2019 isic2018 milk10k derm7pt; do for cfg in ZM HA HB HBf HC; do
    echo; echo "== $ds | $cfg"
    python "$SRC/coordinator/fuse_agents.py" --aggregate "$S/fusion/$cfg/$ds/la_"* 2>&1 | grep -E "variant|V0 |@val|chosen"
  done; done; } > "$S/head_summary.txt"
join() { local IFS=,; echo "$*"; }
MM="$S/missing_metadata_head.txt"; : > "$MM"
for ds in isic2018 isic2019; do
  echo; echo "=================== missing metadata: $ds" | tee -a "$MM"
  python "$SRC/evaluation/missing_meta_analysis.py" --manifest "$M/$ds.csv" \
    "LA=$(join $R/$ds/efficientnet_b0_la_seed{0,1,2})" \
    "ZM=$(join $R/$ds/concat-zerometa_la_seed{0,1,2})" \
    "Concat-LA=$(join $R/$ds/concat_la_seed{0,1,2})" \
    "HB=$(join $S/fusion/HB/$ds/la_seed{0,1,2}:V3@val)" \
    "HBf=$(join $S/fusion/HBf/$ds/la_seed{0,1,2}:V3@val)" 2>&1 | tee -a "$MM"
done
python "$SRC/evaluation/summarize_runs.py" --runs "$R" > "$R/summary_head.txt" 2>&1
echo "done: $OUTF  $S/head_summary.txt  $MM  $R/summary_head.txt"
