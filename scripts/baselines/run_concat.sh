#!/usr/bin/env bash
# Robust end-to-end image+metadata baseline: feature concatenation (same paper as MetaBlock), recipe R1 + LA.
# Then: validation-tuned operating point, paired bootstrap vs our system B, and the missing-metadata breakdown.
# Usage: bash scripts/baselines/run_concat.sh [manifest_dir] [runs_dir] [stage2_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}
mkdir -p "$R/logs"
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4 --loss la --fusion concat"
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }
run() { CUDA_VISIBLE_DEVICES=$1 python "$SRC/agents/train_metablock.py" --manifest "$M/$2.csv" --out "$R" $RECIPE $(extra_for $2) "${@:3}"; }

( for seed in 0 1 2; do run 0 isic2019 --seed $seed > "$R/logs/concat_isic2019_s$seed.log" 2>&1; done
  for seed in 0 1 2; do run 0 derm7pt --seed $seed > "$R/logs/concat_derm7pt_s$seed.log" 2>&1; done ) &
( for seed in 0 1 2; do run 1 isic2018 --seed $seed > "$R/logs/concat_isic2018_s$seed.log" 2>&1; done
  for fold in 0 1 2 3 4; do run 1 milk10k --fold $fold --seed 0 > "$R/logs/concat_milk10k_f$fold.log" 2>&1; done ) &
wait

export CUDA_VISIBLE_DEVICES=""
OUTF="$S/significance_concat.txt"; : > "$OUTF"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; suf="_seed0"; pool="--pool"; else ids="seed0 seed1 seed2"; suf=""; pool=""; fi
  for id in $ids; do
    python "$SRC/coordinator/fuse_agents.py" --agents "$R/$ds/concat_la_$id$suf" --names concat --out "$S/fusion/CC/$ds/concat_la_$id$suf" \
      --alphas 0 0.25 0.5 0.75 1 > /dev/null
  done
  B=$(for id in $ids; do echo "$S/fusion/B/$ds/la_$id:V3@val"; done)
  RAW=$(for id in $ids; do echo "$R/$ds/concat_la_$id$suf"; done)
  TUN=$(for id in $ids; do echo "$S/fusion/CC/$ds/concat_la_$id$suf:V1@val"; done)
  echo; echo "=================== $ds" | tee -a "$OUTF"
  python "$SRC/evaluation/bootstrap_compare.py" --a $B --b $RAW --names ours-B concat-LA --metric bacc f1 auc $pool | tee -a "$OUTF"
  python "$SRC/evaluation/bootstrap_compare.py" --a $B --b $TUN --names ours-B concat-LA+bias@val --metric bacc f1 auc $pool | tee -a "$OUTF"
done

# missing-metadata breakdown (ISIC 2018 has ~19% test images without metadata; ISIC 2019 ~5-10%)
join() { local IFS=,; echo "$*"; }
for ds in isic2018 isic2019; do
  echo; echo "=================== missing metadata: $ds" | tee -a "$S/missing_metadata.txt"
  python "$SRC/evaluation/missing_meta_analysis.py" --manifest "$M/$ds.csv" \
    "LA=$(join $R/$ds/efficientnet_b0_la_seed{0,1,2})" \
    "MetaBlock-LA=$(join $R/$ds/metablock_la_seed{0,1,2})" \
    "Concat-LA=$(join $R/$ds/concat_la_seed{0,1,2})" \
    "Ours-A=$(join $S/fusion/A/$ds/la_seed{0,1,2}:V3@val)" \
    "Ours-B=$(join $S/fusion/B/$ds/la_seed{0,1,2}:V3@val)" | tee -a "$S/missing_metadata.txt"
done
python "$SRC/evaluation/summarize_runs.py" --runs "$R" > "$R/summary_with_concat.txt"
