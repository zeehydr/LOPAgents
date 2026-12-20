#!/usr/bin/env bash
# Follow-up to run_concat.sh
#  1) GPU: concat with metadata zeroed in train AND test (valid image-only control for concat; no gate here)
#          -> tells whether concat's Derm7pt/ISIC 2018 gain comes from metadata or from the concat head.
#  2) CPU: our agents on top of concat: D = concat + shape + colour, E = concat + meta + shape + colour,
#          bootstrap vs concat+bias@val and vs B.
#  3) CPU: missing-metadata breakdown (stderr now kept, missing inputs listed first).
# Usage: bash scripts/analysis/run_concat_followup.sh [manifest_dir] [runs_dir] [stage2_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}
mkdir -p "$R/logs" "$S/logs"
for f in agents/train_metablock.py coordinator/fuse_agents.py evaluation/bootstrap_compare.py evaluation/missing_meta_analysis.py evaluation/summarize_runs.py; do
  [ -f "$SRC/$f" ] || { echo "MISSING SCRIPT: $SRC/$f"; exit 1; }
done

# ---- 1) GPU in background
RECIPE="--epochs 30 --patience 0 --ema --lr 3e-4 --loss la --fusion concat --zero-meta"
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }
run() { CUDA_VISIBLE_DEVICES=$1 python "$SRC/agents/train_metablock.py" --manifest "$M/$2.csv" --out "$R" $RECIPE $(extra_for $2) "${@:3}"; }
( for seed in 0 1 2; do run 0 derm7pt --seed $seed > "$R/logs/concatzm_derm7pt_s$seed.log" 2>&1; done ) &
( for seed in 0 1 2; do run 1 isic2018 --seed $seed > "$R/logs/concatzm_isic2018_s$seed.log" 2>&1; done ) &

# ---- 2) CPU: agents on top of concat
export CUDA_VISIBLE_DEVICES=""
A="--alphas 0 0.25 0.5 0.75 1"
OUTF="$S/significance_concat_agents.txt"; : > "$OUTF"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; pool="--pool"; else ids="seed0 seed1 seed2"; pool=""; fi
  for id in $ids; do
    suf=$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")
    CC="$R/$ds/concat_la$suf"; ME="$R/$ds/meta_mlp$suf"; SH="$R/$ds/shape_mlp$suf"; CO="$R/$ds/color_mlp$suf"
    python "$SRC/coordinator/fuse_agents.py" --agents "$CC" "$SH" "$CO" --names concat shape color --out "$S/fusion/D/$ds/la_$id" $A > /dev/null \
      || echo "fusion D failed: $ds $id" | tee -a "$OUTF"
    python "$SRC/coordinator/fuse_agents.py" --agents "$CC" "$ME" "$SH" "$CO" --names concat meta shape color --out "$S/fusion/E/$ds/la_$id" $A > /dev/null \
      || echo "fusion E failed: $ds $id" | tee -a "$OUTF"
  done
  CCT=$(for id in $ids; do echo "$S/fusion/CC/$ds/concat_la_$id$( [ "$ds" = milk10k ] && echo _seed0 ):V1@val"; done)
  D=$(for id in $ids; do echo "$S/fusion/D/$ds/la_$id:V3@val"; done)
  E=$(for id in $ids; do echo "$S/fusion/E/$ds/la_$id:V3@val"; done)
  B=$(for id in $ids; do echo "$S/fusion/B/$ds/la_$id:V3@val"; done)
  echo; echo "=================== $ds" | tee -a "$OUTF"
  python "$SRC/evaluation/bootstrap_compare.py" --a $D --b $CCT --names concat+shape+colour concat+bias@val --metric bacc f1 auc $pool 2>&1 | tee -a "$OUTF"
  python "$SRC/evaluation/bootstrap_compare.py" --a $E --b $CCT --names concat+meta+shape+colour concat+bias@val --metric bacc f1 auc $pool 2>&1 | tee -a "$OUTF"
  python "$SRC/evaluation/bootstrap_compare.py" --a $D --b $B --names concat+shape+colour ours-B --metric bacc f1 auc $pool 2>&1 | tee -a "$OUTF"
done

# ---- 3) CPU: missing-metadata breakdown
join() { local IFS=,; echo "$*"; }
MM="$S/missing_metadata.txt"; : > "$MM"
for ds in isic2018 isic2019; do
  systems=(
    "LA=$(join $R/$ds/efficientnet_b0_la_seed{0,1,2})"
    "MetaBlock-LA=$(join $R/$ds/metablock_la_seed{0,1,2})"
    "Concat-LA=$(join $R/$ds/concat_la_seed{0,1,2})"
    "Ours-A=$(join $S/fusion/A/$ds/la_seed{0,1,2}:V3@val)"
    "Ours-B=$(join $S/fusion/B/$ds/la_seed{0,1,2}:V3@val)"
    "Concat+shape+colour=$(join $S/fusion/D/$ds/la_seed{0,1,2}:V3@val)"
  )
  echo; echo "=================== missing metadata: $ds" | tee -a "$MM"
  for s in "${systems[@]}"; do               # list any missing input before running
    IFS=, read -ra parts <<< "${s#*=}"
    for p in "${parts[@]}"; do [ -d "${p%%:*}" ] || echo "  missing run dir: ${p%%:*}" | tee -a "$MM"; done
  done
  python "$SRC/evaluation/missing_meta_analysis.py" --manifest "$M/$ds.csv" "${systems[@]}" 2>&1 | tee -a "$MM"
done

# ---- wait for GPU, then image-only control summary
wait
python "$SRC/evaluation/summarize_runs.py" --runs "$R" > "$R/summary_concat_followup.txt" 2>&1
echo "done: $OUTF  $MM  $R/summary_concat_followup.txt"
