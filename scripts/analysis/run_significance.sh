#!/usr/bin/env bash
# Paired bootstrap tests for the key comparisons (operating points chosen on validation).
# Needs: runs_r1 (CE/LA triage + MetaBlock) and stage2/fusion (A = triage+meta, B = + shape + colour).
# Usage: bash scripts/analysis/run_significance.sh [runs_dir] [stage2_dir] [n_boot]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export CUDA_VISIBLE_DEVICES=""
R=${1:-runs_r1}
S=${2:-stage2}
NB=${3:-2000}
OUTF="$S/significance.txt"; JS="$S/significance.jsonl"; : > "$OUTF"; : > "$JS"

specs() {  # dataset kind(loss) source  -> spec list
  local ds=$1 loss=$2 src=$3 list=""
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; else ids="seed0 seed1 seed2"; fi
  for id in $ids; do
    case $src in
      LA_triage) if [ "$ds" = milk10k ]; then list="$list $R/$ds/efficientnet_b0_${loss}_${id}_seed0";
                 else list="$list $R/$ds/efficientnet_b0_${loss}_${id}"; fi ;;
      metablock) if [ "$ds" = milk10k ]; then list="$list $R/$ds/metablock_${loss}_${id}_seed0";
                 else list="$list $R/$ds/metablock_${loss}_${id}"; fi ;;
      *) list="$list $S/fusion/${src%%:*}/$ds/${loss}_${id}:${src#*:}" ;;
    esac
  done
  echo $list
}

cmp() {  # dataset loss nameA srcA nameB srcB
  local ds=$1 loss=$2 pool=""
  [ "$ds" = milk10k ] && pool="--pool"
  python "$SRC/evaluation/bootstrap_compare.py" --a $(specs $ds $loss "$4") --b $(specs $ds $loss "$6") --names "$3" "$5" \
    --metric bacc f1 auc --n-boot $NB $pool --json "$JS" | tee -a "$OUTF"
}

for ds in isic2019 isic2018 milk10k derm7pt; do
  for loss in la ce; do
    echo; echo "=================== $ds | triage $loss" | tee -a "$OUTF"
    cmp $ds $loss "B:all-agents" "B:V3@val" "trained-${loss}" "LA_triage"
    cmp $ds $loss "B:all-agents" "B:V3@val" "posthoc-LA@val" "A:V1@val"
    cmp $ds $loss "B:all-agents" "B:V3@val" "A:triage+meta" "A:V3@val"
    cmp $ds $loss "B:all-agents" "B:V3@val" "MetaBlock-${loss}" "metablock"
    cmp $ds $loss "A:triage+meta" "A:V3@val" "MetaBlock-${loss}" "metablock"
    cmp $ds $loss "B:V4" "B:V4@val" "B:V3" "B:V3@val"
  done
done
