#!/usr/bin/env bash
# Early vs late metadata fusion: does the concat network use metadata, and does a separate metadata agent do better?
# Run AFTER run_head.sh (needs ZM runs and the fusions ZM / HA).
#   2x2 design, every system with its operating point tuned on validation:
#                       no metadata agent        + metadata agent (late)
#   image-only (ZM)     ZM + bias@val            HA = ZM + meta
#   early-fused (concat) concat + bias@val       CM = concat + meta
# Plus a permutation probe of every concat model (GPU 0, inference only).
# Usage: bash scripts/analysis/run_fusion_study.sh [manifest_dir] [runs_dir] [stage2_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}
for f in evaluation/probe_meta_usage.py coordinator/fuse_agents.py evaluation/bootstrap_compare.py agents/train_metablock.py agents/train_baseline.py agents/train_metadata_agent.py; do
  [ -f "$SRC/$f" ] || { echo "MISSING SCRIPT: $SRC/$f"; exit 1; }
done
A="--alphas 0 0.25 0.5 0.75 1"
OUTF="$S/fusion_study.txt"; : > "$OUTF"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; pool="--pool"; else ids="seed0 seed1 seed2"; pool=""; fi
  rsuf() { [ "$ds" = milk10k ] && echo "_${1}_seed0" || echo "_$1"; }
  for id in $ids; do
    CUDA_VISIBLE_DEVICES="" python "$SRC/coordinator/fuse_agents.py" --agents "$R/$ds/concat_la$(rsuf $id)" "$R/$ds/meta_mlp$(rsuf $id)" \
      --names concat meta --out "$S/fusion/CM/$ds/la_$id" $A > /dev/null || echo "fusion CM failed: $ds $id"
  done
  ZMB=$(for id in $ids; do echo "$S/fusion/ZM/$ds/la_$id:V1@val"; done)
  CCB=$(for id in $ids; do echo "$S/fusion/CC/$ds/concat_la_$id$([ "$ds" = milk10k ] && echo _seed0):V1@val"; done)
  HA=$(for id in $ids; do echo "$S/fusion/HA/$ds/la_$id:V3@val"; done)
  CM=$(for id in $ids; do echo "$S/fusion/CM/$ds/la_$id:V3@val"; done)
  cmp() { CUDA_VISIBLE_DEVICES="" python "$SRC/evaluation/bootstrap_compare.py" --a $1 --b $2 --names "$3" "$4" --metric bacc f1 auc $pool 2>&1 | tee -a "$OUTF"; }
  echo; echo "=================== $ds" | tee -a "$OUTF"
  cmp "$CCB" "$ZMB" early-fusion image-only        # what early fusion adds
  cmp "$HA"  "$ZMB" late-agent   image-only        # what the metadata agent adds
  cmp "$HA"  "$CCB" late-agent   early-fusion      # late vs early
  cmp "$CM"  "$CCB" early+agent  early-fusion      # agent on top of early fusion
done

PR="$S/meta_probe.txt"; : > "$PR"
for ds in isic2019 isic2018 milk10k derm7pt; do
  runs=$(ls -d "$R/$ds"/concat_la_* 2>/dev/null)
  [ -n "$runs" ] || { echo "no concat runs for $ds" | tee -a "$PR"; continue; }
  echo; echo "=================== $ds" | tee -a "$PR"
  CUDA_VISIBLE_DEVICES=0 python "$SRC/evaluation/probe_meta_usage.py" --runs $runs --manifest "$M/$ds.csv" 2>&1 | grep -v -i "warn" | tee -a "$PR"
done
echo "done: $OUTF  $PR"
