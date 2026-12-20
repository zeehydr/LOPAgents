#!/usr/bin/env bash
# Fair-baseline check for MetaBlock:
#  1) MetaBlock with the OFFICIAL training recipe (SGD, weighted CE, plateau LR, up to 150 epochs, early stop 15)
#  2) diagnostic: our R1 MetaBlock with all-zero metadata (does the head itself lose accuracy?)
#  3) give MetaBlock the same validation-tuned operating point our system gets (post-hoc bias, V1@val)
#  4) paired bootstrap: our system B vs each MetaBlock variant
# Usage: bash scripts/baselines/run_metablock_official.sh [manifest_dir] [runs_dir] [stage2_dir]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}   # set 1 once the timm weights are cached
M=${1:-manifests}; R=${2:-runs_r1}; S=${3:-stage2}
mkdir -p "$R/logs"
extra_for() { case $1 in derm7pt) echo "--extra-cat elevation";; milk10k) echo "--extra-cat skin_tone";; *) echo "";; esac; }
run() { CUDA_VISIBLE_DEVICES=$1 python "$SRC/agents/train_metablock.py" --manifest "$M/$2.csv" --out "$R" $(extra_for $2) "${@:3}"; }

q0() {
  for seed in 0 1 2; do run 0 isic2019 --recipe official --seed $seed > "$R/logs/mbo_isic2019_s$seed.log" 2>&1; done
  run 0 isic2019 --zero-meta --seed 0 --epochs 30 --patience 0 --ema > "$R/logs/mbz_isic2019_s0.log" 2>&1
  for seed in 0 1 2; do run 0 derm7pt --recipe official --seed $seed > "$R/logs/mbo_derm7pt_s$seed.log" 2>&1; done
}
q1() {
  for seed in 0 1 2; do run 1 isic2018 --recipe official --seed $seed > "$R/logs/mbo_isic2018_s$seed.log" 2>&1; done
  run 1 isic2018 --zero-meta --seed 0 --epochs 30 --patience 0 --ema > "$R/logs/mbz_isic2018_s0.log" 2>&1
  for fold in 0 1 2 3 4; do run 1 milk10k --recipe official --fold $fold --seed 0 > "$R/logs/mbo_milk10k_f$fold.log" 2>&1; done
}
q0 & q1 & wait

# 3) validation-tuned operating point for every MetaBlock variant (CPU)
export CUDA_VISIBLE_DEVICES=""
for ds in isic2019 isic2018 derm7pt milk10k; do
  if [ "$ds" = milk10k ]; then ids="fold0_seed0 fold1_seed0 fold2_seed0 fold3_seed0 fold4_seed0"; else ids="seed0 seed1 seed2"; fi
  for v in metablock_la metablock-official_wce; do
    for id in $ids; do
      d="$R/$ds/${v}_$id"; [ -d "$d" ] || continue
      python "$SRC/coordinator/fuse_agents.py" --agents "$d" --names metablock --out "$S/fusion/MB/$ds/${v}_$id" \
        --alphas 0 0.25 0.5 0.75 1 > /dev/null
    done
  done
done

# 4) significance: our system B (LA triage, V3@val) vs MetaBlock variants
OUTF="$S/significance_metablock.txt"; : > "$OUTF"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; suf="_seed0"; pool="--pool"; else ids="seed0 seed1 seed2"; suf=""; pool=""; fi
  B=$(for id in $ids; do echo "$S/fusion/B/$ds/la_$id:V3@val"; done)
  echo; echo "=================== $ds" | tee -a "$OUTF"
  for v in metablock-official_wce metablock_la; do
    RAW=$(for id in $ids; do echo "$R/$ds/${v}_$id$suf"; done)
    TUN=$(for id in $ids; do echo "$S/fusion/MB/$ds/${v}_$id$suf:V1@val"; done)
    python "$SRC/evaluation/bootstrap_compare.py" --a $B --b $RAW --names "ours-B" "$v" --metric bacc f1 auc $pool | tee -a "$OUTF"
    python "$SRC/evaluation/bootstrap_compare.py" --a $B --b $TUN --names "ours-B" "$v+bias@val" --metric bacc f1 auc $pool | tee -a "$OUTF"
  done
done
python "$SRC/evaluation/summarize_runs.py" --runs "$R" | tee "$R/summary_with_metablock_official.txt"
