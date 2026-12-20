#!/usr/bin/env bash
# Final tables: checks every finished run, adds the one missing ablation fusion (triage + field-dropout metadata),
# then writes stage2/final_ege/{main_table,significance,ablation}.md, table8_*.csv and missing.txt. CPU only.
# Usage: bash scripts/method/run_final.sh [runs_dir] [stage2_dir] [workers] [segmenter: ege (paper) | unet]
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
R=${1:-runs_r1}; S=${2:-stage2}; W=${3:-16}; SEG=${4:-ege}
export CUDA_VISIBLE_DEVICES=""
for f in evaluation/final_report.py coordinator/fuse_agents.py evaluation/bootstrap_compare.py evaluation/table_metrics.py checks/check_runs.py agents/train_baseline.py; do
  [ -f "$SRC/$f" ] || { echo "MISSING SCRIPT: $SRC/$f"; exit 1; }
done
echo "== consistency of the SOTA runs"
python "$SRC/checks/check_runs.py" --runs "$R" | tail -n 3
echo "== ablation fusion: triage + metadata (field dropout)"
for ds in isic2019 isic2018 milk10k derm7pt; do
  if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; else ids="seed0 seed1 seed2"; fi
  for id in $ids; do
    suf=$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")
    [ -f "$S/fusion/HAf/$ds/la_$id/fusion_results.json" ] && continue
    python "$SRC/coordinator/fuse_agents.py" --agents "$R/$ds/concat-zerometa_la$suf" "$R/$ds/metafd_mlp$suf" --names triage meta \
      --out "$S/fusion/HAf/$ds/la_$id" --alphas 0 0.25 0.5 0.75 1 > /dev/null || echo "fusion HAf failed: $ds $id"
  done
done
echo "== tables (paired bootstrap, 2000 resamples; takes a while)"
python "$SRC/evaluation/final_report.py" --runs "$R" --stage2 "$S" --workers "$W" --seg "$SEG" 2>&1 | grep -v -i "futurewarning\|warnings.warn"
