#!/usr/bin/env bash
# Steps 5-6 of run_lightseg.sh only: fusion with the EGE-UNet shape/colour agents, then the pre-declared decision.
# Faster: skips the dropped V4 variant (~90% of fitting time; V0-V3 unchanged), 8 CPU threads per fusion,
# P fusions in parallel, and keeps finished fusions. The DECISION (HBfE) is computed first, ablations (HBE, HCE) after.
#   nohup bash scripts/method/run_lightseg_fusion.sh > stage2/logs/run_lightseg_fusion.out 2>&1 &
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"; export SRC   # repository code (src/)
R=${1:-runs_r1}; S=${2:-stage2}; P=${3:-6}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python "$SRC/coordinator/fuse_agents.py" --help 2>/dev/null | grep -q -- "--no-v4" || { echo "fuse_agents.py is the old version (no --no-v4): copy the new one"; exit 1; }
jobs_for() {  # config -> one line per run: out_dir agent...
  local cfg=$1
  for ds in isic2019 isic2018 milk10k derm7pt; do
    if [ "$ds" = milk10k ]; then ids="fold0 fold1 fold2 fold3 fold4"; else ids="seed0 seed1 seed2"; fi
    for id in $ids; do
      suf=$([ "$ds" = milk10k ] && echo "_${id}_seed0" || echo "_$id")
      ZM="$R/$ds/concat-zerometa_la$suf"; MF="$R/$ds/metafd_mlp$suf"; ME="$R/$ds/meta_mlp$suf"
      SH="$R/$ds/shapeege_mlp$suf"; CO="$R/$ds/colorege_mlp$suf"; OUT="$S/fusion/$cfg/$ds/la_$id"
      [ -f "$OUT/fusion_results.json" ] && continue
      case $cfg in
        HBfE) echo "$OUT $ZM $MF $SH $CO";;
        HBE)  echo "$OUT $ZM $ME $SH $CO";;
        HCE)  echo "$OUT $ZM $SH $CO";;
      esac
    done
  done
}
fuse_one() {
  set -- $1
  out=$1; shift
  t0=$(date +%s)
  if [ $# -eq 4 ]; then names="triage meta shape color"; else names="triage shape color"; fi
  mkdir -p "$out"
  if python "$SRC/coordinator/fuse_agents.py" --agents "$@" --names $names --out "$out" --alphas 0 0.25 0.5 0.75 1 --no-v4 > "$out/fuse.log" 2>&1; then
    st="done  "; else st="FAILED ($(grep -v -i warn "$out/fuse.log" | tail -n 1))"; fi
  echo x >> "$COUNTER"
  echo "[$(wc -l < "$COUNTER")/$TOTAL] $st $out ($(( $(date +%s) - t0 )) s)"
}
export -f fuse_one
for cfg in HBfE HBE HCE; do
  export COUNTER=$(mktemp) TOTAL=$(jobs_for $cfg | wc -l)
  echo "== $cfg: $(( 14 - TOTAL ))/14 already complete, $TOTAL to fuse ($P in parallel) $(date '+%H:%M:%S')"
  jobs_for $cfg | xargs -P "$P" -I{} bash -c 'fuse_one "{}"'
  rm -f "$COUNTER"
  echo "$cfg: $(ls $S/fusion/$cfg/*/la_*/fusion_results.json 2>/dev/null | wc -l)/14 complete $(date '+%H:%M:%S')"
  if [ $cfg = HBfE ]; then python "$SRC/checks/seg_decision.py" --stage2 "$S" | tee "$S/seg_decision.txt"; fi
done
