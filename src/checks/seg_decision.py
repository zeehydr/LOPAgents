#!/usr/bin/env python3
"""
Pre-declared rule (2026-12-12) for replacing the U-Net (5.8 M params, 3-pass TTA) by EGE-UNet (0.05 M params, 1 pass)
as the segmenter behind the shape and colour agents. Validation data only:
  1. EGE-UNet validation Dice (ISIC 2018 Task 1 validation split) >= 0.85, and
  2. the full system's validation score with EGE-UNet masks (HBfE) is at most 0.5 points below the current one (HBf);
     score = mean of validation balanced accuracy and macro-F1 of the operating point chosen on validation (V3@val),
     averaged over seeds / folds, then over the four datasets.
Usage: python src/checks/seg_decision.py [--stage2 stage2]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from fuse_agents import select_on_val  # noqa: E402

DATASETS = ["isic2019", "isic2018", "milk10k", "derm7pt"]


def val_score(cfg, ds, S):
    vals = []
    for p in sorted(glob.glob(os.path.join(S, "fusion", cfg, ds, "la_*", "fusion_results.json"))):
        var = json.load(open(p))["variants"]
        k = select_on_val(var, "V3") or "V3"
        v = var[k]["val"]
        vals.append((v["balanced_accuracy"] + v["macro_f1"]) / 2 * 100)
    return (np.mean(vals), len(vals)) if vals else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", default="stage2")
    a = ap.parse_args()
    S = a.stage2
    seg = json.load(open(os.path.join(S, "seg_ege", "result.json")))
    vd = seg["val"]["dice"]
    print(f"EGE-UNet validation Dice {vd:.4f} (rule: >= 0.85) | test Dice {seg['test']['dice']:.4f}, "
          f"thresholded Jaccard {seg['test']['thresholded_jaccard']:.4f} (test shown for the report only)")
    rows = []
    for ds in DATASETS:
        (old, n0), (new, n1) = val_score("HBf", ds, S), val_score("HBfE", ds, S)
        rows.append((ds, old, new, n0, n1))
        print(f"  {ds:9s} validation score  U-Net masks {old:6.2f} ({n0} runs) | EGE-UNet masks {new:6.2f} ({n1} runs)")
    old = np.mean([r[1] for r in rows])
    new = np.mean([r[2] for r in rows])
    missing = [r[0] for r in rows if not (r[3] == r[4] and r[3] > 0)]
    if missing:
        print(f"NO DECISION: EGE-UNet fusions incomplete for {', '.join(missing)} "
              "(the rule compares the same runs on all four datasets). Finish the fusions and run this again.")
        return
    ok = vd >= 0.85 and new >= old - 0.5
    print(f"mean over datasets: U-Net {old:.2f} | EGE-UNet {new:.2f} (difference {new - old:+.2f}; rule: >= -0.50)")
    print("DECISION -> " + ("ADOPT EGE-UNet (main system = HBfE)" if ok else "KEEP U-Net (main system = HBf)"))


if __name__ == "__main__":
    main()
