#!/usr/bin/env python3
"""
Pre-declared freeze rule (decided 2026-12-10, validation data only):
  use the field-dropout metadata agent (metafd_mlp) instead of the plain one (meta_mlp) only if its mean validation
  score (BACC + macro-F1) / 2, averaged over seeds / folds, is higher.
Reads val_predictions.csv of both agents (cases where the agent abstains are excluded, identically for both).
Usage: python src/checks/freeze_check.py [--runs runs_r1]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics  # noqa: E402


def val_score(run):
    v = pd.read_csv(os.path.join(run, "val_predictions.csv"))
    if "abstain" in v.columns:
        v = v[v["abstain"] == 0]
    pc = [c for c in v.columns if c.startswith("prob_")]
    classes = [c[5:] for c in pc]
    m = compute_metrics(v["y"].values.astype(int), v[pc].values, classes)
    return m["balanced_accuracy"] * 100, m["macro_f1"] * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_r1")
    a = ap.parse_args()
    rows = []
    for ds in ["isic2019", "isic2018", "milk10k", "derm7pt"]:
        for agent in ["meta_mlp", "metafd_mlp"]:
            runs = sorted(glob.glob(os.path.join(a.runs, ds, f"{agent}_*seed*")))
            runs = [r for r in runs if os.path.exists(os.path.join(r, "val_predictions.csv"))]
            if not runs:
                print(f"missing: {ds}/{agent}")
                continue
            s = np.array([val_score(r) for r in runs])
            rows.append({"dataset": ds, "agent": agent, "n_runs": len(runs), "val_BACC": s[:, 0].mean(),
                         "val_F1": s[:, 1].mean(), "val_score": s.mean()})
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    piv = df.pivot(index="dataset", columns="agent", values="val_score")
    piv["winner"] = np.where(piv["metafd_mlp"] > piv["meta_mlp"], "metafd_mlp", "meta_mlp")
    print("\nper dataset:\n" + piv.round(2).to_string())
    overall = piv[["meta_mlp", "metafd_mlp"]].mean()
    choice = "metafd_mlp (field dropout)" if overall["metafd_mlp"] > overall["meta_mlp"] else "meta_mlp (plain)"
    print(f"\nmean over datasets: plain {overall['meta_mlp']:.2f} | field dropout {overall['metafd_mlp']:.2f}")
    print(f"FREEZE RULE -> metadata agent = {choice}")


if __name__ == "__main__":
    main()
