#!/usr/bin/env python3
"""
Summarize runs written by train_baseline.py.

For each dataset and method (run name without seed/fold):
  - mean ± std over seeds (or folds) of test BACC, macro-F1, macro-AUC, accuracy
  - per-class recall, mean over runs
  - for fold runs (MILK10k): metrics on pooled out-of-fold test predictions, so every lesion is scored once

Usage: python src/evaluation/summarize_runs.py --runs runs [--csv runs/summary.csv]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics  # noqa: E402

KEYS = ["balanced_accuracy", "macro_f1", "macro_auc", "accuracy"]


def method_of(run):
    return re.sub(r"(_fold\d+)?_seed\d+$", "", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    recs = []
    for p in glob.glob(os.path.join(a.runs, "*", "*", "test_metrics.json")):
        r = json.load(open(p))
        cfg = json.load(open(os.path.join(os.path.dirname(p), "config.json")))
        cv = cfg.get("fold") is not None
        recs.append({"dataset": r["dataset"], "method": method_of(r["run"]) + ("_cv" if cv else ""),
                     "run": r["run"], "dir": os.path.dirname(p), "fold": cfg.get("fold"),
                     "seed": cfg.get("seed"), "classes": cfg["classes"],
                     **{k: r["test"][k] for k in KEYS},
                     **{f"recall_{c}": v["recall"] for c, v in r["test"]["per_class"].items()},
                     "params_M": r["efficiency"].get("params_M"), "gmacs": r["efficiency"].get("gmacs")})
    if not recs:
        print("no finished runs found")
        return
    df = pd.DataFrame(recs)
    rows = []
    for (ds, meth), g in df.groupby(["dataset", "method"]):
        row = {"dataset": ds, "method": meth, "n_runs": len(g)}
        for k in KEYS:
            row[k] = f"{g[k].mean() * 100:.2f} ± {g[k].std(ddof=1) * 100 if len(g) > 1 else 0:.2f}"
        rc = [c for c in g.columns if c.startswith("recall_")]
        row["recall"] = ", ".join(f"{c[7:]} {g[c].mean() * 100:.1f}" for c in rc if g[c].notna().any())
        row["params_M"], row["gmacs"] = round(g["params_M"].mean(), 2), g["gmacs"].mean()
        if g["fold"].notna().all():  # pooled out-of-fold predictions, one pool per seed
            classes = g["classes"].iloc[0]
            pooled = []
            for seed, gs in g.groupby("seed"):
                preds = pd.concat([pd.read_csv(os.path.join(d, "test_predictions.csv")) for d in gs["dir"]])
                m = compute_metrics(preds["y"].values, preds[[f"prob_{c}" for c in classes]].values, classes)
                pooled.append(f"seed {seed} ({len(gs)} folds, n={m['n']}): BACC {m['balanced_accuracy'] * 100:.2f}"
                              f" | F1 {m['macro_f1'] * 100:.2f} | recall " + ", ".join(
                                  f"{c} {v['recall'] * 100:.1f}" for c, v in m["per_class"].items()
                                  if v["recall"] is not None))
            row["pooled_oof"] = "\n    ".join(pooled)
        rows.append(row)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    for ds, g in out.groupby("dataset"):
        print(f"\n===== {ds}")
        cols = ["method", "n_runs"] + KEYS + ["params_M"]
        print(g[cols].to_string(index=False))
        for _, r in g.iterrows():
            print(f"  {r['method']} recall: {r['recall']}")
            if isinstance(r.get("pooled_oof"), str):
                print(f"  {r['method']} pooled out-of-fold:\n    {r['pooled_oof']}")
    if a.csv:
        out.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
