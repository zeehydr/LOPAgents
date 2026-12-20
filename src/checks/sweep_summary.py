#!/usr/bin/env python3
"""
Validation-only comparison of training recipes. Reads history.csv of every run under the given folders.
Prints, per dataset: best val BACC (epoch), val BACC at the last epoch, and the mean of the last 5 epochs.
The last two show stability: a recipe whose late epochs sit close to its best is less dependent on
lucky checkpoint selection.
Only cross-entropy, seed 0 runs (and MILK10k fold 0) are compared, so R0 (existing runs/) is like-for-like.
Usage: python src/checks/sweep_summary.py runs runs_sweep
"""
import glob
import json
import os
import sys

import pandas as pd

rows = []
for root in sys.argv[1:] or ["runs", "runs_sweep"]:
    for h in glob.glob(os.path.join(root, "*", "*", "history.csv")):
        d = os.path.dirname(h)
        cfg = json.load(open(os.path.join(d, "config.json")))
        if cfg.get("loss") != "ce" or cfg.get("seed") != 0 or cfg.get("fold") not in (None, 0):
            continue
        hist = pd.read_csv(h)
        name = os.path.basename(d)
        recipe = name.split("_")[0] if name.startswith("R") else "R0 (current)"
        rows.append({"dataset": cfg["dataset"], "recipe": recipe,
                     "best_val": hist["val_bacc"].max(), "best_ep": int(hist["val_bacc"].idxmax()),
                     "last_val": hist["val_bacc"].iloc[-1], "last5_mean": hist["val_bacc"].tail(5).mean(),
                     "epochs": len(hist)})
df = pd.DataFrame(rows).sort_values(["dataset", "recipe"])
pd.set_option("display.width", 200)
for ds, g in df.groupby("dataset"):
    print(f"\n===== {ds} (validation BACC, %)")
    g = g.copy()
    for c in ("best_val", "last_val", "last5_mean"):
        g[c] = (g[c] * 100).round(2)
    print(g.drop(columns="dataset").to_string(index=False))
