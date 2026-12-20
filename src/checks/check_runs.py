#!/usr/bin/env python3
"""
Detect runs that were trained twice at the same time into the same folder (e.g. the same job started on two nodes
by the old run_lt_baseline.sh). Such runs can mix the checkpoint of one process with the predictions of the other.
Checks, for every finished run of the given methods:
  1. history.csv has consecutive epochs 0..E-1 and E equals the configured number of epochs
  2. best_val_bacc / best_epoch in test_metrics.json match the maximum of history.csv
  3. balanced accuracy recomputed from val_predictions.csv matches best_val_bacc
  4. the log contains one training start, one TEST line and no NUL bytes (a second writer truncates the log)
Any failed check -> SUSPECT: delete that run folder and rerun it.
Usage: python src/checks/check_runs.py [--runs runs_r1] [--methods ecl bcl ride explicd]
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics  # noqa: E402


def check(run, logs_dir):
    probs = []
    ds, name = run.rstrip("/").split(os.sep)[-2:]
    tm = json.load(open(os.path.join(run, "test_metrics.json")))
    cfg = json.load(open(os.path.join(run, "config.json")))
    h = pd.read_csv(os.path.join(run, "history.csv"))
    e0 = int(h["epoch"].iloc[0]) if len(h) else 0
    if list(h["epoch"]) != list(range(e0, e0 + len(h))):
        probs.append("epochs in history.csv not consecutive")
    if "epochs" in cfg and len(h) != cfg["epochs"]:
        probs.append(f"history has {len(h)} epochs, config {cfg['epochs']}")
    best = tm.get("best_val_bacc", tm.get("best_val_score"))  # SOTA scripts / train_metablock.py (B4)
    if best is None:
        raise KeyError("no best_val_bacc / best_val_score in test_metrics.json")
    tm["best_val_bacc"] = best
    i = h["val_bacc"].idxmax()
    if abs(h.loc[i, "val_bacc"] - best) > 1e-6:
        probs.append(f"best_val_bacc {best:.4f} != history max {h.loc[i, 'val_bacc']:.4f}")
    v = pd.read_csv(os.path.join(run, "val_predictions.csv"))
    pc = [c for c in v.columns if c.startswith("prob_")]
    vb = compute_metrics(v["y"].values.astype(int), v[pc].values, [c[5:] for c in pc])["balanced_accuracy"]
    if abs(vb - tm["best_val_bacc"]) > 1e-4:
        probs.append(f"val_predictions BACC {vb:.4f} != best_val_bacc {tm['best_val_bacc']:.4f}")
    log = os.path.join(logs_dir, f"{ds}_{name}.log")
    if os.path.exists(log):
        raw = open(log, "rb").read()
        if b"\x00" in raw:
            probs.append("log contains NUL bytes (written by two processes)")
        txt = raw.decode("utf-8", "replace")
        if txt.count("ep 000 ") > 1 or txt.count("TEST BACC") > 1:
            probs.append("log shows more than one training run")
    else:
        probs.append("log missing")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_r1")
    ap.add_argument("--methods", nargs="+", default=["ecl", "bcl", "ride", "explicd"])
    a = ap.parse_args()
    n_ok, bad = 0, []
    for m in a.methods:
        for run in sorted(glob.glob(os.path.join(a.runs, "*", f"{m}_*seed*"))):
            if not os.path.exists(os.path.join(run, "test_metrics.json")):
                continue
            try:
                p = check(run, os.path.join(a.runs, "logs"))
            except Exception as ex:  # e.g. a result file written by two processes at once is not valid JSON/CSV
                p = [f"unreadable result files ({type(ex).__name__}: {str(ex)[:80]})"]
            if p:
                bad.append(run)
                print(f"SUSPECT {run}: " + "; ".join(p))
            else:
                n_ok += 1
    print(f"\n{n_ok} finished runs consistent, {len(bad)} suspect")
    if bad:
        print("delete and rerun:\n  rm -r " + " ".join(bad))


if __name__ == "__main__":
    main()
