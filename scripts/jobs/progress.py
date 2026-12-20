#!/usr/bin/env python3
"""
Progress of all pending experiments (works from either node; reads the shared runs folder).
Usage:  python scripts/jobs/progress.py            (once)
        watch -n 300 python scripts/jobs/progress.py   (refresh every 5 minutes)
Status per run: done | ep k/E (running) | FAILED (see log; retried when a runner reaches it again) |
               STALLED (no update for 20 min, no result, no error in log) | - (not started)
"""
import glob
import json
import os
import time

import pandas as pd

R, S = "runs_r1", "stage2"
METHODS = ["b4la"]
DATASETS = {"isic2019": ["_seed0", "_seed1", "_seed2"], "isic2018": ["_seed0", "_seed1", "_seed2"],
            "milk10k": [f"_fold{f}_seed0" for f in range(5)], "derm7pt": ["_seed0", "_seed1", "_seed2"]}
OUTPUTS = ["stage2/seg_decision.txt", "stage2/final/main_table.md", "stage2/final/efficiency.md"]
FUSIONS = ["HBfE", "HBE", "HCE"]


def failed(run):
    ds, name = run.rstrip("/").split(os.sep)[-2:]
    method, suf = name.split("_", 1) if not name.startswith("concat-zerometa_ce") else ("", name[len("concat-zerometa_ce"):])
    logs = [os.path.join(R, "logs", f"{ds}_{name}.log"), os.path.join(R, "logs", f"zmce_{ds}{suf}.log")]
    for lg in logs:
        if os.path.exists(lg) and (time.time() - os.path.getmtime(lg)) / 60 > 1:
            txt = open(lg, errors="replace").read()[-4000:]
            if "Traceback" in txt or "Error" in txt:
                return True
    return False


def status(run):
    if os.path.exists(os.path.join(run, "test_metrics.json")):
        return "done", 1
    if failed(run) and not os.path.exists(os.path.join(R, "locks", "_".join(run.rstrip("/").split(os.sep)[-2:]))):
        return "FAILED (see log)", 0
    if not os.path.isdir(run):
        return "-", 0
    h = os.path.join(run, "history.csv")
    newest = max([os.path.getmtime(p) for p in glob.glob(os.path.join(run, "*"))] or [os.path.getmtime(run)])
    age = (time.time() - newest) / 60
    try:
        ep = len(pd.read_csv(h))
        total = json.load(open(os.path.join(run, "config.json"))).get("epochs", "?")
    except Exception:
        ep, total = 0, "?"
    if age > 20:
        return f"STALLED ep {ep}/{total}", 0
    return f"ep {ep}/{total}", 0


def main():
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    for m in METHODS:
        rows, n_done, n_all = [], 0, 0
        for ds, sufs in DATASETS.items():
            cells = []
            for s in sufs:
                st, d = status(os.path.join(R, ds, m + s))
                cells.append(st)
                n_done, n_all = n_done + d, n_all + 1
            rows.append(f"  {ds:9s} " + " | ".join(f"{c:16s}" for c in cells))
        print(f"\n{m}: {n_done}/{n_all} done")
        print("\n".join(rows))
    print("\nfusion (EGE-UNet agents):")
    for cfg in FUSIONS:
        n = len(glob.glob(os.path.join(S, "fusion", cfg, "*", "la_*", "fusion_results.json")))
        print(f"  {cfg:5s} {n:2d}/14 " + "#" * n + "." * (14 - n))
    locks = sorted(glob.glob(os.path.join(R, "locks", "*", "owner")))
    if locks:
        print("\nclaimed by run_lt_baseline.sh:")
        for p in locks:
            print(f"  {os.path.basename(os.path.dirname(p)):32s} {open(p).read().strip()}")
    print("\noutputs:")
    for p in OUTPUTS:
        print(f"  {'ready  ' if os.path.exists(p) else 'pending'} {p}")


if __name__ == "__main__":
    main()
