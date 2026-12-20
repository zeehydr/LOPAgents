#!/usr/bin/env python3
"""
Paired bootstrap test: is system A better than system B on the same test images?

Each system is given as one spec per seed (or per fold), in matching order:
  DIR              a run folder with test_predictions.csv (train_baseline / train_metablock)
  DIR:V3@val       a fuse_agents.py output folder; the operating point is chosen on VALIDATION exactly as in
                   the summary (max mean of val BACC and val macro-F1); V3, V4, V1 or a fixed key like V3@a0.5
For each bootstrap resample of test images (the same resample for A and B), the metric is computed per seed,
averaged over seeds, and the difference A - B recorded. Reported: observed difference, 95% CI, and a
two-sided p-value (twice the smaller tail fraction of differences <= 0 or >= 0).

--pool concatenates the specs of each system instead of averaging them (for MILK10k folds: every lesion
is tested once, so pooled out-of-fold predictions form one test set).

Example
  python src/evaluation/bootstrap_compare.py --metric bacc f1 \
    --a stage2/fusion/B/isic2019/la_seed{0,1,2}:V3@val --b runs_r1/isic2019/efficientnet_b0_la_seed{0,1,2}
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from fuse_agents import select_on_val  # noqa: E402


def load_spec(spec):
    d, _, var = spec.partition(":")
    if not var:
        p = os.path.join(d, "test_predictions.csv")
    else:
        res = json.load(open(os.path.join(d, "fusion_results.json")))
        key = var
        if var.endswith("@val"):
            key = select_on_val(res["variants"], var[:-4])
            if key is None:  # single operating point was fitted
                key = var[:-4]
        p = os.path.join(d, f"test_predictions_{key}.csv")
    df = pd.read_csv(p)
    cls = [c for c in df.columns if c.startswith("prob_")]
    return df.set_index("image_id"), cls


def confusion_metrics(y, pred, k, which):
    cm = np.zeros((k, k))
    np.add.at(cm, (y, pred), 1)
    sup, tp, pn = cm.sum(1), np.diag(cm), cm.sum(0)
    present = sup > 0
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    prec = np.divide(tp, pn, out=np.zeros(k), where=pn > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    out = {}
    if "bacc" in which:
        out["bacc"] = rec[present].mean()
    if "f1" in which:
        out["f1"] = f1[present].mean()
    if "acc" in which:
        out["acc"] = tp.sum() / len(y)
    return out


def auc_macro(y, P):
    aucs = []
    for c in range(P.shape[1]):
        pos = y == c
        npos, nneg = pos.sum(), (~pos).sum()
        if npos == 0 or nneg == 0:
            continue
        r = pd.Series(P[:, c]).rank().values
        aucs.append((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(aucs))


def metrics(y, P, which):
    m = confusion_metrics(y, P.argmax(1), P.shape[1], which)
    if "auc" in which:
        m["auc"] = auc_macro(y, P)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="system A specs (one per seed/fold)")
    ap.add_argument("--b", nargs="+", required=True, help="system B specs, same order")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--metric", nargs="+", default=["bacc", "f1"], choices=["bacc", "f1", "acc", "auc"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="append the result as one JSON line to this file")
    a = ap.parse_args()
    if len(a.a) != len(a.b):
        raise SystemExit("--a and --b need the same number of specs")

    pairs = []
    for sa, sb in zip(a.a, a.b):
        da, ca = load_spec(sa)
        db, cb = load_spec(sb)
        if ca != cb:
            raise SystemExit(f"class columns differ: {sa} vs {sb}")
        ids = da.index.intersection(db.index)
        if len(ids) != len(da) or len(ids) != len(db):
            raise SystemExit(f"test image ids differ between {sa} and {sb}")
        pairs.append((da.loc[ids, "y"].values.astype(int), da.loc[ids, ca].values, db.loc[ids, ca].values))
    if a.pool:
        pairs = [(np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]),
                  np.concatenate([p[2] for p in pairs]))]
    n = {len(p[0]) for p in pairs}
    if len(n) != 1:
        raise SystemExit("seeds have different test sets; use --pool for cross-validation folds")
    n = n.pop()

    def avg(idx):
        ma = [metrics(y[idx], PA[idx], a.metric) for y, PA, _ in pairs]
        mb = [metrics(y[idx], PB[idx], a.metric) for y, _, PB in pairs]
        return ({k: np.mean([m[k] for m in ma]) for k in a.metric},
                {k: np.mean([m[k] for m in mb]) for k in a.metric})

    obs_a, obs_b = avg(np.arange(n))
    rng = np.random.default_rng(a.seed)
    diffs = {k: [] for k in a.metric}
    for _ in range(a.n_boot):
        idx = rng.integers(0, n, n)
        ma, mb = avg(idx)
        for k in a.metric:
            diffs[k].append(ma[k] - mb[k])
    res = {"A": a.names[0], "B": a.names[1], "n_test": n, "n_runs": len(pairs), "n_boot": a.n_boot}
    print(f"{a.names[0]} vs {a.names[1]} | test images {n} | runs averaged {len(pairs)} | {a.n_boot} resamples")
    for k in a.metric:
        d = np.array(diffs[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        res[k] = {"A": obs_a[k], "B": obs_b[k], "diff": obs_a[k] - obs_b[k], "ci95": [lo, hi], "p": p}
        ptxt = f"< {1 / a.n_boot:.4f}" if p == 0 else f"= {p:.4f}"
        print(f"  {k:4s}: {obs_a[k] * 100:6.2f} vs {obs_b[k] * 100:6.2f} | diff {(obs_a[k] - obs_b[k]) * 100:+.2f} "
              f"[95% CI {lo * 100:+.2f}, {hi * 100:+.2f}] | p {ptxt}")
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
