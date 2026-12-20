#!/usr/bin/env python3
"""
Compute the 8 columns used in the comparison table (Top-1 accuracy, macro precision, macro recall, macro F1,
mean sensitivity, mean specificity, mean AUC, mean per-class accuracy) for our systems, mean ± std over seeds.

Definitions (one-vs-rest per class, then averaged over classes):
  sensitivity_c = recall_c = TP/(TP+FN)        -> Mean Sensitivity == Recall-Macro == balanced accuracy
  specificity_c = TN/(TN+FP)
  per-class accuracy_c = (TP+TN)/N             -> inflated by true negatives; NOT an imbalance-aware metric
Specs: a run folder (test_predictions.csv) or fusion folder + variant, e.g. stage2/fusion/B/isic2019/la_seed0:V3@val

Example
  python src/evaluation/table_metrics.py --name "Ours (B, LA triage)" --specs stage2/fusion/B/isic2019/la_seed{0,1,2}:V3@val
  python src/evaluation/table_metrics.py --name "EfficientNet-B0 CE" --specs runs_r1/isic2019/efficientnet_b0_ce_seed{0,1,2}
"""
import argparse
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from bootstrap_compare import auc_macro, load_spec  # noqa: E402

COLS = ["Top-1 Acc", "Prec-Macro", "Recall-Macro", "F1-Macro", "Mean Sens", "Mean Spec", "Mean AUC",
        "Mean Per-Class Acc"]


def table_row(y, P):
    k, n = P.shape[1], len(y)
    pred = P.argmax(1)
    cm = np.zeros((k, k))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    fn, fp = cm.sum(1) - tp, cm.sum(0) - tp
    tn = n - tp - fn - fp
    present = cm.sum(1) > 0
    sens = np.divide(tp, tp + fn, out=np.zeros(k), where=(tp + fn) > 0)
    spec = np.divide(tn, tn + fp, out=np.zeros(k), where=(tn + fp) > 0)
    prec = np.divide(tp, tp + fp, out=np.zeros(k), where=(tp + fp) > 0)
    f1 = np.divide(2 * prec * sens, prec + sens, out=np.zeros(k), where=(prec + sens) > 0)
    return [tp.sum() / n, prec[present].mean(), sens[present].mean(), f1[present].mean(),
            sens[present].mean(), spec[present].mean(), auc_macro(y, P), ((tp + tn) / n)[present].mean()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--pool", action="store_true", help="concatenate specs (cross-validation folds)")
    a = ap.parse_args()
    data = []
    for s in a.specs:
        df, cls = load_spec(s)
        data.append((df["y"].values.astype(int), df[cls].values))
    if a.pool:
        data = [(np.concatenate([d[0] for d in data]), np.concatenate([d[1] for d in data]))]
    rows = np.array([table_row(y, P) for y, P in data]) * 100
    mu, sd = rows.mean(0), rows.std(0, ddof=1) if len(rows) > 1 else np.zeros(rows.shape[1])
    print(f"{a.name} ({len(rows)} run{'s' if len(rows) > 1 else ''})")
    for c, m, s in zip(COLS, mu, sd):
        print(f"  {c:<19} {m:6.2f} ± {s:.2f}")
    print("  tab-separated: " + "\t".join([a.name] + [f"{m:.2f}" for m in mu]))


if __name__ == "__main__":
    main()
