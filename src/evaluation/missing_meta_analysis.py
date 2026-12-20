#!/usr/bin/env python3
"""
How does each system behave when patient metadata is missing at test time?
Splits the test set by metadata completeness (number of missing fields among age, sex, site: 0 / 1-2 / 3)
and reports balanced accuracy, macro-F1 and accuracy per subset, averaged over seeds.

Systems are given as NAME=spec[,spec,...] (specs as in bootstrap_compare.py; folds are pooled with --pool).
Example
  python src/evaluation/missing_meta_analysis.py --manifest manifests/isic2018.csv \
    "LA=runs_r1/isic2018/efficientnet_b0_la_seed0,runs_r1/isic2018/efficientnet_b0_la_seed1,..." \
    "MetaBlock-LA=runs_r1/isic2018/metablock_la_seed0,..." \
    "Ours-B=stage2/fusion/B/isic2018/la_seed0:V3@val,..."
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from bootstrap_compare import load_spec  # noqa: E402


def table_row(y, P):
    """[accuracy, macro precision, balanced accuracy, macro-F1] over classes present in y."""
    k, n = P.shape[1], len(y)
    cm = np.zeros((k, k))
    np.add.at(cm, (y, P.argmax(1)), 1)
    tp, sup, pn = np.diag(cm), cm.sum(1), cm.sum(0)
    present = sup > 0
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    prec = np.divide(tp, pn, out=np.zeros(k), where=pn > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return [tp.sum() / n, prec[present].mean(), rec[present].mean(), f1[present].mean()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("systems", nargs="+", help="NAME=spec1,spec2,...")
    a = ap.parse_args()
    man = pd.read_csv(a.manifest).set_index("image_id")
    n_missing = man["age_missing"] + man["sex_missing"] + man["site_missing"]
    group = n_missing.map(lambda k: "complete" if k == 0 else ("all missing" if k == 3 else "partly missing"))

    rows = []
    for sysdef in a.systems:
        name, specs = sysdef.split("=", 1)
        runs = [load_spec(s) for s in specs.split(",")]
        if a.pool:
            cls = runs[0][1]
            runs = [(pd.concat([r[0] for r in runs]), cls)]
        for gname in ("complete", "partly missing", "all missing", "ALL"):
            vals = []
            for df, cls in runs:
                g = group.reindex(df.index)
                sub = df if gname == "ALL" else df[g == gname]
                if len(sub) < 20:
                    continue
                r = table_row(sub["y"].values.astype(int), sub[cls].values)
                vals.append((r[2], r[3], r[0], len(sub)))
            if vals:
                v = np.array(vals)
                rows.append({"system": name, "subset": gname, "n": int(v[0, 3]),
                             "BACC": round(v[:, 0].mean() * 100, 2), "F1": round(v[:, 1].mean() * 100, 2),
                             "Acc": round(v[:, 2].mean() * 100, 2)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("\nBACC by subset (rows = system):")
    print(out.pivot(index="system", columns="subset", values="BACC").to_string())


if __name__ == "__main__":
    main()
