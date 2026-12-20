#!/usr/bin/env python3
"""
Final tables for the paper (all datasets, all methods, frozen system), from the saved test predictions.

Writes to --out (default stage2/final):
  main_table.md / .csv     every method: balanced accuracy, macro-F1, macro-AUC, accuracy (mean ± std over seeds/folds)
  significance.md / .csv   ours (final system) vs every other method: difference, 95% CI, p (paired bootstrap,
                           seeds averaged / MILK10k folds pooled) and Holm-adjusted p within dataset x metric
  ablation.md / .csv       agent ablations of the final system, each vs image-only triage (+ bias@val)
  table8_<dataset>.csv     the 8-column format of your backbone table (Top-1, Prec/Recall/F1-macro, sens, spec, AUC, ...)
Missing runs are reported and the row is skipped.
Usage: python src/evaluation/final_report.py [--runs runs_r1] [--stage2 stage2] [--n-boot 2000] [--workers 16]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from bootstrap_compare import load_spec, metrics  # noqa: E402
from table_metrics import COLS, table_row  # noqa: E402

DATASETS = {"isic2019": "ISIC 2019", "isic2018": "ISIC 2018", "milk10k": "MILK10k", "derm7pt": "Derm7pt"}
MAIN = "Ours (final)"
METRICS = ["bacc", "f1", "auc", "acc"]
MNAME = {"bacc": "Bal. acc.", "f1": "Macro-F1", "auc": "Macro-AUC", "acc": "Accuracy"}


def ids(ds):
    return [f"fold{k}" for k in range(5)] if ds == "milk10k" else [f"seed{k}" for k in range(3)]


def systems(ds, R, S, v=""):
    rs = (lambda i: f"_{i}_seed0") if ds == "milk10k" else (lambda i: f"_{i}")
    run = lambda name: [f"{R}/{ds}/{name}{rs(i)}" for i in ids(ds)]  # noqa: E731
    fus = lambda cfg, var: [f"{S}/fusion/{cfg}/{ds}/la_{i}:{var}" for i in ids(ds)]  # noqa: E731
    cc = [f"{S}/fusion/CC/{ds}/concat_la_{i}{'_seed0' if ds == 'milk10k' else ''}:V1@val" for i in ids(ds)]
    main = [
        ("EfficientNet-B0 (CE)", "image", run("efficientnet_b0_ce")),
        ("EfficientNet-B0 (LA)", "image", run("efficientnet_b0_la")),
        ("B0 + MLP head (CE)", "image", run("concat-zerometa_ce")),
        ("B0 + MLP head (LA)", "image", run("concat-zerometa_la")),
        ("B0 + MLP head (LA) + val. operating point", "image", fus("ZM", "V1@val")),
        ("EfficientNet-B4 + MLP head (LA, 380 px)", "image, larger model", run("b4la")),
        ("RIDE", "image, long-tail", run("ride")),
        ("BCL", "image, long-tail", run("bcl")),
        ("ECL", "image, long-tail", run("ecl")),
        ("Explicd", "image, concepts", run("explicd")),
        ("MetaBlock (CE)", "image + metadata", run("metablock_ce")),
        ("MetaBlock (LA)", "image + metadata", run("metablock_la")),
        ("MetaBlock (official recipe)", "image + metadata", run("metablock-official_wce")),
        ("Concatenation (LA)", "image + metadata", run("concat_la")),
        ("Concatenation (LA) + val. operating point", "image + metadata", cc),
        (MAIN, "multi-agent", fus("HBf" + v, "V3@val")),
    ]
    ablation = [
        ("Triage only (+ val. operating point)", fus("ZM", "V1@val")),
        ("Triage + metadata (plain)", fus("HA", "V3@val")),
        ("Triage + metadata (field dropout)", fus("HAf", "V3@val")),
        ("Triage + shape + colour", fus("HC" + v, "V3@val")),
        ("Triage + metadata (plain) + shape + colour", fus("HB" + v, "V3@val")),
        (MAIN + ": triage + metadata (field dropout) + shape + colour", fus("HBf" + v, "V3@val")),
    ]
    return main, ablation


def exists(spec):
    d, _, var = spec.partition(":")
    return os.path.exists(os.path.join(d, "fusion_results.json" if var else "test_predictions.csv"))


def load(specs):
    out = []
    for s in specs:
        df, cls = load_spec(s)
        out.append((df["y"].astype(int), df[cls]))
    return out


def per_run(loaded):
    rows = []
    for y, P in loaded:
        m = metrics(y.values, P.values, METRICS)
        rows.append({k: m[k] * 100 for k in METRICS})
    return pd.DataFrame(rows)


def fmt(mean, std):
    return f"{mean:.2f} ± {std:.2f}"


def boot_job(args):
    name, ds, a_specs, b_specs, n_boot, pool = args
    A, B = load(a_specs), load(b_specs)
    pairs = []
    for (ya, PA), (yb, PB) in zip(A, B):
        common = PA.index.intersection(PB.index)
        if len(common) != len(PA) or len(common) != len(PB) or not (ya.loc[common] == yb.loc[common]).all():
            return name, ds, None
        pairs.append((ya.loc[common].values, PA.loc[common].values, PB.loc[common].values))
    if pool:
        pairs = [tuple(np.concatenate([p[j] for p in pairs]) for j in range(3))]
    n = len(pairs[0][0])
    which = ["bacc", "f1", "auc"]

    def avg(idx):
        ma = [metrics(y[idx], pa[idx], which) for y, pa, _ in pairs]
        mb = [metrics(y[idx], pb[idx], which) for y, _, pb in pairs]
        return {k: np.mean([m[k] for m in ma]) - np.mean([m[k] for m in mb]) for k in which}

    obs = avg(np.arange(n))
    rng = np.random.default_rng(0)
    bd = {k: [] for k in which}
    for _ in range(n_boot):
        d = avg(rng.integers(0, n, n))
        for k in which:
            bd[k].append(d[k])
    res = {}
    for k in which:
        d = np.array(bd[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[k] = (obs[k] * 100, lo * 100, hi * 100, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return name, ds, res


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (len(p) - r) * p[i])
        adj[i] = min(1.0, running)
    return adj


def ptxt(p, n_boot):
    return f"<{1 / n_boot:.4f}" if p == 0 else f"{p:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_r1")
    ap.add_argument("--stage2", default="stage2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seg", choices=["unet", "ege"], default="unet",
                    help="which segmenter feeds the shape/colour agents (ege = configurations with suffix E)")
    a = ap.parse_args()
    v = "E" if a.seg == "ege" else ""
    out = a.out or os.path.join(a.stage2, "final" + ("_ege" if v else ""))
    os.makedirs(out, exist_ok=True)

    main_rows, abl_rows, t8, jobs, missing = [], [], {}, [], []
    for ds, dsn in DATASETS.items():
        main_sys, abl_sys = systems(ds, a.runs, a.stage2, v)
        pool = ds == "milk10k"
        avail = {}
        for name, kind, specs in main_sys:
            miss = [s for s in specs if not exists(s)]
            if miss:
                missing.append(f"{dsn} | {name}: {len(miss)}/{len(specs)} missing, e.g. {miss[0]}")
                continue
            avail[name] = specs
            L = load(specs)
            pr = per_run(L)
            main_rows.append({"dataset": dsn, "method": name, "inputs": kind, "n_runs": len(specs),
                              **{MNAME[k]: fmt(pr[k].mean(), pr[k].std(ddof=0)) for k in METRICS},
                              **{f"_{k}": pr[k].mean() for k in METRICS}})
            r8 = np.array([table_row(y.values, P.values) for y, P in L]) * 100
            t8.setdefault(ds, []).append({"method": name, **{c: fmt(r8[:, j].mean(), r8[:, j].std())
                                                             for j, c in enumerate(COLS)}})
        if MAIN in avail:
            for name, specs in avail.items():
                if name != MAIN:
                    jobs.append((name, ds, avail[MAIN], specs, a.n_boot, pool))
        abl_avail = {}
        for name, specs in abl_sys:
            if all(exists(s) for s in specs):
                abl_avail[name] = specs
                pr = per_run(load(specs))
                abl_rows.append({"dataset": dsn, "configuration": name,
                                 **{MNAME[k]: fmt(pr[k].mean(), pr[k].std(ddof=0)) for k in ["bacc", "f1", "auc"]}})
            else:
                missing.append(f"{dsn} | ablation {name}: missing")
        base = "Triage only (+ val. operating point)"
        if base in abl_avail:
            for name, specs in abl_avail.items():
                if name != base:
                    jobs.append(("ABL::" + name, ds, specs, abl_avail[base], a.n_boot, pool))

    print(f"running {len(jobs)} paired bootstrap comparisons ({a.n_boot} resamples) on {a.workers} workers ...",
          flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(boot_job, jobs))

    sig, abl_sig = [], {}
    for name, ds, res in results:
        if res is None:
            missing.append(f"{DATASETS[ds]} | {name}: test images differ, not compared")
            continue
        if name.startswith("ABL::"):
            abl_sig[(DATASETS[ds], name[5:])] = res
            continue
        sig.append({"dataset": DATASETS[ds], "vs method": name,
                    **{f"{k}_{f}": v for k in ["bacc", "f1", "auc"] for f, v in zip(["diff", "lo", "hi", "p"], res[k])}})
    sig = pd.DataFrame(sig)
    if len(sig):
        for k in ["bacc", "f1", "auc"]:
            sig[f"{k}_p_holm"] = sig.groupby("dataset")[f"{k}_p"].transform(lambda p: holm(p.values))

    # ---------- write
    mt = pd.DataFrame(main_rows)
    mt.drop(columns=[c for c in mt.columns if c.startswith("_")]).to_csv(os.path.join(out, "main_table.csv"), index=False)
    with open(os.path.join(out, "main_table.md"), "w") as f:
        f.write("Test results, mean ± std over seeds (MILK10k: over the 5 folds). Best balanced accuracy per dataset "
                "in bold.\n\n")
        for dsn in DATASETS.values():
            sub = mt[mt["dataset"] == dsn]
            if not len(sub):
                continue
            best = sub["_bacc"].max()
            f.write(f"### {dsn}\n\n| Method | Inputs | {' | '.join(MNAME[k] for k in METRICS)} |\n"
                    f"|---|---|{'---|' * len(METRICS)}\n")
            for _, r in sub.iterrows():
                cells = [f"**{r[MNAME[k]]}**" if (k == "bacc" and abs(r['_bacc'] - best) < 1e-9) else r[MNAME[k]]
                         for k in METRICS]
                f.write(f"| {r['method']} | {r['inputs']} | {' | '.join(cells)} |\n")
            f.write("\n")
    if len(sig):
        sig.to_csv(os.path.join(out, "significance.csv"), index=False)
        with open(os.path.join(out, "significance.md"), "w") as f:
            f.write(f"{MAIN} minus each method. Paired bootstrap over test images ({a.n_boot} resamples; seeds "
                    "averaged, MILK10k folds pooled). p_Holm = Holm-adjusted within dataset and metric. "
                    "* = p_Holm < 0.05.\n\n")
            for dsn in DATASETS.values():
                sub = sig[sig["dataset"] == dsn]
                if not len(sub):
                    continue
                f.write(f"### {dsn}\n\n| vs method | Bal. acc. diff [95% CI] (p, p_Holm) | Macro-F1 diff | "
                        "Macro-AUC diff |\n|---|---|---|---|\n")
                for _, r in sub.iterrows():
                    cells = []
                    for k in ["bacc", "f1", "auc"]:
                        star = "*" if r[f"{k}_p_holm"] < 0.05 else ""
                        cells.append(f"{r[f'{k}_diff']:+.2f}{star} [{r[f'{k}_lo']:+.2f}, {r[f'{k}_hi']:+.2f}] "
                                     f"(p {ptxt(r[f'{k}_p'], a.n_boot)}, {ptxt(r[f'{k}_p_holm'], a.n_boot)})")
                    f.write(f"| {r['vs method']} | {' | '.join(cells)} |\n")
                f.write("\n")
    ab = pd.DataFrame(abl_rows)
    if len(ab):
        for k, col in [("bacc", "Bal. acc."), ("f1", "Macro-F1"), ("auc", "Macro-AUC")]:
            ab[f"{col} vs triage only"] = [
                (lambda r: f"{r[0]:+.2f} (p {ptxt(r[3], a.n_boot)})")(abl_sig[(d, c)][k]) if (d, c) in abl_sig else ""
                for d, c in zip(ab["dataset"], ab["configuration"])]
        ab.to_csv(os.path.join(out, "ablation.csv"), index=False)
        with open(os.path.join(out, "ablation.md"), "w") as f:
            f.write("Agent ablation (mean ± std; differences vs triage only with the same validation-tuned operating "
                    "point, paired bootstrap, unadjusted p).\n\n")
            for dsn in DATASETS.values():
                sub = ab[ab["dataset"] == dsn].drop(columns=["dataset"])
                if len(sub):
                    f.write(f"### {dsn}\n\n| " + " | ".join(sub.columns) + " |\n|" + "---|" * len(sub.columns) + "\n")
                    for _, r in sub.iterrows():
                        f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
                    f.write("\n")
    for ds, rows in t8.items():
        pd.DataFrame(rows).to_csv(os.path.join(out, f"table8_{ds}.csv"), index=False)
    with open(os.path.join(out, "missing.txt"), "w") as f:
        f.write("\n".join(missing) + "\n")
    print("\n".join(missing) if missing else "no missing runs")
    print(f"written: {out}/main_table.md, significance.md, ablation.md, table8_*.csv, missing.txt")


if __name__ == "__main__":
    main()
