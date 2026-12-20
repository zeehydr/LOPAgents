#!/usr/bin/env python3
"""
Tiered collaboration of the agents (no retraining; uses the saved agent predictions and refits the coordinator).

PRE-DECLARED RULES (fixed 2026-12-13, before any real run; validation data only; the test set is used once)
---------------------------------------------------------------------------------------------------------
Inputs per run: the final system HBfE (stage2/fusion/HBfE/<ds>/la_<id>), i.e. image agent + metadata (field
dropout) + shape + colour agents. Two coordinators are refitted exactly as in fuse_agents.py, each at the operating
point that fuse_agents chose on validation:
  P_img = image agent with its own class bias (V1@val)        P_pan = full agent panel (V3@val)
The refit must reproduce the saved test predictions of fuse_agents.py (checked; the run stops otherwise).

Tier 1 (easy): the image agent decides alone when its confidence max_c P_img >= tau1.
  tau1 is the SMALLEST value on the grid 0.50, 0.55, ..., 0.95, 0.99 (i.e. the largest tier-1 share) for which the
  validation score of the tiered system (tier 1 + tier 2, nothing referred) is at most 0.5 points below that of the
  full panel. Score = mean of validation balanced accuracy and macro-F1 (the criterion used everywhere else).
  If no value qualifies, tau1 = 1 (no tier 1).
Tier 2 (uncertain): all other cases are decided by the full panel (P_pan).
Tier 3 (refer): among tier-2 cases, those with the lowest keep-score are referred to a dermatologist.
  Candidate keep-scores (higher = keep):
    msp_panel   max_c P_pan                                     (standard confidence of the panel)
    agree       weighted agreement of the agents with the panel's class: sum_a m_a w_a r_a / sum_a m_a w_a,
                r_a = p_a(yhat) / max_c p_a(c) (1 if the class is agent a's own top class); w_a = panel weights
    msp_x_agree msp_panel * agree
  The keep-score used by the system is the candidate with the lowest validation AURC (area under the
  balanced-error vs coverage curve, coverage 0.50-1.00, 26 points), averaged over the runs of the dataset. Tier-1 cases are referred only after all
  tier-2 cases (they rank above every tier-2 case, in order of image-agent confidence).
  Operating points: referral thresholds set on validation so that 10% and 20% of validation cases are referred.
Baselines for referral (same thresholds rule): image agent alone + its confidence (max P_img); full panel + its
  confidence (msp_panel). All candidate scores are also reported on test, for transparency.
Statistics: paired bootstrap over test images (2000 resamples; metric per seed, averaged over seeds; MILK10k folds
  pooled), two-sided p; Holm within dataset over the comparisons of each table.

Usage (from the repository root; CPU only)
  python src/coordinator/tiered.py --stage2 stage2 --out stage2/tiered --workers 8
Writes <out>/summary.md, results.json, rc_<dataset>.csv and (with matplotlib) fig_risk_coverage.pdf/png.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from fuse_agents import fit, load, predict, select_on_val  # noqa: E402
from train_baseline import compute_metrics  # noqa: E402

DATASETS = {"isic2019": "ISIC 2019", "isic2018": "ISIC 2018", "milk10k": "MILK10k", "derm7pt": "Derm7pt"}
TAU_GRID = [round(0.50 + 0.05 * i, 2) for i in range(10)] + [0.99]
MAX_DROP = 0.5            # points of validation score that tier 1 may cost
REFER = (0.10, 0.20)      # referral rates fixed on validation
COV_GRID = np.linspace(0.5, 1.0, 26)
CANDIDATES = ("msp_panel", "agree", "msp_x_agree")


def ids(ds):
    return [f"fold{k}" for k in range(5)] if ds == "milk10k" else [f"seed{k}" for k in range(3)]


# ------------------------------------------------------------------ metrics on arrays
def bacc_f1(y, pred, n_cls, keep=None):
    if keep is not None:
        y, pred = y[keep], pred[keep]
    if len(y) == 0:
        return np.nan, np.nan
    cm = np.zeros((n_cls, n_cls))
    np.add.at(cm, (y, pred), 1)
    sup, tp, pn = cm.sum(1), np.diag(cm), cm.sum(0)
    present = sup > 0
    rec = np.where(present, tp / np.maximum(sup, 1), np.nan)
    prec = np.where(pn > 0, tp / np.maximum(pn, 1), 0.0)
    f1 = np.where(prec + np.nan_to_num(rec) > 0, 2 * prec * np.nan_to_num(rec) / np.maximum(prec + np.nan_to_num(rec), 1e-12), 0)
    return float(np.nanmean(rec[present])), float(f1[present].mean())


def score(y, pred, n_cls):
    b, f = bacc_f1(y, pred, n_cls)
    return 100 * (b + f) / 2


def aurc(y, pred, keep_score, n_cls):
    """Mean balanced error (%) over coverages 0.50-1.00: keep the cases with the highest keep_score."""
    order = np.argsort(-keep_score, kind="stable")
    ys, ok = y[order], (pred[order] == y[order])
    tot = np.zeros((len(y), n_cls))
    tot[np.arange(len(y)), ys] = 1
    cor = tot * ok[:, None]
    ctot, ccor = tot.cumsum(0), cor.cumsum(0)
    errs = []
    for c in COV_GRID:
        k = max(1, int(np.ceil(c * len(y)))) - 1
        sup = ctot[k]
        rec = ccor[k][sup > 0] / sup[sup > 0]
        errs.append(1 - rec.mean())
    return 100 * float(np.mean(errs))


def keep_mask(keep_score, thr):
    return keep_score >= thr


# ------------------------------------------------------------------ one run
def refit(fdir):
    res = json.load(open(os.path.join(fdir, "fusion_results.json")))
    agents = list(res["agents"].values())
    names = list(res["agents"].keys())
    classes, ids_v, yv, lv, mv = load(agents, "val")
    _, ids_t, yt, lt, mt = load(agents, "test")
    out = {"names": names, "classes": classes, "ids_test": np.asarray(ids_t), "yv": yv, "yt": yt}
    for fam in ("V1", "V3"):
        key = select_on_val(res["variants"], fam) or fam
        alpha = res["variants"][key]["alpha"]
        kw = {"alpha": alpha} if alpha is not None else {}
        model = fit(lv, mv, yv, fam, len(classes), **kw)
        pv, pt = predict(model, lv, mv), predict(model, lt, mt)
        saved = pd.read_csv(os.path.join(fdir, f"test_predictions_{key}.csv")).set_index("image_id")
        sp = saved.loc[ids_t, [f"prob_{c}" for c in classes]].values
        dev, same = np.abs(sp - pt).max(), (sp.argmax(1) == pt.argmax(1)).mean()
        if same < 0.999:
            raise SystemExit(f"{fdir} {key}: refit does not reproduce the saved predictions "
                             f"(max |diff| {dev:.4f}, same class {same:.4f})")
        out[fam] = {"key": key, "pv": pv, "pt": pt, "max_dev": float(dev),
                    "w": model.weights(len(names), len(classes)).detach().numpy()[:, 0]}
    w = out["V3"]["w"]
    for split, lp, m, P in (("v", lv, mv, out["V3"]["pv"]), ("t", lt, mt, out["V3"]["pt"])):
        pa = np.exp(lp)                                   # (A, N, C) raw agent probabilities
        yhat = P.argmax(1)
        r = pa[:, np.arange(P.shape[0]), yhat] / pa.max(2)          # (A, N)
        wm = m * w[:, None]
        agree = (wm * r).sum(0) / np.maximum(wm.sum(0), 1e-12)
        msp = P.max(1)
        out[f"scores_{split}"] = {"msp_panel": msp, "agree": agree, "msp_x_agree": msp * agree}
    return out


def tiered_probs(Pimg, Ppan, tau):
    t1 = Pimg.max(1) >= tau
    P = np.where(t1[:, None], Pimg, Ppan)
    return P, t1


def run_one(fdir):
    o = refit(fdir)
    C = len(o["classes"])
    Piv, Ppv, Pit, Ppt = o["V1"]["pv"], o["V3"]["pv"], o["V1"]["pt"], o["V3"]["pt"]
    yv, yt = o["yv"], o["yt"]
    pan_val = score(yv, Ppv.argmax(1), C)
    tau1, trace = 1.0, []
    for tau in TAU_GRID:
        P, t1 = tiered_probs(Piv, Ppv, tau)
        s = score(yv, P.argmax(1), C)
        trace.append((tau, round(float(t1.mean()), 4), round(s, 3)))
        if s >= pan_val - MAX_DROP and tau1 == 1.0:
            tau1 = tau
    Pv, t1v = tiered_probs(Piv, Ppv, tau1)
    Pt, t1t = tiered_probs(Pit, Ppt, tau1)
    # keep-score of the tiered system per candidate: tier-1 cases rank above every tier-2 case
    cand_val = {c: aurc(yv, Pv.argmax(1), np.where(t1v, 1 + Piv.max(1), o["scores_v"][c]), C) for c in CANDIDATES}
    chosen = min(cand_val, key=cand_val.get)
    ks = {}
    for split, t1, Pi, sc in (("v", t1v, Piv, o["scores_v"]), ("t", t1t, Pit, o["scores_t"])):
        ks[split] = {f"tiered:{c}": np.where(t1, 1 + Pi.max(1), sc[c]) for c in CANDIDATES}
        ks[split]["image:msp"] = Pi.max(1)
        ks[split]["panel:msp"] = sc["msp_panel"]
    thr = {m: {r: float(np.quantile(ks["v"][m], r)) for r in REFER} for m in ks["v"]}
    preds_t = {"image": Pit.argmax(1), "panel": Ppt.argmax(1), "tiered": Pt.argmax(1)}
    return {"fdir": fdir, "classes": o["classes"], "ids": o["ids_test"], "y": yt, "preds": preds_t,
            "probs": {"panel": Ppt, "tiered": Pt}, "tier1": t1t, "tau1": tau1, "trace": trace,
            "pan_val": pan_val, "cand_val_aurc": cand_val, "chosen": chosen, "keep": ks["t"], "thr": thr,
            "refit_dev": {k: o[k]["max_dev"] for k in ("V1", "V3")}, "keys": {k: o[k]["key"] for k in ("V1", "V3")}}


# ------------------------------------------------------------------ dataset-level evaluation
def stack(runs, pool):
    """Align runs: seeds -> same test images (sorted by id); MILK folds -> pooled into one test set."""
    if pool:
        return [{"y": np.concatenate([r["y"] for r in runs]),
                 "preds": {k: np.concatenate([r["preds"][k] for r in runs]) for k in runs[0]["preds"]},
                 "tier1": np.concatenate([r["tier1"] for r in runs]),
                 "kept": {m: {q: np.concatenate([r["keep"][m] >= r["thr"][m][q] for r in runs]) for q in REFER}
                          for m in runs[0]["keep"]},
                 "ks": {m: np.concatenate([r["keep"][m] for r in runs]) for m in runs[0]["keep"]}}]
    out = []
    for r in runs:
        o = np.argsort(r["ids"])
        out.append({"y": r["y"][o], "preds": {k: v[o] for k, v in r["preds"].items()}, "tier1": r["tier1"][o],
                    "kept": {m: {q: (r["keep"][m] >= r["thr"][m][q])[o] for q in REFER} for m in r["keep"]},
                    "ks": {m: v[o] for m, v in r["keep"].items()}})
    return out


def system_metrics(S, C, idx=None):
    """All reported quantities for one (re)sample of test images; averaged over seeds."""
    acc = {}
    for s in S:
        y = s["y"] if idx is None else s["y"][idx]
        g = (lambda a: a) if idx is None else (lambda a: a[idx])
        vals = {}
        for k in ("panel", "tiered", "image"):
            b, f = bacc_f1(y, g(s["preds"][k]), C)
            vals[f"{k}:bacc"], vals[f"{k}:f1"] = 100 * b, 100 * f
        vals["tier1_share"] = 100 * g(s["tier1"]).mean()
        for m in s["kept"]:
            sysk = "image" if m.startswith("image") else ("panel" if m.startswith("panel") else "tiered")
            pred = g(s["preds"][sysk])
            vals[f"{m}:aurc"] = aurc(y, pred, g(s["ks"][m]), C)
            for q in REFER:
                kp = g(s["kept"][m][q])
                b, f = bacc_f1(y, pred, C, kp)
                vals[f"{m}@{q:g}:bacc"], vals[f"{m}@{q:g}:f1"] = 100 * b, 100 * f
                vals[f"{m}@{q:g}:referred"] = 100 * (1 - kp.mean())
        for k, v in vals.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


def boot_worker(args):
    S, C, seed, n = args
    rng = np.random.default_rng(seed)
    N = len(S[0]["y"])
    return [system_metrics(S, C, rng.integers(0, N, N)) for _ in range(n)]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", default="stage2")
    ap.add_argument("--config", default="HBfE")
    ap.add_argument("--out", default="stage2/tiered")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lat", nargs=2, type=float, default=[27.0, 79.5], help="ms: image agent alone, full system")
    ap.add_argument("--gmacs", nargs=2, type=float, default=[0.40, 0.48])
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    results, lines = {}, ["# Tiered collaboration (rules fixed in advance; see tiered.py docstring)\n"]
    for ds in a.datasets:
        dirs = [os.path.join(a.stage2, "fusion", a.config, ds, f"la_{i}") for i in ids(ds)]
        miss = [d for d in dirs if not os.path.exists(os.path.join(d, "fusion_results.json"))]
        if miss:
            print(f"{DATASETS[ds]}: missing {miss[0]} -> skipped")
            continue
        print(f"== {DATASETS[ds]}: refitting {len(dirs)} runs ...", flush=True)
        runs = [run_one(d) for d in dirs]
        C = len(runs[0]["classes"])
        S = stack(runs, ds == "milk10k")
        obs = system_metrics(S, C)
        chunks = max(1, a.workers)
        per = int(np.ceil(a.n_boot / chunks))
        with ProcessPoolExecutor(a.workers) as ex:
            boots = [m for part in ex.map(boot_worker, [(S, C, 1000 + j, per) for j in range(chunks)]) for m in part]
        boots = boots[:a.n_boot]
        B = {k: np.array([b[k] for b in boots]) for k in obs}

        def compare(k1, k2):
            d = B[k1] - B[k2]
            d = d[~np.isnan(d)]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
            return obs[k1] - obs[k2], np.percentile(d, 2.5), np.percentile(d, 97.5), p

        mean_val = {c: float(np.mean([r["cand_val_aurc"][c] for r in runs])) for c in CANDIDATES}
        best = min(mean_val, key=mean_val.get)
        sysname = f"tiered:{best}"
        chosen = [best] * len(runs)
        s1 = obs["tier1_share"] / 100
        lat = a.lat[0] + (1 - s1) * (a.lat[1] - a.lat[0])
        gm = a.gmacs[0] + (1 - s1) * (a.gmacs[1] - a.gmacs[0])
        comp = {"tiered vs panel (BACC)": compare("tiered:bacc", "panel:bacc"),
                "tiered vs panel (F1)": compare("tiered:f1", "panel:f1")}
        sel = {}
        for q in REFER:
            for base in ("image:msp", "panel:msp"):
                sel[f"{sysname} vs {base} @{q:g} (BACC kept)"] = compare(f"{sysname}@{q:g}:bacc", f"{base}@{q:g}:bacc")
        for base in ("image:msp", "panel:msp"):
            d, lo, hi, p = compare(f"{sysname}:aurc", f"{base}:aurc")
            sel[f"{sysname} vs {base} (AURC, lower is better)"] = (d, lo, hi, p)
        # secondary (added after the first run): full panel vs image agent, both referring by their own confidence
        for q in REFER:
            sel[f"panel:msp vs image:msp @{q:g} (BACC kept)"] = compare(f"panel:msp@{q:g}:bacc", f"image:msp@{q:g}:bacc")
        sel["panel:msp vs image:msp (AURC, lower is better)"] = compare("panel:msp:aurc", "image:msp:aurc")
        ps = holm([v[3] for v in sel.values()])
        results[ds] = {"tau1": [r["tau1"] for r in runs], "chosen_score": chosen,
                       "val_aurc": [r["cand_val_aurc"] for r in runs], "tau_trace": [r["trace"] for r in runs],
                       "refit_max_dev": [r["refit_dev"] for r in runs], "observed": obs,
                       "expected_latency_ms": lat, "expected_gmacs": gm,
                       "tiered_vs_panel": {k: list(map(float, v)) for k, v in comp.items()},
                       "selective": {k: list(map(float, v)) + [float(ph)] for (k, v), ph in zip(sel.items(), ps)}}
        L = [f"## {DATASETS[ds]}\n",
             f"tau1 per run: {[r['tau1'] for r in runs]} | tier-1 share (test): {obs['tier1_share']:.1f}% | "
             f"expected latency {lat:.1f} ms (image only {a.lat[0]:g}, full {a.lat[1]:g}) | expected GMACs {gm:.3f}\n",
             f"keep-score chosen on validation (mean val AURC: " + ", ".join(f"{c} {v:.2f}" for c, v in mean_val.items()) + f") -> {best}\n",
             "| System (no referral) | BACC | Macro-F1 |\n|---|---|---|",
             f"| Image agent alone (+op.) | {obs['image:bacc']:.2f} | {obs['image:f1']:.2f} |",
             f"| Full panel (current system) | {obs['panel:bacc']:.2f} | {obs['panel:f1']:.2f} |",
             f"| Tiered (tier 1 + tier 2) | {obs['tiered:bacc']:.2f} | {obs['tiered:f1']:.2f} |\n"]
        for k, (d, lo, hi, p) in comp.items():
            L.append(f"- {k}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}], p {p:.4f}")
        L.append("\n| Referral | Method | Referred (test %) | BACC kept | F1 kept | AURC |\n|---|---|---|---|---|---|")
        for q in REFER:
            for m in ["image:msp", "panel:msp"] + [f"tiered:{c}" for c in CANDIDATES]:
                star = " (chosen)" if m == sysname else ""
                L.append(f"| {int(q * 100)}% | {m}{star} | {obs[f'{m}@{q:g}:referred']:.1f} | "
                         f"{obs[f'{m}@{q:g}:bacc']:.2f} | {obs[f'{m}@{q:g}:f1']:.2f} | {obs[f'{m}:aurc']:.2f} |")
        L.append("\nChosen tiered system vs baselines (paired bootstrap; p_Holm within this table):\n")
        for (k, (d, lo, hi, p)), ph in zip(sel.items(), ps):
            L.append(f"- {k}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}], p {p:.4f}, p_Holm {ph:.4f}")
        lines += L + [""]
        print("\n".join(L), flush=True)
        rc = []
        for s_i, s in enumerate(S):
            for m in s["ks"]:
                sysk = "image" if m.startswith("image") else ("panel" if m.startswith("panel") else "tiered")
                order = np.argsort(-s["ks"][m], kind="stable")
                for c in COV_GRID:
                    keep = np.zeros(len(s["y"]), bool)
                    keep[order[:max(1, int(np.ceil(c * len(s["y"]))))]] = True
                    b, _ = bacc_f1(s["y"], s["preds"][sysk], C, keep)
                    rc.append({"run": s_i, "method": m, "coverage": round(float(c), 3), "bacc": 100 * b})
        pd.DataFrame(rc).groupby(["method", "coverage"], as_index=False)["bacc"].mean().to_csv(
            os.path.join(a.out, f"rc_{ds}.csv"), index=False)
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    try:
        plot(a.out, [d for d in a.datasets if d in results], results)
    except ImportError:
        print("matplotlib not installed: figure skipped")
    print(f"=== tiered DONE in {(time.time() - t0) / 60:.1f} min: {a.out}/summary.md")


def plot(out, dss, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"image:msp": "#f47230", "panel:msp": "#257de0", "tiered": "#00b894"}
    fig, axs = plt.subplots(1, len(dss), figsize=(3.3 * len(dss), 3.0), squeeze=False)
    for ax, ds in zip(axs[0], dss):
        rc = pd.read_csv(os.path.join(out, f"rc_{ds}.csv"))
        ch = results[ds]["chosen_score"][0]
        for m, lab, key in (("image:msp", "Image agent, confidence", "image:msp"),
                            ("panel:msp", "Agent panel, confidence", "panel:msp"),
                            (f"tiered:{ch}", "Tiered system (ours)", "tiered")):
            d = rc[rc["method"] == m]
            ax.plot(100 * d["coverage"], d["bacc"], color=col[key], lw=2, label=lab)
        ax.set_title(DATASETS[ds], fontsize=10)
        ax.set_xlabel("Cases decided by the system (%)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3, lw=0.5)
    axs[0][0].set_ylabel("Balanced accuracy on kept cases (%)")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_risk_coverage.{ext}"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
