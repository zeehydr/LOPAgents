#!/usr/bin/env python3
"""
Coordinator v1: fuse agent predictions. Fitted on the VALIDATION predictions, evaluated once on TEST.

Each agent folder must contain val_predictions.csv and test_predictions.csv (written by
train_baseline.py or train_metadata_agent.py; optional 'abstain' column). Rows are matched by image_id.

Fusion works in log-probability space. For class c:
    score_c = sum_a  m_a * w_{a,c} * log p_a(c)  +  b_c
m_a = 0 when agent a abstains on that case. Variants (all fitted with class-balanced cross-entropy):
  V0  first agent alone, raw                      (no fitting)
  V1  first agent + per-class bias b_c             <- post-hoc logit adjustment; the key CONTROL:
                                                      any gain of V4 over V1 comes from fusion, not from re-biasing
  V2  equal weights (w = 1), no bias               (MARBLE-style fixed weighting, no learning)
  V3  one learned weight per agent + bias          (global reliability)
  V4  learned class-conditional weights + bias     (C1: class-conditional agent reliability)

Operating points (--alphas): a per-class bias can trade BACC for macro-F1. Fitting V1/V3/V4 at several
alphas traces each method's BACC-F1 frontier; fusion is only better if its frontier dominates V1's.

Usage
  python src/coordinator/fuse_agents.py --agents runs_r1/isic2019/efficientnet_b0_ce_seed0 runs_r1/isic2019/meta_mlp_seed0 \
      --names triage meta --out fusion/isic2019/ce_seed0
  python src/coordinator/fuse_agents.py --aggregate fusion/isic2019/ce_seed*          # mean ± std over seeds
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics  # noqa: E402

EPS = 1e-6


def load(agent_dirs, split):
    frames, classes = [], None
    for i, d in enumerate(agent_dirs):
        p = pd.read_csv(os.path.join(d, f"{split}_predictions.csv"))
        cls = [c[5:] for c in p.columns if c.startswith("prob_")]
        if classes is None:
            classes = cls
        elif cls != classes:
            raise SystemExit(f"class order differs in {d}: {cls} vs {classes}")
        if "abstain" not in p:
            p["abstain"] = 0
        frames.append(p.set_index("image_id"))
    ids = frames[0].index
    for f, d in zip(frames[1:], agent_dirs[1:]):
        if set(f.index) != set(ids):
            raise SystemExit(f"{split}: image ids differ between {agent_dirs[0]} and {d}")
    y = frames[0].loc[ids, "y"].values.astype(int)
    logp = np.stack([np.log(np.clip(f.loc[ids, [f"prob_{c}" for c in classes]].values, EPS, 1)) for f in frames])
    mask = np.stack([1 - f.loc[ids, "abstain"].values for f in frames]).astype(np.float32)  # (A, N)
    return classes, ids, y, logp.astype(np.float32), mask


class Fusion(torch.nn.Module):
    """w_{a,c} = softplus(g_a) * exp(d_{a,c}): a global reliability per agent (V3, V4) times a
    class-specific deviation (V4 only). The deviations d are shrunk toward 0, more strongly for rare
    classes, so with little validation data V4 falls back to V3."""
    def __init__(self, n_agents, n_cls, mode):
        super().__init__()
        self.mode = mode
        init = float(np.log(np.e - 1))  # softplus(init) = 1
        n_g = {"V1": 1, "V2": 0, "V3": n_agents, "V4": n_agents}[mode]
        self.g = torch.nn.Parameter(torch.full((n_g, 1), init)) if n_g else None
        self.d = torch.nn.Parameter(torch.zeros(n_agents, n_cls)) if mode == "V4" else None
        self.b = torch.nn.Parameter(torch.zeros(n_cls)) if mode != "V2" else None

    def weights(self, n_agents, n_cls):
        if self.mode == "V2":
            return torch.ones(n_agents, n_cls)
        if self.mode == "V1":
            w = torch.zeros(n_agents, n_cls)
            w[0] = F.softplus(self.g)[0]
            return w
        w = F.softplus(self.g).expand(n_agents, n_cls)
        return w * torch.exp(self.d) if self.d is not None else w

    def forward(self, logp, mask):  # logp (A, N, C), mask (A, N)
        A, _, C = logp.shape
        w = self.weights(A, C)
        s = (mask[:, :, None] * w[:, None, :] * logp).sum(0)
        return s + self.b if self.b is not None else s


def class_weights(y, n_cls, alpha=1.0):
    """alpha = 1: fully class-balanced loss (targets BACC); alpha = 0: plain loss (targets accuracy)."""
    counts = np.bincount(y, minlength=n_cls).astype(np.float32)
    w = np.where(counts > 0, (counts.sum() / (n_cls * np.maximum(counts, 1))) ** alpha, 0.0)
    w = w / (w[counts > 0] * counts[counts > 0]).sum() * counts.sum()  # keep the average weight at 1
    return torch.tensor(w, dtype=torch.float32)


def fit(logp, mask, y, mode, n_cls, lam=0.1, steps=500, lr=0.05, alpha=1.0):
    model = Fusion(logp.shape[0], n_cls, mode)
    if mode == "V2":
        return model
    cw = class_weights(y, n_cls, alpha)
    shrink = class_weights(y, n_cls, 1.0).clamp(min=1.0)  # rarer class -> larger penalty on its deviation  # rarer class -> larger penalty on its deviation
    lp, m, yt = torch.tensor(logp), torch.tensor(mask), torch.tensor(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(lp, m), yt, weight=cw)
        loss = loss + 1e-3 * ((F.softplus(model.g) - 1) ** 2).sum() + 1e-4 * (model.b ** 2).sum()
        if model.d is not None:
            loss = loss + lam * ((model.d ** 2) * shrink[None, :]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def balanced_nll(model, logp, mask, y, n_cls, alpha=1.0):
    with torch.no_grad():
        return F.cross_entropy(model(torch.tensor(logp), torch.tensor(mask)), torch.tensor(y),
                               weight=class_weights(y, n_cls, alpha)).item()


def choose_lambda(logp, mask, y, n_cls, grid=(0.003, 0.03, 0.3, 3.0), k=5, seed=0, alpha=1.0):
    """Pick the V4 shrinkage by stratified k-fold CV inside the validation predictions."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    scores = {}
    for lam in grid:
        s = []
        for f in range(k):
            tr, te = fold != f, fold == f
            m = fit(logp[:, tr], mask[:, tr], y[tr], "V4", n_cls, lam=lam, alpha=alpha)
            s.append(balanced_nll(m, logp[:, te], mask[:, te], y[te], n_cls, alpha))
        scores[lam] = float(np.mean(s))
    return min(scores, key=scores.get), scores


def predict(model, logp, mask):
    with torch.no_grad():
        return F.softmax(model(torch.tensor(logp), torch.tensor(mask)), 1).numpy()


def run_fusion(a):
    classes, _, yv, lv, mv = load(a.agents, "val")
    _, ids_t, yt, lt, mt = load(a.agents, "test")
    names = a.names or [os.path.basename(d.rstrip("/")) for d in a.agents]
    os.makedirs(a.out, exist_ok=True)
    res = {"agents": dict(zip(names, a.agents)), "classes": classes,
           "val_abstain_rate": dict(zip(names, (1 - mv.mean(1)).round(4).tolist())),
           "test_abstain_rate": dict(zip(names, (1 - mt.mean(1)).round(4).tolist())), "variants": {}}
    print(f"agents: {names} | val {len(yv)} | test {len(yt)} | test abstain {res['test_abstain_rate']}")
    fams = ("V1", "V3") if a.no_v4 else ("V1", "V3", "V4")
    jobs = [("V0", None), ("V2", None)] + [(m, al) for al in a.alphas for m in fams]
    for mode, alpha in jobs:
        key = mode if alpha is None or (len(a.alphas) == 1 and alpha == 1.0) else f"{mode}@a{alpha:g}"
        if mode == "V0":
            pv, pt = np.exp(lv[0]), np.exp(lt[0])
            wts = None
        else:
            lam = None
            if mode == "V4":
                lam, cv = choose_lambda(lv, mv, yv, len(classes), alpha=alpha)
                res.setdefault("v4_lambda_cv", {})[key] = {"chosen": lam, "balanced_nll": cv}
            kw = {"alpha": alpha} if alpha is not None else {}
            if lam:
                kw["lam"] = lam
            model = fit(lv, mv, yv, mode, len(classes), **kw)
            pv, pt = predict(model, lv, mv), predict(model, lt, mt)
            wts = model.weights(len(names), len(classes)).detach().numpy().round(3).tolist()
        mval = compute_metrics(yv, pv, classes)
        mtest = compute_metrics(yt, pt, classes)
        res["variants"][key] = {"val": {k: mval[k] for k in ("balanced_accuracy", "macro_f1")},
                                "test": mtest, "weights": wts, "alpha": alpha}
        out = pd.DataFrame({"image_id": ids_t, "y": yt, "pred": pt.argmax(1)})
        for j, c in enumerate(classes):
            out[f"prob_{c}"] = pt[:, j]
        out.to_csv(os.path.join(a.out, f"test_predictions_{key}.csv"), index=False)
        print(f"  {key:<9} val BACC {mval['balanced_accuracy']:.4f} (fit set) | TEST BACC "
              f"{mtest['balanced_accuracy']:.4f} F1 {mtest['macro_f1']:.4f} AUC {mtest['macro_auc']:.4f} "
              f"acc {mtest['accuracy']:.4f}")
    v4keys = [k for k in res["variants"] if k.startswith("V4")]
    v4key = v4keys[-1] if v4keys else None
    res["v4_key_for_weights"] = v4key
    if v4key and res["variants"][v4key]["weights"] is not None:
        w = np.array(res["variants"][v4key]["weights"])
        print(f"  {v4key} class-conditional weights (rows = agents):")
        print("   " + pd.DataFrame(w, index=names, columns=classes).to_string().replace("\n", "\n   "))
    json.dump(res, open(os.path.join(a.out, "fusion_results.json"), "w"), indent=2)


def select_on_val(variants, family):
    """Pick the operating point of one family (V1/V3/V4) by the pre-declared validation criterion:
    maximise the mean of validation BACC and validation macro-F1. The test set plays no part."""
    keys = [k for k in variants if k == family or k.startswith(family + "@a")]
    if len(keys) < 2:
        return None
    return max(keys, key=lambda k: (variants[k]["val"]["balanced_accuracy"] + variants[k]["val"]["macro_f1"]) / 2)


def aggregate(dirs):
    rows, chosen = [], defaultdict(list)
    for d in dirs:
        for p in glob.glob(os.path.join(d, "fusion_results.json")):
            r = json.load(open(p))
            variants = dict(r["variants"])
            for fam in ("V1", "V3", "V4"):
                k = select_on_val(r["variants"], fam)
                if k:
                    variants[f"{fam}@val"] = r["variants"][k]
                    chosen[fam].append(r["variants"][k].get("alpha"))
            for mode, v in variants.items():
                t = v["test"]
                rows.append({"run": d, "variant": mode, "bacc": t["balanced_accuracy"],
                             "macro_f1": t["macro_f1"], "macro_auc": t["macro_auc"], "acc": t["accuracy"],
                             **{f"rec_{c}": pc["recall"] for c, pc in t["per_class"].items()}})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no fusion_results.json found")
        return
    print(f"runs: {df['run'].nunique()}  (mean ± std over runs, test set, %)")
    out = []
    for mode, g in df.groupby("variant"):
        r = {"variant": mode}
        for k in ("bacc", "macro_f1", "macro_auc", "acc"):
            r[k] = f"{g[k].mean() * 100:.2f} ± {g[k].std(ddof=1) * 100 if len(g) > 1 else 0:.2f}"
        out.append(r)
    print(pd.DataFrame(out).to_string(index=False))
    if chosen:
        print("operating point chosen on validation (alpha per run): " +
              "; ".join(f"{f}@val {v}" for f, v in chosen.items()))
    rc = [c for c in df.columns if c.startswith("rec_")]
    print("\nper-class recall (mean %):")
    print((df.groupby("variant")[rc].mean() * 100).round(1).rename(columns=lambda c: c[4:]).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="*", help="agent run folders; the FIRST one is the triage agent")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--aggregate", nargs="*", default=None, help="fusion output folders to summarise")
    ap.add_argument("--alphas", nargs="*", type=float, default=[1.0],
                    help="operating points: class-weight exponent for the fitting loss "
                         "(1 = balanced/BACC, 0 = plain/accuracy). Several values trace a BACC-F1 frontier")
    ap.add_argument("--no-v4", action="store_true",
                    help="skip V4 (dropped variant; ~90%% of the fitting time). V0-V3 results are unchanged: every fit "
                         "starts from the same fixed initialisation, so skipping V4 does not alter them")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.aggregate)
    else:
        if not a.agents or not a.out:
            raise SystemExit("--agents and --out are required (or use --aggregate)")
        run_fusion(a)


if __name__ == "__main__":
    main()
