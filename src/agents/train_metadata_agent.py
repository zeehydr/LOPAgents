#!/usr/bin/env python3
"""
Metadata agent: a small MLP that predicts the diagnosis from patient metadata only
(age, sex, anatomic site, plus optional dataset-specific categorical fields such as Derm7pt elevation).

- Missing values are encoded explicitly (missing flags / 'unknown' category).
- The agent ABSTAINS on a case when age, sex and site are all missing (column 'abstain' = 1).
- Trained with plain cross-entropy so its probabilities stay calibrated; imbalance is handled later
  by the coordinator. Checkpoint selected by validation log-loss (calibration), not BACC.
- Output files match train_baseline.py: val_predictions.csv / test_predictions.csv (+ 'abstain').

Runs on CPU in seconds to minutes.
Examples
  python src/agents/train_metadata_agent.py --manifest manifests/isic2019.csv --seed 0
  python src/agents/train_metadata_agent.py --manifest manifests/derm7pt.csv --extra-cat elevation --seed 0
  python src/agents/train_metadata_agent.py --manifest manifests/milk10k.csv --fold 2 --extra-cat skin_tone
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics, save_predictions, set_seed, split_frames  # noqa: E402

SEXES = ["male", "female", "unknown"]
SITES = ["head_neck", "torso", "upper_ext", "lower_ext", "acral", "genital_oral", "unknown"]


def featurize(df, extra_levels):
    age = df["age"].astype(float)
    cols = [((age.fillna(50.0) - 50.0) / 20.0).values[:, None], df["age_missing"].values[:, None]]
    cols.append(np.stack([(df["sex"] == s).values for s in SEXES], 1))
    cols.append(np.stack([(df["site"] == s).values for s in SITES], 1))
    for col, levels in extra_levels.items():
        v = df[col].astype(str).fillna("nan")
        cols.append(np.stack([(v == lv).values for lv in levels], 1))
    return np.concatenate([c.astype(np.float32) for c in cols], 1)


def mask_fields(x, p, g):
    """Hide age, sex and site independently with probability p, exactly as a missing field is encoded by featurize():
    age -> normalised 0 with age_missing = 1; sex / site -> the 'unknown' one-hot. Extra columns are left as they are."""
    x = x.clone()
    n = len(x)
    i_sex, i_site = 2, 2 + len(SEXES)
    m = torch.rand(n, 3, generator=g) < p
    x[m[:, 0], 0], x[m[:, 0], 1] = 0.0, 1.0
    x[m[:, 1], i_sex:i_sex + len(SEXES)] = 0.0
    x[m[:, 1], i_sex + SEXES.index("unknown")] = 1.0
    x[m[:, 2], i_site:i_site + len(SITES)] = 0.0
    x[m[:, 2], i_site + SITES.index("unknown")] = 1.0
    return x


def abstain_flags(df):
    return (df["age_missing"].astype(bool) & (df["sex"] == "unknown") & (df["site"] == "unknown")).astype(int).values


class MLP(nn.Module):
    def __init__(self, d_in, n_cls, hidden=64, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(hidden, n_cls))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--extra-cat", nargs="*", default=[], help="extra categorical columns, e.g. elevation")
    ap.add_argument("--out", default="runs_r1")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--field-dropout", type=float, default=0.0,
                    help="training only: hide age / sex / site independently with this probability per sample, "
                         "so the agent learns to predict from partial metadata (test-time missing fields)")
    a = ap.parse_args()
    set_seed(a.seed)

    df = pd.read_csv(a.manifest)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    class_names = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)
    extra_levels = {c: sorted(tr[c].astype(str).fillna("nan").unique().tolist()) for c in a.extra_cat}

    base = "metafd_mlp" if a.field_dropout > 0 else "meta_mlp"
    run = a.run_name or f"{base}{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)

    Xtr, Xva, Xte = (torch.tensor(featurize(x, extra_levels)) for x in (tr, va, te))
    ytr, yva = torch.tensor(tr["y"].values), torch.tensor(va["y"].values)
    model = MLP(Xtr.shape[1], len(class_names))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state, best_ep = float("inf"), None, -1
    g = torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            xb = Xtr[b]
            if a.field_dropout > 0:
                xb = mask_fields(xb, a.field_dropout, g)
            loss = F.cross_entropy(model(xb), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(Xva), yva).item()
        if vl < best:
            best, best_ep = vl, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = F.softmax(model(Xva), 1).numpy()
        pt = F.softmax(model(Xte), 1).numpy()

    for frame, probs, name in ((va, pv, "val"), (te, pt, "test")):
        if name == "test" and a.no_test:
            continue
        path = os.path.join(out, f"{name}_predictions.csv")
        save_predictions(path, frame, probs, class_names)
        p = pd.read_csv(path)
        p["abstain"] = abstain_flags(frame)
        p.to_csv(path, index=False)

    mv = compute_metrics(va["y"].values, pv, class_names)
    cfg = {**vars(a), "dataset": dataset, "classes": class_names, "loss": "ce", "agent": "metadata",
           "n_features": int(Xtr.shape[1]), "extra_levels": extra_levels}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_logloss": best,
           "best_val_bacc": mv["balanced_accuracy"],
           "val_abstain_rate": float(abstain_flags(va).mean())}
    if not a.no_test:
        res["test"] = compute_metrics(te["y"].values, pt, class_names)
        res["test_abstain_rate"] = float(abstain_flags(te).mean())
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    msg = f"[{dataset}] metadata agent: val log-loss {best:.4f} (ep {best_ep}) | val BACC {mv['balanced_accuracy']:.4f}"
    if not a.no_test:
        msg += f" | test BACC {res['test']['balanced_accuracy']:.4f} | test abstain {res['test_abstain_rate']:.3f}"
    print(msg)


if __name__ == "__main__":
    main()
