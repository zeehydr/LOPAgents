#!/usr/bin/env python3
"""
Feature agent: an MLP over one group of hand-crafted lesion features (written by extract_features.py),
e.g. the shape agent (columns starting with shape_) or the colour agent (color_).

- Features are standardised with training-split statistics; missing values become 0 after standardising.
- The agent ABSTAINS on cases whose mask is degenerate (mask_ok = 0); those cases are also left out of
  training.
- Plain cross-entropy (calibrated probabilities); checkpoint chosen by validation log-loss.
- Output matches the other agents: val_predictions.csv / test_predictions.csv with an 'abstain' column.

Examples
  python src/agents/train_feature_agent.py --manifest manifests/isic2019.csv --features features/isic2019.csv \
      --prefix shape_ --name shape --seed 0
  python src/agents/train_feature_agent.py --manifest manifests/milk10k.csv --features features/milk10k.csv \
      --prefix color_ --name color --fold 2
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics, save_predictions, set_seed, split_frames  # noqa: E402
from train_metadata_agent import MLP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--prefix", required=True, help="feature column prefix, e.g. shape_ or color_")
    ap.add_argument("--name", required=True, help="agent name used in the run folder, e.g. shape")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out", default="runs_r1")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)

    df = pd.read_csv(a.manifest)
    feats = pd.read_csv(a.features)
    cols = [c for c in feats.columns if c.startswith(a.prefix)]
    if not cols:
        raise SystemExit(f"no columns with prefix {a.prefix} in {a.features}")
    df = df.merge(feats[["image_id", "mask_ok"] + cols], on="image_id", how="left")
    df["mask_ok"] = df["mask_ok"].fillna(0).astype(int)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    class_names = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)

    tr_ok = tr[tr["mask_ok"] == 1]
    mu, sd = tr_ok[cols].mean(), tr_ok[cols].std().replace(0, 1).fillna(1)

    def X(frame):
        return torch.tensor(((frame[cols] - mu) / sd).fillna(0).values.astype(np.float32))

    run = f"{a.name}_mlp{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)

    Xtr, ytr = X(tr_ok), torch.tensor(tr_ok["y"].values)
    va_ok = va[va["mask_ok"] == 1]
    Xva_ok, yva_ok = X(va_ok), torch.tensor(va_ok["y"].values)
    model = MLP(len(cols), len(class_names), hidden=a.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    g = torch.Generator().manual_seed(a.seed)
    best, best_state, best_ep = float("inf"), None, -1
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            loss = F.cross_entropy(model(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(Xva_ok), yva_ok).item()
        if vl < best:
            best, best_ep = vl, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    res = {"dataset": dataset, "run": run, "agent": a.name, "n_features": len(cols), "features": cols,
           "best_epoch": best_ep, "best_val_logloss": best}
    for frame, split in ((va, "val"), (te, "test")):
        with torch.no_grad():
            probs = F.softmax(model(X(frame)), 1).numpy()
        path = os.path.join(out, f"{split}_predictions.csv")
        save_predictions(path, frame, probs, class_names)
        p = pd.read_csv(path)
        p["abstain"] = (frame["mask_ok"].values == 0).astype(int)
        p.to_csv(path, index=False)
        ok = frame["mask_ok"].values == 1
        m = compute_metrics(frame["y"].values[ok], probs[ok], class_names)
        res[f"{split}_bacc_on_answered"] = m["balanced_accuracy"]
        res[f"{split}_abstain_rate"] = float(1 - ok.mean())
    json.dump({**vars(a), "dataset": dataset, "classes": class_names, "loss": "ce", "agent": a.name},
              open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    print(f"[{dataset}] {a.name} agent ({len(cols)} features): val log-loss {best:.4f} | val BACC "
          f"{res['val_bacc_on_answered']:.4f} | test BACC {res['test_bacc_on_answered']:.4f} | "
          f"test abstain {res['test_abstain_rate']:.3f}")


if __name__ == "__main__":
    main()
