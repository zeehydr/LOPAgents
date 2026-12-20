#!/usr/bin/env python3
"""
Does an early-fusion (concat) model actually USE the metadata it is given?

For each trained concat run (train_metablock.py --fusion concat) this script reloads best.pt, runs the test images once,
and then re-scores the same image features with different metadata (exact, because the head is linear):
  true      : the real metadata
  shuffled  : metadata rows permuted across test cases (5 permutations, mean)  -> the standard permutation test
  missing   : every case encoded as "age, sex, site unknown" (extra columns kept)
  zero      : all-zero metadata vector
It reports balanced accuracy / macro-F1 for each, the share of predictions that change, and how much of the
logit variation comes from the metadata part of the head versus the image part.

Usage
  python src/evaluation/probe_meta_usage.py --runs runs_r1/isic2019/concat_la_seed0 runs_r1/isic2019/concat_la_seed1 ...
  (manifest path, fold and extra columns are read from each run's config.json; use --manifest to override the path)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import build_transforms, compute_metrics, split_frames  # noqa: E402
from train_metablock import DS, MetaNetModel  # noqa: E402
from train_metadata_agent import featurize  # noqa: E402


def missing_version(df):
    d = df.copy()
    d["age"], d["age_missing"], d["sex"], d["site"] = np.nan, 1, "unknown", "unknown"
    return d


@torch.no_grad()
def probe(run, manifest_override=None, workers=4, n_perm=5):
    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg.get("fusion") != "concat" or cfg.get("zero_meta"):
        raise SystemExit(f"{run}: not a concat run with real metadata")
    df = pd.read_csv(manifest_override or cfg["manifest"])
    tr, _, te = split_frames(df, cfg["fold"])
    levels = {c: sorted(tr[c].astype(str).unique().tolist()) for c in cfg["extra_cat"]}
    m_true = torch.tensor(featurize(te, levels))
    m_miss = torch.tensor(featurize(missing_version(te), levels))
    classes = cfg["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MetaNetModel(cfg["model"], m_true.shape[1], len(classes), "concat", reducer=cfg.get("reducer", 256),
                         pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device))
    model.eval()
    _, t_ev = build_transforms(cfg["img_size"])
    dl = DataLoader(DS(te, m_true, t_ev), batch_size=128, num_workers=workers)
    feats = torch.zeros(len(te), model.head.in_features - m_true.shape[1])
    for x, _, _, i in dl:
        feats[i] = model.reducer(model.cnn(x.to(device))).float().cpu()
    W = model.head.weight.detach().float().cpu()
    b = model.head.bias.detach().float().cpu()
    w_img, w_meta = W[:, :feats.shape[1]], W[:, feats.shape[1]:]
    img_part = feats @ w_img.T
    y = te["y"].values.astype(int)

    def score(m):
        lo = img_part + m @ w_meta.T + b
        p = torch.softmax(lo, 1).numpy()
        r = compute_metrics(y, p, classes)
        return r["balanced_accuracy"] * 100, r["macro_f1"] * 100, p.argmax(1)

    out = {}
    bt, ft, pred_t = score(m_true)
    saved = pd.read_csv(os.path.join(run, "test_predictions.csv")).set_index("image_id")
    saved = saved.loc[te["image_id"], [c for c in saved.columns if c.startswith("prob_")]].values.argmax(1)
    agree = (saved == pred_t).mean() * 100
    if agree < 99:
        print(f"WARNING {run}: re-scored predictions agree with test_predictions.csv on only {agree:.1f}%")
    out["true"] = (bt, ft, 0.0)
    g = torch.Generator().manual_seed(0)
    perm = [score(m_true[torch.randperm(len(te), generator=g)]) for _ in range(n_perm)]
    out["shuffled"] = (np.mean([r[0] for r in perm]), np.mean([r[1] for r in perm]),
                       np.mean([(r[2] != pred_t).mean() * 100 for r in perm]))
    for name, m in (("missing", m_miss), ("zero", torch.zeros_like(m_true))):
        bb, ff, pp = score(m)
        out[name] = (bb, ff, (pp != pred_t).mean() * 100)
    meta_part = m_true @ w_meta.T
    share = (meta_part.std(0) / (meta_part.std(0) + img_part.std(0))).mean().item() * 100
    return out, share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        res, share = probe(run, a.manifest, a.workers)
        for k, (bacc, f1, changed) in res.items():
            rows.append({"run": os.path.basename(run.rstrip("/")), "metadata": k, "BACC": bacc, "F1": f1,
                         "pred_changed_%": changed, "meta_logit_share_%": share})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    print("\nmean over runs:")
    print(df.groupby("metadata", sort=False)[["BACC", "F1", "pred_changed_%", "meta_logit_share_%"]]
          .mean().round(2).to_string())
    print("\nmeta_logit_share_% = std of the metadata part of the logits / (std metadata part + std image part), "
          "averaged over classes; ~0 means the head ignores metadata.")


if __name__ == "__main__":
    main()
