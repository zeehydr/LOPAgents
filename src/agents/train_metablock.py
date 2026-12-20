#!/usr/bin/env python3
"""
MetaBlock baseline (Pacheco & Krohling, IEEE JBHI 2021): end-to-end fusion of image and metadata.

Port of the official module (github.com/paaatcha/MetaBlock, my_models/metablock.py + effnet.py):
  pooled CNN features (1280 for EfficientNet-B0) are reshaped to (V = 40 maps, 32);
  f_b(m), g_b(m) = Linear(U -> V) + BatchNorm on the metadata vector m;
  out = sigmoid( tanh(features * f_b(m)) + g_b(m) );  then flatten -> Linear(1280->256)+BN+ReLU+Dropout(0.5)
  -> classifier.  --fusion concat gives the plain concatenation baseline from the same paper.
Training uses OUR shared recipe R1 (not the paper's optimiser settings) so every method is compared under
the same budget; say so in the paper.
Metadata encoding is identical to the metadata agent (train_metadata_agent.featurize).

Example
  CUDA_VISIBLE_DEVICES=0 python src/agents/train_metablock.py --manifest manifests/isic2019.csv --loss la --seed 0 \
      --epochs 30 --patience 0 --ema
  python src/agents/train_metablock.py --manifest manifests/derm7pt.csv --extra-cat elevation ...
Outputs: <out>/<dataset>/metablock_<loss>[_foldk]_seed<s>/ with the same files as train_baseline.py.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import (EMA, build_transforms, compute_metrics, save_predictions,  # noqa: E402
                            set_seed, split_frames)
from train_metadata_agent import featurize  # noqa: E402


class MetaBlock(nn.Module):  # official formulation
    def __init__(self, V, U):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(U, V), nn.BatchNorm1d(V))
        self.gb = nn.Sequential(nn.Linear(U, V), nn.BatchNorm1d(V))

    def forward(self, v, u):
        return torch.sigmoid(torch.tanh(v * self.fb(u).unsqueeze(-1)) + self.gb(u).unsqueeze(-1))


class MetaNetModel(nn.Module):
    def __init__(self, backbone, n_meta, n_cls, fusion="metablock", maps=40, reducer=256, p=0.5, **kw):
        super().__init__()
        self.cnn = timm.create_model(backbone, num_classes=0, global_pool="avg", **kw)
        nf = self.cnn.num_features
        self.fusion = fusion
        if fusion == "metablock":
            if nf % maps:
                raise SystemExit(f"{nf} features cannot be split into {maps} maps")
            self.maps = maps
            self.comb = MetaBlock(maps, n_meta)
        if reducer > 0:
            self.reducer = nn.Sequential(nn.Linear(nf, reducer), nn.BatchNorm1d(reducer), nn.ReLU(), nn.Dropout(p))
            width = reducer
        else:  # official ISIC benchmark default: no reducer block
            self.reducer, width = nn.Identity(), nf
        self.head = nn.Linear(width + (n_meta if fusion == "concat" else 0), n_cls)

    def forward(self, x, m):
        f = self.cnn(x)
        if self.fusion == "metablock":
            f = self.comb(f.view(f.size(0), self.maps, -1), m).flatten(1)
            return self.head(self.reducer(f))
        return self.head(torch.cat([self.reducer(f), m], 1))


class DS(Dataset):
    def __init__(self, df, meta, t):
        self.p, self.y, self.m, self.t = df["path"].tolist(), df["y"].astype(int).tolist(), meta, t

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            x = self.t(im.convert("RGB"))
        return x, self.m[i], self.y[i], i


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, idx = [], []
    for x, m, _, i in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            lo = model(x.to(device, non_blocking=True), m.to(device))
        probs.append(F.softmax(lo.float(), 1).cpu().numpy())
        idx.append(i.numpy())
    order = np.concatenate(idx)
    out = np.zeros((len(order), probs[0].shape[1]), dtype=np.float32)
    out[order] = np.concatenate(probs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--extra-cat", nargs="*", default=[])
    ap.add_argument("--fusion", choices=["metablock", "concat"], default="metablock")
    ap.add_argument("--out", default="runs_r1")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--pretrained-file", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--loss", choices=["ce", "la"], default="ce")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reducer", type=int, default=256, help="reducer width; 0 = none (official ISIC default)")
    ap.add_argument("--recipe", choices=["r1", "official"], default="r1",
                    help="official = settings of the MetaBlock ISIC benchmark: SGD lr 1e-3 momentum 0.9 wd 1e-3, "
                         "frequency-weighted CE, ReduceLROnPlateau(0.1, patience 10), up to 150 epochs, early stop "
                         "15, batch 30, best checkpoint by validation loss, no reducer, no EMA")
    ap.add_argument("--zero-meta", action="store_true", help="ablation: feed all-zero metadata")
    ap.add_argument("--fast", action="store_true",
                    help="speed only: cudnn autotuning + channels-last memory format (helps depthwise convs a lot)")
    ap.add_argument("--run-prefix", default=None, help="name runs <prefix>[_fold<k>]_seed<s> instead of the default")
    a = ap.parse_args()
    if a.recipe == "official":
        a.epochs, a.patience, a.bs, a.ema, a.reducer = 150, 15, 30, False, 0
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    df = pd.read_csv(a.manifest)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    classes = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)
    levels = {c: sorted(tr[c].astype(str).unique().tolist()) for c in a.extra_cat}
    M = {k: torch.tensor(featurize(x, levels)) for k, x in (("tr", tr), ("va", va), ("te", te))}
    if a.zero_meta:
        M = {k: torch.zeros_like(v) for k, v in M.items()}
    tag = a.fusion + ("-official" if a.recipe == "official" else "") + ("-zerometa" if a.zero_meta else "")
    lossname = "wce" if a.recipe == "official" else a.loss
    run = f"{tag}_{lossname}{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    if a.run_prefix:
        run = f"{a.run_prefix}{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] {a.fusion}: train {len(tr)} | val {len(va)} | test {len(te)} | "
          f"metadata dims {M['tr'].shape[1]} -> {out}")

    t_tr, t_ev = build_transforms(a.img_size)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(DS(tr, M["tr"], t_tr), batch_size=a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    dl_va = DataLoader(DS(va, M["va"], t_ev), batch_size=a.bs * 2, **kw)
    dl_te = DataLoader(DS(te, M["te"], t_ev), batch_size=a.bs * 2, **kw)

    ckw = {"pretrained": not a.no_pretrained}
    if a.pretrained_file:
        ckw["pretrained_cfg_overlay"] = dict(file=a.pretrained_file)
    model = MetaNetModel(a.model, M["tr"].shape[1], len(classes), a.fusion, reducer=a.reducer, **ckw).to(device)
    if a.fast and device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        model.cnn = model.cnn.to(memory_format=torch.channels_last)
        model.cnn.register_forward_pre_hook(lambda m, i: (i[0].contiguous(memory_format=torch.channels_last),))
    ema = EMA(model, a.ema_decay) if a.ema else None
    prior = tr["y"].value_counts(normalize=True).reindex(range(len(classes))).fillna(1e-8).values
    log_prior = torch.log(torch.tensor(prior, dtype=torch.float32, device=device))
    if a.recipe == "official":
        opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-3)
        sched = None
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=10, min_lr=1e-6)
        freq = tr["y"].value_counts().reindex(range(len(classes))).fillna(1).values.astype(np.float64)
        class_w = torch.tensor(np.round(freq.sum() / freq, 3), dtype=torch.float32, device=device)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        spe = max(1, len(dl_tr))
        total, warm = a.epochs * spe, int(a.warmup_epochs * spe)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        plateau, class_w = None, None
    json.dump({**vars(a), "dataset": dataset, "classes": classes, "n_train": len(tr), "n_val": len(va),
               "n_test": len(te), "train_prior": prior.tolist()}, open(os.path.join(out, "config.json"), "w"),
              indent=2)

    best, best_ep, bad, hist = -float("inf"), -1, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, m, y, _ in dl_tr:
            x, m, y = x.to(device, non_blocking=True), m.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                lo = model(x, m)
            lo = lo.float()
            if a.loss == "la":
                lo = lo + a.tau * log_prior
            loss = F.cross_entropy(lo, y, weight=class_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            if ema is not None:
                ema.update(model)
            tl += loss.item() * len(y)
            n += len(y)
        em = ema.shadow if ema is not None else model
        pv = predict(em, dl_va, device, amp)
        mv = compute_metrics(va["y"].values.astype(int), pv, classes)
        yv = torch.tensor(va["y"].values.astype(int))
        val_loss = F.nll_loss(torch.log(torch.tensor(pv).clamp(min=1e-8)), yv,
                              weight=None if class_w is None else class_w.cpu()).item()
        if plateau is not None:
            plateau.step(val_loss)
        hist.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": val_loss,
                     "val_bacc": mv["balanced_accuracy"], "val_macro_f1": mv["macro_f1"],
                     "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        print(f"ep {ep:03d} loss {hist[-1]['train_loss']:.4f} val BACC {mv['balanced_accuracy']:.4f} "
              f"({hist[-1]['sec']:.0f}s)")
        score = -val_loss if a.recipe == "official" else mv["balanced_accuracy"]  # official: best by val loss
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save(em.state_dict(), os.path.join(out, "best.pt"))
            save_predictions(os.path.join(out, "val_predictions.csv"), va, pv, classes)
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                break
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    pt = predict(model, dl_te, device, amp)
    save_predictions(os.path.join(out, "test_predictions.csv"), te, pt, classes)
    eff = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    try:
        from fvcore.nn import FlopCountAnalysis
        f = FlopCountAnalysis(model.eval(), (torch.zeros(1, 3, a.img_size, a.img_size, device=device),
                                             torch.zeros(1, M["tr"].shape[1], device=device)))
        f.unsupported_ops_warnings(False)
        f.uncalled_modules_warnings(False)
        eff["gmacs"] = f.total() / 1e9
    except Exception as e:
        eff["gmacs_error"] = str(e)[:200]
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_score": best,
           "test": compute_metrics(te["y"].values.astype(int), pt, classes), "efficiency": eff}
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    t = res["test"]
    print(f"TEST BACC {t['balanced_accuracy']:.4f} | macro-F1 {t['macro_f1']:.4f} | "
          f"macro-AUC {t['macro_auc']:.4f} | acc {t['accuracy']:.4f}")


if __name__ == "__main__":
    main()
