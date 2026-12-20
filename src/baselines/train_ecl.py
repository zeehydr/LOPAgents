#!/usr/bin/env python3
"""
ECL baseline (Zhang et al., "ECL: Class-Enhancement Contrastive Learning for Long-tailed Skin Lesion
Classification", MICCAI 2023), ported from the official code github.com/zylbuaa/ECL onto our splits.

Kept from the official implementation (models/ecl.py, models/loss.py, train.py):
  - model: backbone -> fc logits; projection head Linear-BN-ReLU-Linear (feat_dim 128), L2-normalised
  - balanced proxies: per class int(max_count / count // 10) + 2 proxies (1 for the largest class), xavier init,
    own SGD optimiser whose gradient is accumulated over the epoch and stepped ONCE per epoch (as in the official loop)
  - BHP loss (balanced hybrid-proxy contrastive loss, temperature 0.1) on two views:
    view 1 = Resize + flip + colour jitter, view 2 = RandomResizedCrop(0.8-1) + flips + rotation 90 + jitter + grayscale
  - CE_weight: plain CE until E1, then class weights (inverse frequency)^((e-E1)/(E2-E1)), after E2 weights
    (1 / validation F1)^((e-E2)/(E-E2)), with per-class validation F1 recomputed every epoch
  - loss = 2.0 * CE_weight + 1.0 * BHP; SGD lr 0.002 momentum 0.9 wd 1e-4, cosine over 100 epochs, batch 64
Deliberate changes (same for every method in our study):
  - our splits (manifest), EfficientNet-B0 backbone (timm, ImageNet weights) instead of ResNet-50
  - ImageNet normalisation added to all transforms; our evaluation transform; checkpoint chosen by validation
    balanced accuracy (official: validation accuracy)
  - validation F1 clamped at 0.01 before 1/F1 (the official code divides by zero when a class has F1 = 0)
Outputs follow train_baseline.py (val/test_predictions.csv, test_metrics.json, history.csv, config.json).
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
import torchvision.transforms as T

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import (IMAGENET_MEAN, IMAGENET_STD, build_transforms, compute_metrics,  # noqa: E402
                            save_predictions, set_seed, split_frames)


# ----------------------------------------------------------------------------- model (official ecl.py)
class BalancedProxies(nn.Module):
    def __init__(self, dim, proxy_num):
        super().__init__()
        self.proxies = nn.Parameter(nn.init.xavier_uniform_(torch.empty(proxy_num, dim), gain=1))

    def forward(self):
        return F.normalize(self.proxies, dim=-1)


class ECLModel(nn.Module):
    def __init__(self, backbone, n_cls, feat_dim=128, **kw):
        super().__init__()
        self.backbone = timm.create_model(backbone, num_classes=0, global_pool="avg", **kw)
        d = self.backbone.num_features
        self.head = nn.Sequential(nn.Linear(d, feat_dim), nn.BatchNorm1d(feat_dim), nn.ReLU(inplace=True),
                                  nn.Linear(feat_dim, feat_dim))
        self.fc = nn.Linear(d, n_cls)

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            f1, f2 = self.backbone(x[0]), self.backbone(x[1])
            return self.fc(f1), [F.normalize(self.head(f1)), F.normalize(self.head(f2))]
        return self.fc(self.backbone(x))


def get_proxies_num(cls_num_list):
    m = max(cls_num_list)
    return [1 if m / n == 1 else int((m / n) // 10) + 2 for n in cls_num_list]


# ----------------------------------------------------------------------------- losses (official loss.py)
class CEWeight:
    def __init__(self, cls_num_list, E1, E2, E, device):
        w = 1.0 / torch.tensor(cls_num_list, dtype=torch.float32, device=device)
        self.weight = w / w.sum() * len(cls_num_list)
        self.n, self.E1, self.E2, self.E, self.device = len(cls_num_list), E1, E2, E, device

    def __call__(self, x, target, e, f1_score):
        if e <= self.E1:
            return F.cross_entropy(x, target)
        if e <= self.E2:
            p = (e - self.E1) / (self.E2 - self.E1)
            return F.cross_entropy(x, target, weight=self.weight.pow(p))
        f1 = torch.tensor(f1_score, dtype=torch.float32, device=self.device).clamp(min=0.01)
        w = 1.0 / f1
        self.weight = w / w.sum() * self.n
        p = (e - self.E2) / (self.E - self.E2)
        return F.cross_entropy(x, target, weight=self.weight.pow(p))


class BHP(nn.Module):
    def __init__(self, n_cls, proxy_num_list, temperature=0.1):
        super().__init__()
        self.t, self.n_cls = temperature, n_cls
        self.register_buffer("targets_proxy",
                             torch.cat([torch.full((k, 1), i) for i, k in enumerate(proxy_num_list)]).long())

    def forward(self, proxy, features, targets):
        dev = features.device
        bs = features.shape[0]
        targets = torch.cat([targets.view(-1, 1).repeat(2, 1), self.targets_proxy.to(dev)], 0)
        n = targets.shape[0]
        batch_cls_count = torch.eye(self.n_cls, device=dev)[targets.squeeze(1)].sum(0)
        mask = torch.eq(targets, targets.T).float()
        logits_mask = torch.ones_like(mask).scatter_(1, torch.arange(n, device=dev).view(-1, 1), 0)
        mask = mask * logits_mask
        feats = torch.cat([torch.cat(torch.unbind(features, 1), 0), proxy], 0)
        logits = feats.mm(feats.T) / self.t
        logits = logits - logits.max(1, keepdim=True)[0].detach()
        exp_logits = torch.exp(logits) * logits_mask
        per_ins_weight = batch_cls_count[targets.squeeze(1)].view(1, -1).expand(n, n) - mask
        exp_sum = exp_logits.div(per_ins_weight).sum(1, keepdim=True)
        log_prob = logits - torch.log(exp_sum)
        return -((mask * log_prob).sum(1) / mask.sum(1)).mean()


# ----------------------------------------------------------------------------- data
def ecl_views(size):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    rand = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(0.5),
                      T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8)] + norm)
    sim = T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0)), T.RandomHorizontalFlip(0.5),
                     T.RandomVerticalFlip(0.5), T.RandomRotation(90),
                     T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2)] + norm)
    return rand, sim


class TwoViewDS(Dataset):
    def __init__(self, df, views=None, t=None):
        self.p, self.y, self.views, self.t = df["path"].tolist(), df["y"].astype(int).tolist(), views, t

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            im = im.convert("RGB")
            x = [v(im) for v in self.views] if self.views else self.t(im)
        return x, self.y[i], i


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    out = None
    for x, _, i in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            lo = model(x.to(device, non_blocking=True))
        p = F.softmax(lo.float(), 1).cpu().numpy()
        if out is None:
            out = np.zeros((len(loader.dataset), p.shape[1]), dtype=np.float32)
        out[i.numpy()] = p
    return out


def per_class_f1(y, pred, k):
    cm = np.zeros((k, k))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0).tolist()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out", default="runs_r1")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--pretrained-file", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--E1", type=int, default=20)
    ap.add_argument("--E2", type=int, default=50)
    ap.add_argument("--feat-dim", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    df = pd.read_csv(a.manifest)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    classes = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)
    k = len(classes)
    cls_num = tr["y"].value_counts().reindex(range(k)).fillna(0).astype(int).tolist()
    if min(cls_num) == 0:
        raise SystemExit(f"a class has no training images: {dict(zip(classes, cls_num))}")
    proxy_num = get_proxies_num(cls_num)
    run = f"ecl{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] ECL: train {len(tr)} | val {len(va)} | test {len(te)} | proxies {proxy_num} -> {out}")

    _, t_ev = build_transforms(a.img_size)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(TwoViewDS(tr, views=ecl_views(a.img_size)), batch_size=a.bs, shuffle=True,
                       drop_last=len(tr) > a.bs, **kw)
    dl_va = DataLoader(TwoViewDS(va, t=t_ev), batch_size=a.bs * 2, **kw)
    dl_te = DataLoader(TwoViewDS(te, t=t_ev), batch_size=a.bs * 2, **kw)

    ckw = {"pretrained": not a.no_pretrained}
    if a.pretrained_file:
        ckw["pretrained_cfg_overlay"] = dict(file=a.pretrained_file)
    model = ECLModel(a.model, k, a.feat_dim, **ckw).to(device)
    proxies = BalancedProxies(a.feat_dim, sum(proxy_num)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, weight_decay=a.wd, momentum=0.9)
    opt_p = torch.optim.SGD(proxies.parameters(), lr=a.lr, weight_decay=a.wd, momentum=0.9)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=a.epochs)
    ce_w = CEWeight(cls_num, a.E1, a.E2, a.epochs, device)
    bhp = BHP(k, proxy_num).to(device)
    json.dump({**vars(a), "dataset": dataset, "classes": classes, "n_train": len(tr), "n_val": len(va),
               "n_test": len(te), "cls_num": cls_num, "proxy_num": proxy_num},
              open(os.path.join(out, "config.json"), "w"), indent=2)

    f1_list = [1.0] * k
    best, best_ep, hist = -1.0, -1, []
    for e in range(a.epochs):
        t0 = time.time()
        model.train()
        proxies.train()
        opt_p.zero_grad()  # official: proxy gradients accumulate over the epoch, one step per epoch
        tot, nb = 0.0, 0
        for x, y, _ in dl_tr:
            x = [v.to(device, non_blocking=True) for v in x]
            y = y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, feats = model(x)
            feats = torch.stack([feats[0].float(), feats[1].float()], 1)
            loss = a.alpha * ce_w(logits.float(), y, e + 1, f1_list) + a.beta * bhp(proxies(), feats, y)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        opt_p.step()
        sch.step()
        sch_p.step()
        pv = predict(model, dl_va, device, amp)
        yv = va["y"].values.astype(int)
        f1_list = per_class_f1(yv, pv.argmax(1), k)
        mv = compute_metrics(yv, pv, classes)
        if not math.isfinite(tot):
            raise SystemExit(f"non-finite loss at epoch {e}")
        hist.append({"epoch": e, "train_loss": tot / max(1, nb), "val_bacc": mv["balanced_accuracy"],
                     "val_macro_f1": mv["macro_f1"], "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        print(f"ep {e:03d} loss {hist[-1]['train_loss']:.4f} val BACC {mv['balanced_accuracy']:.4f} "
              f"({hist[-1]['sec']:.0f}s)", flush=True)
        if mv["balanced_accuracy"] > best:
            best, best_ep = mv["balanced_accuracy"], e
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))
            save_predictions(os.path.join(out, "val_predictions.csv"), va, pv, classes)

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    pt = predict(model, dl_te, device, amp)
    save_predictions(os.path.join(out, "test_predictions.csv"), te, pt, classes)
    eff = {"params_M_inference": (sum(p.numel() for p in model.backbone.parameters())
                                  + sum(p.numel() for p in model.fc.parameters())) / 1e6}
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_bacc": best,
           "test": compute_metrics(te["y"].values.astype(int), pt, classes), "efficiency": eff}
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    t = res["test"]
    print(f"TEST BACC {t['balanced_accuracy']:.4f} | macro-F1 {t['macro_f1']:.4f} | "
          f"macro-AUC {t['macro_auc']:.4f} | acc {t['accuracy']:.4f}")


if __name__ == "__main__":
    main()
