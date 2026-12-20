#!/usr/bin/env python3
"""
BCL baseline (Zhu et al., "Balanced Contrastive Learning for Long-Tailed Visual Recognition", CVPR 2022), ported from
the official code github.com/FlamieZhu/Balanced-Contrastive-Learning onto our splits.

Kept from the official implementation (models/resnext.py BCLModel, loss/contrastive.py BalSCL, loss/logitadjust.py,
main.py with --cl_views sim-sim):
  - model: encoder -> NormedLinear classifier (cosine, s = 30); projection head MLP(d, d)-BN-ReLU-Linear(d, 1024);
    class centres = normalised head_fc(classifier weights), a second MLP of the same shape
  - three views per image: view 0 (RandomResizedCrop 0.08-1 + flip + ColorJitter + RandAugment n2 m10) feeds the
    logit-adjusted CE; views 1 and 2 (RandomResizedCrop + flip + jitter p0.8 + grayscale p0.2) feed the balanced
    supervised contrastive loss (class-averaging + class-complement, temperature 0.07)
  - loss = 1.0 * LogitAdjust-CE (tau 1) + 0.35 * BalSCL
Deliberate changes (same for every method in our study):
  - our splits, EfficientNet-B0 (timm, ImageNet weights) instead of ResNeXt-50 trained from scratch on ImageNet-LT
  - optimiser schedule for fine-tuning a pretrained backbone on skin images (as in ECL, the skin-lesion follow-up of
    BCL): SGD lr 0.002, momentum 0.9, wd 5e-4 (BCL value), cosine over 100 epochs, batch 64
    (official ImageNet-LT schedule lr 0.1 / batch 256 / 90 epochs is for training from scratch)
  - our evaluation transform; checkpoint chosen by validation balanced accuracy
Outputs follow train_baseline.py.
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
import torchvision.transforms as T
from timm.data.auto_augment import rand_augment_transform
from torch.utils.data import DataLoader

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import (IMAGENET_MEAN, IMAGENET_STD, build_transforms, compute_metrics,  # noqa: E402
                            save_predictions, set_seed, split_frames)
from train_ecl import TwoViewDS, predict  # noqa: E402


class NormedLinear(nn.Module):
    def __init__(self, d_in, d_out, s=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_in, d_out).uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5))
        self.s = s

    def forward(self, x):
        return self.s * F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))


class BCLModel(nn.Module):
    def __init__(self, backbone, n_cls, feat_dim=1024, **kw):
        super().__init__()
        self.encoder = timm.create_model(backbone, num_classes=0, global_pool="avg", **kw)
        d = self.encoder.num_features
        mlp = lambda: nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(inplace=True),  # noqa: E731
                                    nn.Linear(d, feat_dim))
        self.head, self.head_fc, self.fc = mlp(), mlp(), NormedLinear(d, n_cls)

    def forward(self, x, train=False):
        feat = self.encoder(x)
        logits = self.fc(feat)
        if not train:
            return logits
        return F.normalize(self.head(feat), dim=1), logits, F.normalize(self.head_fc(self.fc.weight.T), dim=1)


class BalSCL(nn.Module):
    def __init__(self, n_cls, temperature=0.07):
        super().__init__()
        self.n_cls, self.t = n_cls, temperature

    def forward(self, centers, features, targets):
        dev = features.device
        bs = features.shape[0]
        targets = torch.cat([targets.view(-1, 1).repeat(2, 1), torch.arange(self.n_cls, device=dev).view(-1, 1)], 0)
        batch_cls_count = torch.eye(self.n_cls, device=dev)[targets.squeeze(1)].sum(0)
        mask = torch.eq(targets[:2 * bs], targets.T).float()
        logits_mask = torch.ones_like(mask).scatter_(1, torch.arange(2 * bs, device=dev).view(-1, 1), 0)
        mask = mask * logits_mask
        feats = torch.cat([torch.cat(torch.unbind(features, 1), 0), centers], 0)
        logits = feats[:2 * bs].mm(feats.T) / self.t
        logits = logits - logits.max(1, keepdim=True)[0].detach()
        exp_logits = torch.exp(logits) * logits_mask
        per_ins_weight = batch_cls_count[targets.squeeze(1)].view(1, -1).expand(2 * bs, 2 * bs + self.n_cls) - mask
        exp_sum = exp_logits.div(per_ins_weight).sum(1, keepdim=True)
        log_prob = logits - torch.log(exp_sum)
        return -((mask * log_prob).sum(1) / mask.sum(1)).view(2, bs).mean()


def bcl_views(size, n=2, m=10):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    ra = dict(translate_const=int(size * 0.45), img_mean=tuple(min(255, round(255 * x)) for x in IMAGENET_MEAN))
    cls_view = T.Compose([T.RandomResizedCrop(size, scale=(0.08, 1.)), T.RandomHorizontalFlip(),
                          T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=1.0),
                          rand_augment_transform(f"rand-n{n}-m{m}-mstd0.5", ra)] + norm)
    sim = T.Compose([T.RandomResizedCrop(size), T.RandomHorizontalFlip(),
                     T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2)] + norm)
    return [cls_view, sim, sim]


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
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--feat-dim", type=int, default=1024)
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
    run = f"bcl{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] BCL: train {len(tr)} | val {len(va)} | test {len(te)} -> {out}")

    _, t_ev = build_transforms(a.img_size)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(TwoViewDS(tr, views=bcl_views(a.img_size)), batch_size=a.bs, shuffle=True,
                       drop_last=len(tr) > a.bs, **kw)
    dl_va = DataLoader(TwoViewDS(va, t=t_ev), batch_size=a.bs * 2, **kw)
    dl_te = DataLoader(TwoViewDS(te, t=t_ev), batch_size=a.bs * 2, **kw)

    ckw = {"pretrained": not a.no_pretrained}
    if a.pretrained_file:
        ckw["pretrained_cfg_overlay"] = dict(file=a.pretrained_file)
    model = BCLModel(a.model, k, a.feat_dim, **ckw).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd)
    prior = torch.tensor(cls_num, dtype=torch.float32, device=device)
    log_prior = torch.log(prior / prior.sum()).view(1, -1)
    scl = BalSCL(k, a.temp)
    json.dump({**vars(a), "dataset": dataset, "classes": classes, "n_train": len(tr), "n_val": len(va),
               "n_test": len(te), "cls_num": cls_num}, open(os.path.join(out, "config.json"), "w"), indent=2)

    best, best_ep, hist = -1.0, -1, []
    for e in range(a.epochs):
        lr = a.lr * 0.5 * (1. + math.cos(math.pi * (e + 1) / (a.epochs + 1)))  # official adjust_lr, no warm-up
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in dl_tr:
            bs = y.shape[0]
            x = torch.cat([v.to(device, non_blocking=True) for v in x], 0)
            y = y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                feat_mlp, logits, centers = model(x, train=True)
            feat_mlp, logits, centers = feat_mlp.float(), logits.float(), centers.float()
            _, f2, f3 = torch.split(feat_mlp, [bs, bs, bs], 0)
            loss_ce = F.cross_entropy(logits[:bs] + log_prior, y)
            loss = a.alpha * loss_ce + a.beta * scl(centers[:k], torch.stack([f2, f3], 1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        if not math.isfinite(tot):
            raise SystemExit(f"non-finite loss at epoch {e}")
        pv = predict(model, dl_va, device, amp)
        mv = compute_metrics(va["y"].values.astype(int), pv, classes)
        hist.append({"epoch": e, "train_loss": tot / max(1, nb), "val_bacc": mv["balanced_accuracy"],
                     "val_macro_f1": mv["macro_f1"], "lr": lr, "sec": time.time() - t0})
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
    eff = {"params_M_inference": (sum(p.numel() for p in model.encoder.parameters())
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
