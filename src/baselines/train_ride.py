#!/usr/bin/env python3
"""
RIDE baseline (Wang et al., "Long-tailed Recognition by Routing Diverse Distribution-Aware Experts", ICLR 2021),
ported from the official code github.com/frank-xwang/RIDE-LongTailRecognition onto our splits.

Kept from the official implementation (model/fb_resnets/RIDEResNet.py, model/loss.py RIDELoss,
configs/config_iNaturalist_resnet50_ride.json, train.py CustomLR):
  - 3 experts sharing the early network, each with its own late stages and a cosine (NormedLinear) classifier, s = 30;
    prediction = mean of the expert logits
  - RIDELoss: per expert LDAM loss (margins prop. to n^-1/4, max 0.5) + diversity term (factor -0.2, KL to the mean
    output, temperature 1); deferred re-weighting from epoch 80 (effective-number weights, beta 0.9999, diversity
    re-weight factor 0.015 as in the iNaturalist config)
  - schedule: 100 epochs, 5 warm-up epochs, LR x0.1 at epochs 60 and 80; SGD momentum 0.9 nesterov, wd 2e-4
Deliberate changes (same for every method in our study):
  - our splits; EfficientNet-B0 (timm, ImageNet weights). Shared part = stem + stages 1-5; each expert = its own copy
    of stages 6-7 + conv head (initialised from the same pretrained weights). The official ResNet version shares
    layer1-2 and copies layer3-4 with reduced width; pretrained weights cannot be reduced, so experts keep full width.
  - learning rate 0.002 at batch 64 for fine-tuning a pretrained backbone (official 0.2 at batch 512 from scratch)
  - RIDE without the expert-assignment router (all experts always used); our augmentation and evaluation transforms;
    checkpoint chosen by validation balanced accuracy
Outputs follow train_baseline.py.
"""
import argparse
import copy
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
from torch.utils.data import DataLoader

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import build_transforms, compute_metrics, save_predictions, set_seed, split_frames  # noqa: E402
from train_ecl import TwoViewDS, predict  # noqa: E402


class NormedLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_in, d_out).uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5))

    def forward(self, x):
        return F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))


class RIDEEffNet(nn.Module):
    def __init__(self, backbone, n_cls, num_experts=3, split_stage=5, s=30.0, **kw):
        super().__init__()
        net = timm.create_model(backbone, num_classes=0, global_pool="avg", **kw)
        self.shared = nn.Sequential(net.conv_stem, net.bn1, *net.blocks[:split_stage])
        tail = nn.Sequential(*net.blocks[split_stage:], net.conv_head, net.bn2)
        self.experts = nn.ModuleList([copy.deepcopy(tail) for _ in range(num_experts)])
        d = net.num_features
        self.linears = nn.ModuleList([NormedLinear(d, n_cls) for _ in range(num_experts)])
        self.s = s

    def forward(self, x, return_experts=False):
        h = self.shared(x)
        outs = [lin(exp(h).mean((2, 3))) * self.s for exp, lin in zip(self.experts, self.linears)]
        logits = torch.stack(outs, 1)
        final = logits.mean(1)
        return (final, logits) if return_experts else final


class RIDELoss(nn.Module):
    def __init__(self, cls_num_list, max_m=0.5, s=30, reweight_epoch=80, base_diversity_temperature=1.0,
                 additional_diversity_factor=-0.2, reweight_factor=0.015):
        super().__init__()
        n = np.array(cls_num_list, dtype=np.float64)
        m = 1.0 / np.sqrt(np.sqrt(n))
        self.register_buffer("m_list", torch.tensor(m * (max_m / m.max()), dtype=torch.float32))
        self.s = s
        eff = 1.0 - np.power(0.9999, n)
        w = (1.0 - 0.9999) / eff
        self.register_buffer("w_base", torch.tensor(w / w.sum() * len(n), dtype=torch.float32))
        p = n / n.sum()
        wd = len(n) * p * reweight_factor + 1 - reweight_factor
        if not np.all(wd > 0):
            raise SystemExit("reweight factor is too large: out of bounds")
        self.register_buffer("w_div", torch.tensor(wd / wd.max(), dtype=torch.float32))
        self.reweight_epoch, self.T0, self.div = reweight_epoch, base_diversity_temperature, additional_diversity_factor
        self.cur_base, self.cur_div = None, None

    def hook_before_epoch(self, epoch):  # epoch counted from 1, as in the official trainer
        on = self.reweight_epoch != -1 and epoch > self.reweight_epoch
        self.cur_base, self.cur_div = (self.w_base, self.w_div) if on else (None, None)

    def forward(self, final, expert_logits, target):
        loss = 0.0
        onehot = F.one_hot(target, final.shape[1]).bool()
        for j in range(expert_logits.shape[1]):
            x = expert_logits[:, j]
            x_m = torch.where(onehot, x - (self.m_list[target] * self.s).view(-1, 1), x)
            loss = loss + F.cross_entropy(x_m, target, weight=self.cur_base)
            if self.cur_div is not None:
                temp = self.T0 * self.cur_div.view(1, -1)
                tmean = temp.mean().item()
            else:
                temp, tmean = self.T0, self.T0
            out_dist = F.log_softmax(x / temp, dim=1)
            with torch.no_grad():
                mean_dist = F.softmax(final / temp, dim=1)
            loss = loss + self.div * tmean * tmean * F.kl_div(out_dist, mean_dist, reduction="batchmean")
        return loss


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
    ap.add_argument("--step1", type=int, default=60)
    ap.add_argument("--step2", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reweight-epoch", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wd", type=float, default=2e-4)
    ap.add_argument("--experts", type=int, default=3)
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
    run = f"ride{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] RIDE ({a.experts} experts): train {len(tr)} | val {len(va)} | test {len(te)} -> {out}")

    t_tr, t_ev = build_transforms(a.img_size)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(TwoViewDS(tr, t=t_tr), batch_size=a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    dl_va = DataLoader(TwoViewDS(va, t=t_ev), batch_size=a.bs * 2, **kw)
    dl_te = DataLoader(TwoViewDS(te, t=t_ev), batch_size=a.bs * 2, **kw)

    ckw = {"pretrained": not a.no_pretrained}
    if a.pretrained_file:
        ckw["pretrained_cfg_overlay"] = dict(file=a.pretrained_file)
    model = RIDEEffNet(a.model, k, a.experts, **ckw).to(device)
    crit = RIDELoss(cls_num, reweight_epoch=a.reweight_epoch).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)

    def lr_lambda(ep):
        f = 0.01 if ep >= a.step2 else (0.1 if ep >= a.step1 else 1.0)
        return f * (1 + ep) / a.warmup if ep < a.warmup else f
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    json.dump({**vars(a), "dataset": dataset, "classes": classes, "n_train": len(tr), "n_val": len(va),
               "n_test": len(te), "cls_num": cls_num}, open(os.path.join(out, "config.json"), "w"), indent=2)

    best, best_ep, hist = -1.0, -1, []
    for e in range(a.epochs):
        crit.hook_before_epoch(e + 1)
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                final, experts = model(x, return_experts=True)
            loss = crit(final.float(), experts.float(), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        sch.step()
        if not math.isfinite(tot):
            raise SystemExit(f"non-finite loss at epoch {e}")
        pv = predict(model, dl_va, device, amp)
        mv = compute_metrics(va["y"].values.astype(int), pv, classes)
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
    eff = {"params_M_inference": sum(p.numel() for p in model.parameters()) / 1e6}
    try:
        from fvcore.nn import FlopCountAnalysis
        f = FlopCountAnalysis(model.eval(), torch.zeros(1, 3, a.img_size, a.img_size, device=device))
        f.unsupported_ops_warnings(False)
        f.uncalled_modules_warnings(False)
        eff["gmacs"] = f.total() / 1e9
    except Exception as ex:
        eff["gmacs_error"] = str(ex)[:200]
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_bacc": best,
           "test": compute_metrics(te["y"].values.astype(int), pt, classes), "efficiency": eff}
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    t = res["test"]
    print(f"TEST BACC {t['balanced_accuracy']:.4f} | macro-F1 {t['macro_f1']:.4f} | "
          f"macro-AUC {t['macro_auc']:.4f} | acc {t['accuracy']:.4f}")


if __name__ == "__main__":
    main()
