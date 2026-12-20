#!/usr/bin/env python3
"""
Image-only baseline: fine-tune a timm backbone (default EfficientNet-B0) on one manifest
made by prepare_data.py. Covers baselines 1 (cross-entropy) and 2 (logit adjustment).

Examples
  # ISIC 2019, plain cross-entropy, seed 0, GPU 0
  CUDA_VISIBLE_DEVICES=0 python src/agents/train_baseline.py --manifest manifests/isic2019.csv --loss ce --seed 0

  # MILK10k, logit adjustment, cross-validation fold 3
  python src/agents/train_baseline.py --manifest manifests/milk10k.csv --fold 3 --loss la --seed 0

  # If huggingface.co is unreachable from the server, either use a mirror:
  HF_ENDPOINT=https://hf-mirror.com python src/agents/train_baseline.py ...
  # or point to downloaded timm weights:
  python src/agents/train_baseline.py ... --pretrained-file /path/to/efficientnet_b0.safetensors

Outputs go to <out>/<dataset>/<run_name>/:
  config.json, history.csv, best.pt, val_predictions.csv, test_predictions.csv, test_metrics.json
Model selection: best validation balanced accuracy; the test set is evaluated once, with the best checkpoint.
"""
import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Metrics (numpy only)
# ----------------------------------------------------------------------------
def auc_ovr(y_true, scores):
    """One-vs-rest ROC AUC per class via the rank (Mann-Whitney) formula; NaN if a class is absent."""
    out = []
    for c in range(scores.shape[1]):
        pos = y_true == c
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            out.append(float("nan"))
            continue
        ranks = pd.Series(scores[:, c]).rank(method="average").values
        out.append(float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)))
    return out


def compute_metrics(y_true, probs, class_names):
    y_true = np.asarray(y_true)
    y_pred = probs.argmax(1)
    k = len(class_names)
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    support = cm.sum(1)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.full(k, np.nan), where=support > 0)
    pred_n = cm.sum(0)
    precision = np.divide(tp, pred_n, out=np.zeros(k), where=pred_n > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(k), where=(precision + recall) > 0)
    present = support > 0
    aucs = auc_ovr(y_true, probs)
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(np.nanmean(recall[present])),
        "macro_f1": float(f1[present].mean()),
        "macro_auc": float(np.nanmean(np.array(aucs)[present])),
        "per_class": {c: {"support": int(support[i]),
                          "recall": None if not present[i] else float(recall[i]),
                          "precision": float(precision[i]), "f1": float(f1[i]),
                          "auc": None if math.isnan(aucs[i]) else aucs[i]}
                      for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class ManifestDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["path"].tolist()
        self.ys = df["y"].astype(int).tolist()
        self.ids = df["image_id"].tolist()
        self.t = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.t(im.convert("RGB"))
        return x, self.ys[i], i


def build_transforms(size):
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(90)], p=0.5),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evalt = T.Compose([
        T.Resize(int(size * 1.14)), T.CenterCrop(size),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, evalt


def split_frames(df, fold):
    df = df[df["y"].notna()].copy()
    df["y"] = df["y"].astype(int)
    if fold is None:
        return (df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"])
    if "fold" not in df:
        raise SystemExit("--fold given but the manifest has no 'fold' column")
    df = df[df["fold"].notna()]
    k = int(df["fold"].max()) + 1
    f = df["fold"].astype(int)
    test, val = f == fold, f == (fold + 1) % k
    return df[~test & ~val], df[val], df[test]


# ----------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------
class EMA:
    """Exponential moving average of weights, with warm-up so tiny datasets (few steps) also work."""
    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    probs, idx = [], []
    for x, _, i in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        probs.append(F.softmax(logits.float(), 1).cpu().numpy())
        idx.append(i.numpy())
    order = np.concatenate(idx)
    out = np.zeros((len(order), probs[0].shape[1]), dtype=np.float32)
    out[order] = np.concatenate(probs)
    return out


def save_predictions(path, frame, probs, class_names):
    out = pd.DataFrame({"image_id": frame["image_id"].values, "label": frame["label"].values,
                        "y": frame["y"].values, "pred": probs.argmax(1)})
    for j, c in enumerate(class_names):
        out[f"prob_{c}"] = probs[:, j]
    out.to_csv(path, index=False)


def efficiency(model, size, device, bench_cpu):
    info = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(model.eval(), torch.zeros(1, 3, size, size, device=device))
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        info["gmacs"] = fca.total() / 1e9  # fvcore counts one multiply-add as one flop
    except Exception as e:  # fvcore missing or op unsupported
        info["gmacs_error"] = str(e)[:200]
    if bench_cpu:
        m = model.to("cpu").eval()
        torch.set_num_threads(1)
        x = torch.zeros(1, 3, size, size)
        with torch.no_grad():
            for _ in range(5):
                m(x)
            t = time.perf_counter()
            for _ in range(30):
                m(x)
        info["cpu_latency_ms_bs1_1thread"] = (time.perf_counter() - t) / 30 * 1000
        model.to(device)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", type=int, default=None, help="use the 'fold' column (MILK10k CV)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--pretrained-file", default=None, help="local timm weights (.safetensors/.pth)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=12,
                    help="early stop after N epochs without val BACC gain (0 = never stop early)")
    ap.add_argument("--ema", action="store_true", help="evaluate/select an EMA of the weights")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth rate (timm drop_path_rate)")
    ap.add_argument("--no-test", action="store_true",
                    help="recipe tuning: never touch the test split (writes result.json only)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--loss", choices=["ce", "la"], default="ce", help="ce or logit adjustment")
    ap.add_argument("--tau", type=float, default=1.0, help="logit adjustment strength")
    ap.add_argument("--sampler", choices=["none", "balanced"], default="none")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench-cpu", action="store_true", help="measure batch-1 CPU latency")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap rows per split")
    a = ap.parse_args()

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    if device.type == "cpu":
        amp_dtype = None

    df = pd.read_csv(a.manifest)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    class_names = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)
    if a.limit:
        tr, va, te = (x.groupby("y", group_keys=False).head(max(1, a.limit // len(class_names)))
                      for x in (tr, va, te))
    run = a.run_name or f"{a.model}_{a.loss}{'_bal' if a.sampler == 'balanced' else ''}" \
                        f"{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] train {len(tr)} | val {len(va)} | test {len(te)} | classes {class_names} -> {out}")

    t_train, t_eval = build_transforms(a.img_size)
    sampler = None
    if a.sampler == "balanced":
        cnt = tr["y"].value_counts()
        w = tr["y"].map(1.0 / cnt).values
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), replacement=True)
    dl_kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda",
                 persistent_workers=a.workers > 0)
    dl_tr = DataLoader(ManifestDataset(tr, t_train), batch_size=a.bs, shuffle=sampler is None,
                       sampler=sampler, drop_last=len(tr) > a.bs, **dl_kw)
    dl_va = DataLoader(ManifestDataset(va, t_eval), batch_size=a.bs * 2, **dl_kw)
    dl_te = DataLoader(ManifestDataset(te, t_eval), batch_size=a.bs * 2, **dl_kw)

    kw = {}
    if a.pretrained_file:
        kw["pretrained_cfg_overlay"] = dict(file=a.pretrained_file)
    model = timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=len(class_names),
                              drop_path_rate=a.drop_path, **kw)
    model.to(device)
    ema = EMA(model, a.ema_decay) if a.ema else None

    prior = tr["y"].value_counts(normalize=True).reindex(range(len(class_names))).fillna(1e-8).values
    log_prior = torch.log(torch.as_tensor(prior, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = max(1, len(dl_tr))
    total, warm = a.epochs * steps_per_epoch, int(a.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype == torch.float16)

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(a), "dataset": dataset, "classes": class_names, "device": str(device),
                   "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                   "train_prior": prior.tolist()}, f, indent=2)

    best, best_ep, hist, bad = -1.0, -1, [], 0
    for ep in range(a.epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y, _ in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            logits = logits.float()
            if a.loss == "la":  # Menon et al., logit-adjusted loss; raw logits are used at test time
                logits = logits + a.tau * log_prior
            loss = F.cross_entropy(logits, y, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            run_loss += loss.item() * len(y)
            n += len(y)
        eval_model = ema.shadow if ema is not None else model
        pv = predict(eval_model, dl_va, device, amp_dtype)
        mv = compute_metrics(va["y"].values, pv, class_names)
        hist.append({"epoch": ep, "train_loss": run_loss / max(n, 1), "val_bacc": mv["balanced_accuracy"],
                     "val_macro_f1": mv["macro_f1"], "val_acc": mv["accuracy"],
                     "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        print(f"ep {ep:03d} loss {hist[-1]['train_loss']:.4f} val BACC {mv['balanced_accuracy']:.4f} "
              f"F1 {mv['macro_f1']:.4f} ({hist[-1]['sec']:.0f}s)")
        if mv["balanced_accuracy"] > best:
            best, best_ep, bad = mv["balanced_accuracy"], ep, 0
            torch.save(eval_model.state_dict(), os.path.join(out, "best.pt"))
            save_predictions(os.path.join(out, "val_predictions.csv"), va, pv, class_names)
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                print(f"early stop at epoch {ep} (best epoch {best_ep})")
                break

    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump({"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_bacc": best,
                   "epochs_run": len(hist)}, f, indent=2)
    if a.no_test:
        print(f"best val BACC {best:.4f} at epoch {best_ep} (test split not evaluated)")
        return
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    pt = predict(model, dl_te, device, amp_dtype)
    save_predictions(os.path.join(out, "test_predictions.csv"), te, pt, class_names)
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_bacc": best,
           "test": compute_metrics(te["y"].values, pt, class_names),
           "efficiency": efficiency(model, a.img_size, device, a.bench_cpu)}
    with open(os.path.join(out, "test_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    t = res["test"]
    print(f"TEST  BACC {t['balanced_accuracy']:.4f} | macro-F1 {t['macro_f1']:.4f} | "
          f"macro-AUC {t['macro_auc']:.4f} | acc {t['accuracy']:.4f}")
    print("recall per class: " + ", ".join(
        f"{c} {v['recall']:.3f}" for c, v in t["per_class"].items() if v["recall"] is not None))


if __name__ == "__main__":
    main()
