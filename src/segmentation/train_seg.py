#!/usr/bin/env python3
"""
Lesion segmentation helper for the shape and colour agents.

Train:   python src/segmentation/train_seg.py train --seg-manifest manifests/seg_isic2018.csv --out seg_runs/effb0_unet
         (uses rows with use_for_seg_training = True; seg_split training -> train, validation -> val,
          testing -> test. Images that are in any classification val/test split were already excluded.)
         Reports Dice and thresholded Jaccard (ISIC 2018 Task 1 metric: per-image Jaccard, set to 0 if < 0.65).
Predict: python src/segmentation/train_seg.py predict --ckpt seg_runs/effb0_unet/best.pt --manifests manifests/isic2019.csv ... \
             --mask-dir masks
         Writes masks/<dataset>/<image_id>.png (0/255) at an aspect-preserving size: shorter side = --size,
         both sides rounded to a multiple of 32. Feature extraction resizes the image to the same size.

Model: timm EfficientNet-B0 encoder (features_only, ImageNet weights) + small U-Net decoder (~6M params).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class UNet(nn.Module):
    def __init__(self, encoder="efficientnet_b0", pretrained=True):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()  # e.g. [16, 24, 40, 112, 320] at strides 2..32
        dec = [256, 128, 64, 32, 16]
        self.up = nn.ModuleList()
        c_in = ch[-1]
        skips = ch[-2::-1] + [0]
        for c_skip, c_out in zip(skips, dec):
            self.up.append(nn.Sequential(
                nn.Conv2d(c_in + c_skip, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True)))
            c_in = c_out
        self.head = nn.Conv2d(dec[-1], 1, 1)

    def forward(self, x):
        feats = self.enc(x)
        y = feats[-1]
        skips = feats[-2::-1] + [None]
        for blk, s in zip(self.up, skips):
            y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
            if s is not None:
                y = torch.cat([y, s], 1)
            y = blk(y)
        return self.head(y)


class SegDataset(Dataset):
    def __init__(self, df, size, train):
        self.img, self.msk = df["path"].tolist(), df["mask_path"].tolist()
        self.size, self.train = size, train

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        im = Image.open(self.img[i]).convert("RGB")
        mk = Image.open(self.msk[i]).convert("L")
        s = self.size
        if self.train:  # joint geometric augmentation
            scale = random.uniform(0.6, 1.0)
            w, h = im.size
            cw, ch = int(w * scale), int(h * scale)
            x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
            im, mk = im.crop((x0, y0, x0 + cw, y0 + ch)), mk.crop((x0, y0, x0 + cw, y0 + ch))
        im = TF.resize(im, [s, s])
        mk = TF.resize(mk, [s, s], interpolation=TF.InterpolationMode.NEAREST)
        if self.train:
            if random.random() < 0.5:
                im, mk = TF.hflip(im), TF.hflip(mk)
            if random.random() < 0.5:
                im, mk = TF.vflip(im), TF.vflip(mk)
            k = random.randint(0, 3)
            im, mk = TF.rotate(im, 90 * k), TF.rotate(mk, 90 * k)
            im = TF.adjust_brightness(im, random.uniform(0.8, 1.2))
            im = TF.adjust_contrast(im, random.uniform(0.8, 1.2))
            im = TF.adjust_saturation(im, random.uniform(0.8, 1.2))
            im = TF.adjust_hue(im, random.uniform(-0.03, 0.03))
        x = TF.normalize(TF.to_tensor(im), MEAN, STD)
        y = (TF.to_tensor(mk) > 0.5).float()
        return x, y


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps
    return 1 - (num / den).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, jacs = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (p * y).sum((1, 2, 3))
        union = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) - inter
        dices.append((2 * inter / (p.sum((1, 2, 3)) + y.sum((1, 2, 3))).clamp(min=1e-6)).cpu())
        jacs.append((inter / union.clamp(min=1e-6)).cpu())
    d, j = torch.cat(dices).numpy(), torch.cat(jacs).numpy()
    return {"dice": float(d.mean()), "jaccard": float(j.mean()),
            "thresholded_jaccard": float(np.where(j >= 0.65, j, 0.0).mean()), "n": int(len(d))}


def train(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.seg_manifest)
    df = df[df["use_for_seg_training"].astype(bool) & df["mask_path"].notna()]
    parts = {k: df[df["seg_split"] == v] for k, v in (("train", "training"), ("val", "validation"),
                                                      ("test", "testing"))}
    if a.limit:
        parts = {k: v.head(a.limit) for k, v in parts.items()}
    print({k: len(v) for k, v in parts.items()})
    os.makedirs(a.out, exist_ok=True)
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda")
    dl_tr = DataLoader(SegDataset(parts["train"], a.size, True), batch_size=a.bs, shuffle=True,
                       drop_last=len(parts["train"]) > a.bs, **kw)
    dl_va = DataLoader(SegDataset(parts["val"], a.size, False), batch_size=a.bs, **kw)
    dl_te = DataLoader(SegDataset(parts["test"], a.size, False), batch_size=a.bs, **kw)

    model = UNet(a.encoder, pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * max(1, len(dl_tr)))
    amp = device.type == "cuda"
    best, hist = -1.0, []
    for ep in range(a.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        mv = evaluate(model, dl_va, device)
        hist.append({"epoch": ep, "loss": tot / max(n, 1), **{f"val_{k}": v for k, v in mv.items()},
                     "sec": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
        print(f"ep {ep:03d} loss {tot / max(n, 1):.4f} val Dice {mv['dice']:.4f} "
              f"Jaccard {mv['jaccard']:.4f} ({hist[-1]['sec']:.0f}s)")
        if mv["dice"] > best:
            best = mv["dice"]
            torch.save({"state_dict": model.state_dict(), "encoder": a.encoder, "size": a.size},
                       os.path.join(a.out, "best.pt"))
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=device)
    model.load_state_dict(ck["state_dict"])
    res = {"best_val_dice": best, "test": evaluate(model, dl_te, device),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print("TEST", res["test"])


def target_size(w, h, short, mult=32):
    s = short / min(w, h)
    return max(mult, int(round(w * s / mult)) * mult), max(mult, int(round(h * s / mult)) * mult)


@torch.no_grad()
def predict(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device)
    model = UNet(ck["encoder"], pretrained=False).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    size = a.size or ck["size"]
    for m in a.manifests:
        df = pd.read_csv(m)
        df = df[df["path"].notna()]
        ds = str(df["dataset"].iloc[0])
        out_dir = os.path.join(a.mask_dir, ds)
        os.makedirs(out_dir, exist_ok=True)
        done = 0
        for iid, p in zip(df["image_id"], df["path"]):
            dst = os.path.join(out_dir, f"{iid}.png")
            if os.path.exists(dst) and not a.overwrite:
                continue
            im = Image.open(p).convert("RGB")
            tw, th = target_size(*im.size, size)
            x = TF.normalize(TF.to_tensor(TF.resize(im, [th, tw])), MEAN, STD)[None].to(device)
            prob = torch.sigmoid(model(x))[0, 0]
            if a.tta:  # flip test-time augmentation
                prob = (prob + torch.sigmoid(model(torch.flip(x, [3])))[0, 0].flip(1)
                        + torch.sigmoid(model(torch.flip(x, [2])))[0, 0].flip(0)) / 3
            Image.fromarray(((prob > 0.5).cpu().numpy() * 255).astype(np.uint8)).save(dst)
            done += 1
        print(f"[{ds}] wrote {done} masks to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seg-manifest", required=True)
    t.add_argument("--out", default="seg_runs/effb0_unet")
    t.add_argument("--encoder", default="efficientnet_b0")
    t.add_argument("--no-pretrained", action="store_true")
    t.add_argument("--size", type=int, default=256)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int, default=0, help="debug: cap images per split")
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--mask-dir", default="masks")
    p.add_argument("--size", type=int, default=0, help="shorter side; default = training size")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
