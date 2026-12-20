#!/usr/bin/env python3
"""
Lightweight lesion segmentation for the shape and colour agents: EGE-UNet (Ruan et al., MICCAI 2023; 0.053 M params,
~0.08 GMACs at 256x256), model code unchanged from github.com/JCruan519/EGE-UNet (egeunet.py, Apache-2.0).

Official training recipe (configs/config_setting.py, engine.py, utils.py): input 256x256, per-image min-max scaling to
[0, 255] (the official myNormalize: standardisation followed by min-max, so only the min-max matters), random h/v flip
p 0.5 and rotation p 0.5 by ONE angle drawn per run (official myRandomRotation draws the angle once), GT_BceDiceLoss
with deep supervision (weights 0.1..0.5), AdamW lr 1e-3 wd 1e-2, CosineAnnealingLR(T_max 50, eta_min 1e-5) stepped per
epoch, 300 epochs, batch 8, threshold 0.5.
Our protocol: ISIC 2018 Task 1 official training split for training, official validation split (100 images) for
checkpoint selection (official criterion: lowest validation loss; the official code uses its test split for this),
images that are in any classification validation/test split are excluded (use_for_seg_training, as train_seg.py),
official test split (1000) for the report.
Metrics: per-image mean Dice / Jaccard / thresholded Jaccard (same as train_seg.py, comparable with our U-Net) and
pixel-pooled DSC / IoU (the way the EGE-UNet paper computes them).

  python src/segmentation/train_egeunet.py train   --seg-manifest manifests/seg_isic2018.csv --out stage2/seg_ege
  python src/segmentation/train_egeunet.py predict --ckpt stage2/seg_ege/best.pt --mask-dir stage2/masks_ege --manifests manifests/*.csv
Speed: training images are decoded and resized once and kept in memory; prediction decodes images in parallel.
Masks are written at the same size convention as train_seg.py (short side 256, multiples of 32); no test-time
augmentation (one pass per image).
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from egeunet import EGEUNet  # noqa: E402
from train_seg import target_size  # noqa: E402

SIZE = 256


def build_model():
    return EGEUNet(num_classes=1, input_channels=3, c_list=[8, 16, 24, 32, 48, 64], bridge=True, gt_ds=True)


def minmax255(arr):
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / max(hi - lo, 1e-6) * 255.0


def _load_pair(args):
    """Decode one image/mask pair and resize both to 256x256 once (bilinear, as the official myResize)."""
    ip, mp = args
    im = Image.open(ip).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    mk = Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8), np.asarray(mk, dtype=np.uint8)


class SegDS(Dataset):
    """Images and masks are decoded and resized to 256x256 ONCE, in parallel, and kept in memory (~0.3 MB per pair).
    Augmentation then runs on 256x256 arrays. The official code feeds pre-converted arrays as well; resizing before
    the flips/rotation instead of after changes nothing but speed (ISIC originals are up to ~6000x4000 px)."""

    def __init__(self, df, train, angle, workers=8):
        pairs = list(zip(df["path"], df["mask_path"]))
        if workers > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                data = pool.map(_load_pair, pairs, chunksize=16)
        else:
            data = [_load_pair(p) for p in pairs]
        self.x = [d[0] for d in data]
        self.y = [d[1] for d in data]
        self.train, self.angle = train, angle

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = torch.from_numpy(minmax255(self.x[i])).permute(2, 0, 1)
        y = torch.from_numpy(self.y[i].astype(np.float32) / 255.0)[None]
        if self.train:
            if random.random() < 0.5:
                x, y = TF.hflip(x), TF.hflip(y)
            if random.random() < 0.5:
                x, y = TF.vflip(x), TF.vflip(y)
            if random.random() < 0.5:
                x, y = TF.rotate(x, self.angle), TF.rotate(y, self.angle)
        return x, y


class PredDS(Dataset):
    def __init__(self, ids, paths, out_dir):
        self.ids, self.paths, self.out_dir = list(ids), list(paths), out_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        tw, th = target_size(*im.size, SIZE)
        x = torch.from_numpy(minmax255(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)))).permute(2, 0, 1)
        return x, th, tw, os.path.join(self.out_dir, f"{self.ids[i]}.png")


def bce_dice(pred, target):
    n = pred.size(0)
    p, t = pred.view(n, -1), target.view(n, -1)
    bce = F.binary_cross_entropy(p, t)
    dice = 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).sum() / n
    return bce + dice


def gt_bce_dice(gt_pre, out, target):
    loss = bce_dice(out, target)
    for w, g in zip([0.1, 0.2, 0.3, 0.4, 0.5], gt_pre):
        loss = loss + w * bce_dice(g, target)
    return loss


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, jacs, losses = [], [], []
    tp = fp = fn = 0.0
    for x, y in loader:
        x, y = x.to(device).float(), y.to(device).float()
        gt_pre, out = model(x)
        losses.append(gt_bce_dice(gt_pre, out, y).item() * len(x))
        p, t = (out > 0.5).float(), (y >= 0.5).float()
        inter = (p * t).sum((1, 2, 3))
        ps, ts = p.sum((1, 2, 3)), t.sum((1, 2, 3))
        dices.append((2 * inter / (ps + ts).clamp(min=1e-6)).cpu())
        jacs.append((inter / (ps + ts - inter).clamp(min=1e-6)).cpu())
        tp, fp, fn = tp + inter.sum().item(), fp + (ps - inter).sum().item(), fn + (ts - inter).sum().item()
    d, j = torch.cat(dices).numpy(), torch.cat(jacs).numpy()
    return {"loss": float(np.sum(losses) / len(d)), "dice": float(d.mean()), "jaccard": float(j.mean()),
            "thresholded_jaccard": float(np.where(j >= 0.65, j, 0.0).mean()),
            "pooled_dsc": 2 * tp / max(2 * tp + fp + fn, 1), "pooled_iou": tp / max(tp + fp + fn, 1), "n": int(len(d))}


def train(a):
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.seg_manifest)
    # same leakage control as train_seg.py: no image that sits in a classification validation/test split
    df = df[df["use_for_seg_training"].astype(bool) & df["mask_path"].notna()]
    split = {s: df[df["seg_split"] == s] for s in ["training", "validation", "testing"]}
    if a.limit:
        split = {k: v.head(a.limit) for k, v in split.items()}
    print({k: len(v) for k, v in split.items()}, flush=True)
    angle = random.uniform(0, 360)
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda")
    dl_tr = DataLoader(SegDS(split["training"], True, angle, a.workers), batch_size=a.bs, shuffle=True,
                       persistent_workers=a.workers > 0, **kw)
    dl_va = DataLoader(SegDS(split["validation"], False, angle, a.workers), batch_size=16, **kw)
    dl_te = DataLoader(SegDS(split["testing"], False, angle, a.workers), batch_size=16, **kw)
    print("images cached in memory", flush=True)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    os.makedirs(a.out, exist_ok=True)
    best, hist = float("inf"), []
    for e in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device).float(), y.to(device).float()
            opt.zero_grad()
            gt_pre, out = model(x)
            loss = gt_bce_dice(gt_pre, out, y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        sch.step()
        v = evaluate(model, dl_va, device)
        hist.append({"epoch": e, "train_loss": tot / len(dl_tr.dataset), **{f"val_{k}": v[k] for k in
                                                                            ["loss", "dice", "jaccard"]}})
        pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
        if v["loss"] < best:
            best = v["loss"]
            torch.save({"state_dict": model.state_dict(), "epoch": e}, os.path.join(a.out, "best.pt"))
        if e % 10 == 0 or e == 1:
            print(f"ep {e:03d} train {hist[-1]['train_loss']:.4f} val loss {v['loss']:.4f} dice {v['dice']:.4f}",
                  flush=True)
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=device)
    model.load_state_dict(ck["state_dict"])
    res = {"model": "EGE-UNet", "best_epoch": ck["epoch"], "val": evaluate(model, dl_va, device),
           "test": evaluate(model, dl_te, device), "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
           "rotation_angle": angle}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


@torch.no_grad()
def predict(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=device)["state_dict"])
    for m in a.manifests:
        df = pd.read_csv(m)
        if "path" not in df.columns or "dataset" not in df.columns:
            continue
        df = df[df["path"].notna()]
        ds = str(df["dataset"].iloc[0])
        out_dir = os.path.join(a.mask_dir, ds)
        os.makedirs(out_dir, exist_ok=True)
        todo = [(i, p) for i, p in zip(df["image_id"], df["path"])
                if a.overwrite or not os.path.exists(os.path.join(out_dir, f"{i}.png"))]
        done = 0
        if todo:
            dl = DataLoader(PredDS([t[0] for t in todo], [t[1] for t in todo], out_dir), batch_size=32,
                            num_workers=a.workers, collate_fn=lambda b: b)
            for batch in dl:
                x = torch.stack([b[0] for b in batch]).to(device).float()
                probs = model(x)[1]
                for (_, th, tw, dst), pr in zip(batch, probs):
                    pr = F.interpolate(pr[None], size=(th, tw), mode="bilinear", align_corners=False)[0, 0]
                    Image.fromarray(((pr > 0.5).cpu().numpy() * 255).astype(np.uint8)).save(dst)
                    done += 1
        print(f"[{ds}] wrote {done} masks to {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seg-manifest", required=True)
    t.add_argument("--out", default="stage2/seg_ege")
    t.add_argument("--epochs", type=int, default=300)
    t.add_argument("--bs", type=int, default=8)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--limit", type=int, default=0, help="debug: cap images per split")
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--mask-dir", default="stage2/masks_ege")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
