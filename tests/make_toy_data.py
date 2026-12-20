#!/usr/bin/env python3
"""Synthetic toy data for the smoke test: small "dermoscopic" images, lesion masks, patient metadata and a manifest in
the same format as src/data/prepare_data.py writes. It only checks that the code runs end to end; the numbers mean
nothing.

  3 imbalanced classes (60 / 25 / 15 %), each with its own lesion shape, colour and typical age / site
  about 10 % of the cases have no metadata at all (the metadata agent abstains), a few have one field missing
  2 masks are empty (the shape and colour agents abstain)

The dataset is called "derm7pt" so that scripts with a fixed list of dataset names (tiered.py) accept it.

Usage: python tests/make_toy_data.py --out /tmp/lopagents_toy [--n 240] [--size 96]
Writes <out>/images/*.jpg, <out>/masks/derm7pt/*.png and <out>/manifests/derm7pt.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

CLASSES = [  # label, share, lesion RGB, shape, mean age, likely site
    ("NV", 0.60, (120, 80, 55), "round", 35, "trunk"),
    ("MEL", 0.25, (55, 35, 40), "irregular", 60, "back"),
    ("BCC", 0.15, (205, 130, 140), "elongated", 70, "head/neck"),
]
SITES = ["trunk", "back", "head/neck", "lower extremity", "upper extremity"]


def lesion_polygon(kind, size, rng):
    c = size / 2 + rng.normal(0, size * 0.04, 2)
    r = size * rng.uniform(0.18, 0.28)
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if kind == "round":
        rad = r * (1 + 0.04 * rng.normal(size=t.size))
        sx, sy = 1.0, 1.0
    elif kind == "irregular":
        rad = r * (1 + 0.25 * np.sin(5 * t + rng.uniform(0, 6)) + 0.12 * rng.normal(size=t.size))
        sx, sy = 1.0, 1.0
    else:
        rad = r * (1 + 0.05 * rng.normal(size=t.size))
        sx, sy = 1.5, 0.55
    a = rng.uniform(0, np.pi)
    x, y = sx * rad * np.cos(t), sy * rad * np.sin(t)
    x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    return list(zip(c[0] + x, c[1] + y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks", "derm7pt"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "manifests"), exist_ok=True)
    rows = []
    for i in range(a.n):
        y = int(rng.choice(len(CLASSES), p=[c[1] for c in CLASSES]))
        label, _, col, kind, age, site = CLASSES[y]
        skin = np.array([228, 190, 165]) + rng.normal(0, 8, 3)
        img = Image.new("RGB", (a.size, a.size), tuple(int(v) for v in skin))
        mask = Image.new("L", (a.size, a.size), 0)
        poly = lesion_polygon(kind, a.size, rng)
        ImageDraw.Draw(img).polygon(poly, fill=tuple(int(v + rng.normal(0, 10)) for v in col))
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        img = img.filter(ImageFilter.GaussianBlur(1.2))
        arr = np.clip(np.asarray(img, float) + rng.normal(0, 6, (a.size, a.size, 3)), 0, 255).astype(np.uint8)
        iid = f"toy_{i:04d}"
        path = os.path.abspath(os.path.join(a.out, "images", f"{iid}.jpg"))
        Image.fromarray(arr).save(path, quality=92)
        if i in (5, 17):                                   # degenerate masks -> shape/colour agents abstain
            mask = Image.new("L", (a.size, a.size), 0)
        mask.save(os.path.join(a.out, "masks", "derm7pt", f"{iid}.png"))
        split = ("train", "val", "test")[int(rng.choice(3, p=[0.5, 0.25, 0.25]))]
        rec = {"dataset": "derm7pt", "image_id": iid, "path": path, "label": label, "y": y, "split": split,
               "age": float(np.clip(rng.normal(age, 10), 5, 95)), "sex": str(rng.choice(["male", "female"])),
               "site": site if rng.random() < 0.6 else str(rng.choice(SITES))}
        u = rng.random()
        if u < 0.10:                                       # whole record missing -> metadata agent abstains
            rec.update(age=np.nan, sex="unknown", site="unknown")
        elif u < 0.20:                                     # one field missing
            rec.update(**{str(rng.choice(["sex", "site"])): "unknown"})
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["age_missing"] = df["age"].isna().astype(int)
    df["sex_missing"] = (df["sex"] == "unknown").astype(int)
    df["site_missing"] = (df["site"] == "unknown").astype(int)
    df.to_csv(os.path.join(a.out, "manifests", "derm7pt.csv"), index=False)
    print(f"toy data: {len(df)} images -> {a.out}")
    print(pd.crosstab(df["label"], df["split"]).to_string())


if __name__ == "__main__":
    main()
