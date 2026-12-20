#!/usr/bin/env python3
"""
Hand-crafted, interpretable lesion features from an image + predicted mask (numpy only).

Shape (prefix shape_), computed on the mask:
  area_frac, compactness (4*pi*A/P^2), asym_major / asym_minor / asym_mean (non-overlap after flipping
  about each principal axis, as a fraction of area), elongation (minor/major axis), radial_cv (coefficient
  of variation of boundary-to-centroid distance: border irregularity), border_touch (fraction of the image
  frame covered by lesion: lesion cut off by the field of view).
Colour (prefix color_), computed in CIE Lab:
  lesion mean / std of L, a, b; surrounding-skin mean of L, a, b; lesion-skin contrast (dL, da, db, dE);
  variegation (mean per-pixel distance to the lesion mean colour); fractions of lesion pixels nearest to six
  APPROXIMATE reference colours (white, red, light brown, dark brown, blue-grey, black). The anchors are
  rough RGB prototypes, not clinically calibrated values.
Quality: mask_ok = 0 when the mask is degenerate (< 0.5% or > 95% of the image); feature agents abstain then.

Usage: python src/agents/extract_features.py --manifests manifests/*.csv --mask-dir masks --out features
       -> features/<dataset>.csv (image_id + feature columns)
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

REF_RGB = {  # approximate prototypes only
    "white": (235, 230, 225), "red": (190, 60, 60), "light_brown": (180, 120, 80),
    "dark_brown": (100, 60, 40), "blue_grey": (110, 120, 140), "black": (35, 30, 30),
}


def rgb2lab(rgb):
    """sRGB uint8 (..., 3) -> CIE Lab (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


REF_LAB = rgb2lab(np.array(list(REF_RGB.values()), dtype=np.uint8))


def perimeter_pixels(m):
    pad = np.pad(m, 1)
    inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return m & ~inner


def asymmetry(m):
    """Rotate the mask so its major axis is horizontal, centre it on its centroid, then measure the
    non-overlapping area after flipping about the major axis and about the minor axis."""
    ys, xs = np.nonzero(m)
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], 1)
    evals, evecs = np.linalg.eigh(np.cov(pts.T))        # ascending; columns are (x, y) directions
    vx, vy = evecs[:, -1]
    angle = np.degrees(np.arctan2(vy, vx))
    rot = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).rotate(angle, resample=Image.NEAREST,
                                                                         expand=True)) > 127
    ry, rx = np.nonzero(rot)
    cy, cx = int(round(ry.mean())), int(round(rx.mean()))
    hh = max(cy, rot.shape[0] - cy) + 1
    hw = max(cx, rot.shape[1] - cx) + 1
    canvas = np.zeros((2 * hh + 1, 2 * hw + 1), dtype=bool)
    canvas[hh - cy:hh - cy + rot.shape[0], hw - cx:hw - cx + rot.shape[1]] = rot
    area = canvas.sum()
    a_major = float((canvas & ~canvas[::-1, :]).sum() / area)   # flip about the horizontal (major) axis
    a_minor = float((canvas & ~canvas[:, ::-1]).sum() / area)   # flip about the vertical (minor) axis
    elong = float(np.sqrt(max(evals[0], 1e-9) / max(evals[-1], 1e-9)))
    cyy, cxx = np.cov(np.stack(np.nonzero(canvas)))[[0, 1], [0, 1]]  # var(y), var(x) after rotation
    return a_major, a_minor, elong, bool(cxx >= cyy)


def features(img, mask):
    h, w = mask.shape
    m = mask > 127
    a = m.mean()
    out = {"mask_ok": int(0.005 <= a <= 0.95), "shape_area_frac": float(a)}
    if not out["mask_ok"]:
        return out
    per = perimeter_pixels(m)
    pad = np.pad(m, 1)
    crack = (pad[1:, :] != pad[:-1, :]).sum() + (pad[:, 1:] != pad[:, :-1]).sum()
    P = crack * np.pi / 4          # crack length overestimates a smooth boundary by ~4/pi
    A = m.sum()
    out["shape_compactness"] = float(4 * np.pi * A / max(P, 1) ** 2)
    am, an, el, _ = asymmetry(m)
    out.update(shape_asym_major=am, shape_asym_minor=an, shape_asym_mean=(am + an) / 2, shape_elongation=el)
    ys, xs = np.nonzero(m)
    by, bx = np.nonzero(per)
    r = np.hypot(by - ys.mean(), bx - xs.mean())
    out["shape_radial_cv"] = float(r.std() / max(r.mean(), 1e-6))
    frame = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    out["shape_border_touch"] = float(frame.mean())

    lab = rgb2lab(np.asarray(img))
    les, skin = lab[m], lab[~m]
    mu, sd = les.mean(0), les.std(0)
    mu_s = skin.mean(0) if len(skin) > 50 else mu
    for i, ch in enumerate("Lab"):
        out[f"color_lesion_mean_{ch}"] = float(mu[i])
        out[f"color_lesion_std_{ch}"] = float(sd[i])
        out[f"color_skin_mean_{ch}"] = float(mu_s[i])
        out[f"color_contrast_d{ch}"] = float(mu[i] - mu_s[i])
    out["color_contrast_dE"] = float(np.linalg.norm(mu - mu_s))
    out["color_variegation"] = float(np.linalg.norm(les - mu, axis=1).mean())
    d = np.linalg.norm(les[:, None, :] - REF_LAB[None], axis=2)
    nearest = d.argmin(1)
    for k, name in enumerate(REF_RGB):
        out[f"color_frac_{name}"] = float((nearest == k).mean())
    out["color_n_refs_over5pct"] = int(sum(out[f"color_frac_{n}"] > 0.05 for n in REF_RGB))
    return out


def _one(args):
    iid, p, mp = args
    if not os.path.exists(mp):
        return {"image_id": iid, "mask_ok": 0, "_missing": 1}
    try:
        mask = np.asarray(Image.open(mp).convert("L"))
        img = Image.open(p).convert("RGB").resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)
        return {"image_id": iid, **features(img, mask)}
    except Exception as e:  # a corrupt file should not stop the whole dataset
        return {"image_id": iid, "mask_ok": 0, "_error": str(e)[:100]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--mask-dir", default="masks")
    ap.add_argument("--out", default="features")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for mf in a.manifests:
        df = pd.read_csv(mf)
        df = df[df["path"].notna()]
        ds = str(df["dataset"].iloc[0])
        jobs = [(iid, p, os.path.join(a.mask_dir, ds, f"{iid}.png")) for iid, p in zip(df["image_id"], df["path"])]
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                rows = pool.map(_one, jobs, chunksize=64)
        else:
            rows = [_one(j) for j in jobs]
        missing = sum(r.pop("_missing", 0) for r in rows)
        errors = sum(1 for r in rows if r.pop("_error", None))
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(a.out, f"{ds}.csv"), index=False)
        print(f"[{ds}] {len(out)} rows | mask missing {missing} | read errors {errors} | degenerate masks "
              f"{int((out['mask_ok'] == 0).sum())} | {out.shape[1] - 1} columns -> {a.out}/{ds}.csv")


if __name__ == "__main__":
    main()
