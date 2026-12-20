#!/usr/bin/env python3
"""
Build leakage-checked manifests for ISIC 2018, ISIC 2019, Derm7pt and MILK10k.

Reads only. Writes:
  <out>/isic2018.csv, isic2019.csv, derm7pt.csv, milk10k.csv
  <out>/classes.json   (class order per dataset -> integer label y)
  <out>/report.txt     (counts, missing metadata, leakage and duplicate checks)
  <out>/seg_isic2018.csv (with --seg-root: image/mask pairs + held-out exclusion flags)

Example:
  python src/data/prepare_data.py --root /path/to/classification/data \
      --seg-root /path/to/segmentation/isic2018 \
      --out ./manifests --seed 42 --hash --regroup-isic2019

Expected layout under --root:
  isic2018/{train,val,test}/<CLASS>/*.jpg + ISIC2018_Task3_* csv files
  isic2019/{train,val,test}/<CLASS>/*.jpg + ISIC_2019_* csv + isic2019_{train,val}.csv
  derm7pt/images/<folder>/*.jpg + derm7pt/meta/{meta.csv,train,valid,test}_indexes.csv
  MILK10K/MILK10k_Training_Input/<lesion_id>/*.jpg + MILK10k_* csv files

Only numpy and pandas are required.
"""
import argparse
import hashlib
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png"}

# ----------------------------------------------------------------------------
# Class definitions (order defines integer label y)
# ----------------------------------------------------------------------------
CLASSES = {
    "isic2018": ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"],
    "isic2019": ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"],
    "derm7pt": ["BCC", "MEL", "MISC", "NEV", "SK"],
    "milk10k": ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH",
                "MEL", "NV", "SCCKA", "VASC"],
}
FOLDER2LABEL = {
    "isic2018": {"ACK": "AKIEC", "AKIEC": "AKIEC", "BCC": "BCC", "BKL": "BKL",
                 "DF": "DF", "MEL": "MEL", "NV": "NV", "VASC": "VASC"},
    "isic2019": {"ACK": "AK", "AK": "AK", "BCC": "BCC", "BKL": "BKL", "DF": "DF",
                 "MEL": "MEL", "NV": "NV", "SCC": "SCC", "VASC": "VASC"},
}

# ----------------------------------------------------------------------------
# Metadata harmonisation
# ----------------------------------------------------------------------------
# Coarse anatomic site shared by all datasets. The original value is kept in site_fine.
SITE_COARSE = ["head_neck", "torso", "upper_ext", "lower_ext", "acral", "genital_oral", "unknown"]
SITE_EXPLICIT = {
    # ISIC anatom_site_general
    "anterior torso": "torso", "posterior torso": "torso", "lateral torso": "torso",
    "torso": "torso", "head/neck": "head_neck", "upper extremity": "upper_ext",
    "lower extremity": "lower_ext", "palms/soles": "acral", "oral/genital": "genital_oral",
    # HAM10000 localization
    "abdomen": "torso", "back": "torso", "chest": "torso", "trunk": "torso",
    "face": "head_neck", "scalp": "head_neck", "ear": "head_neck", "neck": "head_neck",
    "hand": "upper_ext", "foot": "lower_ext", "acral": "acral", "genital": "genital_oral",
    # Derm7pt location
    "head neck": "head_neck", "upper limbs": "upper_ext", "lower limbs": "lower_ext",
    "buttocks": "torso", "genital areas": "genital_oral",
    # common unknowns
    "unknown": "unknown", "": "unknown", "nan": "unknown",
}
SITE_KEYWORDS = [  # fallback for vocabularies not listed above (e.g. MILK10k)
    (("palm", "sole", "acral", "nail"), "acral"),
    (("genital", "oral", "mucos", "lip"), "genital_oral"),
    (("head", "face", "neck", "scalp", "ear", "nose"), "head_neck"),
    (("upper", "arm", "hand", "shoulder", "forearm"), "upper_ext"),
    (("lower", "leg", "foot", "thigh", "knee", "buttock"), "lower_ext"),
    (("torso", "trunk", "back", "chest", "abdomen", "flank"), "torso"),
]
UNMAPPED_SITES = defaultdict(set)


def coarse_site(value, dataset):
    v = "" if pd.isna(value) else str(value).strip().lower()
    if v in SITE_EXPLICIT:
        return SITE_EXPLICIT[v]
    for keys, target in SITE_KEYWORDS:
        if any(k in v for k in keys):
            return target
    UNMAPPED_SITES[dataset].add(v)
    return "unknown"


def norm_sex(value):
    v = "" if pd.isna(value) else str(value).strip().lower()
    return v if v in ("male", "female") else "unknown"


def norm_age(value):
    try:
        a = float(value)
        return a if 0 <= a <= 110 else np.nan
    except (TypeError, ValueError):
        return np.nan


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def scan_class_folders(split_dir, folder_map):
    """Rows (image_id, path, label) from <split_dir>/<CLASS>/<img>."""
    rows, unknown = [], set()
    if not os.path.isdir(split_dir):
        return rows, unknown
    for cls in sorted(os.listdir(split_dir)):
        cdir = os.path.join(split_dir, cls)
        if not os.path.isdir(cdir):
            continue
        if cls not in folder_map:
            unknown.add(cls)
            continue
        for fn in sorted(os.listdir(cdir)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in IMG_EXT:
                rows.append((stem, os.path.join(cdir, fn), folder_map[cls]))
    return rows, unknown


def base_id(image_id):
    """ISIC_0000096_downsampled -> ISIC_0000096 (for metadata joins)."""
    return str(image_id).replace("_downsampled", "")


def grouped_stratified_split(df, label_col, group_col, fracs, seed):
    """Assign each group to a split, stratified by the group's majority label.
    Every split gets at least one group of a class when the class has >= len(fracs) groups."""
    rng = np.random.default_rng(seed)
    names = list(fracs)
    glabel = df.groupby(group_col)[label_col].agg(lambda s: s.value_counts().index[0])
    assign = {}
    for _, gids in glabel.groupby(glabel):
        ids = gids.index.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        counts = [int(np.floor(fracs[k] * n)) for k in names]
        counts[0] = n - sum(counts[1:])  # remainder to the first split (train)
        for j in range(1, len(names)):
            if counts[j] == 0 and n >= len(names) and counts[0] > 1:
                counts[j], counts[0] = 1, counts[0] - 1
        start = 0
        for k, c in zip(names, counts):
            for g in ids[start:start + c]:
                assign[g] = k
            start += c
    return df[group_col].map(assign)


def stratified_folds(df, label_col, group_col, k, seed):
    """Round-robin assignment of shuffled groups to k folds within each class (group-level)."""
    rng = np.random.default_rng(seed)
    glabel = df.groupby(group_col)[label_col].agg(lambda s: s.value_counts().index[0])
    assign = {}
    offset = 0
    for _, gids in glabel.groupby(glabel):
        ids = gids.index.to_numpy().copy()
        rng.shuffle(ids)
        for i, g in enumerate(ids):
            assign[g] = (i + offset) % k
        offset += len(ids)  # rotate start so small classes do not all begin at fold 0
    return df[group_col].map(assign)


def unify_duplicate_groups(df, mask):
    """Put exact-duplicate images (same md5) into the same group (union-find over group ids)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sub = df[mask & df["md5"].notna()]
    merged = 0
    for _, g in sub.groupby("md5"):
        gs = list(pd.unique(g["group"]))
        for x in gs[1:]:
            a, b = find(gs[0]), find(x)
            if a != b:
                parent[b] = a
                merged += 1
    df.loc[mask, "group"] = df.loc[mask, "group"].map(find)
    return merged


def add_md5(df, col="path"):
    df["md5"] = df[col].map(lambda p: md5(p) if isinstance(p, str) and os.path.exists(p) else np.nan)
    return df


def fill_meta_from_duplicates(target, source, log):
    """Copy age/sex/site_fine from byte-identical images in another dataset where target lacks them."""
    src = source[source["md5"].notna()].drop_duplicates("md5").set_index("md5")
    n = 0
    for col, missing in (("age", target["age"].isna()), ("sex", target["sex"] == "unknown"),
                         ("site_fine", target["site"] == "unknown")):
        fill = target.loc[missing, "md5"].map(src[col]) if col in src else pd.Series(dtype=object)
        ok = fill.notna() & (fill.astype(str) != "unknown")
        target.loc[fill[ok].index, col] = fill[ok]
        n += int(ok.sum())
    return n


def refresh_meta(df, dataset):
    df["age"] = df["age"].map(norm_age)
    df["sex"] = df["sex"].map(norm_sex)
    df["site"] = df["site_fine"].map(lambda v: coarse_site(v, dataset))
    df["age_missing"] = df["age"].isna().astype(int)
    df["sex_missing"] = (df["sex"] == "unknown").astype(int)
    df["site_missing"] = (df["site"] == "unknown").astype(int)
    return df


ISIC_ID = re.compile(r"(ISIC_\d{7})", re.IGNORECASE)


def build_seg(seg_root, cls_frames, do_hash, log):
    """Pair ISIC 2018 Task 1 images with masks; flag images that are in any classification val/test split."""
    def scan(sub):
        out = {}
        base = os.path.join(seg_root, sub)
        if not os.path.isdir(base):
            return out
        for split in os.listdir(base):
            for dp, _, fns in os.walk(os.path.join(base, split)):
                for fn in fns:
                    m = ISIC_ID.search(fn)
                    if m and os.path.splitext(fn)[1].lower() in IMG_EXT:
                        out[m.group(1).upper()] = (split.lower(), os.path.join(dp, fn))
        return out

    imgs, masks = scan("images"), scan("annotations")
    if not imgs:
        log(f"[seg] no images found under {seg_root}/images/<split>/")
        return None
    rows = [{"image_id": iid, "seg_split": sp, "path": p,
             "mask_path": masks.get(iid, (None, np.nan))[1]} for iid, (sp, p) in sorted(imgs.items())]
    seg = pd.DataFrame(rows)
    held = pd.concat([f[f["split"].isin(["val", "test", "benchmark"])] for f in cls_frames])
    held_ids = set(held["image_id"].map(lambda x: base_id(x).upper()))
    seg["in_cls_heldout_id"] = seg["image_id"].isin(held_ids)
    if do_hash:
        add_md5(seg)
        held_md5 = set(held["md5"].dropna())
        seg["in_cls_heldout_md5"] = seg["md5"].isin(held_md5)
    else:
        seg["in_cls_heldout_md5"] = False
    seg["in_cls_heldout"] = seg["in_cls_heldout_id"] | seg["in_cls_heldout_md5"]
    seg["use_for_seg_training"] = seg["mask_path"].notna() & ~seg["in_cls_heldout"]
    log("\n==================== segmentation (ISIC 2018 Task 1)")
    log(pd.crosstab(seg["seg_split"], [seg["use_for_seg_training"]], margins=True)
        .rename(columns={True: "usable", False: "excluded"}).to_string())
    log(f"  images without a mask: {int(seg['mask_path'].isna().sum())} | "
        f"masks without an image: {len(set(masks) - set(imgs))}")
    log(f"  excluded because the image is in a classification val/test split: "
        f"{int(seg['in_cls_heldout'].sum())} (by id {int(seg['in_cls_heldout_id'].sum())}, "
        f"by md5 {int(seg['in_cls_heldout_md5'].sum())})")
    return seg


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def add_y(df, dataset):
    order = CLASSES[dataset]
    df["y"] = df["label"].map({c: i for i, c in enumerate(order)})
    return df


def finalize(df, dataset):
    df.insert(0, "dataset", dataset)
    df["age"] = df["age"].map(norm_age)
    df["sex"] = df["sex"].map(norm_sex)
    df["site"] = df["site_fine"].map(lambda v: coarse_site(v, dataset))
    df["age_missing"] = df["age"].isna().astype(int)
    df["sex_missing"] = (df["sex"] == "unknown").astype(int)
    df["site_missing"] = (df["site"] == "unknown").astype(int)
    if "group" not in df:
        df["group"] = np.nan
    df["lesion_id_known"] = df["group"].notna().astype(int)
    df["group"] = df["group"].fillna(df["image_id"])  # images without a lesion id form their own group
    return add_y(df, dataset)


def merge_extra_metadata(df, extra):
    """Fill missing age/sex/site from user-supplied CSVs keyed by image id."""
    if extra is None or extra.empty:
        return df
    key = df["image_id"].map(base_id)
    for col in ("age", "sex", "site_fine"):
        if col in extra:
            fill = key.map(extra[col])
            df[col] = df[col].where(df[col].notna() & (df[col].astype(str) != ""), fill)
    return df


def load_extra_metadata(paths):
    frames = []
    for p in paths or []:
        e = pd.read_csv(p)
        idcol = next(c for c in ("image", "image_id", "isic_id") if c in e)
        out = pd.DataFrame({"image_id": e[idcol].map(base_id)})
        for src, dst in (("age_approx", "age"), ("age", "age"), ("sex", "sex"),
                         ("anatom_site_general", "site_fine"), ("localization", "site_fine"),
                         ("site", "site_fine")):
            if src in e and dst not in out:
                out[dst] = e[src].values
        frames.append(out)
    if not frames:
        return None
    return pd.concat(frames).drop_duplicates("image_id").set_index("image_id")


# ----------------------------------------------------------------------------
# Dataset builders
# ----------------------------------------------------------------------------
def build_isic2018(root, log, extra):
    d = os.path.join(root, "isic2018")
    rows = []
    for split in ("train", "val", "test"):
        r, unk = scan_class_folders(os.path.join(d, split), FOLDER2LABEL["isic2018"])
        if unk:
            log(f"[isic2018] WARNING unknown class folders in {split}: {sorted(unk)}")
        rows += [(i, p, l, split) for i, p, l in r]
    df = pd.DataFrame(rows, columns=["image_id", "path", "label", "split"])

    grp = os.path.join(d, "ISIC2018_Task3_Training_LesionGroupings.csv")
    if os.path.exists(grp):  # lesion_id only; diagnosis_confirm_type is NOT used (label leak)
        g = pd.read_csv(grp).set_index("image")["lesion_id"]
        df["group"] = df["image_id"].map(g)
    sites = []
    for f in ("ISIC2018_Task3_Training_Supplement.csv", "ISIC2018_Task3_Validation_Supplement.csv",
              "ISIC2018_Task3_Test_Supplement.csv"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            sites.append(pd.read_csv(p)[["image", "localization"]])
    site_map = pd.concat(sites).drop_duplicates("image").set_index("image")["localization"] if sites else {}
    df["site_fine"] = df["image_id"].map(site_map)
    df["age"], df["sex"] = np.nan, np.nan
    # ISIC 2018 images are re-released inside ISIC 2019 with the same ids, so the ISIC 2019
    # metadata files supply age/sex (and site where the 2018 supplement has none).
    auto = [os.path.join(root, "isic2019", f) for f in
            ("ISIC_2019_Training_Metadata.csv", "ISIC_2019_Test_Metadata.csv")]
    auto = [p for p in auto if os.path.exists(p)]
    if auto:
        df = merge_extra_metadata(df, load_extra_metadata(auto))
        log(f"[isic2018] age/sex/site filled by image id from: {[os.path.basename(p) for p in auto]}")
    df = merge_extra_metadata(df, extra)
    return finalize(df, "isic2018")


def build_isic2019(root, log, extra):
    d = os.path.join(root, "isic2019")
    rows = []
    for split in ("train", "val", "test"):
        r, unk = scan_class_folders(os.path.join(d, split), FOLDER2LABEL["isic2019"])
        if unk:
            log(f"[isic2019] WARNING unknown class folders in {split}: {sorted(unk)}")
        rows += [(i, p, l, split) for i, p, l in r]
    df = pd.DataFrame(rows, columns=["image_id", "path", "label", "split"])
    cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]

    # Cross-check folder labels against the CSVs.
    checks = [("isic2019_train.csv", "train"), ("isic2019_val.csv", "val"),
              ("ISIC_2019_Test_GroundTruth.csv", "test")]
    for f, split in checks:
        p = os.path.join(d, f)
        if not os.path.exists(p):
            log(f"[isic2019] note: {f} not found, skipping label cross-check for {split}")
            continue
        g = pd.read_csv(p)
        if "UNK" in g:
            n_unk = int((g["UNK"] == 1).sum())
            log(f"[isic2019] {f}: {n_unk} UNK images (out-of-distribution class) excluded")
            g = g[g["UNK"] != 1]
        g["gt"] = g[cols].values.argmax(1)
        g["gt"] = g["gt"].map(dict(enumerate(cols)))
        gt = g.set_index(g["image"].map(base_id))["gt"]
        sub = df[df["split"] == split]
        mapped = sub["image_id"].map(base_id).map(gt)
        n_missing_csv = int(mapped.isna().sum())
        n_mismatch = int((mapped.notna() & (mapped != sub["label"])).sum())
        n_missing_folder = len(set(gt.index) - set(sub["image_id"].map(base_id)))
        log(f"[isic2019] {split}: {len(sub)} images in folders | not in {f}: {n_missing_csv} | "
            f"label mismatch: {n_mismatch} | in csv but not in folders: {n_missing_folder}")

    meta = []
    for f in ("ISIC_2019_Training_Metadata.csv", "ISIC_2019_Test_Metadata.csv"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            meta.append(pd.read_csv(p))
    m = pd.concat(meta).drop_duplicates("image")
    m["image"] = m["image"].map(base_id)
    m = m.set_index("image")
    key = df["image_id"].map(base_id)
    df["age"] = key.map(m["age_approx"])
    df["sex"] = key.map(m["sex"])
    df["site_fine"] = key.map(m["anatom_site_general"])
    df["group"] = key.map(m["lesion_id"]) if "lesion_id" in m else np.nan
    df = merge_extra_metadata(df, extra)
    return finalize(df, "isic2019")


DERM7PT_CONCEPTS = ["pigment_network", "streaks", "pigmentation", "regression_structures",
                    "dots_and_globules", "blue_whitish_veil", "vascular_structures"]


def derm7pt_dx5(d):
    d = str(d).strip().lower()
    if d == "basal cell carcinoma":
        return "BCC"
    if d.startswith("melanoma"):
        return "MEL"
    if "nevus" in d:
        return "NEV"
    if d == "seborrheic keratosis":
        return "SK"
    return "MISC"


def build_derm7pt(root, log):
    d = os.path.join(root, "derm7pt")
    meta = pd.read_csv(os.path.join(d, "meta", "meta.csv"))
    img_root = os.path.join(d, "images")
    lower_index = {}
    for dp, _, fns in os.walk(img_root):
        for fn in fns:
            full = os.path.join(dp, fn)
            lower_index[os.path.relpath(full, img_root).lower()] = full

    def resolve(rel):
        if pd.isna(rel):
            return np.nan
        p = os.path.join(img_root, rel)
        return p if os.path.exists(p) else lower_index.get(str(rel).lower(), np.nan)

    split = pd.Series(index=meta.index, dtype=object)
    for name, f in (("train", "train_indexes.csv"), ("val", "valid_indexes.csv"),
                    ("test", "test_indexes.csv")):
        idx = pd.read_csv(os.path.join(d, "meta", f))["indexes"].values  # 0-based row positions
        split.iloc[idx] = name

    df = pd.DataFrame({
        "image_id": "derm7pt_" + meta["case_num"].astype(str),
        "path": meta["derm"].map(resolve),
        # clinical image is missing when the release copied the derm image into the clinic column
        "clinic_path": np.where(meta["clinic"] == meta["derm"], np.nan, meta["clinic"].map(resolve)),
        "label": meta["diagnosis"].map(derm7pt_dx5),
        "split": split.values,
        "age": np.nan,
        "sex": meta["sex"],
        "site_fine": meta["location"],
        "elevation": meta["elevation"],
        "eval_diagnosis_full": meta["diagnosis"],          # analysis only, never an input
        "eval_difficulty": meta["level_of_diagnostic_difficulty"],  # analysis only
    })
    for c in DERM7PT_CONCEPTS:  # training targets for concept agents, never test-time inputs
        df["concept_" + c] = meta[c].values
    # Dropped on purpose: management (label leak), seven_point_score (sum of concepts),
    # case_id / notes (bookkeeping).
    n_bad = int(df["path"].isna().sum())
    n_noclin = int(df["clinic_path"].isna().sum())
    log(f"[derm7pt] cases: {len(df)} | dermoscopic path not found: {n_bad} | "
        f"no separate clinical image: {n_noclin}")
    if split.isna().any():
        log(f"[derm7pt] WARNING {int(split.isna().sum())} cases not in any split file")
    return finalize(df, "derm7pt")


MONET_COLS = ["MONET_ulceration_crust", "MONET_hair", "MONET_vasculature_vessels", "MONET_erythema",
              "MONET_pigmented", "MONET_gel_water_drop_fluid_dermoscopy_liquid",
              "MONET_skin_markings_pen_ink_purple_pen"]


def build_milk10k(root, log, seed, fracs):
    d = os.path.join(root, "MILK10K")
    if not os.path.isdir(d):
        log("[milk10k] folder not found, skipped")
        return None

    def lesion_rows(meta_csv, input_dir, has_gt):
        m = pd.read_csv(os.path.join(d, meta_csv))
        out = []
        for lid, g in m.groupby("lesion_id"):
            der = g[g["image_type"].str.lower().str.startswith("dermoscopic")]
            cli = g[g["image_type"].str.lower().str.startswith("clinical")]
            row = {"image_id": lid, "group": lid}
            for tag, sub in (("", der), ("clinic_", cli)):
                if len(sub):
                    r = sub.iloc[0]
                    p = os.path.join(d, input_dir, lid, f"{r['isic_id']}.jpg")
                    if not os.path.exists(p):  # fall back to a case-insensitive stem match
                        ldir = os.path.join(d, input_dir, lid)
                        hits = [f for f in (os.listdir(ldir) if os.path.isdir(ldir) else [])
                                if os.path.splitext(f)[0].lower() == str(r["isic_id"]).lower()]
                        p = os.path.join(ldir, hits[0]) if hits else np.nan
                    row[f"{tag}path"] = p
                    for c in MONET_COLS:
                        if c in r:
                            row[f"{tag}monet_{c[6:]}"] = r[c]
                else:
                    row[f"{tag}path"] = np.nan
            r0 = g.iloc[0]
            row.update(age=r0.get("age_approx"), sex=r0.get("sex"), site_fine=r0.get("site"),
                       skin_tone=r0.get("skin_tone_class"))
            # Dropped: image_manipulation, attribution, license (not diagnostic / possible confounders)
            out.append(row)
        return pd.DataFrame(out)

    tr = lesion_rows("MILK10k_Training_Metadata.csv", "MILK10k_Training_Input", True)
    gt = pd.read_csv(os.path.join(d, "MILK10k_Training_GroundTruth.csv")).set_index("lesion_id")
    cls = CLASSES["milk10k"]
    vals = gt[cls].values
    non_onehot = int(((vals.max(1) < 1.0) | ((vals > 0).sum(1) > 1)).sum())
    if non_onehot:
        log(f"[milk10k] WARNING {non_onehot} lesions with soft/multi labels; argmax used")
    gt["label"] = pd.Series(vals.argmax(1), index=gt.index).map(dict(enumerate(cls)))
    tr["label"] = tr["image_id"].map(gt["label"])
    supp = os.path.join(d, "MILK10k_Training_Supplement.csv")
    if os.path.exists(supp):  # only diagnosis_full kept, for analysis; confirm_type/thickness dropped
        s = pd.read_csv(supp).set_index("isic_id")["diagnosis_full"]
        m = pd.read_csv(os.path.join(d, "MILK10k_Training_Metadata.csv"))
        der = m[m["image_type"].str.lower().str.startswith("dermoscopic")].set_index("lesion_id")["isic_id"]
        tr["eval_diagnosis_full"] = tr["image_id"].map(der).map(s)
    tr["split"] = grouped_stratified_split(tr, "label", "group", fracs, seed).values

    frames = [tr]
    if os.path.exists(os.path.join(d, "MILK10k_Test_Metadata.csv")):
        te = lesion_rows("MILK10k_Test_Metadata.csv", "MILK10k_Test_Input", False)
        te["label"], te["split"] = np.nan, "benchmark"  # hidden labels (ISIC leaderboard)
        frames.append(te)
    df = pd.concat(frames, ignore_index=True)
    log(f"[milk10k] lesions: train-set {len(tr)}, benchmark {len(df) - len(tr)} | "
        f"dermoscopic path not found: {int(df['path'].isna().sum())} | "
        f"clinical path not found: {int(df['clinic_path'].isna().sum())}")
    return finalize(df, "milk10k")


# ----------------------------------------------------------------------------
# Checks and report
# ----------------------------------------------------------------------------
def report_dataset(df, name, log):
    log(f"\n==================== {name}: {len(df)} rows")
    lab = df[df["label"].notna()]
    tab = pd.crosstab(lab["label"], lab["split"], margins=True)
    log(tab.to_string())
    for s, sub in lab.groupby("split"):
        vc = sub["label"].value_counts()
        log(f"  {s}: imbalance ratio (max/min class) = {vc.max() / max(vc.min(), 1):.1f}")
    miss = df.groupby("split")[["age_missing", "sex_missing", "site_missing"]].mean().round(3)
    log("  fraction missing metadata:\n" + miss.to_string())
    log(f"  path missing: {int(df['path'].isna().sum())} | unmapped label: "
        f"{int((df['label'].notna() & df['y'].isna()).sum())}")
    # lesion leakage across splits
    g = df.groupby("group")["split"].nunique()
    leak = int((g > 1).sum())
    n_leak_rows = int(df["group"].isin(g[g > 1].index).sum())
    log(f"  rows with a known lesion id: {int(df['lesion_id_known'].sum())} | "
        f"lesions spanning >1 split: {leak} ({n_leak_rows} rows)")
    if UNMAPPED_SITES.get(name):
        log(f"  site values mapped to 'unknown' (please check): {sorted(UNMAPPED_SITES[name])}")


def duplicate_check(frames, log):
    log("\n==================== exact-duplicate check (md5 of image bytes)")
    allr = pd.concat([f[["dataset", "split", "image_id", "md5"]] for f in frames], ignore_index=True)
    allr = allr[allr["md5"].notna()]
    dup = allr[allr.duplicated("md5", keep=False)]
    within, examples = 0, []
    across = defaultdict(int)
    for _, g in dup.groupby("md5"):
        for ds, gd in g.groupby("dataset"):
            if gd["split"].nunique() > 1:
                within += 1
                if len(examples) < 10:
                    examples.append(list(gd[["dataset", "split", "image_id"]].itertuples(index=False, name=None)))
        keys = sorted(set(zip(g["dataset"], g["split"])))
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                if keys[a][0] != keys[b][0]:
                    across[(keys[a], keys[b])] += 1
    log(f"  duplicate groups crossing splits inside one dataset: {within}")
    for ex in examples:
        log(f"    e.g. {ex}")
    log("  duplicates shared between datasets (by split; matters for cross-dataset tests and pretraining):")
    for (a, b), n in sorted(across.items()):
        log(f"    {a[0]}/{a[1]} <-> {b[0]}/{b[1]}: {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder containing isic2018/, isic2019/, derm7pt/, MILK10K/")
    ap.add_argument("--out", default="manifests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hash", action="store_true",
                    help="md5 every image: duplicate report, duplicate-aware regrouping, seg exclusions (slow)")
    ap.add_argument("--regroup-isic2019", action="store_true",
                    help="replace the existing ISIC2019 train/val split with a lesion- and duplicate-grouped one")
    ap.add_argument("--isic2019-val-frac", type=float, default=0.15)
    ap.add_argument("--isic2018-val-from-train", type=float, default=0.0,
                    help="move this lesion-grouped, stratified fraction of ISIC 2018 train into val "
                         "(official val is kept; official test untouched). 0 = official split only")
    ap.add_argument("--milk-fracs", default="0.7,0.1,0.2", help="fixed train,val,test fractions for MILK10k")
    ap.add_argument("--milk-folds", type=int, default=5,
                    help="also write a lesion-level stratified 'fold' column for MILK10k (0 = off)")
    ap.add_argument("--seg-root", default=None,
                    help="ISIC 2018 Task 1 folder with images/<split>/ and annotations/<split>/")
    ap.add_argument("--extra-metadata", nargs="*", default=[],
                    help="CSV(s) keyed by image id with age/sex/site to fill remaining gaps")
    ap.add_argument("--only", nargs="*", default=["isic2018", "isic2019", "derm7pt", "milk10k"])
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    extra = load_extra_metadata(a.extra_metadata)
    fr = [float(x) for x in a.milk_fracs.split(",")]
    builders = {
        "isic2018": lambda: build_isic2018(a.root, log, extra),
        "isic2019": lambda: build_isic2019(a.root, log, extra),
        "derm7pt": lambda: build_derm7pt(a.root, log),
        "milk10k": lambda: build_milk10k(a.root, log, a.seed, dict(zip(["train", "val", "test"], fr))),
    }
    frames = {}
    for name in a.only:
        df = builders[name]()
        if df is not None and not df.empty:
            frames[name] = df

    if a.hash:
        for name, df in frames.items():
            log(f"[hash] {name}: hashing {int(df['path'].notna().sum())} images ...")
            add_md5(df)
        if "isic2018" in frames and "isic2019" in frames:
            n = fill_meta_from_duplicates(frames["isic2018"], frames["isic2019"], log)
            refresh_meta(frames["isic2018"], "isic2018")
            log(f"[isic2018] metadata values copied from byte-identical ISIC 2019 images: {n}")
    else:
        for df in frames.values():
            df["md5"] = np.nan

    if a.regroup_isic2019 and "isic2019" in frames:
        df = frames["isic2019"]
        tv = df["split"].isin(["train", "val"])
        if a.hash:
            merged = unify_duplicate_groups(df, tv)
            log(f"[isic2019] exact-duplicate images merged into shared groups: {merged} merges")
        else:
            log("[isic2019] WARNING --regroup-isic2019 without --hash: exact duplicates with different "
                "lesion ids can still cross train/val")
        df.loc[tv, "split"] = grouped_stratified_split(
            df[tv], "label", "group",
            {"train": 1 - a.isic2019_val_frac, "val": a.isic2019_val_frac}, a.seed).values
        log(f"[isic2019] train/val re-split: grouped by lesion (+duplicates), stratified, "
            f"{1 - a.isic2019_val_frac:.0%}/{a.isic2019_val_frac:.0%}; official test untouched")

    if a.isic2018_val_from_train > 0 and "isic2018" in frames:
        df = frames["isic2018"]
        tr = df["split"] == "train"
        f = a.isic2018_val_from_train
        df.loc[tr, "split"] = grouped_stratified_split(
            df[tr], "label", "group", {"train": 1 - f, "val": f}, a.seed).values
        df["official_split"] = np.where(df["split"].eq("val") & tr, "train", df["split"])
        log(f"[isic2018] {f:.0%} of official train moved to val (lesion-grouped, stratified); "
            f"column official_split keeps the original assignment")

    if a.milk_folds and "milk10k" in frames:
        df = frames["milk10k"]
        lab = df["split"] != "benchmark"
        df["fold"] = np.nan
        df.loc[lab, "fold"] = stratified_folds(df[lab], "label", "group", a.milk_folds, a.seed).values
        log(f"[milk10k] fold column added ({a.milk_folds} folds). Run k: test = fold k, "
            f"val = fold (k+1) % {a.milk_folds}, train = the rest.")

    for name, df in frames.items():
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        report_dataset(df, name, log)
        if name == "milk10k" and "fold" in df:
            log("  lesions per fold:\n" + pd.crosstab(df["label"], df["fold"], margins=True).to_string())
    if a.hash:
        duplicate_check(list(frames.values()), log)
    if a.seg_root:
        seg = build_seg(a.seg_root, list(frames.values()), a.hash, log)
        if seg is not None:
            seg.to_csv(os.path.join(a.out, "seg_isic2018.csv"), index=False)
    with open(os.path.join(a.out, "classes.json"), "w") as f:
        json.dump({k: CLASSES[k] for k in frames}, f, indent=2)
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote manifests and report to {a.out}/")


if __name__ == "__main__":
    main()
