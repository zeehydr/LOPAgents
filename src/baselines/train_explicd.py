#!/usr/bin/env python3
"""
Explicd baseline (Gao et al., "Aligning Human Knowledge with Visual Concepts Towards Explainable Medical Image
Classification", MICCAI 2024), ported from the official code github.com/yhygao/Explicd onto our splits.

Kept from the official implementation (model/explicd.py, train_explicd.py, concept_dataset.py, dataset/isic_dataset.py):
  - BiomedCLIP (open_clip, hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224); the visual trunk is
    re-initialised from timm vit_base_patch16_224.orig_in21k and fine-tuned, the text tower is frozen
  - the GPT diagnostic criteria (7 axes, 34 concepts) with prefix "this is a dermoscopic image, the {axis} of the lesion
    is ...", encoded once by the text tower as knowledge anchors
  - 7 learnable visual tokens cross-attend to the patch tokens of block 11 -> FFN -> LayerNorm -> Linear(768, 512),
    L2-normalised; concept logits = logit_scale * token . anchor; class logits = Linear(34, n_classes)
  - loss = weighted CE(class) + mean over axes of CE(concept of the true class on that axis)
  - AdamW (backbone 0.1 x lr, bridge lr = 1e-4), batch 128, 150 epochs, 5 exponential warm-up epochs then poly(0.9)
    decay. As in the official utils.exp_lr_scheduler_with_warmup, the schedule sets the SAME lr on both parameter
    groups each epoch (the 0.1 x backbone factor therefore only acts before the first schedule call); kept as is.
  - train transform: RandomResizedCrop(224, 0.75-1, bicubic) + h/v flips + BiomedCLIP normalisation; eval = BiomedCLIP
    preprocess; checkpoint by validation balanced accuracy (as official)
Deliberate changes (needed for our datasets; same splits as every method):
  - the official class -> concept table covers the 7 HAM10000 classes only. Classes are matched by name
    (AK -> AKIEC row, NEV -> NV row, SK -> BKL row); classes the official table does not describe (ISIC 2019 SCC;
    MILK10k BEN_OTH, INF, MAL_OTH, SCCKA; Derm7pt MISC) get no concept supervision (concept loss ignored for them)
  - class weights: official hand-set weights on ISIC 2018; on the other datasets weights prop. to n_c^-1/4 scaled to
    mean 1 (the official ISIC 2018 weights follow this rule closely: 1/0.5/1.2/1.3/1/2/2 vs 1/0.64/1.21/1.35/1/1.75/1.67)
Outputs follow train_baseline.py.
NOTE: needs open_clip_torch + transformers, and the two weight files (download once with HF_ENDPOINT, see
check_explicd_env.py). Explicd is NOT lightweight (ViT-B/16 image encoder); it is the explainable-SOTA reference.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from train_baseline import compute_metrics, save_predictions, set_seed, split_frames  # noqa: E402

CONCEPTS = {  # official concept_dataset.explicid_isic_dict
    'color': ['highly variable, often with multiple colors (black, brown, red, white, blue)', 'uniformly tan, brown, or black', 'translucent, pearly white, sometimes with blue, brown, or black areas', 'red, pink, or brown, often with a scale', 'light brown to black', 'pink brown or red', 'red, purple, or blue'],  # noqa: E501
    'shape': ['irregular', 'round', 'round to irregular', 'variable'],
    'border': ['often blurry and irregular', 'sharp and well-defined', 'rolled edges, often indistinct'],
    'dermoscopic patterns': ['atypical pigment network, irregular streaks, blue-whitish veil, irregular', 'regular pigment network, symmetric dots and globules', 'arborizing vessels, leaf-like areas, blue-gray avoid nests', 'strawberry pattern, glomerular vessels, scale', 'cerebriform pattern, milia-like cysts, comedo-like openings', 'central white patch, peripheral pigment network', 'depends on type (e.g., cherry angiomas have red lacunae; spider angiomas have a central red dot with radiating legs'],  # noqa: E501
    'texture': ['a raised or ulcerated surface', 'smooth', 'smooth, possibly with telangiectasias', 'rough, scaly', 'warty or greasy surface', 'firm, may dimple when pinched'],  # noqa: E501
    'symmetry': ['asymmetrical', 'symmetrical', 'can be symmetrical or asymmetrical depending on type'],
    'elevation': ['flat to raised', 'raised with possible central ulceration', 'slightly raised', 'slightly raised maybe thick'],  # noqa: E501
}
CONCEPT_ROWS = {  # official dataset/isic_dataset.concept_label_map, by class name
    "MEL": [0, 0, 0, 0, 0, 0, 0], "NV": [1, 1, 1, 1, 1, 1, 0], "BCC": [2, 0, 2, 2, 2, 0, 1],
    "AKIEC": [3, 0, 0, 3, 3, 0, 2], "BKL": [4, 2, 1, 4, 4, 1, 3], "DF": [5, 1, 1, 5, 5, 1, 0],
    "VASC": [6, 3, 1, 6, 1, 2, 0],
}
ALIASES = {"AK": "AKIEC", "NEV": "NV", "SK": "BKL"}
OFFICIAL_ISIC2018_W = {"MEL": 1, "NV": 0.5, "BCC": 1.2, "AKIEC": 1.3, "BKL": 1, "DF": 2, "VASC": 2}
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class FFN(nn.Module):
    def __init__(self, d, dff):
        super().__init__()
        self.linear1, self.linear2, self.relu = nn.Linear(d, dff), nn.Linear(dff, d), nn.ReLU()

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


class Explicd(nn.Module):
    def __init__(self, clip_model, tokenizer, n_cls, device):
        super().__init__()
        self.model = clip_model.to(device)
        self.concept_feats = {}
        with torch.no_grad():
            for key, concepts in CONCEPTS.items():
                prefix = f"this is a dermoscopic image, the {key} of the lesion is "
                tok = tokenizer([prefix + c for c in concepts]).to(device)
                _, feats, logit_scale = self.model(None, tok)
                self.concept_feats[key] = feats.detach()
        self.logit_scale = logit_scale.detach()
        self._feat = []
        self.model.visual.trunk.blocks[11].register_forward_hook(lambda m, i, o: self._feat.append(o))
        self.visual_tokens = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(len(CONCEPTS), 768)))
        self.cross_attn = nn.MultiheadAttention(embed_dim=768, num_heads=12, batch_first=True)
        self.ffn, self.norm = FFN(768, 768 * 4), nn.LayerNorm(768)
        self.proj = nn.Linear(768, 512, bias=False)
        self.cls_head = nn.Linear(sum(len(v) for v in CONCEPTS.values()), n_cls)
        for p in self.model.text.parameters():
            p.requires_grad = False
        for p in self.model.visual.trunk.parameters():
            p.requires_grad = True

    def backbone_params(self):
        return list(self.model.visual.trunk.parameters())

    def bridge_params(self):
        mods = [self.cross_attn, self.ffn, self.norm, self.proj, self.cls_head]
        return [self.visual_tokens] + [p for m in mods for p in m.parameters()]

    def forward(self, imgs):
        self._feat.clear()
        self.model(imgs, None)
        fmap = self._feat[0][:, 1:, :]
        b = fmap.shape[0]
        tok, _ = self.cross_attn(self.visual_tokens.repeat(b, 1, 1), fmap, fmap)
        tok = F.normalize(self.proj(self.norm(self.ffn(tok))), dim=-1)
        concept_logits = [(self.logit_scale * tok[:, i:i + 1, :] @ self.concept_feats[k].T.to(tok.dtype)).squeeze(1)
                          for i, k in enumerate(CONCEPTS)]
        return self.cls_head(torch.cat(concept_logits, -1)), concept_logits


def exp_lr_with_warmup(opt, init_lr, epoch, warmup, max_epoch):  # official utils.exp_lr_scheduler_with_warmup
    if 0 <= epoch <= warmup:
        lr = init_lr if epoch == warmup else init_lr * 2.718 ** (10 * (float(epoch) / float(warmup) - 1.))
    else:
        lr = init_lr * (1 - epoch / max_epoch) ** 0.9
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


class DS(Dataset):
    def __init__(self, df, t, concept_rows):
        self.p, self.y, self.t, self.c = df["path"].tolist(), df["y"].astype(int).tolist(), t, concept_rows

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            x = self.t(im.convert("RGB"))
        return x, self.y[i], torch.tensor(self.c[self.y[i]]), i


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = None
    for x, _, _, i in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lo, _ = model(x.to(device, non_blocking=True))
        p = F.softmax(lo.float(), 1).cpu().numpy()
        if out is None:
            out = np.zeros((len(loader.dataset), p.shape[1]), dtype=np.float32)
        out[i.numpy()] = p
    return out


def build_clip(fake=False):
    if fake:  # tiny stand-in with the same interface, only for smoke tests without the weights
        import timm

        class FakeCLIP(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.Module()
                self.visual.trunk = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0,
                                                      depth=12, img_size=32, patch_size=16)
                self.text = nn.Embedding(1000, 512)

            def forward(self, image, text):
                img = F.normalize(self.visual.trunk(image)[:, :512], dim=-1) if image is not None else None
                txt = F.normalize(self.text(text).mean(1), dim=-1) if text is not None else None
                return img, txt, torch.tensor(100.0)
        tok = lambda xs: torch.stack([torch.tensor([hash(w) % 1000 for w in (s.split() + ["."] * 8)[:8]])  # noqa
                                      for s in xs])
        pre = T.Compose([T.Resize(32), T.CenterCrop(32), T.ToTensor()])
        return FakeCLIP(), pre, tok
    from open_clip import create_model_from_pretrained, get_tokenizer
    model, pre = create_model_from_pretrained(BIOMEDCLIP)
    import timm
    vit = timm.create_model("vit_base_patch16_224.orig_in21k", pretrained=True, num_classes=0)
    model.visual.trunk.load_state_dict(vit.state_dict())
    return model, pre, get_tokenizer(BIOMEDCLIP)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out", default="runs_r1")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake-clip", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(a.manifest)
    dataset = str(df["dataset"].iloc[0])
    lab = df[df["y"].notna()]
    classes = lab.groupby(lab["y"].astype(int))["label"].first().sort_index().tolist()
    tr, va, te = split_frames(df, a.fold)
    k = len(classes)
    rows = [CONCEPT_ROWS.get(ALIASES.get(c.upper(), c.upper()), [-100] * len(CONCEPTS)) for c in classes]
    covered = [c for c, r in zip(classes, rows) if r[0] != -100]
    cls_num = tr["y"].value_counts().reindex(range(k)).fillna(0).astype(int).values
    if dataset == "isic2018" and all(c.upper() in OFFICIAL_ISIC2018_W for c in classes):
        w = np.array([OFFICIAL_ISIC2018_W[c.upper()] for c in classes], dtype=np.float32)
        wrule = "official ISIC 2018 weights"
    else:
        w = np.power(np.maximum(cls_num, 1), -0.25)
        w = (w / w.mean()).astype(np.float32)
        wrule = "n_c^-1/4, mean 1"
    run = f"explicd{'' if a.fold is None else f'_fold{a.fold}'}_seed{a.seed}"
    out = os.path.join(a.out, dataset, run)
    os.makedirs(out, exist_ok=True)
    print(f"[{dataset}] Explicd: train {len(tr)} | val {len(va)} | test {len(te)} | concept supervision for "
          f"{covered} | class weights ({wrule}) {np.round(w, 2).tolist()} -> {out}")

    clip_model, pre, tokenizer = build_clip(a.fake_clip)
    model = Explicd(clip_model, tokenizer, k, device).to(device)
    size = 32 if a.fake_clip else 224
    t_ev = pre
    t_tr = copy.deepcopy(pre)
    t_tr.transforms = t_tr.transforms[2:]  # drop Resize + CenterCrop, as official (non-'clip' models pop two)
    t_tr.transforms = [T.RandomResizedCrop(size=(size, size), scale=(0.75, 1.0), ratio=(0.75, 1.33),
                                           interpolation=T.InterpolationMode.BICUBIC),
                       T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + t_tr.transforms
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    dl_tr = DataLoader(DS(tr, t_tr, rows), batch_size=a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    dl_va = DataLoader(DS(va, t_ev, rows), batch_size=a.bs, **kw)
    dl_te = DataLoader(DS(te, t_ev, rows), batch_size=a.bs, **kw)
    opt = torch.optim.AdamW([{"params": model.backbone_params(), "lr": a.lr * 0.1},
                             {"params": model.bridge_params(), "lr": a.lr}])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device))
    json.dump({**vars(a), "dataset": dataset, "classes": classes, "concept_rows": rows, "class_weights": w.tolist(),
               "weight_rule": wrule, "n_train": len(tr), "n_val": len(va), "n_test": len(te)},
              open(os.path.join(out, "config.json"), "w"), indent=2)

    best, best_ep, hist = -1.0, -1, []
    for e in range(a.epochs):
        t0 = time.time()
        model.train()
        lr = exp_lr_with_warmup(opt, a.lr, e, a.warmup, a.epochs)
        tot, nb = 0.0, 0
        for x, y, c, _ in dl_tr:
            x, y, c = x.to(device, non_blocking=True), y.to(device), c.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                cls_logits, concept_logits = model(x)
            loss_cls = crit(cls_logits.float(), y)
            lc = [F.cross_entropy(cl.float(), c[:, j], ignore_index=-100) for j, cl in enumerate(concept_logits)]
            lc = [v for v in lc if torch.isfinite(v)]  # a batch with only uncovered classes has no concept loss
            loss = loss_cls + (sum(lc) / len(CONCEPTS) if lc else 0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        if not math.isfinite(tot):
            raise SystemExit(f"non-finite loss at epoch {e}")
        pv = predict(model, dl_va, device)
        mv = compute_metrics(va["y"].values.astype(int), pv, classes)
        hist.append({"epoch": e, "train_loss": tot / max(1, nb), "val_bacc": mv["balanced_accuracy"],
                     "val_macro_f1": mv["macro_f1"], "lr": lr, "sec": time.time() - t0})
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        print(f"ep {e:03d} loss {hist[-1]['train_loss']:.4f} val BACC {mv['balanced_accuracy']:.4f} "
              f"({hist[-1]['sec']:.0f}s)", flush=True)
        if mv["balanced_accuracy"] >= best:  # official uses >=
            best, best_ep = mv["balanced_accuracy"], e
            torch.save({n: p for n, p in model.state_dict().items()}, os.path.join(out, "best.pt"))
            save_predictions(os.path.join(out, "val_predictions.csv"), va, pv, classes)

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    pt = predict(model, dl_te, device)
    save_predictions(os.path.join(out, "test_predictions.csv"), te, pt, classes)
    n_vis = sum(p.numel() for p in model.model.visual.parameters())
    n_bridge = sum(p.numel() for p in model.bridge_params())
    eff = {"params_M_inference": (n_vis + n_bridge) / 1e6, "params_M_text_tower_frozen":
           sum(p.numel() for p in model.model.text.parameters()) / 1e6}
    res = {"dataset": dataset, "run": run, "best_epoch": best_ep, "best_val_bacc": best,
           "test": compute_metrics(te["y"].values.astype(int), pt, classes), "efficiency": eff}
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    t = res["test"]
    print(f"TEST BACC {t['balanced_accuracy']:.4f} | macro-F1 {t['macro_f1']:.4f} | "
          f"macro-AUC {t['macro_auc']:.4f} | acc {t['accuracy']:.4f}")


if __name__ == "__main__":
    main()
