#!/usr/bin/env python3
"""
Efficiency of our pipeline and of the baselines: parameters, GMACs (fvcore; one multiply-add = 1 MAC) and CPU latency
per image (batch 1, median over repeats, given thread counts). Random weights: speed does not depend on the values.

Our pipeline per image = triage (B0 + MLP head, 224 px) + lesion mask + hand-crafted shape/colour features (numpy,
real extract_features.features) + three agent MLPs + coordinator (a weighted sum of log-probabilities; negligible).
Two segmenters: U-Net (short side 256, flip TTA = 3 passes, as run_stage2.sh used it) and EGE-UNet (256x256, 1 pass).
Explicd: exact model if open_clip and the cached BiomedCLIP weights are available (run in the 'explicd' env with
HF_HUB_OFFLINE=1), otherwise its ViT-B/16 image encoder alone as a lower bound (marked "proxy").

Usage: python src/evaluation/efficiency_bench.py [--threads 1 4] [--repeats 30] [--out stage2/final/efficiency.md]
"""
import argparse
import os
import statistics
import sys
import time

import numpy as np
import timm
import torch
import torch.nn as nn

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
from extract_features import features  # noqa: E402
from train_metablock import MetaNetModel  # noqa: E402
from train_metadata_agent import MLP  # noqa: E402
from train_ride import RIDEEffNet  # noqa: E402
from train_seg import UNet  # noqa: E402

try:
    from egeunet import EGEUNet
except Exception:  # einops missing
    EGEUNet = None

N_CLS, N_META, N_SHAPE, N_COLOR = 8, 12, 8, 21
SEG_HW = (256, 352)  # a 450x600 dermoscopic image resized to short side 256, multiple of 32


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def gmacs(m, inputs):
    try:
        from fvcore.nn import FlopCountAnalysis
        f = FlopCountAnalysis(m, inputs)
        f.unsupported_ops_warnings(False)
        f.uncalled_modules_warnings(False)
        return f.total() / 1e9
    except Exception:
        return float("nan")


@torch.no_grad()
def latency_ms(fn, repeats, warmup=5):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


def synthetic_case():
    h, w = SEG_HW
    yy, xx = np.mgrid[:h, :w]
    mask = ((((yy - h / 2) / (h / 3)) ** 2 + ((xx - w / 2) / (w / 4)) ** 2) < 1).astype(np.uint8) * 255
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return img, mask


def build_models(try_explicd):
    x224 = torch.zeros(1, 3, 224, 224)
    meta = torch.zeros(1, N_META)
    models = {}
    tri = MetaNetModel("efficientnet_b0", N_META, N_CLS, "concat", reducer=256, pretrained=False).eval()
    models["triage"] = (tri, (x224, meta))
    models["unet"] = (UNet("efficientnet_b0", pretrained=False).eval(), (torch.zeros(1, 3, *SEG_HW),))
    if EGEUNet is not None:
        models["ege"] = (EGEUNet(num_classes=1, input_channels=3, c_list=[8, 16, 24, 32, 48, 64], bridge=True,
                                 gt_ds=True).eval(), (torch.zeros(1, 3, 256, 256),))
    models["mlp_meta"] = (MLP(N_META, N_CLS).eval(), (meta,))
    models["mlp_shape"] = (MLP(N_SHAPE, N_CLS).eval(), (torch.zeros(1, N_SHAPE),))
    models["mlp_color"] = (MLP(N_COLOR, N_CLS).eval(), (torch.zeros(1, N_COLOR),))
    models["EfficientNet-B0 (CE / LA / ECL / BCL at inference)"] = (
        timm.create_model("efficientnet_b0", num_classes=N_CLS, pretrained=False).eval(), (x224,))
    models["EfficientNet-B4 + MLP head (380 px, larger image model)"] = (
        MetaNetModel("efficientnet_b4", N_META, N_CLS, "concat", reducer=256, pretrained=False).eval(),
        (torch.zeros(1, 3, 380, 380), meta))
    models["MetaBlock"] = (MetaNetModel("efficientnet_b0", N_META, N_CLS, "metablock", reducer=256,
                                        pretrained=False).eval(), (x224, meta))
    models["Concatenation"] = (tri, (x224, meta))
    models["RIDE (3 experts)"] = (RIDEEffNet("efficientnet_b0", N_CLS, 3, pretrained=False).eval(), (x224,))
    exp_name = "Explicd (proxy: ViT-B/16 image encoder only)"
    exp_model = timm.create_model("vit_base_patch16_224", num_classes=0, pretrained=False).eval()
    if try_explicd:
        try:
            from train_explicd import Explicd, build_clip
            clip_model, _, tok = build_clip(False)
            e = Explicd(clip_model, tok, N_CLS, torch.device("cpu")).eval()

            class Wrap(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, x):
                    return self.m(x)[0]
            exp_model, exp_name = Wrap(e), "Explicd"
        except Exception as ex:
            print(f"Explicd exact model not available ({type(ex).__name__}); using the ViT-B/16 proxy")
    models[exp_name] = (exp_model, (x224,))
    return models, exp_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--explicd", action="store_true", help="try to build the exact Explicd model")
    ap.add_argument("--out", default="stage2/final/efficiency.md")
    a = ap.parse_args()
    models, exp_name = build_models(a.explicd)
    img, mask = synthetic_case()

    stat = {}
    for name, (m, inp) in models.items():
        stat[name] = {"params": count_params(m), "gmacs": gmacs(m, inp)}
    if exp_name == "Explicd":
        # trainable/used at inference: visual tower + bridge (text tower only encodes the fixed concepts once)
        e = models[exp_name][0].m
        stat[exp_name]["params"] = (count_params(e.model.visual) + sum(p.numel() for p in e.bridge_params()) / 1e6)
    stat["features"] = {"params": 0.0, "gmacs": float("nan")}

    for th in a.threads:
        torch.set_num_threads(th)
        for name, (m, inp) in models.items():
            stat[name][f"ms_{th}"] = latency_ms(lambda: m(*inp), a.repeats)
        stat["features"][f"ms_{th}"] = latency_ms(lambda: features(img, mask), a.repeats)

    mlps = ["mlp_meta", "mlp_shape", "mlp_color"]

    def pipeline(seg, passes):
        tot = {"params": sum(stat[p]["params"] for p in ["triage", seg, "features"] + mlps),
               "gmacs": stat["triage"]["gmacs"] + passes * stat[seg]["gmacs"] + sum(stat[p]["gmacs"] for p in mlps)}
        for th in a.threads:
            tot[f"ms_{th}"] = (stat["triage"][f"ms_{th}"] + passes * stat[seg][f"ms_{th}"] + stat["features"][f"ms_{th}"]
                               + sum(stat[p][f"ms_{th}"] for p in mlps))
        return tot
    pipes = [("**Ours, U-Net masks (3-pass TTA)**", pipeline("unet", 3))]
    if "ege" in stat:
        pipes.append(("**Ours, EGE-UNet masks (1 pass)**", pipeline("ege", 1)))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    head = "| Model | Params (M) | GMACs | " + " | ".join(f"CPU ms/image ({t} thr)" for t in a.threads) + " |"
    sep = "|---|---|---|" + "---|" * len(a.threads)
    row = lambda n, s: (f"| {n} | {s['params']:.2f} | {s['gmacs']:.3f} | "  # noqa: E731
                        + " | ".join(f"{s[f'ms_{t}']:.1f}" for t in a.threads) + " |")
    lines = [f"CPU: {os.cpu_count()} logical cores; torch {torch.__version__}; batch 1; median of {a.repeats} runs; "
             "random weights.", "", "### Our pipeline, per component", "", head, sep]
    names = {"triage": "Triage agent (B0 + MLP head, 224 px)", "unet": "Segmentation U-Net (256x352, one pass)",
             "ege": "Segmentation EGE-UNet (256x256, one pass)", "features": "Shape + colour features (numpy)",
             "mlp_meta": "Metadata agent MLP", "mlp_shape": "Shape agent MLP", "mlp_color": "Colour agent MLP"}
    lines += [row(names[p], stat[p]) for p in names if p in stat]
    lines += ["", "### Comparison", "", head, sep] + [row(n, t) for n, t in pipes]
    lines += [row(n, stat[n]) for n in models if n not in names]
    txt = "\n".join(lines) + "\n"
    open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
