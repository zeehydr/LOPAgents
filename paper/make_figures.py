#!/usr/bin/env python3
"""Result figures of the LOPAgents paper (Figs. 3-6 and 8-14), drawn at print size (text width 390 pt).
Every number comes from the result tables in tables/ or the coordinator results in data/ (see figure_data.py).
Usage:  python paper/make_figures.py        -> paper/figures/<name>.pdf and .png
"""
import json
import re
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to the paper/ folder
os.makedirs("figures", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402
import numpy as np                                    # noqa: E402

from figure_data import (MAIN, AUC, SIG, ABL, COORD, BREC, GMACS, GROUP, SHORT, DS, DSK, W, ALPHA)  # noqa: E402

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.labelweight": "bold", "axes.titleweight": "bold", "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.linewidth": 0.55, "axes.edgecolor": "black", "xtick.color": "black",
    "ytick.color": "black", "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": 0.35,
    "grid.color": "#D4D4D4", "axes.axisbelow": True, "legend.frameon": True, "legend.edgecolor": "#555555",
    "legend.framealpha": 1.0, "legend.fancybox": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "hatch.linewidth": 0.4, "patch.linewidth": 0.5, "lines.linewidth": 1.0,
})
RED = "#E63946"                                       # LOPAgents in every figure
EDGE = dict(edgecolor="black", linewidth=0.35)
AG = {"img": "#257DE0", "meta": "#F47230", "shape": "#00B894", "col": "#F2A600"}   # agent colours
AGNAME = {"img": "Image agent", "meta": "Metadata agent", "shape": "Shape agent", "col": "Colour agent"}
SUB = ["(a)", "(b)", "(c)", "(d)"]


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def sublabel(ax, text, pad=22):
    ax.set_xlabel(text, fontsize=8.5, fontweight="bold", labelpad=6)


def bar_labels(ax, bars, vals, fmt="{:.1f}", fs=5.6, rot=90, pad=0.25):
    for b, v in zip(bars, vals):
        if v is None or np.isnan(v):
            continue
        y = v
        ax.text(b.get_x() + b.get_width() / 2, y + (pad if v >= 0 else -pad), fmt.format(v),
                ha="center", va="bottom" if v >= 0 else "top", fontsize=fs, rotation=rot)


def metrics_of(n, i):
    return [MAIN[n][2 * i][0], MAIN[n][2 * i + 1][0], AUC[n][2 * i][0]]


# ================================================================== A. main comparison (grouped bars)
def fig_main_bars():
    meths = [("EfficientNet-B0, LA", "EfficientNet-B0 (LA)", "#EEF6EA"),
             ("B4 + MLP head, LA, 380 px", "EfficientNet-B4 (LA)", "#A8D5D1"),
             ("RIDE", "RIDE", "#6BAED6"),
             ("BCL", "BCL", "#2C4A72"),
             ("Concatenation, LA + op.", "Concatenation (LA + op.)", "#F4C27A"),
             ("LOPAgents", "LOPAgents (ours)", RED)]
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.0))
    k = len(meths)
    bw = 0.8 / k
    for i, (ax, ds) in enumerate(zip(axes.flat, DS)):
        x = np.arange(3)
        allv = []
        for j, (key, lab, col) in enumerate(meths):
            v = metrics_of(key, i)
            allv += v
            bars = ax.bar(x + (j - (k - 1) / 2) * bw, v, bw, color=col, label=lab, **EDGE, zorder=2)
            bar_labels(ax, bars, v, fs=5.3)
        lo = 5 * np.floor((min(allv) - 8) / 5)
        top = 104 if max(allv) > 92 else 5 * np.ceil((max(allv) + 8) / 5)
        ax.set_ylim(lo, top)
        ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= min(top, 100)])
        ax.set_xticks(x)
        ax.set_xticklabels(["Balanced accuracy", "Macro-F1", "Macro-AUC"])
        ax.set_ylabel("Score (%)")
        ax.grid(axis="x", visible=False)
        sublabel(ax, f"{SUB[i]} {ds}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.035), columnspacing=0.9,
               handlelength=1.4, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.0, w_pad=1.2)
    save(fig, "fig_main_bars")


# ================================================================== B. ablation (grouped bars, absolute values)
def fig_ablation():
    conf = [("Image agent (+ op.)", "Image agent", "#EEF6EA"), ("+ metadata", "+ Metadata agent", "#A8D5D1"),
            ("+ shape + colour", "+ Shape & colour agents", "#2C4A72"), ("LOPAgents (full)", "LOPAgents (all agents)", RED)]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.45))
    k = len(conf)
    bw = 0.8 / k
    for i, (ax, ds) in enumerate(zip(axes, DS)):
        x = np.arange(3)
        allv = []
        for j, (key, lab, col) in enumerate(conf):
            v = [ABL[ds][key][2 * m][0] for m in range(3)]
            allv += v
            bars = ax.bar(x + (j - (k - 1) / 2) * bw, v, bw, color=col, label=lab, **EDGE, zorder=2)
        ax.set_ylim(5 * np.floor((min(allv) - 4) / 5), 100 if max(allv) > 95 else 5 * np.ceil((max(allv) + 3) / 5))
        ax.set_xticks(x)
        ax.set_xticklabels(["BACC", "F1", "AUC"])
        ax.grid(axis="x", visible=False)
        sublabel(ax, f"{SUB[i]} {ds}")
        if i == 0:
            ax.set_ylabel("Score (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    save(fig, "fig_ablation")


# ================================================================== C. operating point alpha (marker lines)
def fig_alpha():
    data = ALPHA
    al = ["0", "0.25", "0.5", "0.75", "1"]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.2))
    for i, (ax, d) in enumerate(zip(axes, data)):
        b = [d[a][0] for a in al]
        f = [d[a][1] for a in al]
        ch = sorted(float(a) for a in d["alphas"])
        xs = np.arange(5)
        pos = [al.index(str(c).rstrip("0").rstrip(".") if c not in (0.0, 1.0) else str(int(c))) for c in ch]
        ax.axvspan(min(pos) - 0.3, max(pos) + 0.3, color="#BBBBBB", alpha=0.25, lw=0, zorder=0)
        ax.plot(xs, b, color="red", marker="o", ms=3.0, lw=1.0, label="Balanced accuracy", zorder=3)
        ax.plot(xs, f, color="blue", marker="^", ms=3.3, lw=1.0, label="Macro-F1", zorder=3)
        ax.axhline(d["V2"][0], color="black", lw=0.7, ls=":", zorder=2, label="Equal weights (BACC)")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("α")
        ax.set_title(f"{SUB[i]} {d['ds']}", pad=4)
        if i == 0:
            ax.set_ylabel("Test score (%)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(Patch(color="#BBBBBB", alpha=0.4, label="α chosen on validation"))
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.5)
    save(fig, "fig_alpha")


# ================================================================== D. learned weights (bars + sd + labels)
def fig_weights():
    keys = ["img", "meta", "shape", "col"]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    x = np.arange(4)
    bw = 0.2
    for j, a in enumerate(keys):
        m = [np.mean(np.array(COORD[k]["w"])[:, j]) for k in DSK]
        s = [np.std(np.array(COORD[k]["w"])[:, j]) for k in DSK]
        bars = ax.bar(x + (j - 1.5) * bw, m, bw, yerr=s, color=AG[a], label=AGNAME[a], **EDGE, zorder=2,
                      error_kw=dict(ecolor="black", elinewidth=0.5, capsize=1.6, capthick=0.5))
        for b, v, e in zip(bars, m, s):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DS)
    ax.set_ylabel("Reliability weight $\\mathbf{w_a}$")
    ax.set_xlabel("Dataset")
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper left")
    save(fig, "fig_agent_weights")


# ================================================================== E. early vs late fusion
def fig_fusion():
    """per dataset: BACC without and with metadata, for early fusion (concatenation, Table 2)
    and for late fusion through the metadata agent (Table 4)"""
    C_WO, C_E, C_L = "#D9DEE5", "#7F8C9D", RED
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.55))
    for i, (ax, ds) in enumerate(zip(axes, DS)):
        e0, e1 = MAIN["B0 + MLP head, LA"][2 * i][0], MAIN["Concatenation, LA"][2 * i][0]
        l0, l1 = ABL[ds]["Image agent (+ op.)"][0][0], ABL[ds]["+ metadata"][0][0]
        ldelta, lsig = ABL[ds]["+ metadata"][1]
        x = np.array([0, 1])
        b0 = ax.bar(x - 0.19, [e0, l0], 0.36, color=C_WO, label="Without metadata", **EDGE, zorder=2)
        b1 = ax.bar(x + 0.19, [e1, l1], 0.36, color=[C_E, C_L], **EDGE, zorder=2)
        bar_labels(ax, b0, [e0, l0], fmt="{:.2f}", fs=5.6, pad=0.15)
        bar_labels(ax, b1, [e1, l1], fmt="{:.2f}", fs=5.6, pad=0.15)
        lo = np.floor(min(e0, e1, l0, l1) - 4)
        hi = max(e0, e1, l0, l1) + 5.0
        ax.set_ylim(lo, hi)
        for xx, d, sg, col in ((0, e1 - e0, False, "#4A5563"), (1, ldelta, lsig, RED)):
            top = max(e0, e1) if xx == 0 else max(l0, l1)
            yb = top + 2.3
            ax.plot([xx - 0.19, xx - 0.19, xx + 0.19, xx + 0.19], [yb - 0.35, yb, yb, yb - 0.35], color=col, lw=0.55)
            ax.text(xx, yb + 0.25, f"{d:+.2f}" + ("*" if sg else ""), ha="center", va="bottom", fontsize=6.6,
                    fontweight="bold", color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(["Early\nfusion", "Metadata\nagent (ours)"], fontsize=6.6)
        ax.grid(axis="x", visible=False)
        sublabel(ax, f"{SUB[i]} {ds}")
        if i == 0:
            ax.set_ylabel("Balanced accuracy (%)")
    hs = [Patch(facecolor=C_WO, edgecolor="black", lw=0.35, label="Without metadata"),
          Patch(facecolor=C_E, edgecolor="black", lw=0.35, label="With metadata, early fusion (concatenation)"),
          Patch(facecolor=C_L, edgecolor="black", lw=0.35, label="With metadata, late fusion (metadata agent)")]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=6.4,
               columnspacing=1.0, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    save(fig, "fig_fusion")


# ================================================================== F. accuracy vs computation
def fig_efficiency():
    fam = {"Image only": ("o", "#6BAED6"), "Long-tailed learning": ("s", "#2C4A72"),
           "Concept-based": ("D", "#F4C27A"), "Image + metadata": ("^", "#A8D5D1")}
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.3))
    for i, (ax, ds) in enumerate(zip(axes.flat, DS)):
        pts = [(GMACS[n], MAIN[n][2 * i][0], n) for n in MAIN]
        front = sorted([p for p in pts if not any(q[0] <= p[0] and q[1] > p[1] or q[0] < p[0] and q[1] >= p[1] for q in pts)])
        ax.step([p[0] for p in front] + [30], [p[1] for p in front] + [front[-1][1]], where="post",
                color="black", lw=0.7, ls="--", zorder=1)
        for x, y, n in pts:
            if n == "LOPAgents":
                continue
            mk, col = fam[GROUP[n]]
            ax.scatter(x, y, s=22, marker=mk, color=col, edgecolor="black", lw=0.35, zorder=3)
        ours = MAIN["LOPAgents"][2 * i][0]
        ax.scatter(0.48, ours, s=110, marker="*", color=RED, edgecolor="black", lw=0.4, zorder=5)
        ax.annotate("LOPAgents", (0.48, ours), xytext=(7, 3), textcoords="offset points", color=RED,
                    fontsize=7.5, fontweight="bold")
        for n, lab, off, ha in (("B4 + MLP head, LA, 380 px", "B4", (6, -9), "left"),
                                ("Explicd", "Explicd", (-6, -9), "right"), ("RIDE", "RIDE", (6, -9), "left")):
            ax.annotate(lab, (GMACS[n], MAIN[n][2 * i][0]), xytext=off, textcoords="offset points",
                        fontsize=6.3, ha=ha, annotation_clip=True)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 30)
        ax.set_xticks([0.4, 1, 4, 17])
        ax.set_xticklabels(["0.4", "1", "4", "17"])
        ax.minorticks_off()
        ys = [p[1] for p in pts]
        ax.set_ylim(np.floor(min(ys) - 2), np.ceil(max(ys) + 3))
        ax.set_title(f"{SUB[i]} {ds}", pad=4)
        ax.set_xlabel("GMACs per image (log scale)")
        ax.set_ylabel("Balanced accuracy (%)")
    hs = [Line2D([], [], ls="", marker="*", ms=9, mfc=RED, mec="black", mew=0.4, label="LOPAgents (ours)")]
    hs += [Line2D([], [], ls="", marker=m, ms=4.4, mfc=c, mec="black", mew=0.35, label=g) for g, (m, c) in fam.items()]
    hs += [Line2D([], [], color="black", lw=0.7, ls="--", label="Pareto front")]
    fig.legend(handles=hs, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.035), fontsize=6.4,
               columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.0, w_pad=1.2)
    save(fig, "fig_accuracy_vs_compute")


# ================================================================== G. advantage map (heat map)
def fig_advantage():
    """LOPAgents minus each method on every dataset and metric (Table 2); * = significant (Holm)"""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    names = [n for n in MAIN if n != "LOPAgents"]
    ours, oa = MAIN["LOPAgents"], AUC["LOPAgents"]
    D = np.zeros((len(names), 12))
    S = np.zeros((len(names), 12), bool)
    for r, n in enumerate(names):
        for i in range(4):
            for m, (o, v) in enumerate(((ours[2 * i], MAIN[n][2 * i]), (ours[2 * i + 1], MAIN[n][2 * i + 1]),
                                        (oa[2 * i], AUC[n][2 * i]))):
                D[r, 3 * i + m] = o[0] - v[0]
                S[r, 3 * i + m] = v[1]
    cmap = LinearSegmentedColormap.from_list("adv", ["#2C6FB7", "#9CC3E6", "#FFFFFF", "#F6B4A6", "#E63946", "#9E1B26"])
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=24)
    fig, ax = plt.subplots(figsize=(W, 4.45))
    im = ax.imshow(np.clip(D, -6, 24), cmap=cmap, norm=norm, aspect="auto")
    for r in range(D.shape[0]):
        for c in range(12):
            v = D[r, c]
            ax.text(c, r, f"{v:+.1f}" + ("*" if S[r, c] else ""), ha="center", va="center", fontsize=5.6,
                    color="white" if v > 14 else "black", fontweight="bold" if S[r, c] else "normal")
    ax.set_xticks(range(12))
    ax.set_xticklabels(["BACC", "F1", "AUC"] * 4, fontsize=6.4)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([SHORT.get(n, n) for n in names], fontsize=6.6)
    ax.tick_params(length=0)
    ax.grid(False)
    for c in (2.5, 5.5, 8.5):
        ax.axvline(c, color="black", lw=0.7)
    prev = None
    for r, n in enumerate(names):
        if prev is not None and GROUP[n] != prev:
            ax.axhline(r - 0.5, color="black", lw=0.45)
        prev = GROUP[n]
    for i, ds in enumerate(DS):
        ax.text(3 * i + 1, -1.05, ds, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(len(names) - 0.5, -1.6)
    for sp in ("top",):
        ax.spines[sp].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label("LOPAgents minus method (points)", fontsize=7, fontweight="bold")
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.4)
    save(fig, "fig_advantage")


# ================================================================== H. per-class recall (stacked rows)
def fig_recall():
    meths = [("efficientnet_b0_la", "EfficientNet-B0 (LA)", "#EEF6EA"), ("ride", "RIDE", "#6BAED6"),
             ("bcl", "BCL", "#2C4A72"), ("img", "Image agent", "#A8D5D1"), ("ours", "LOPAgents (ours)", RED)]
    fig, axes = plt.subplots(4, 1, figsize=(W, 6.9))
    bw = 0.16
    for r, (ax, k, ds) in enumerate(zip(axes, DSK, DS)):
        cls = COORD[k]["classes"]
        x = np.arange(len(cls))
        for j, (key, lab, col) in enumerate(meths):
            if key == "ours":
                v = [np.mean(COORD[k]["rec"][c]) for c in cls]
            elif key == "img":
                v = [np.mean(COORD[k]["rec_img"][c]) for c in cls]
            else:
                v = [BREC[k][key][c] for c in cls]
            bars = ax.bar(x + (j - 2) * bw, v, bw, color=col, label=lab, **EDGE, zorder=2)
            if key == "ours":
                bar_labels(ax, bars, v, fmt="{:.0f}", rot=0, fs=5.6, pad=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", " ") for c in cls], fontsize=6.6)
        ax.set_xlim(-0.5, len(cls) - 0.5)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Recall (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{SUB[r]} {ds}", pad=3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=1.6)
    save(fig, "fig_per_class_recall")


# ================================================================== I. confusion matrices
def fig_confusion():
    """four row-normalised confusion matrices placed at fixed positions (inches), so that the gap between the
    two rows holds only the tilted class names of the upper row and the titles of the lower row"""
    s_ = 1.95                                     # side of one matrix (in)
    xl, xg, yb, yg, yt = 0.62, 0.62, 0.50, 0.50, 0.20
    Wf = xl + 2 * s_ + xg + 0.62
    Hf = yb + 2 * s_ + yg + yt
    fig = plt.figure(figsize=(Wf, Hf))
    spots = [(xl, yb + s_ + yg), (xl + s_ + xg, yb + s_ + yg), (xl, yb), (xl + s_ + xg, yb)]
    axes = [fig.add_axes([x / Wf, y / Hf, s_ / Wf, s_ / Hf]) for x, y in spots]
    for r, (ax, k, ds) in enumerate(zip(axes, DSK, DS)):
        cm = COORD[k]["cm"]
        cmn = 100 * cm / cm.sum(1, keepdims=True)
        cls = [c.replace("_OTH", " OTH").replace("_", " ") for c in COORD[k]["classes"]]
        n = len(cls)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        fs = 4.9 if n > 8 else 6.0
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=fs,
                        color="white" if cmn[i, j] > 55 else "black", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(cls, rotation=45, ha="right", rotation_mode="anchor", fontsize=5.8)
        ax.set_yticklabels(cls, fontsize=5.8)
        ax.tick_params(length=1.8, width=0.45, pad=1.5)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        ax.set_title(f"{SUB[r]} {ds}", pad=2.5)
    fig.text(0.5 * (xl + Wf - 0.62) / Wf, 0.004, "Predicted class", ha="center", va="bottom", fontsize=7.2,
             fontweight="bold")
    fig.text(0.004, (yb + s_ + yg / 2) / Hf, "True class", rotation=90, ha="left", va="center", fontsize=7.2,
             fontweight="bold")
    cax = fig.add_axes([(xl + 2 * s_ + xg + 0.1) / Wf, yb / Hf, 0.09 / Wf, (2 * s_ + yg) / Hf])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Share of the true class (%)", fontsize=6.8, fontweight="bold")
    cb.ax.tick_params(labelsize=5.8, width=0.45, length=1.8)
    cb.outline.set_linewidth(0.4)
    fig.savefig("figures/fig_confusion.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig("figures/fig_confusion.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote fig_confusion")


# ================================================================== J. referral (safe setting), from Table 6
def fig_referral():
    rows = {}
    for line in open("tables/tab_referral.tex"):
        for ds in DS:
            if line.startswith(ds):
                c = [x.strip() for x in line.rstrip("\\\n ").split("&")]
                num = lambda t: float(t.replace("$-$", "-").split("$")[0].split("(")[0])
                rows[ds] = dict(a_img=float(c[1]), a_pan=float(c[2]), a_d=num(c[3]), a_s="^*" in c[3],
                                b_img=float(c[4]), b_pan=float(c[5]), b_d=num(c[6]), b_s="^*" in c[6])
    C_IMG = "#7F8C9D"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.75))
    x = np.arange(4)
    for ax, (ki, kp, kd, ks), ylab, title, lo in (
            (a1, ("a_img", "a_pan", "a_d", "a_s"), "AURC (%), lower is better", "(a) Area under the risk–coverage curve", 0),
            (a2, ("b_img", "b_pan", "b_d", "b_s"), "BACC on kept cases (%)", "(b) Accuracy after referring 10% of cases", 40)):
        vi = [rows[d][ki] for d in DS]
        vp = [rows[d][kp] for d in DS]
        b0 = ax.bar(x - 0.19, vi, 0.36, color=C_IMG, label="Image agent alone", **EDGE, zorder=2)
        b1 = ax.bar(x + 0.19, vp, 0.36, color=RED, label="LOPAgents", **EDGE, zorder=2)
        bar_labels(ax, b0, vi, fmt="{:.2f}", rot=0, fs=5.3, pad=0.4)
        bar_labels(ax, b1, vp, fmt="{:.2f}", rot=0, fs=5.3, pad=0.4)
        top = max(vi + vp)
        span = top - lo
        for xx, d in zip(x, DS):
            yb = max(rows[d][ki], rows[d][kp]) + 0.11 * span
            dd, sg = rows[d][kd], rows[d][ks]
            ax.plot([xx - 0.19, xx - 0.19, xx + 0.19, xx + 0.19], [yb - 0.025 * span, yb, yb, yb - 0.025 * span],
                    color="black", lw=0.5)
            ax.text(xx, yb + 0.015 * span, f"{dd:+.2f}".replace("-", "−") + ("*" if sg else ""), ha="center",
                    va="bottom", fontsize=6.6, fontweight="bold", color=RED if sg else "#4A5563")
        ax.set_ylim(lo, top + 0.30 * span)
        ax.set_xticks(x)
        ax.set_xticklabels(DS)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        sublabel(ax, title)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.6)
    save(fig, "fig_referral")


# ================================================================== K. per-class recall across operating points
def fig_alpha_classes():
    """change in test recall of every class (relative to alpha = 0) as the operating point alpha of the
    coordinator grows (variants V3@a*); one line per class, coloured from most to fewest test cases"""
    import glob
    AL = ["0", "0.25", "0.5", "0.75", "1"]
    xa = np.array([0, 0.25, 0.5, 0.75, 1.0])
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.3))
    for r, (ax, k, ds) in enumerate(zip(axes.flat, DSK, DS)):
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"data/fusion_hbfe/{k}/*/fusion_results.json"))]
        cls = runs[0]["classes"]
        sup = {c: np.mean([d["variants"]["V3@a0"]["test"]["per_class"][c]["support"] for d in runs]) for c in cls}
        order = sorted(cls, key=lambda c: -sup[c])
        cols = plt.cm.plasma(np.linspace(0.05, 0.92, len(order)))
        D = []
        for c in order:
            rec = np.array([np.mean([100 * d["variants"][f"V3@a{a}"]["test"]["per_class"][c]["recall"] for d in runs])
                            for a in AL])
            D.append(rec - rec[0])
        D = np.array(D)
        hi, lo = D.max(0), D.min(0)
        ax.fill_between(xa, 0, hi, color="#8FD19E", alpha=0.45, lw=0, zorder=1)
        ax.fill_between(xa, lo, 0, color="#F4B6B6", alpha=0.45, lw=0, zorder=1)
        ax.axhline(0, color="#E31A1C", lw=1.2, zorder=2)
        for c, d, col in zip(order, D, cols):
            n = sup[c]
            ax.plot(xa, d, color=col, lw=1.0, marker="o", ms=2.8, zorder=3,
                    label=f"{c.replace('_OTH', ' OTH')} ({n:,.0f})")
        ax.set_xticks(xa)
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlim(-0.04, 1.04)
        ax.grid(True, linestyle=":", linewidth=0.45, color="#C4C4C4")
        ax.set_xlabel("Operating point α")
        ax.set_ylabel("Change in recall (points)")
        ax.set_title(f"{SUB[r]} {ds}", pad=4)
        h, l = ax.get_legend_handles_labels()
        h.append(Line2D([], [], color="#E31A1C", lw=1.2))
        l.append("no change")
        ax.legend(h, l, title="Class (test cases)", title_fontsize=6.0, fontsize=5.6, loc="upper left",
                  ncol=2 if len(order) > 6 else 1, handlelength=1.6, borderpad=0.4, labelspacing=0.25,
                  columnspacing=0.8)
        ymax = hi.max()
        ax.set_ylim(min(lo.min(), 0) - 4, ymax + (0.55 if len(order) > 6 else 0.45) * (ymax - min(lo.min(), 0)) + 2)
    fig.tight_layout(h_pad=1.2, w_pad=1.4)
    save(fig, "fig_alpha_classes")


if __name__ == "__main__":
    fig_main_bars()
    fig_ablation()
    fig_alpha()
    fig_weights()
    fig_fusion()
    fig_efficiency()
    fig_advantage()
    fig_recall()
    fig_confusion()
    fig_referral()
    fig_alpha_classes()
