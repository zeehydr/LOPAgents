#!/usr/bin/env python3
"""Fig. 7 of the paper (fig_datasets_perf): test-set class distribution of each dataset (pies, top) above grouped
bars of BACC and macro-F1 for the image agent alone (with its fitted bias) and for LOPAgents. Also prints the
number of test cases on which the metadata agent and the shape and colour agents abstain (Section 5).
All numbers come from data/fusion_hbfe/*/fusion_results.json (the runs behind Tables 2 and 4).
Usage:  python paper/make_figure_datasets.py"""
import glob
import json
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to the paper/ folder
os.makedirs("figures", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402
import numpy as np                                    # noqa: E402

DSK = ["isic2019", "isic2018", "milk10k", "derm7pt"]
DS = ["ISIC 2019", "ISIC 2018", "MILK10k", "Derm7pt"]
W = 390 / 72


def runs(k):
    return [json.load(open(f)) for f in sorted(glob.glob(f"data/fusion_hbfe/{k}/*/fusion_results.json"))]


def chosen(d, prefix):
    keys = [k for k in d["variants"] if k.startswith(prefix + "@a")]
    return max(keys, key=lambda k: d["variants"][k]["val"]["balanced_accuracy"] + d["variants"][k]["val"]["macro_f1"])


# ------------------------------------------------------------------ data
PERF, DIST, ABST, ABSN = {}, {}, {}, {}
GROUPS = [("NV", {"NV", "NEV"}), ("MEL", {"MEL"}), ("BCC", {"BCC"}), ("BKL / SK", {"BKL", "SK"}),
          ("AK", {"AK", "AKIEC"}), ("Other", None)]
for k in DSK:
    R = runs(k)
    for name, pre in (("img", "V1"), ("ours", "V3")):
        b = np.mean([100 * d["variants"][chosen(d, pre)]["test"]["balanced_accuracy"] for d in R])
        f = np.mean([100 * d["variants"][chosen(d, pre)]["test"]["macro_f1"] for d in R])
        PERF[(k, name)] = (b, f)
    cls = R[0]["classes"]
    pool = R if k == "milk10k" else R[:1]          # MILK10k: the five test folds together cover every lesion once
    sup = {c: sum(d["variants"]["V3@a0"]["test"]["per_class"][c]["support"] for d in pool) for c in cls}
    n = sum(sup.values())
    shares = []
    for g, members in GROUPS:
        if members is None:
            used = set().union(*[m for _, m in GROUPS if m])
            v = sum(s for c, s in sup.items() if c not in used)
        else:
            v = sum(s for c, s in sup.items() if c in members)
        shares.append(100 * v / n)
    DIST[k] = (shares, n)
    # stored rates are rounded to 4 decimals: recover whole case counts per test set, then pool
    tests = pool
    nt = [d["variants"]["V3@a0"]["test"]["n"] for d in tests]
    cnt = {a: [round(d["test_abstain_rate"][a] * m) for d, m in zip(tests, nt)] for a in ("meta", "shape", "color")}
    assert cnt["shape"] == cnt["color"]
    ABST[k] = (100 * sum(cnt["meta"]) / sum(nt), 100 * sum(cnt["shape"]) / sum(nt))
    ABSN[k] = (sum(cnt["meta"]), sum(cnt["shape"]), sum(nt))

# check against Table 2 (LOPAgents) and Table 4 (image agent)
TAB = {"isic2019": (66.79, 62.88, 63.83, 60.80), "isic2018": (77.45, 77.82, 76.24, 75.45),
       "milk10k": (51.49, 47.01, 48.68, 44.78), "derm7pt": (63.70, 57.16, 62.15, 55.31)}
for k, (ob, of, ib, iff) in TAB.items():
    assert abs(PERF[(k, "ours")][0] - ob) < 0.02 and abs(PERF[(k, "ours")][1] - of) < 0.02, k
    assert abs(PERF[(k, "img")][0] - ib) < 0.02 and abs(PERF[(k, "img")][1] - iff) < 0.02, k


# ------------------------------------------------------------------ pies above grouped bars
def fig_datasets_perf():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    BAR = [("img", 0, "Image agent BACC", "#4874CB"), ("img", 1, "Image agent F1", "#6E86B5"),
           ("ours", 0, "LOPAgents BACC", "#EE8344"), ("ours", 1, "LOPAgents F1", "#C9906C")]
    PIE = [plt.cm.viridis(v) for v in np.linspace(0.13, 0.86, len(GROUPS))]
    H = 3.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.085, 0.115, 0.9, 0.525])
    bw, x = 0.215, np.arange(4)                      # four bars fill 0.86 of each group: small gaps between groups
    for j, (sysk, m, lab, col) in enumerate(BAR):
        vals = [PERF[(k, sysk)][m] / 100 for k in DSK]
        bars = ax.bar(x + (j - 1.5) * bw, vals, bw * 0.94, color=col, label=lab, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v - 0.02, f"{100 * v + 1e-6:.1f}%", rotation=90, ha="center",
                    va="top", color="white", fontsize=5.8, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 1.01, 0.2)], fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(DS, fontsize=7, fontweight="bold")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("Performance Score", fontsize=7.5, fontweight="bold")
    ax.grid(axis="y", color="#E3E3E3", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=2.5)
    # pies centred over each group, directly above the bars; the class legend sits right under the pies
    fig.canvas.draw()
    ph = 0.27                                        # pie height as a fraction of the figure height
    for i, k in enumerate(DSK):
        cx = fig.transFigure.inverted().transform(ax.transData.transform((i, 0)))[0]
        pw = ph * H / W
        pa = fig.add_axes([cx - pw / 2, 0.715, pw, ph])
        shares, n = DIST[k]
        wedges, _ = pa.pie(shares, colors=PIE, startangle=90, counterclock=False,
                           wedgeprops=dict(linewidth=0.6, edgecolor="white"))
        for wdg, sh, col in zip(wedges, shares, PIE):
            if sh < 6.5:
                continue
            ang = np.deg2rad((wdg.theta1 + wdg.theta2) / 2)
            lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            pa.text(0.62 * np.cos(ang), 0.62 * np.sin(ang), f"{sh:.0f}%", ha="center", va="center", fontsize=5.4,
                    fontweight="bold", color="white" if lum < 0.55 else "#1F1F1F")
        pa.set_aspect("equal")
    fig.legend(handles=[Patch(color=c, label=g) for (g, _), c in zip(GROUPS, PIE)], loc="center", ncol=6,
               bbox_to_anchor=(0.53, 0.685), fontsize=5.8, frameon=False, handlelength=1.0, handleheight=0.8,
               columnspacing=1.2, handletextpad=0.35)
    fig.legend(handles=[Patch(color=c, label=l) for _, _, l, c in BAR], loc="lower center", ncol=4,
               bbox_to_anchor=(0.53, 0.0), fontsize=5.8, frameon=False, handlelength=1.0, handleheight=0.8,
               columnspacing=1.4, handletextpad=0.35)
    fig.savefig("figures/fig_datasets_perf.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig("figures/fig_datasets_perf.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote fig_datasets_perf")


if __name__ == "__main__":
    for k in DSK:
        print(k, "BACC/F1 image", np.round(PERF[(k, "img")], 2), "ours", np.round(PERF[(k, "ours")], 2),
              "| pie", np.round(DIST[k][0], 1), "n", DIST[k][1], "| abstain meta/shape", np.round(ABST[k], 2), ABSN[k])
    fig_datasets_perf()
