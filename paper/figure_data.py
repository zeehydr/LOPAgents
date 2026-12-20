#!/usr/bin/env python3
"""Data shared by the figure and table scripts of the paper. Nothing is computed from scratch here: every number is
read from the result tables in tables/ (written by make_tables.py) or from the coordinator results in data/.

  tables/tab_main.tex, tab_auc.tex      -> BACC / macro-F1 / macro-AUC of every method        (MAIN, AUC, GROUP)
  tables/tab_sig.tex                    -> LOPAgents minus each method, 95% CI, significance   (SIG)
  tables/tab_ablation_src.tex           -> ablation of the agents                               (ABL)
  data/fusion_hbfe/<dataset>/<run>/fusion_results.json
                                        -> coordinator of the final system (V3) and image agent (V1):
                                           weights, per-class recall, confusion matrices          (COORD)
                                           operating-point sweep over alpha                       (ALPHA)
  data/summary_zm_ce.txt                -> per-class recall of the baselines                    (BREC)
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DS = ["ISIC 2019", "ISIC 2018", "MILK10k", "Derm7pt"]
DSK = ["isic2019", "isic2018", "milk10k", "derm7pt"]
W = 390 / 72                                       # text width of the paper in inches


def path(rel):
    return os.path.join(HERE, rel)


# ------------------------------------------------------------------ data from the tables
def parse_rows(p):
    groups, rows = {}, []
    cur = None
    for line in open(p):
        g = re.match(r"\\multicolumn\{\d+\}\{l\}\{\\textit\{(.+?)\}\}", line.strip())
        if g:
            cur = g.group(1)
            continue
        if not line.strip().startswith("\\quad"):
            continue
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = re.sub(r"\\textbf\{(.+?)\}", r"\1", cells[0].replace("\\quad", "").strip()).replace("\\,", " ")
        vals = [(float(re.search(r"-?[\d.]+", re.sub(r"\\textbf\{|\}", "", c)).group()), "dagger" in c) for c in cells[1:]]
        rows.append((name, vals))
        groups[name] = cur
    return groups, rows


GROUP, MAIN = parse_rows(path("tables/tab_main.tex"))
_, AUCROWS = parse_rows(path("tables/tab_auc.tex"))
MAIN = dict(MAIN)
AUC = dict(AUCROWS)
GMACS = {n: 0.40 for n in MAIN}                    # B0-based methods share the B0 cost (efficiency_bench.py)
GMACS.update({"B4 + MLP head, LA, 380 px": 4.49, "RIDE": 0.68, "Explicd": 17.14, "LOPAgents": 0.48})
SHORT = {"EfficientNet-B0, CE": "B0, CE", "EfficientNet-B0, LA": "B0, LA", "B0 + MLP head, CE": "B0+head, CE",
         "B0 + MLP head, LA": "B0+head, LA", "B0 + MLP head, LA + op.": "B0+head, LA+op.",
         "B4 + MLP head, LA, 380 px": "B4, LA, 380 px", "MetaBlock, official recipe": "MetaBlock, official",
         "Concatenation, LA": "Concat., LA", "Concatenation, LA + op.": "Concat., LA+op."}


def sig_table():
    out = {}
    for line in open(path("tables/tab_sig.tex")):
        if "[" not in line or line.startswith("\\par"):
            continue
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = cells[0].replace("\\,", " ")
        vals = []
        for c in cells[1:]:
            m = re.match(r"([+-][\d.]+)(\$\^\*\$)?\s*\[([+-][\d.]+),\s*([+-][\d.]+)\]", c)
            vals.append((float(m.group(1)), float(m.group(3)), float(m.group(4)), bool(m.group(2))))
        out[name] = vals
    return out


SIG = sig_table()


def ablation_table():
    out, ds = defaultdict(dict), None
    for line in open(path("tables/tab_ablation_src.tex")):
        g = re.match(r"\\multicolumn\{\d+\}\{l\}\{\\textit\{(.+?)\}\}", line.strip())
        if g:
            ds = g.group(1)
            continue
        if "\\quad" not in line:
            continue
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = re.sub(r"\\textbf\{(.+?)\}|\\rowcolor\{\w+\}", r"\1", cells[0]).replace("\\quad", "").strip()

        def num(c):
            m = re.search(r"-?[+]?[\d.]+", c.replace("$", ""))
            return (float(m.group()), "*" in c) if m else (None, False)
        out[ds][name] = [num(c) for c in cells[1:]]
    return out


ABL = ablation_table()


# ------------------------------------------------------------------ data from the raw coordinator results
def runs(dsk):
    return sorted(glob.glob(path(f"data/fusion_hbfe/{dsk}/*/fusion_results.json")))


def chosen(d, prefix):
    """the variant picked on validation by the mean of balanced accuracy and macro-F1 (Section 3.5)"""
    cands = [k for k in d["variants"] if k.startswith(prefix + "@a")]
    return max(cands, key=lambda k: (d["variants"][k]["val"]["balanced_accuracy"] + d["variants"][k]["val"]["macro_f1"]) / 2)


def coordinator(dsk):
    res = {"classes": None, "w": [], "rec": defaultdict(list), "rec_img": defaultdict(list), "cm": None}
    for f in runs(dsk):
        d = json.load(open(f))
        res["classes"] = d["classes"]
        v3 = d["variants"][chosen(d, "V3")]
        v1 = d["variants"][chosen(d, "V1")]
        res["w"].append([w[0] for w in v3["weights"]])
        for c in d["classes"]:
            res["rec"][c].append(100 * v3["test"]["per_class"][c]["recall"])
            res["rec_img"][c].append(100 * v1["test"]["per_class"][c]["recall"])
        cm = np.array(v3["test"]["confusion_matrix"], float)
        res["cm"] = cm if res["cm"] is None else res["cm"] + cm
    return res


COORD = {k: coordinator(k) for k in DSK}
for k, ds in zip(DSK, DS):                        # sanity check against Table 2
    bacc = np.mean([np.mean(v) for v in COORD[k]["rec"].values()])
    assert abs(bacc - MAIN["LOPAgents"][2 * DS.index(ds)][0]) < 0.05, (ds, bacc)


def alpha_sweep():
    """test BACC / macro-F1 (mean over runs) of the coordinator at every operating point alpha, of the equal-weight
    pool (V2) and of the image agent alone (V0); 'chosen' = alpha picked on validation per run; 'alphas' = how often
    each alpha was picked"""
    out = []
    for ds, k in zip(DS, DSK):
        D = [json.load(open(f)) for f in runs(k)]

        def m(key):
            return [100 * np.mean([d["variants"][key]["test"][x] for d in D]) for x in ("balanced_accuracy", "macro_f1")]
        e = {"ds": ds, "V0": m("V0"), "V2": m("V2")}
        for a in ("0", "0.25", "0.5", "0.75", "1"):
            e[a] = m(f"V3@a{a}")
        ch = [chosen(d, "V3") for d in D]
        e["chosen"] = [100 * np.mean([d["variants"][c]["test"][x] for d, c in zip(D, ch)])
                       for x in ("balanced_accuracy", "macro_f1")]
        e["alphas"] = {}
        for c in ch:
            a = c.split("@a")[1]
            e["alphas"][a] = e["alphas"].get(a, 0) + 1
        out.append(e)
    return out


ALPHA = alpha_sweep()


def baseline_recall():
    out, ds = defaultdict(dict), None
    for line in open(path("data/summary_zm_ce.txt")):
        m = re.search(r"(isic2019|isic2018|milk10k|derm7pt)", line.lower())
        if m and "===" in line:
            ds = m.group(1)
        m = re.match(r"\s*(\S+) recall: (.*)", line)
        if m and ds:
            out[ds][m.group(1).replace("_cv", "")] = {k: float(v) for k, v in re.findall(r"(\S+) ([\d.]+)", m.group(2))}
    return out


BREC = baseline_recall()
