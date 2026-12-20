#!/usr/bin/env python3
"""
Write the LaTeX tables of the paper from the outputs of final_report.py and the manifests.
No numbers are typed by hand: every value comes from the CSV files.

Reads
  <final>/main_table.csv      (final_report.py --seg ege)
  <final>/significance.csv
  <final>/ablation.csv
  <manifests>/{isic2019,isic2018,milk10k,derm7pt}.csv
  <tiered>/results.json        (tiered.py; optional)
Writes  <out>/tab_main.tex, tab_auc.tex, tab_sig.tex, tab_ablation_src.tex, tab_datasets.tex,
        tab_tiered.tex, tab_referral.tex, tab_alpha.tex

Usage (from the repository root)
  python paper/make_tables.py --final stage2/final_ege --manifests manifests --tiered stage2/tiered --out paper/tables
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

DATASETS = [("isic2019", "ISIC 2019"), ("isic2018", "ISIC 2018"), ("milk10k", "MILK10k"), ("derm7pt", "Derm7pt")]
MAIN = "Ours (final)"
ALPHA = 0.05

NAMES = {  # final_report.py name -> name in the paper
    "EfficientNet-B0 (CE)": "EfficientNet-B0, CE",
    "EfficientNet-B0 (LA)": "EfficientNet-B0, LA",
    "B0 + MLP head (CE)": "B0 + MLP head, CE",
    "B0 + MLP head (LA)": "B0 + MLP head, LA",
    "B0 + MLP head (LA) + val. operating point": "B0 + MLP head, LA + op.",
    "EfficientNet-B4 + MLP head (LA, 380 px)": "B4 + MLP head, LA, 380\\,px",
    "RIDE": "RIDE", "BCL": "BCL", "ECL": "ECL", "Explicd": "Explicd",
    "MetaBlock (CE)": "MetaBlock, CE", "MetaBlock (LA)": "MetaBlock, LA",
    "MetaBlock (official recipe)": "MetaBlock, official recipe",
    "Concatenation (LA)": "Concatenation, LA",
    "Concatenation (LA) + val. operating point": "Concatenation, LA + op.",
    MAIN: "\\textbf{Ours}",
}
GROUPS = {  # final_report.py 'inputs' -> group heading
    "image": "Image only", "image, larger model": "Image only", "image, long-tail": "Long-tailed learning",
    "image, concepts": "Concept-based", "image + metadata": "Image + metadata", "multi-agent": "Multi-agent",
}
ABL = {
    "Triage only (+ val. operating point)": "Image agent (+ op.)",
    "Triage + metadata (plain)": "+ metadata, no field dropout",
    "Triage + metadata (field dropout)": "+ metadata",
    "Triage + shape + colour": "+ shape + colour",
    "Triage + metadata (plain) + shape + colour": "+ metadata, no field dropout, + shape + colour",
}
EXTRA = {"isic2019": "--", "isic2018": "--", "milk10k": "skin tone", "derm7pt": "elevation"}


def mean_of(cell):
    return float(str(cell).split("±")[0])


def std_of(cell):
    return float(str(cell).split("±")[1])


def ds_name(key):
    return dict(DATASETS)[key]


def marks(sig, dsn, method, metric):
    """dagger: ours significantly better than `method`; double dagger: `method` significantly better than ours."""
    if sig is None or method == MAIN:
        return ""
    r = sig[(sig["dataset"] == dsn) & (sig["vs method"] == method)]
    if not len(r):
        return ""
    r = r.iloc[0]
    if r[f"{metric}_p_holm"] < ALPHA:
        return "$^\\dagger$" if r[f"{metric}_diff"] > 0 else "$^\\ddagger$"
    return ""


def method_table(mt, sig, metrics, sig_metrics, out):
    """Rows: methods (grouped); columns: two metrics per dataset (means; best in bold)."""
    order = list(dict.fromkeys(mt["method"]))
    groups = {m: GROUPS.get(mt[mt["method"] == m]["inputs"].iloc[0], "") for m in order}
    best = {}
    for _, dsn in DATASETS:
        for col in metrics:
            sub = mt[mt["dataset"] == dsn]
            if len(sub):
                best[(dsn, col)] = max(mean_of(v) for v in sub[col])
    present = [(k, n) for k, n in DATASETS if (mt["dataset"] == n).any()]
    short = {"Bal. acc.": "BACC", "Macro-F1": "F1", "Macro-AUC": "AUC", "Accuracy": "Acc."}
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "rr" * len(present) + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in present) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(present))),
         "Method & " + " & ".join(f"{short[metrics[0]]} & {short[metrics[1]]}" for _ in present) + " \\\\",
         "\\midrule"]
    last = None
    for m in order:
        if groups[m] != last:
            if last is not None:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{{1 + 2 * len(present)}}}{{l}}{{\\textit{{{groups[m]}}}}} \\\\")
            last = groups[m]
        cells = []
        for _, dsn in present:
            r = mt[(mt["dataset"] == dsn) & (mt["method"] == m)]
            for col in metrics:
                if not len(r):
                    cells.append("--")
                    continue
                v = mean_of(r[col].iloc[0])
                txt = f"{v:.2f}"
                if abs(v - best[(dsn, col)]) < 1e-9:
                    txt = f"\\textbf{{{txt}}}"
                if col in sig_metrics:
                    txt += marks(sig, dsn, m, sig_metrics[col])
                cells.append(txt)
        L.append(f"\\quad {NAMES.get(m, m)} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    open(out, "w").write("\n".join(L) + "\n")


def sig_table(sig, out):
    present = [n for _, n in DATASETS if (sig["dataset"] == n).any()]
    order = list(dict.fromkeys(sig["vs method"]))
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "c" * len(present) + "}", "\\toprule",
         "Ours minus & " + " & ".join(present) + " \\\\", "\\midrule"]
    for m in order:
        cells = []
        for dsn in present:
            r = sig[(sig["dataset"] == dsn) & (sig["vs method"] == m)]
            if not len(r):
                cells.append("--")
                continue
            r = r.iloc[0]
            p = r["bacc_p_holm"]
            ptx = "$<$0.001" if p < 0.001 else f"{p:.3f}"
            star = "$^*$" if p < ALPHA else ""
            cells.append(f"{r['bacc_diff']:+.2f}{star} [{r['bacc_lo']:+.2f}, {r['bacc_hi']:+.2f}], {ptx}")
        L.append(f"{NAMES.get(m, m)} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}",
          "\\par\\smallskip\\footnotesize Cells: difference in BACC (percentage points) [95\\% CI], Holm-corrected "
          "$p$. $^*$: corrected $p<0.05$."]
    open(out, "w").write("\n".join(L) + "\n")


def parse_delta(cell):
    """'+2.96 (p <0.0005)' -> (2.96, True); '' -> (None, False)."""
    if not isinstance(cell, str) or not cell.strip():
        return None, False
    m = re.match(r"\s*([+-]?\d+\.\d+)\s*\(p\s*([<]?)([\d.]+)\)", cell)
    if not m:
        return None, False
    d, lt, p = float(m.group(1)), m.group(2), float(m.group(3))
    return d, (lt == "<") or p < ALPHA


def ablation_table(ab, out):
    cols = [("Bal. acc.", "BACC"), ("Macro-F1", "F1"), ("Macro-AUC", "AUC")]
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Configuration & " + " & ".join(f"{s} & $\\Delta$" for _, s in cols) + " \\\\", "\\midrule"]
    first = True
    for _, dsn in DATASETS:
        sub = ab[ab["dataset"] == dsn]
        if not len(sub):
            continue
        if not first:
            L.append("\\midrule")
        first = False
        L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{dsn}}}}} \\\\")
        for _, r in sub.iterrows():
            name = r["configuration"]
            label = "\\textbf{Full system}" if name.startswith(MAIN) else ABL.get(name, name)
            cells = []
            for col, _ in cols:
                cells.append(f"{mean_of(r[col]):.2f}")
                d, s = parse_delta(r.get(f"{col} vs triage only", ""))
                cells.append("" if d is None else f"{d:+.2f}" + ("$^*$" if s else ""))
            L.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    open(out, "w").write("\n".join(L) + "\n")


def datasets_table(mdir, out):
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrrrrll}", "\\toprule",
         "Dataset & Classes & Train & Validation & Test & Imbalance & Extra metadata & Cases with a missing field \\\\",
         "\\midrule"]
    for key, name in DATASETS:
        p = os.path.join(mdir, f"{key}.csv")
        if not os.path.exists(p):
            L.append(f"{name} & \\multicolumn{{7}}{{l}}{{manifest not found}} \\\\")
            continue
        df = pd.read_csv(p, low_memory=False)
        df = df[df["y"].notna()]
        if key == "milk10k":
            df = df[df["fold"].notna()]
            n = len(df)
            tr, va, te = "\\multicolumn{3}{c}{" + f"5-fold CV, {n:,} lesions" + "}", None, None
            counts = df["y"].value_counts()
        else:
            n_tr, n_va, n_te = (int((df["split"] == s).sum()) for s in ("train", "val", "test"))
            tr, va, te = f"{n_tr:,}", f"{n_va:,}", f"{n_te:,}"
            counts = df[df["split"] == "train"]["y"].value_counts()
        n_cls = int(df["y"].nunique())
        ratio = counts.max() / max(counts.min(), 1)
        miss = 100 * (df[["age_missing", "sex_missing", "site_missing"]].sum(axis=1) > 0).mean()
        split_cells = tr if va is None else f"{tr} & {va} & {te}"
        L.append(f"{name} & {n_cls} & {split_cells} & {ratio:.0f}:1 & {EXTRA[key]} & {miss:.1f}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    open(out, "w").write("\n".join(L) + "\n")


def ptex(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tiered_tables(res, out_cost, out_ref):
    """Efficient setting (tiers 1+2) and safe setting (full panel + referral) from tiered.py results.json."""
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrrrrl}", "\\toprule",
         "Dataset & Tier 1 (\\%) & Latency (ms) & GMACs & BACC full & BACC tiered & $\\Delta$ BACC ($p$) \\\\",
         "\\midrule"]
    R = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrlrrl}", "\\toprule",
         "& \\multicolumn{3}{c}{AURC (\\%), lower is better} & \\multicolumn{3}{c}{BACC on kept cases, 10\\% referred} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
         "Dataset & Image agent & Agent panel & $\\Delta$ ($p_{\\mathrm{Holm}}$) & Image agent & Agent panel & $\\Delta$ ($p_{\\mathrm{Holm}}$) \\\\",
         "\\midrule"]
    for key, name in DATASETS:
        if key not in res:
            continue
        r, o = res[key], res[key]["observed"]
        d, lo, hi, p = r["tiered_vs_panel"]["tiered vs panel (BACC)"]
        star = "$^*$" if p < ALPHA else ""
        L.append(f"{name} & {o['tier1_share']:.1f} & {r['expected_latency_ms']:.1f} & {r['expected_gmacs']:.3f} & "
                 f"{o['panel:bacc']:.2f} & {o['tiered:bacc']:.2f} & {d:+.2f}{star} ({ptex(p)}) \\\\")
        sa = r["selective"]["panel:msp vs image:msp (AURC, lower is better)"]
        sb = r["selective"]["panel:msp vs image:msp @0.1 (BACC kept)"]
        ca = "$^*$" if sa[4] < ALPHA else ""
        cb = "$^*$" if sb[4] < ALPHA else ""
        R.append(f"{name} & {o['image:msp:aurc']:.2f} & {o['panel:msp:aurc']:.2f} & {sa[0]:+.2f}{ca} ({ptex(sa[4])}) & "
                 f"{o['image:msp@0.1:bacc']:.2f} & {o['panel:msp@0.1:bacc']:.2f} & {sb[0]:+.2f}{cb} ({ptex(sb[4])}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    R += ["\\bottomrule", "\\end{tabular}}"]
    open(out_cost, "w").write("\n".join(L) + "\n")
    open(out_ref, "w").write("\n".join(R) + "\n")


def alpha_table(fusion_dir, out):
    """Coordinator operating points (alpha grid) and the fixed equal-weight product, from fusion_results.json."""
    import glob
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "coordinator"))
    from fuse_agents import select_on_val
    alphas = ["0", "0.25", "0.5", "0.75", "1"]
    L = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llrrrrrrr}", "\\toprule",
         "& & Equal weights & \\multicolumn{5}{c}{Learned weights, $\\alpha =$} & Chosen on \\\\",
         "\\cmidrule(lr){4-8}",
         "Dataset & Metric & no bias & " + " & ".join(a for a in alphas) + " & validation \\\\", "\\midrule"]
    first = True
    for key, name in DATASETS:
        fs = sorted(glob.glob(os.path.join(fusion_dir, key, "la_*", "fusion_results.json")))
        if not fs:
            continue
        R = [json.load(open(f))["variants"] for f in fs]
        ch = [select_on_val(r, "V3") for r in R]
        if not first:
            L.append("\\midrule")
        first = False
        for met, lab in (("balanced_accuracy", "BACC"), ("macro_f1", "F1")):
            m = lambda k: 100 * np.mean([r[k]["test"][met] for r in R])  # noqa: E731
            vals = [m("V2")] + [m(f"V3@a{a}") for a in alphas]
            chosen = 100 * np.mean([r[c]["test"][met] for r, c in zip(R, ch)])
            L.append(f"{name if met == 'balanced_accuracy' else ''} & {lab} & " +
                     " & ".join(f"{v:.2f}" for v in vals) + f" & {chosen:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    open(out, "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", default="stage2/final_ege")
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--tiered", default="stage2/tiered", help="folder with tiered.py results.json (optional)")
    ap.add_argument("--fusion", default="stage2/fusion/HBfE", help="fusion folders of the final system (optional)")
    ap.add_argument("--out", default="paper/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mt = pd.read_csv(os.path.join(a.final, "main_table.csv"))
    sp = os.path.join(a.final, "significance.csv")
    sig = pd.read_csv(sp) if os.path.exists(sp) else None
    method_table(mt, sig, ["Bal. acc.", "Macro-F1"], {"Bal. acc.": "bacc", "Macro-F1": "f1"},
                 os.path.join(a.out, "tab_main.tex"))
    method_table(mt, sig, ["Macro-AUC", "Accuracy"], {"Macro-AUC": "auc"}, os.path.join(a.out, "tab_auc.tex"))
    if sig is not None:
        sig_table(sig, os.path.join(a.out, "tab_sig.tex"))
    abp = os.path.join(a.final, "ablation.csv")
    if os.path.exists(abp):
        ablation_table(pd.read_csv(abp), os.path.join(a.out, "tab_ablation_src.tex"))
    datasets_table(a.manifests, os.path.join(a.out, "tab_datasets.tex"))
    if os.path.isdir(a.fusion):
        alpha_table(a.fusion, os.path.join(a.out, "tab_alpha.tex"))
    tp = os.path.join(a.tiered, "results.json")
    if os.path.exists(tp):
        import json
        tiered_tables(json.load(open(tp)), os.path.join(a.out, "tab_tiered.tex"), os.path.join(a.out, "tab_referral.tex"))
    else:
        print(f"no {tp}: tiered tables skipped")
    worse = 0
    if sig is not None:
        for k in ("bacc", "f1", "auc"):
            worse += int(((sig[f"{k}_p_holm"] < ALPHA) & (sig[f"{k}_diff"] < 0)).sum())
    print(f"written to {a.out}: tab_main, tab_auc, tab_sig, tab_ablation, tab_datasets (+ tab_tiered, tab_referral)")
    print(f"comparisons where a method is significantly better than ours (any metric): {worse}"
          + ("  <- the text says 'no method is significantly better'; fix the text" if worse else ""))


if __name__ == "__main__":
    main()
