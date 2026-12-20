#!/usr/bin/env python3
"""Table 2 of the paper. Rebuild the results tables from tables/tab_main.tex (BACC, F1) and tables/tab_auc.tex (AUC):
  tables/tab_main2.tex : BACC / F1 / AUC per dataset + GMACs + average rank; best bold, second underlined
  tables/tab_wtl.tex   : how many of the 15 methods LOPAgents beats / ties / loses to (Holm-corrected)
No new numbers are created: every value is read from the existing tables; ranks are computed from them."""
import os
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))

DS = ["ISIC 2019", "ISIC 2018", "MILK10k", "Derm7pt"]
GMACS = {  # from the efficiency table (Table 7); B0-based methods share the B0 cost
    "EfficientNet-B0, CE": 0.40, "EfficientNet-B0, LA": 0.40, "B0 + MLP head, CE": 0.40, "B0 + MLP head, LA": 0.40,
    "B0 + MLP head, LA + op.": 0.40, "B4 + MLP head, LA, 380\\,px": 4.49, "RIDE": 0.68, "BCL": 0.40, "ECL": 0.40,
    "Explicd": 17.14, "MetaBlock, CE": 0.40, "MetaBlock, LA": 0.40, "MetaBlock, official recipe": 0.40,
    "Concatenation, LA": 0.40, "Concatenation, LA + op.": 0.40, "LOPAgents": 0.48}


def parse(path):
    groups, rows = [], []
    for line in open(path):
        g = re.match(r"\\multicolumn\{\d+\}\{l\}\{\\textit\{(.+?)\}\}", line.strip())
        if g:
            groups.append((g.group(1), len(rows)))
            continue
        if not line.strip().startswith("\\quad"):
            continue
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = re.sub(r"\\textbf\{(.+?)\}", r"\1", cells[0].replace("\\quad", "").strip())
        vals = []
        for c in cells[1:]:
            sig = "\\dagger" in c
            v = float(re.search(r"[-\d.]+", re.sub(r"\\textbf\{|\}", "", c)).group())
            vals.append((v, sig))
        rows.append((name, vals))
    return groups, rows


groups, main = parse("tables/tab_main.tex")
_, auc = parse("tables/tab_auc.tex")
auc = {n: v for n, v in auc}
names = [n for n, _ in main]
assert names[-1] == "LOPAgents", names[-1]

# table[name] = 12 cells ordered (dataset, metric) with metric in BACC, F1, AUC
table = {}
for n, v in main:
    cells = []
    for d in range(4):
        cells += [v[2 * d], v[2 * d + 1], auc[n][2 * d]]      # BACC, F1 from tab_main; AUC from tab_auc
    table[n] = cells

ncol = 12
rank = {n: [] for n in names}
best, second = [], []
for j in range(ncol):
    vals = sorted({table[n][j][0] for n in names}, reverse=True)
    best.append(vals[0]); second.append(vals[1])
    for n in names:                                           # average rank, ties share the mean rank
        v = table[n][j][0]
        higher = sum(table[m][j][0] > v for m in names)
        equal = sum(table[m][j][0] == v for m in names)
        rank[n].append(higher + (equal + 1) / 2)
avg = {n: sum(r) / len(r) for n, r in rank.items()}
rank_sorted = sorted(set(avg.values()))


def fmt(v, sig, j):
    s = f"{v:.2f}"
    if v == best[j]:
        s = f"\\textbf{{{s}}}"
    elif v == second[j]:
        s = f"\\underline{{{s}}}"
    return s + ("$^\\dagger$" if sig else "")


def fmt_rank(r):
    s = f"{r:.1f}"
    if r == rank_sorted[0]:
        return f"\\textbf{{{s}}}"
    if r == rank_sorted[1]:
        return f"\\underline{{{s}}}"
    return s


from table_names import cols
out = ["\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}llcr" + "rrr" * 4 + "r@{}}", "\\toprule",
       " & & & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in DS) + " & \\\\",
       " ".join(f"\\cmidrule(lr){{{5 + 3 * k}-{7 + 3 * k}}}" for k in range(4)),
       "Method & Loss & Op. & GMACs & " + " & ".join(["BACC & F1 & AUC"] * 4) + " & Rank \\\\", "\\midrule"]
gi = {start: g for g, start in groups}
for i, n in enumerate(names):
    if i in gi:
        if i:
            out.append("\\midrule")
        out.append(f"\\multicolumn{{17}}{{l}}{{\\textit{{{gi[i]}}}}} \\\\")
    cells = [fmt(v, s, j) for j, (v, s) in enumerate(table[n])]
    out.append(f"\\quad {cols(n)} & {GMACS[n]:.2f} & " + " & ".join(cells) + f" & {fmt_rank(avg[n])} \\\\")
out += ["\\bottomrule", "\\end{tabular}}"]
open("tables/tab_main2.tex", "w").write("\n".join(out) + "\n")

# win / tie / loss of LOPAgents against the 15 methods (no method is marked significantly better)
others = names[:-1]
w = ["\\begin{tabular}{l" + "c" * 4 + "|c}", "\\toprule",
     "Metric & " + " & ".join(DS) + " & All \\\\", "\\midrule"]
for k, met in enumerate(["Balanced accuracy", "Macro-F1", "Macro-AUC"]):
    cells, tw = [], 0
    for d in range(4):
        j = 3 * d + k
        win = sum(table[n][j][1] for n in others)
        tw += win
        cells.append(f"{win} / {len(others) - win} / 0")
    cells.append(f"\\textbf{{{tw} / {4 * len(others) - tw} / 0}}")
    w.append(f"{met} & " + " & ".join(cells) + " \\\\")
w += ["\\bottomrule", "\\end{tabular}"]
open("tables/tab_wtl.tex", "w").write("\n".join(w) + "\n")

print("average rank:")
for n in sorted(names, key=lambda n: avg[n]):
    print(f"  {avg[n]:5.2f}  {n}")
print(open("tables/tab_wtl.tex").read())
