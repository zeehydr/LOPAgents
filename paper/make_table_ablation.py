#!/usr/bin/env python3
"""Table 4 (ablation) with one tick column per component, generated from tables/tab_ablation_src.tex."""
import os
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))

CONF = {  # configuration -> (metadata, field dropout, shape, colour)
    "Image agent (+ op.)": (0, None, 0, 0),
    "+ metadata, no field dropout": (1, 0, 0, 0),
    "+ metadata": (1, 1, 0, 0),
    "+ shape + colour": (0, None, 1, 1),
    "+ metadata, no field dropout, + shape + colour": (1, 0, 1, 1),
    "LOPAgents (full)": (1, 1, 1, 1),
}
T, X, NA = r"\checkmark", "", "--"
rows, out = [], []
for line in open("tables/tab_ablation_src.tex"):
    g = re.match(r"\\multicolumn\{7\}\{l\}\{\\textit\{(.+?)\}\}", line.strip())
    if g:
        out.append(("ds", g.group(1)))
        continue
    if "\\quad" in line:
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = re.sub(r"\\quad|\\textbf\{|\}", "", cells[0]).strip()
        out.append(("row", name, cells[1:]))

# best value per metric within each dataset block -> bold
blocks, cur = [], None
for item in out:
    if item[0] == "ds":
        cur = []
        blocks.append(cur)
    else:
        cur.append(item)
best = []
for b in blocks:
    best.append([max(float(r[2][2 * m]) for r in b) for m in range(3)])
bi, body = -1, []
for item in out:
    if item[0] == "ds":
        bi += 1
        if body:
            body.append(r"\midrule")
        body.append(r"\multicolumn{11}{l}{\textit{" + item[1] + r"}} \\")
        continue
    _, name, v = item
    m, fd, s, c = CONF[name]
    ticks = [T, T if m else X, NA if fd is None else (T if fd else X), T if s else X, T if c else X]
    full = name.startswith("LOPAgents")
    vals = [x if x else "--" for x in v]
    vals = [x[1:] if x.startswith("+") else (r"$-$" + x[1:] if x.startswith("-") and x != "--" else x) for x in vals]
    for m in range(3):
        if float(v[2 * m]) == best[bi][m]:
            vals[2 * m] = r"\textbf{" + vals[2 * m] + "}"
    body.append(" & ".join(ticks) + " & " + " & ".join(vals) + r" \\")

head = r"""\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}ccccc rr rr rr@{}}
\toprule
\multicolumn{5}{c}{Agents and training} & \multicolumn{2}{c}{BACC} & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{Macro-AUC}\\
\cmidrule(lr){1-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}
Image & Metadata & Field dropout & Shape & Colour & Value & $\Delta$ & Value & $\Delta$ & Value & $\Delta$\\
\midrule
"""
tail = "\n\\bottomrule\n\\end{tabular}}\n"
open("tables/tab_ablation.tex", "w").write(head + "\n".join(body) + tail)
print(head + "\n".join(body[:8]))
