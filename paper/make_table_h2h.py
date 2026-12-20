#!/usr/bin/env python3
"""Table 3: LOPAgents against every method with an average rank below 7 in Table 2.
Per dataset: difference in balanced accuracy (LOPAgents minus method, points) and its Holm-corrected p-value,
both from tables/tab_sig.tex (paired bootstrap). W/T/L: significant wins / ties / losses of LOPAgents over the
12 dataset-metric tests, from the significance marks of Table 2.
"""
import os
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from figure_data import MAIN, AUC, SIG, GMACS  # noqa: E402
from table_names import cols  # noqa: E402

# average ranks from Table 2
ranks = {}
for line in open("tables/tab_main2.tex"):
    if "\\quad" in line:
        ranks_cell = line.split("&")[-1]
        ranks[len(ranks)] = float(re.findall(r"[\d.]+", ranks_cell)[0])
order = [n for n in MAIN]                      # same order as Table 2
avg = dict(zip(order, ranks.values()))
rivals = sorted([n for n in order if avg[n] < 7 and n != "LOPAgents"], key=lambda n: avg[n])

# Holm-corrected p-values from tab_sig.tex
PV = {}
for line in open("tables/tab_sig.tex"):
    if "[" in line and "&" in line:
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        PV[cells[0].replace("\\,", " ")] = [c.split("],")[-1].strip() for c in cells[1:]]


def num(x):
    return f"{x:.2f}" if x >= 0 else f"$-${-x:.2f}"


def pval(p):
    return "$<$0.001" if "<" in p else p


rows = []
for n in rivals:
    cells = []
    for i, (d, lo, hi, s) in enumerate(SIG[n]):
        dv = num(d)
        cells += [f"\\textbf{{{dv}}}" if s else dv, pval(PV[n][i])]
    assert [MAIN[n][2 * i][1] for i in range(4)] == [x[3] for x in SIG[n]], n
    wins = sum(MAIN[n][j][1] for j in range(8)) + sum(AUC[n][2 * i][1] for i in range(4))
    rows.append(f"{cols(n)} & {GMACS[n]:.2f} & " + " & ".join(cells) + f" & {wins}/{12 - wins}/0 \\\\")

out = r"""\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcr rr rr rr rr c@{}}
\toprule
 & & & & \multicolumn{2}{c}{ISIC 2019} & \multicolumn{2}{c}{ISIC 2018} & \multicolumn{2}{c}{MILK10k} & \multicolumn{2}{c}{Derm7pt} & \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
LOPAgents vs. & Loss & Op. & GMACs & $\Delta$BACC & $p$ & $\Delta$BACC & $p$ & $\Delta$BACC & $p$ & $\Delta$BACC & $p$ & W/T/L\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
"""
open("tables/tab_h2h.tex", "w").write(out)
print(out)
