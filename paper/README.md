# Tables and figures of the paper

The scripts in this folder turn the experiment outputs into the tables and figures of the paper. No number is typed by hand.

## 1. From the experiment outputs to the result tables

Run this where the experiment outputs are, from the repository root, after `scripts/method/run_final.sh` and `src/coordinator/tiered.py`:

```bash
python paper/make_tables.py --final stage2/final_ege --manifests manifests --tiered stage2/tiered \
    --fusion stage2/fusion/HBfE --out paper/tables
mkdir -p paper/data/fusion_hbfe
for d in stage2/fusion/HBfE/*/la_*; do
  mkdir -p paper/data/fusion_hbfe/${d#stage2/fusion/HBfE/} && cp $d/fusion_results.json paper/data/fusion_hbfe/${d#stage2/fusion/HBfE/}/
done
cp runs_r1/summary_zm_ce.txt paper/data/          # written by scripts/baselines/run_zm_ce.sh
```

`make_tables.py` writes `tab_main.tex` (BACC and macro-F1), `tab_auc.tex`, `tab_sig.tex` (paired bootstrap with Holm correction), `tab_ablation_src.tex`, `tab_datasets.tex` (Table 1), `tab_tiered.tex`, `tab_referral.tex` and `tab_alpha.tex`.

The files in `tables/` and `data/` are the results reported in the paper. With them, everything below runs without the experiment outputs.

## 2. Tables 2–4

```bash
python paper/make_table_main.py       # Table 2: tab_main2.tex (all methods, GMACs, average rank)
python paper/make_table_h2h.py        # Table 3: tab_h2h.tex (LOPAgents against the strongest methods)
python paper/make_table_ablation.py   # Table 4: tab_ablation.tex (one tick column per agent)
```

`table_names.py` holds the display name, loss and operating-point flag of every method.

## 3. Figures

```bash
python paper/make_figures.py          # result figures -> paper/figures/*.pdf and *.png
python paper/make_figure_datasets.py  # class distribution and per-dataset scores (fig_datasets_perf)
```

`figure_data.py` reads the tables and the coordinator results once for all figures. It also checks that the per-class recalls it reads reproduce the balanced accuracy of LOPAgents in Table 2.

| Figure file | Content |
|---|---|
| `fig_main_bars` | BACC, macro-F1 and macro-AUC of LOPAgents and the strongest methods |
| `fig_advantage` | LOPAgents minus every method, all datasets and metrics |
| `fig_accuracy_vs_compute` | balanced accuracy against GMACs per image |
| `fig_ablation` | contribution of each agent |
| `fig_datasets_perf` | class distribution of each test set; image agent alone vs LOPAgents |
| `fig_alpha`, `fig_alpha_classes` | operating point α: overall scores and per-class recall |
| `fig_agent_weights` | reliability weight of each agent |
| `fig_fusion` | early fusion (concatenation) vs the metadata agent |
| `fig_per_class_recall`, `fig_confusion` | per-class recall and confusion matrices |
| `fig_referral` | tiered decision: referral results |

The two diagrams of the paper (the introduction figure and the method overview) were drawn by hand and are not generated here.
