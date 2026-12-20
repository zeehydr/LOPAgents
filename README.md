# LOPAgents

**LOPAgents: A lightweight multi-agent opinion-pooling method for imbalanced skin lesion diagnosis with incomplete metadata**

Zeeshan Haider\*, Haiyu Huang<br>
School of Computing and Artificial Intelligence, Southwest Jiaotong University, Chengdu, China<br>
\*Corresponding author

> **Status:** the paper is under review at *Expert Systems with Applications*. The citation below will be updated after publication.

This repository has the code for the paper: data preparation, the four agents, the coordinator, the tiered decision, all baselines, the statistical tests and the scripts that produce every table and figure.

---

## Contents

- [Overview](#overview)
- [Main results](#main-results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Smoke test](#smoke-test)
- [Training LOPAgents](#training-lopagents)
- [Reproducing the paper](#reproducing-the-paper)
- [Outputs and naming](#outputs-and-naming)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

## Overview

![LOPAgents overview](assets/overview.png)

LOPAgents (**L**ogarithmic **O**pinion **P**ooling **Agents**) classifies dermoscopic skin lesions with four small agents. Each agent reads a different kind of evidence, as a dermatologist would, and a learned coordinator pools their opinions.

| Agent | Input | Model | Abstains when |
|---|---|---|---|
| Image agent | dermoscopic image | EfficientNet-B0 with an MLP head, trained with logit adjustment | never |
| Metadata agent | age, sex, anatomic site (+ dataset-specific fields) | MLP trained with field dropout | age, sex and site are all missing |
| Shape agent | 8 asymmetry and border features of the lesion mask | MLP | the mask is degenerate |
| Colour agent | 21 CIE Lab colour features of the lesion | MLP | the mask is degenerate |

Lesion masks come from EGE-UNet (0.05 M parameters). The **coordinator** is a logarithmic opinion pool with one learned reliability weight per agent and one bias per class:

$$
s_c(x,z) = \sum_{a} m_a(x,z)\, w_a \log p_a(c \mid x,z) + b_c, \qquad \hat{y} = \arg\max_c\, s_c(x,z),
$$

where $m_a = 0$ when agent $a$ abstains. Every decision therefore splits exactly into one contribution per agent, and missing metadata needs no imputation. The weights and biases are fitted on the validation split with a class-weighted cross-entropy. Its exponent $\alpha$ sets the operating point between balanced accuracy and macro-F1, and is also chosen on validation.

A **tiered decision** lets the image agent decide alone when it is confident (tier 1). Other cases go to the full panel (tier 2), and the least confident cases can be referred to a dermatologist (tier 3).

**Key properties**

- **Class imbalance:** a logit-adjusted image agent and a class-weighted coordinator with a tunable operating point.
- **Incomplete metadata:** field dropout during training, and agents that abstain instead of guessing.
- **Interpretable:** each decision decomposes into the contributions of the agents.
- **Lightweight:** 4.41 M parameters and 0.48 GMACs per image, close to a single EfficientNet-B0.

## Main results

Test results: mean over three seeds (MILK10k: five-fold cross-validation). BACC = balanced accuracy.

| Dataset | Classes | System | BACC (%) | Macro-F1 (%) | Macro-AUC (%) |
|---|---|---|---|---|---|
| ISIC 2019 | 8 | Image agent alone | 63.83 | 60.80 | 92.76 |
| | | **LOPAgents** | **66.79** | **62.88** | **93.90** |
| ISIC 2018 | 7 | Image agent alone | 76.24 | 75.45 | 96.77 |
| | | **LOPAgents** | **77.45** | **77.82** | **97.50** |
| MILK10k | 11 | Image agent alone | 48.68 | 44.78 | 85.86 |
| | | **LOPAgents** | **51.49** | **47.01** | **89.19** |
| Derm7pt | 5 | Image agent alone | 62.15 | 55.31 | 89.17 |
| | | **LOPAgents** | **63.70** | **57.16** | **90.22** |

"Image agent alone" is the image agent with its own class bias fitted on validation (same operating-point rule as LOPAgents).

LOPAgents was compared with 15 methods under the same splits, using paired bootstrap tests with Holm correction. These include long-tailed learning (RIDE, BCL, ECL), a concept-based model (Explicd), image + metadata fusion (MetaBlock, concatenation) and a larger EfficientNet-B4. LOPAgents has the best average rank (1.9). On ISIC 2019 it is significantly better than all 15 methods in balanced accuracy and macro-AUC. On the other datasets it is on par with the strongest methods. One image costs 0.48 GMACs and 79.5 ms on a single CPU thread.

![Main comparison](assets/main_results.png)

## Repository structure

```
LOPAgents/
├── src/                          Python code, grouped by role
│   ├── data/
│   │   └── prepare_data.py           leakage-checked manifests (splits, metadata, folds) for the four datasets
│   ├── agents/
│   │   ├── train_baseline.py         EfficientNet-B0 trainer (CE / logit adjustment); shared data, metric and training code
│   │   ├── train_metablock.py        image agent (--fusion concat --zero-meta); also the MetaBlock and concatenation baselines
│   │   ├── train_metadata_agent.py   metadata agent (MLP, field dropout, abstention)
│   │   ├── extract_features.py       8 shape + 21 colour features from image and mask
│   │   └── train_feature_agent.py    shape agent and colour agent (MLP on one feature group, abstention)
│   ├── segmentation/
│   │   ├── egeunet.py                EGE-UNet model (unchanged from the official repository, Apache-2.0)
│   │   ├── train_egeunet.py          EGE-UNet training on ISIC 2018 Task 1 and mask prediction
│   │   └── train_seg.py              earlier U-Net segmenter (replaced by EGE-UNet; kept for the ablation)
│   ├── coordinator/
│   │   ├── fuse_agents.py            logarithmic opinion pool: fitting on validation, operating point, test evaluation
│   │   └── tiered.py                 tiered decision and referral (rules fixed in advance)
│   ├── baselines/
│   │   ├── train_ride.py, train_bcl.py, train_ecl.py, train_explicd.py    ports of the official code to our splits
│   │   ├── train_b4la.py             compute-matched EfficientNet-B4 (380 px) baseline
│   │   └── check_explicd_env.py      one-time download and check of the Explicd weights
│   ├── evaluation/
│   │   ├── final_report.py           all methods: metrics, paired bootstrap, Holm correction, ablation
│   │   ├── bootstrap_compare.py      paired bootstrap test between two systems
│   │   ├── table_metrics.py          extra metrics (precision, sensitivity, specificity, ...)
│   │   ├── summarize_runs.py         mean ± std over seeds / folds, per-class recall
│   │   ├── missing_meta_analysis.py  results split by how much metadata is missing
│   │   ├── probe_meta_usage.py       does an early-fusion model use its metadata? (permutation probe)
│   │   └── efficiency_bench.py       parameters, GMACs and CPU latency
│   └── checks/
│       ├── freeze_check.py           pre-declared rule: field-dropout metadata agent or not (validation only)
│       ├── seg_decision.py           pre-declared rule: EGE-UNet instead of U-Net (validation only)
│       ├── check_runs.py             detects runs written twice into the same folder
│       └── sweep_summary.py          validation-only comparison of training recipes
├── scripts/                      shell pipelines that run the experiments (run them from the repository root)
│   ├── method/                       LOPAgents: stage 1, stage 2, image agent, EGE-UNet agents, final tables
│   ├── baselines/                    every compared method
│   ├── analysis/                     recipe sweep, operating-point frontier, early vs late fusion, extra tests
│   └── jobs/                         run long jobs in the background (runjob.sh, jobs.sh) and watch progress
├── paper/                        tables and figures of the paper, from the result files
│   ├── make_tables.py                experiment outputs -> paper/tables/*.tex
│   ├── make_table_main.py, make_table_h2h.py, make_table_ablation.py      Tables 2, 3 and 4
│   ├── make_figures.py, make_figure_datasets.py, figure_data.py           result figures
│   ├── tables/                       result tables of the paper (inputs of the figure scripts)
│   └── data/                         coordinator results of the final system (fusion_results.json per run)
├── tests/
│   ├── make_toy_data.py              synthetic images, masks and metadata
│   └── smoke_test.sh                 end-to-end run of the whole pipeline on the toy data (CPU, ~2 min)
├── assets/                       images used in this README
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

All Python scripts are standalone command-line programs: run them with `python src/<group>/<script>.py --help` to see their options. Scripts that use code from another group find it by themselves; nothing needs to be installed as a package.

## Installation

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/zeehydr/LOPAgents.git
cd LOPAgents
conda create -n lopagents python=3.11 -y && conda activate lopagents
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version first (see [pytorch.org](https://pytorch.org/get-started/locally/)).

The backbones start from the ImageNet weights of `timm`, which are downloaded from the Hugging Face Hub on first use. If `huggingface.co` is not reachable, set `export HF_ENDPOINT=https://hf-mirror.com`, or pass a local weight file with `--pretrained-file`. Once the weights are cached, `export HF_HUB_OFFLINE=1` keeps all runs offline.

The paper figures use the Liberation Sans font (`sudo apt install fonts-liberation`); without it, matplotlib falls back to its default font.

## Data

The four datasets are public and are not redistributed here. Download them from the original sources:

| Dataset | Source | Used for |
|---|---|---|
| ISIC 2019 | [ISIC Challenge](https://challenge.isic-archive.com/data/) | classification (8 classes) |
| ISIC 2018 Task 3 | [ISIC Challenge](https://challenge.isic-archive.com/data/) | classification (7 classes) |
| ISIC 2018 Task 1 | [ISIC Challenge](https://challenge.isic-archive.com/data/) | training EGE-UNet (lesion masks) |
| MILK10k | [ISIC Challenge](https://challenge.isic-archive.com/data/) | classification (11 classes), 5-fold cross-validation |
| Derm7pt | [Seven-point checklist dataset](https://derm.cs.sfu.ca/) | classification (5 classes), official splits |

`prepare_data.py` expects this layout under `--root`:

```
<root>/
├── isic2018/{train,val,test}/<CLASS>/*.jpg     + ISIC2018_Task3_* csv files
├── isic2019/{train,val,test}/<CLASS>/*.jpg     + ISIC_2019_* csv files + isic2019_{train,val}.csv
├── derm7pt/images/<folder>/*.jpg               + derm7pt/meta/{meta.csv,train_indexes.csv,valid_indexes.csv,test_indexes.csv}
└── MILK10K/MILK10k_Training_Input/<lesion_id>/*.jpg   + MILK10k_* csv files
```

Build the manifests (the splits used in the paper):

```bash
python src/data/prepare_data.py --root /path/to/classification/data \
    --seg-root /path/to/ISIC2018_Task1 --out manifests --seed 42 --hash --regroup-isic2019
```

This writes `manifests/{isic2019,isic2018,milk10k,derm7pt}.csv`, `seg_isic2018.csv`, `classes.json` and `report.txt`. The report lists class counts, missing metadata and the leakage and duplicate checks. The checks group ISIC 2019 by lesion and by exact duplicate images. They also keep every image that is in a classification validation or test split out of the segmentation training set. The test splits are the official ones (ISIC 2019, ISIC 2018, Derm7pt). MILK10k gets a lesion-level, stratified 5-fold column: run *k* tests on fold *k* and validates on fold *k*+1.

## Smoke test

To check an installation, run the whole pipeline on synthetic toy data. It needs a CPU only, takes about two minutes and downloads nothing:

```bash
bash tests/smoke_test.sh
```

It trains the image, metadata, shape and colour agents for three seeds. Then it fits the coordinator, runs the tiered decision and a paired bootstrap test, and ends with `SMOKE TEST PASSED`. The numbers it prints mean nothing.

## Training LOPAgents

The commands below build LOPAgents for one dataset and one seed. The shell pipelines in `scripts/` run the same commands for all datasets, seeds and folds (see [Reproducing the paper](#reproducing-the-paper)).

```bash
DS=isic2019; SEED=0; R=runs_r1; S=stage2
FOLD=""; EXTRA=""   # derm7pt: EXTRA="--extra-cat elevation"    milk10k: FOLD="--fold 0"; EXTRA="--extra-cat skin_tone"

# 1) image agent: EfficientNet-B0 + MLP head, logit adjustment, image only        (GPU)
python src/agents/train_metablock.py --manifest manifests/$DS.csv --out $R --fusion concat --zero-meta \
    --loss la --epochs 30 --patience 0 --ema --lr 3e-4 --seed $SEED $FOLD $EXTRA

# 2) metadata agent with field dropout                                             (CPU, minutes)
python src/agents/train_metadata_agent.py --manifest manifests/$DS.csv --out $R --field-dropout 0.3 \
    --seed $SEED $FOLD $EXTRA

# 3) lesion masks: EGE-UNet trained once on ISIC 2018 Task 1, then one pass per image   (GPU)
python src/segmentation/train_egeunet.py train --seg-manifest manifests/seg_isic2018.csv --out $S/seg_ege
python src/segmentation/train_egeunet.py predict --ckpt $S/seg_ege/best.pt --mask-dir $S/masks_ege \
    --manifests manifests/$DS.csv

# 4) shape and colour features, then the two feature agents                        (CPU)
python src/agents/extract_features.py --manifests manifests/$DS.csv --mask-dir $S/masks_ege --out $S/features_ege
for g in shape color; do
  python src/agents/train_feature_agent.py --manifest manifests/$DS.csv --features $S/features_ege/$DS.csv \
      --prefix ${g}_ --name ${g}ege --seed $SEED $FOLD --out $R
done

# 5) coordinator: logarithmic opinion pool fitted on validation, evaluated once on test   (CPU)
D=$R/$DS; ID=_seed$SEED; RUN=la_seed$SEED          # milk10k: ID=_fold0_seed0; RUN=la_fold0
python src/coordinator/fuse_agents.py \
    --agents $D/concat-zerometa_la$ID $D/metafd_mlp$ID $D/shapeege_mlp$ID $D/colorege_mlp$ID \
    --names triage meta shape color --alphas 0 0.25 0.5 0.75 1 --out $S/fusion/HBfE/$DS/$RUN
```

The first agent passed to `fuse_agents.py` is the image agent (called *triage* in the code). The coordinator writes `fusion_results.json` with validation and test metrics of every variant, the learned weights and biases, and per-image test predictions. The system reported in the paper is variant `V3` at the operating point chosen on validation (`V3@val`). Use `fuse_agents.py --aggregate <folders>` to average over seeds.

**Tiered decision.** When the coordinator has been fitted for every seed (or fold) of a dataset:

```bash
python src/coordinator/tiered.py --stage2 stage2 --out stage2/tiered --datasets isic2019
```

## Reproducing the paper

The pipelines expect two GPUs (`CUDA_VISIBLE_DEVICES=0` and `1`); edit the queues at the top of each script for other set-ups. All scripts take the manifest, runs and output folders as optional arguments (defaults: `manifests`, `runs_r1`, `stage2`); the usage line at the top of each script lists them. For long runs, `bash scripts/jobs/runjob.sh NAME bash scripts/...` starts a job in the background, and `bash scripts/jobs/jobs.sh` shows the status of all jobs.

| Step | Command | What it produces |
|---|---|---|
| 1 | `python src/data/prepare_data.py ...` (see [Data](#data)) | manifests and the leakage report |
| 2 | `bash scripts/baselines/run_baselines.sh` | EfficientNet-B0 with CE and LA (Table 2) |
| 3 | `bash scripts/method/run_stage1.sh` | metadata agents without field dropout (ablation) |
| 4 | `bash scripts/method/run_stage2.sh` | U-Net masks and shape/colour agents (earlier segmenter; optional: without it, step 5 reports errors for the U-Net fusions only) |
| 5 | `bash scripts/method/run_head.sh` | image agent (B0 + MLP head, LA), metadata agent with field dropout, their fusions |
| 6 | `bash scripts/method/run_lightseg.sh` | EGE-UNet, masks, shape/colour agents, the final system and its ablations; applies the pre-declared segmenter rule |
| 7 | `bash scripts/baselines/run_zm_ce.sh` | B0 + MLP head with CE (Table 2) |
| 8 | `bash scripts/baselines/run_lt_baseline.sh METHOD "0 1" isic2019 isic2018 milk10k derm7pt` for `ride`, `bcl`, `ecl`, `explicd`, `b4la` | long-tailed, concept-based and EfficientNet-B4 baselines |
| 9 | `bash scripts/baselines/run_metablock.sh`, `run_metablock_official.sh`, `run_concat.sh` | image + metadata baselines |
| 10 | `bash scripts/method/run_final.sh` | `stage2/final_ege/`: main table, paired bootstrap with Holm correction, ablation |
| 11 | `python src/coordinator/tiered.py --stage2 stage2 --out stage2/tiered` | tiered decision and referral |
| 12 | `python src/evaluation/efficiency_bench.py --threads 1 4` | parameters, GMACs and CPU latency |
| 13 | `python paper/make_tables.py --final stage2/final_ege --manifests manifests --tiered stage2/tiered --fusion stage2/fusion/HBfE --out paper/tables` | LaTeX tables |
| 14 | see [`paper/README.md`](paper/README.md) | Tables 2–4 and the result figures |

Explicd needs the BiomedCLIP weights: run `python src/baselines/check_explicd_env.py` once with network access before step 8.

`scripts/analysis/` has the supporting experiments. `sweep_recipe.sh` chooses the shared training recipe on validation. `run_frontier.sh` traces the BACC/macro-F1 trade-off of the operating point. `run_fusion_study.sh` compares early and late metadata fusion and probes whether early fusion uses metadata. `run_significance.sh` and `run_concat_followup.sh` hold extra tests from development.

**Protocol.** Every choice is made on validation data only: the training recipe, the field-dropout metadata agent (`freeze_check.py`), the segmenter (`seg_decision.py`), the coordinator weights and operating point, and the tier and referral thresholds. Each test set is evaluated once.

## Outputs and naming

```
runs_r1/<dataset>/<run>/          one trained agent or baseline: config.json, history.csv, best.pt,
                                  val_predictions.csv, test_predictions.csv, test_metrics.json
stage2/fusion/<config>/<dataset>/la_<seed|fold>/   one fitted coordinator: fusion_results.json + test predictions
stage2/final_ege/                 main_table, significance and ablation (.md and .csv)
stage2/tiered/                    summary.md, results.json, risk-coverage curves
```

Run names end in `_seed<s>`, or `_fold<k>_seed0` for MILK10k. The main agent runs are:

| Run | Agent |
|---|---|
| `concat-zerometa_la` | image agent (EfficientNet-B0 + MLP head, LA, metadata input zeroed) |
| `metafd_mlp` / `meta_mlp` | metadata agent with / without field dropout |
| `shapeege_mlp`, `colorege_mlp` | shape and colour agents on EGE-UNet masks (`shape_mlp`, `color_mlp`: U-Net masks) |

Coordinator configurations (`stage2/fusion/<config>`):

| Config | Agents | In the paper |
|---|---|---|
| `ZM` | image | image agent alone (+ its own class bias, `V1@val`) |
| `HA` / `HAf` | image + metadata (without / with field dropout) | ablation |
| `HCE` | image + shape + colour | ablation |
| `HBE` | image + metadata without field dropout + shape + colour | ablation |
| `HBfE` | image + metadata + shape + colour | **LOPAgents** |

Configurations without the `E` suffix use the earlier U-Net masks. `A`, `B` and `C` are the stage-1 and stage-2 systems built on the plain EfficientNet-B0 image agent.

Coordinator variants in `fusion_results.json`: `V0` = image agent alone; `V1` = image agent + class bias; `V2` = equal weights, no bias; `V3` = one learned weight per agent + class bias (**LOPAgents**); `V4` = class-conditional weights (not used). `@a<α>` gives the operating point, and `@val` is the one chosen on validation.

## Citation

If you use this code, please cite:

```bibtex
@article{haider2026lopagents,
  title   = {{LOPAgents}: A lightweight multi-agent opinion-pooling method for imbalanced skin lesion diagnosis with incomplete metadata},
  author  = {Haider, Zeeshan and Huang, Haiyu},
  journal = {Expert Systems with Applications},
  note    = {Under review},
  year    = {2026}
}
```

## License and acknowledgements

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). Some files come from, or follow, other projects, which keep their own licences. They are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). These include EGE-UNet (Apache-2.0) and the baselines ported from their official code (RIDE, BCL, ECL, Explicd, MetaBlock). We thank their authors, and the ISIC Archive and the Derm7pt authors for making their data public.

For questions about the paper or the code, please open an issue.
