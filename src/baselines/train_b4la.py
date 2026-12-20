#!/usr/bin/env python3
"""
Compute-matched image-only baseline: EfficientNet-B4 at 380 px with the same MLP head and recipe as our triage
(LA, AdamW 3e-4, 30 epochs, EMA, metadata zeroed = image only). About 4.4 GMACs, i.e. roughly half of our full
pipeline (8.4 GMACs incl. segmentation) and 11x the B0 triage. Runs are named b4la[_fold<k>]_seed<s>.
Used through run_lt_baseline.sh:  bash scripts/baselines/run_lt_baseline.sh b4la "0 1" isic2019 isic2018 milk10k derm7pt
"""
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d)  # src/ groups
                for d in ("agents", "segmentation", "coordinator", "baselines", "evaluation")]
import train_metablock  # noqa: E402

man = sys.argv[sys.argv.index("--manifest") + 1]
extra = {"derm7pt": ["--extra-cat", "elevation"], "milk10k": ["--extra-cat", "skin_tone"]}.get(
    os.path.basename(man).replace(".csv", ""), [])
sys.argv += ["--model", "efficientnet_b4", "--img-size", "380", "--fusion", "concat", "--zero-meta", "--loss", "la",
             "--epochs", "30", "--patience", "0", "--ema", "--lr", "3e-4", "--run-prefix", "b4la", "--fast", "--workers", "12"] + extra
train_metablock.main()
