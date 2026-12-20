# Third-party code

The MIT License in `LICENSE` covers the code written for this project. The files below contain, or follow closely, code from other projects. Those parts remain under the licences of their original authors; please check each original repository before reusing them.

| File | Origin | Licence |
|---|---|---|
| `src/segmentation/egeunet.py` | EGE-UNet model, copied unchanged from [JCruan519/EGE-UNet](https://github.com/JCruan519/EGE-UNet) (`models/egeunet.py`). Ruan et al., MICCAI 2023 | Apache License 2.0 |
| `src/segmentation/train_egeunet.py` | follows the official EGE-UNet training recipe (same repository) | see the original repository |
| `src/baselines/train_ride.py` | port of [frank-xwang/RIDE-LongTailRecognition](https://github.com/frank-xwang/RIDE-LongTailRecognition). Wang et al., ICLR 2021 | see the original repository |
| `src/baselines/train_bcl.py` | port of [FlamieZhu/Balanced-Contrastive-Learning](https://github.com/FlamieZhu/Balanced-Contrastive-Learning). Zhu et al., CVPR 2022 | see the original repository |
| `src/baselines/train_ecl.py` | port of [zylbuaa/ECL](https://github.com/zylbuaa/ECL). Zhang et al., MICCAI 2023 | see the original repository |
| `src/baselines/train_explicd.py` | port of [yhygao/Explicd](https://github.com/yhygao/Explicd). Gao et al., MICCAI 2024 | see the original repository |
| `src/agents/train_metablock.py` (MetaBlock module) | port of [paaatcha/MetaBlock](https://github.com/paaatcha/MetaBlock). Pacheco and Krohling, IEEE JBHI 2021 | see the original repository |

The header of each file says what was kept from the original implementation and what was changed to run it on the splits of this study.

Pretrained weights are downloaded at run time and are not part of this repository: ImageNet weights through [timm](https://github.com/huggingface/pytorch-image-models), and BiomedCLIP for Explicd through [open_clip](https://github.com/mlfoundations/open_clip). Their own licences apply.

The datasets (ISIC 2019, ISIC 2018, MILK10k, Derm7pt) are not distributed here. Their terms of use are set by their providers.
