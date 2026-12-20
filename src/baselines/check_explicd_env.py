#!/usr/bin/env python3
"""Run ONCE on the server before Explicd (needs network to the HF mirror):
  HF_ENDPOINT=https://hf-mirror.com python src/baselines/check_explicd_env.py
Downloads BiomedCLIP and the timm ViT-B/16 in21k weights into the HF cache, builds the model and checks shapes.
Afterwards Explicd runs offline (HF_HUB_OFFLINE=1)."""
import torch
import timm
import open_clip
from open_clip import create_model_from_pretrained, get_tokenizer

print("torch", torch.__version__, "| timm", timm.__version__, "| open_clip", getattr(open_clip, "__version__", "?"))
name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
model, pre = create_model_from_pretrained(name)
tok = get_tokenizer(name)
print("preprocess:", pre)
_, txt, scale = model(None, tok(["this is a dermoscopic image, the color of the lesion is red"]))
print("text features", tuple(txt.shape), "logit scale", float(scale))
vit = timm.create_model("vit_base_patch16_224.orig_in21k", pretrained=True, num_classes=0)
missing = model.visual.trunk.load_state_dict(vit.state_dict())
print("trunk <- in21k ViT:", missing)
img, _, _ = model(torch.zeros(1, 3, 224, 224), None)
print("image features", tuple(img.shape), "| block 11:", type(model.visual.trunk.blocks[11]).__name__)
print("OK")
