#!/usr/bin/env python
"""Reduce a training checkpoint to the file used for inference: the EMA weights and the recipe.

  python scripts/make_release_ckpt.py runs/default/ckpt_last.pt weights/my_default.pt"""
import argparse

import torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('src')
ap.add_argument('dst')
A = ap.parse_args()
ck = torch.load(A.src, map_location='cpu', weights_only=True)
torch.save({'config': ck['config'], 'emas': ck['emas'], 'step': ck['step']}, A.dst)
print(f"{A.dst}: step {ck['step']}, {sum(v.numel() for v in next(iter(ck['emas'].values())).values()) / 1e6:.1f} M parameters")
