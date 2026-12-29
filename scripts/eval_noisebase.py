#!/usr/bin/env python
"""Denoise the Noisebase test sequences and score them (test8 for 2 / 4 / 8 spp, test32 for 32 spp).

  python scripts/eval_noisebase.py --ckpt weights/deyes_default.pt --data $NOISEBASE_DATA --out results/default                 # fp32 weights
  python scripts/eval_noisebase.py --ckpt weights/deyes_default.pt --data $NOISEBASE_DATA --out results/default_int8 \\
      --engine engines/default_1024x1920.plan --engine-cold engines/default_cold_1024x1920.plan                               # INT8 engines

Warm: every sequence with its history.  --cold: every frame on its own.  Metrics: L1 on linear radiance; PSNR, SSIM, LPIPS on ACES +
gamma 2.2, averaged over all frames."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from deyes.data.noisebase_test import RENDER_HW, sequences  # noqa: E402
from deyes.denoiser import Denoiser  # noqa: E402
from deyes.io import write_exr_rgb  # noqa: E402
from deyes.metrics import Metrics  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--data', default=os.environ.get('NOISEBASE_DATA'))
ap.add_argument('--out', default='results')
ap.add_argument('--spps', default='2,4,8,32')
ap.add_argument('--seqs', default='', help='comma list (default: all)')
ap.add_argument('--frames', type=int, default=0, help='only the first N frames of each sequence')
ap.add_argument('--cold', action='store_true')
ap.add_argument('--amp', default='bf16', choices=['none', 'bf16', 'fp16'])
ap.add_argument('--engine', help='use the fast path with this TensorRT engine')
ap.add_argument('--engine-cold', help='default model: its engine for frames without history')
ap.add_argument('--save-exr', action='store_true', help='also write the denoised frames')
A = ap.parse_args()

if A.engine:
    from deyes.deploy.fast.runtime import FastDenoiser
    den = FastDenoiser(A.ckpt, A.engine, A.engine_cold)
else:
    den = Denoiser(A.ckpt, amp=A.amp)
metrics = Metrics('cuda')
os.makedirs(A.out, exist_ok=True)


def denoise(loader, spp):
    """-> (index, output, reference)."""
    refs = {}

    def frames():
        for i, b in enumerate(loader):
            if A.frames and i >= A.frames:
                return
            refs[i] = b['reference']
            yield b
    if A.cold:
        outs = ((i, den.step(b, spp, cold=True) if A.engine else (den.reset(), den.step(b, spp))[1]) for i, b in enumerate(frames()))
    else:
        outs = den.denoise_sequence(frames(), spp, RENDER_HW)
    for i, out in outs:
        yield i, out, refs.pop(i)


for spp in map(int, A.spps.split(',')):
    rows, per = [], {}
    for name, loader in sequences(A.data, spp, [s for s in A.seqs.split(',') if s] or None):
        ms = []
        for i, out, ref in denoise(loader, spp):
            ms.append(metrics(out, ref))
            if A.save_exr:
                path = os.path.join(A.out, f'{name}_{spp}spp', f'{i:04d}.exr')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                write_exr_rgb(path, out)
        per[name] = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}
        rows += ms
        print(f'{spp:3d} spp {name:12s} {len(ms):4d} frames  ' + '  '.join(f'{k} {v:.4f}' for k, v in per[name].items()), flush=True)
    mean = {k: sum(m[k] for m in rows) / len(rows) for k in rows[0]}
    protocol = 'cold' if A.cold else 'warm'
    with open(os.path.join(A.out, f'nb_{protocol}_{spp}spp.json'), 'w') as f:
        json.dump(dict(spp=spp, protocol=protocol, checkpoint=A.ckpt, engine=A.engine, n_frames=len(rows), mean=mean, per_sequence=per), f, indent=1)
    print(f'{spp:3d} spp {protocol} mean     {len(rows):4d} frames  ' + '  '.join(f'{k} {v:.4f}' for k, v in mean.items()), flush=True)
