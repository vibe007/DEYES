#!/usr/bin/env python
"""Denoise the Mitsuba test scenes (single frames, 39 scenes, 1 to 512 samples per pixel) and score them.

  python scripts/eval_mitsuba.py --ckpt weights/deyes_default.pt --root $MITSUBA_DATA --out results/default

Layout: ROOT/SCENE/aovs/progressive/spp_NNNN_{color,depth,normal_noflip,albedo}.exr (depth is log(1 + 1/d)) and
ROOT/SCENE/aovs/aggregated/mean_1024spp_color.exr (reference)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from deyes.denoiser import Denoiser  # noqa: E402
from deyes.io import read_exr_rgb, write_exr_rgb  # noqa: E402
from deyes.metrics import Metrics  # noqa: E402

EXCLUDE = {'volumetric-caustic'}        # its reference has not converged
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--root', default=os.environ.get('MITSUBA_DATA', 'data/mitsuba'))
ap.add_argument('--spps', default='1,2,4,8,16,32,64,128,256,512')
ap.add_argument('--scenes', default='')
ap.add_argument('--amp', default='bf16', choices=['none', 'bf16', 'fp16'])
ap.add_argument('--out', default='results/mitsuba')
ap.add_argument('--dump-exr', action='store_true')
ap.add_argument('--device', default='cuda')
A = ap.parse_args()


def chw(a):
    a = a[..., None] if a.ndim == 2 else a
    return torch.from_numpy(np.ascontiguousarray(np.transpose(a, (2, 0, 1))))[None]


def still_frame(root, scene, spp):
    """A Mitsuba still as a DEYES frame: no motion, no history (cold)."""
    p = os.path.join(root, scene, 'aovs', 'progressive', f'spp_{spp:04d}')
    color, depth = read_exr_rgb(p + '_color.exr'), read_exr_rgb(p + '_depth.exr')
    normal, albedo = read_exr_rgb(p + '_normal_noflip.exr'), read_exr_rgb(p + '_albedo.exr')
    ref = read_exr_rgb(os.path.join(root, scene, 'aovs', 'aggregated', 'mean_1024spp_color.exr'))
    n = np.linalg.norm(normal, axis=-1, keepdims=True)           # sample-averaged unit normals are shortened
    normal = np.where(n > 1e-6, normal / np.maximum(n, 1e-6), 0.0).astype(np.float32)
    f = {'color': chw(color), 'depth': chw(depth[..., :1] if depth.ndim == 3 else depth), 'normal': chw(normal),
         'diffuse': chw(np.clip(albedo, 0.0, 1.0)), 'reference': chw(ref)}
    h, w = color.shape[:2]
    cam = {'view_proj_mat': torch.eye(4)[None], 'camera_position': torch.zeros(1, 3),
           'camera_forward': torch.tensor([[0., 0., 1.]]), 'camera_up': torch.tensor([[0., 1., 0.]]),
           'camera_left': torch.tensor([[1., 0., 0.]]), 'crop_offset': torch.zeros(1, 2, dtype=torch.int32)}
    f.update(cam)
    f['prev_camera'] = dict(cam)
    f['motion'] = torch.zeros(1, 2, h, w)
    f['prev_depth'] = f['depth'].clone()
    return f


den = Denoiser(A.ckpt, device=A.device, amp=A.amp)
met = Metrics(A.device)
os.makedirs(A.out, exist_ok=True)
scenes = [s for s in A.scenes.split(',') if s] or sorted(
    d for d in os.listdir(A.root) if os.path.isdir(os.path.join(A.root, d)) and d not in EXCLUDE)
summary = {}
for spp in [int(s) for s in A.spps.split(',')]:
    per = {}
    for sc in scenes:
        f = still_frame(A.root, sc, spp)
        den.reset()
        out = den.step(f, spp)
        per[sc] = {'denoised': met(out, f['reference']), 'noisy': met(f['color'], f['reference'])}
        if A.dump_exr:
            write_exr_rgb(os.path.join(A.out, f'{sc}_{spp}spp.exr'), out)
    mean = {k: float(np.mean([p['denoised'][k] for p in per.values()])) for k in per[scenes[0]]['denoised']}
    summary[spp] = mean
    json.dump({'spp': spp, 'scenes': len(per), 'mean': mean, 'per_scene': per},
              open(os.path.join(A.out, f'mitsuba_{spp}spp.json'), 'w'), indent=1)
    print(f'[{spp:3d} spp] {len(per)} scenes  PSNR {mean["PSNR"]:.3f}  SSIM {mean["SSIM"]:.4f}  LPIPS {mean["LPIPS"]:.4f}',
          flush=True)
json.dump(summary, open(os.path.join(A.out, 'summary.json'), 'w'), indent=1)
