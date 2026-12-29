#!/usr/bin/env python
"""Denoise the RenderMan test set (8 sequences of 96 frames) and score it.

  python scripts/eval_renderman.py --ckpt weights/deyes_default.pt --root $RENDERMAN_DATA --mode warm --rungs 2,4,8,32 --out results/default

warm: every sequence with its history, with the cameras in deyes/data/rm_poses.npy (--recompute-poses recovers them from the 512-spp frames); cold: every frame on its own.
PSNR, L1 and LPIPS (AlexNet) on ACES + gamma 2.2 with one exposure per scene, SMAPE on linear radiance, PSNR of the worst 32-pixel tile,
and the temporal scores tPSNR and tRMAE."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from deyes.data import renderman as RMD  # noqa: E402
from deyes.denoiser import Denoiser  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--root', default=os.environ.get('RENDERMAN_DATA', 'data/renderman'))
ap.add_argument('--mode', choices=['warm', 'cold'], default='warm')
ap.add_argument('--rungs', default='2,4,8,32')
ap.add_argument('--scenes', default=','.join(RMD.SCENES))
ap.add_argument('--frames', type=int, default=96, help='first N frames of each sequence (smoke tests)')
ap.add_argument('--recompute-poses', action='store_true')
ap.add_argument('--amp', default='bf16', choices=['none', 'bf16', 'fp16'])
ap.add_argument('--device', default='cuda')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--save-exr', default='', help='also write every output frame to DIR/<mode>/<rung>/<S>_wWWW.exr')
ap.add_argument('--out', default='results/renderman')
A = ap.parse_args()
torch.set_num_threads(A.threads)

den = Denoiser(A.ckpt, device=A.device, amp=A.amp)
os.makedirs(A.out, exist_ok=True)
jl = open(os.path.join(A.out, f'rm_{A.mode}.jsonl'), 'w')
scenes = A.scenes.split(',')
poses = {S: RMD.scene_poses(A.root, S, A.frames, A.recompute_poses) for S in scenes} if A.mode == 'warm' else {}
summary = {}
for spp in [int(r) for r in A.rungs.split(',')]:
    t0, recs, temporal = time.time(), [], {}
    for S in scenes:
        ds = RMD.RMSequence(A.root, S, spp, range(A.frames), poses.get(S))
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
        tm = RMD.Temporal()
        if A.mode == 'warm':
            outs = den.denoise_sequence(loader, spp, render_hw=ds.render_hw)
        else:
            outs = ((i, (den.reset(), den.step(b, spp))[1]) for i, b in enumerate(loader))
        for i, out in outs:
            w = ds.fids[i]
            x = np.transpose(out[0].float().cpu().numpy(), (1, 2, 0)).copy()
            gt = RMD.read_rgb(RMD.p_gt(A.root, S, w))
            m = RMD.frame_metrics(x, gt, S)
            tm.feed(RMD.display8(x, S), RMD.display8(gt, S))
            rec = dict(scene=S, key=f'{S}_w{w:03d}', rung=spp, **m)
            recs.append(rec)
            jl.write(json.dumps(rec) + '\n')
            if A.save_exr:
                from deyes.io import write_exr_rgb
                p = os.path.join(A.save_exr, A.mode, str(spp), f'{S}_w{w:03d}.exr')
                os.makedirs(os.path.dirname(p), exist_ok=True)
                write_exr_rgb(p, out)
        temporal[S] = tm.result()
    jl.flush()
    mean = {k: float(np.mean([r[k] for r in recs])) for k in ('psnr', 'lpips', 'l1', 'smape', 'worst_tile')}
    mean['tpsnr'] = float(np.mean([v[0] for v in temporal.values()]))
    mean['trmae'] = float(np.mean([v[1] for v in temporal.values()]))
    mean['n_frames'] = len(recs)
    summary[str(spp)] = dict(mean=mean, per_scene_temporal=temporal)
    print(f'[RM {A.mode} {spp:3d} spp] {len(recs)} frames  PSNR {mean["psnr"]:.3f}  LPIPS {mean["lpips"]:.4f}  L1 {mean["l1"]:.4f}  '
          f'tPSNR {mean["tpsnr"]:.3f}  ({(time.time() - t0) / 60:.1f} min)', flush=True)
    json.dump({'mode': A.mode, 'amp': A.amp, 'checkpoint': A.ckpt, 'scenes': scenes, 'frames': A.frames, 'rungs': summary},
              open(os.path.join(A.out, f'rm_{A.mode}.json'), 'w'), indent=1)
