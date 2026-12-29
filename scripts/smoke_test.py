#!/usr/bin/env python
"""Installation check: denoise four Noisebase test items and compare PSNR and output mean with expected/smoke_test.json.

  python scripts/smoke_test.py --ckpt weights/deyes_default.pt --data $NOISEBASE_DATA [--amp bf16]

Needs only sampleset_v1/test8/{bistro1/frame0000 to 0003, kitchen/frame0000, dining-room/frame0000}.zip (1.9 GB).
Exit status 1 on a mismatch."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402
from torch.utils.data import default_collate  # noqa: E402

from deyes.data.noisebase_test import RENDER_HW, NoisebaseTestSequence  # noqa: E402
from deyes.denoiser import Denoiser  # noqa: E402
from deyes.metrics import Metrics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = [  # (id, sequence, first frame, n frames, spp, mode)
    ('cold_bistro1_f0_4spp', 'bistro1', 0, 1, 4, 'cold'),
    ('cold_kitchen_f0_2spp', 'kitchen', 0, 1, 2, 'cold'),
    ('cold_dining-room_f0_8spp', 'dining-room', 0, 1, 8, 'cold'),
    ('warm_bistro1_f0-3_4spp', 'bistro1', 0, 4, 4, 'warm'),
]
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--data', default=os.environ.get('NOISEBASE_DATA', 'data/noisebase'))
ap.add_argument('--amp', default='none', choices=['none', 'bf16'])
ap.add_argument('--model', default='', help='deyes_default | deyes_interactive (default: from the checkpoint file name)')
ap.add_argument('--expected', default=os.path.join(HERE, '..', 'expected', 'smoke_test.json'))
ap.add_argument('--device', default='cuda')
A = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model = A.model or next((m for m in ('deyes_interactive', 'deyes_default') if m in os.path.basename(A.ckpt)), '')
assert model, 'pass --model deyes_default|deyes_interactive'
den = Denoiser(A.ckpt, device=A.device, amp=A.amp)
met = Metrics(A.device, lpips=False)
res = {}
t0 = time.time()
for iid, seq, f0, n, spp, mode in ITEMS:
    ds = NoisebaseTestSequence(A.data, seq, spp, frames=f0 + n)
    frames = [ds[i] for i in range(f0, f0 + n)]
    frames = [default_collate([b]) for b in frames]                  # batch size 1, as the eval DataLoader gives
    if mode == 'cold':
        den.reset()
        outs = [den.step(frames[0], spp)]
    else:
        outs = [o for _, o in den.denoise_sequence(iter(frames), spp, RENDER_HW)]
    ps = [met(o, b['reference'])['PSNR'] for o, b in zip(outs, frames)]
    res[iid] = {'PSNR': round(sum(ps) / len(ps), 4), 'PSNR_last': round(ps[-1], 4), 'out_mean': float(f'{outs[-1].mean().item():.6g}')}
    print(f'  {iid:28s} PSNR {res[iid]["PSNR"]:.4f} (last {res[iid]["PSNR_last"]:.4f})  out mean {res[iid]["out_mean"]:.6g}', flush=True)
print(f'[smoke] {model} amp={A.amp}: {len(ITEMS)} items in {time.time() - t0:.0f}s', flush=True)

X = json.load(open(A.expected))
E = X['expected'][model][A.amp]
T = X['tolerances'][A.amp]
bad = 0
for iid, r in res.items():
    e = E[iid]
    dp, dm = r['PSNR'] - e['PSNR'], (r['out_mean'] - e['out_mean']) / max(abs(e['out_mean']), 1e-12)
    ok = abs(dp) <= T['PSNR'] and abs(dm) <= T['out_mean_rel']
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {iid:28s} dPSNR {dp:+.4f} (bar {T['PSNR']})  out-mean rel {dm:+.2e} (bar {T['out_mean_rel']})")
print(f'[smoke] {"PASS" if not bad else "FAIL"}: {len(res) - bad}/{len(res)} items match {os.path.basename(A.expected)}')
sys.exit(1 if bad else 0)
