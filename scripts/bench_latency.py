#!/usr/bin/env python
"""Latency of the fast path (paper, appendix "Latency"): Noisebase bistro1 at 4 spp, 1024 x 1920, 60 frames, the first 10 not timed.

  python scripts/bench_latency.py --ckpt weights/deyes_interactive.pt --engine engines/interactive_1024x1920.plan --data $NOISEBASE_DATA
  python scripts/bench_latency.py --ckpt weights/deyes_default.pt --engine engines/default_1024x1920.plan \\
      --engine-cold engines/default_cold_1024x1920.plan --data $NOISEBASE_DATA

warm: the recurrent state is carried; cold: every frame starts without history.  The reported time is everything on the GPU after the
host-to-device copy of the frame (input assembly, network, kernel pyramid): median and 90th percentile."""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402

from deyes.data.noisebase_test import NoisebaseTestSequence  # noqa: E402
from deyes.deploy.fast.runtime import FastDenoiser  # noqa: E402
from deyes.window import WIN_K  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--engine', required=True)
ap.add_argument('--engine-cold')
ap.add_argument('--data', default=os.environ.get('NOISEBASE_DATA'))
ap.add_argument('--frames', type=int, default=60)
A = ap.parse_args()
WARMUP, SPP = 10, 4


def tree(f, b):
    return {k: tree(f, v) if isinstance(v, dict) else f(v) if torch.is_tensor(v) else v for k, v in b.items()}


torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
data = torch.utils.data.Subset(NoisebaseTestSequence(A.data, 'bistro1', SPP), range(A.frames + 3))
host = [tree(torch.Tensor.pin_memory, b) for b in torch.utils.data.DataLoader(data, batch_size=1, num_workers=4)]
den = FastDenoiser(A.ckpt, A.engine, A.engine_cold)
gpu = [tree(torch.Tensor.cuda, b) for b in host] if den.window else None        # the window's future frames are already on the GPU
for mode in ('warm', 'cold'):
    den.reset()
    ms = []
    for i in range(A.frames):
        kw = {}
        if gpu and mode == 'warm':
            ks = [k for k in WIN_K if i + k >= 0]
            kw = dict(win_nb={k: gpu[i + k] for k in ks}, host=(host[i], {k: host[i + k] for k in ks}))
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        den.step(host[i], SPP, cold=mode == 'cold', ev=ev, **kw)
        torch.cuda.synchronize()
        ms.append(ev[1].elapsed_time(ev[3]))
    ms = sorted(ms[WARMUP:])
    print(f'{mode}: median {statistics.median(ms):.1f} ms, p90 {ms[int(0.9 * len(ms))]:.1f} ms '
          f'({torch.cuda.get_device_name(0)}, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB)')
