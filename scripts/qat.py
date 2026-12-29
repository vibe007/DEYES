#!/usr/bin/env python
"""INT8 quantization-aware fine-tuning of a DEYES checkpoint.

  python scripts/qat.py --config configs/interactive.yaml --ckpt weights/deyes_interactive.pt --data $NOISEBASE_DATA --out runs/interactive_qat.pt

The encoder trunk is quantized with NVIDIA ModelOpt (deyes/deploy/quant.py), calibrated on 256 training crops, then fine-tuned for
1500 steps on single frames (8 crops per step, no history): SMAPE to the reference + SMAPE to the float model's output.  The window
and the temporal kernels (default model) only see zeros on such frames and stay frozen.  The output file holds the fine-tuned fp32
weights, every INT8 range and the ModelOpt state."""
import argparse
import copy
import itertools
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402
import yaml  # noqa: E402

from deyes.build import load_checkpoint  # noqa: E402
from deyes.deploy import quant as Q  # noqa: E402
from deyes.deploy.cold import ColdDEYES, spp_plane_value  # noqa: E402
from deyes.train.data import train_loader  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--config', required=True, help='training recipe: sample counts and clean augmentation')
ap.add_argument('--ckpt', required=True)
ap.add_argument('--data', default=os.environ.get('NOISEBASE_DATA'))
ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--batch-size', type=int, default=8)
ap.add_argument('--calib-rows', type=int, default=256)
ap.add_argument('--monitor-rows', type=int, default=128)
ap.add_argument('--num-workers', type=int, default=8)
ap.add_argument('--seed', type=int, default=7)
A = ap.parse_args()
LR, WARMUP, EMA, EVAL_EVERY = 1e-5, 50, 0.999, 250

DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(A.seed)
recipe = yaml.safe_load(open(A.config))
CLEAN = torch.tensor([float(s) for s, n in recipe['clean_aug_spps'].items() for _ in range(n)], device=DEV)


def crops(n, seed):
    """Endless batches of n single frames -> (inputs of ColdDEYES, reference), with the trainer's clean augmentation."""
    g = torch.Generator().manual_seed(seed)
    for b in train_loader(A.data, 0, n, recipe['spp_choices'], A.num_workers):
        color, ref, depth, normal, albedo = (b[k].to(DEV).float() for k in ('color', 'reference', 'depth', 'normal', 'diffuse'))
        spp = b['effective_samples'].float().to(DEV)
        pick = torch.rand(n, generator=g).to(DEV) < recipe['clean_aug']
        target = CLEAN[torch.randint(len(CLEAN), (n,), generator=g).to(DEV)]
        pick = pick & (spp >= recipe['clean_aug_min_src'])
        alpha = torch.where(pick, (spp / target).pow(0.5 * recipe['clean_aug_beta']), torch.ones_like(spp))
        color = (ref + (color - ref) * alpha.view(n, 1, 1, 1)).clamp_min(0)
        plane = torch.tensor([spp_plane_value(s, cfg) for s in torch.where(pick, target, spp).tolist()], device=DEV)
        yield (color, depth, normal, albedo.clamp(0, 1), plane.view(n, 1, 1, 1).expand(n, 1, *color.shape[-2:]).contiguous()), ref


def smape(a, b):
    return ((a - b).abs() / (a.abs() + b.abs() + 1e-2)).mean()


def display(x):
    x = x.clamp_min(0)
    return (x / (1 + x)).pow(1 / 2.2)


@torch.no_grad()
def monitor(net):
    """Mean PSNR difference to the float model on a fixed set of training crops."""
    net.eval()
    d = []
    for (x, ref), t in zip(MONITOR, TEACHER_OUT):
        mse = [((display(y) - display(ref)) ** 2).mean((1, 2, 3)) for y in (net(*x), t)]
        d.append(float((-10 * torch.log10(mse[0])).mean() - (-10 * torch.log10(mse[1])).mean()))
    net.train()
    return sum(d) / len(d)


model, pyramid, cfg = load_checkpoint(A.ckpt, device=DEV)
kind = Q.kind_of(cfg)
pyramid.requires_grad_(False)
teacher = ColdDEYES(copy.deepcopy(model), pyramid, cfg).to(DEV).eval().requires_grad_(False)
MONITOR = list(itertools.islice(crops(8, 2), -(-A.monitor_rows // 8)))
with torch.no_grad():
    TEACHER_OUT = [teacher(*x) for x, _ in MONITOR]


def calibrate(m):
    net = ColdDEYES(m, pyramid, cfg).to(DEV).eval()
    with torch.no_grad():
        for x, _ in itertools.islice(crops(8, 1), -(-A.calib_rows // 8)):
            net(*x)


model, enabled = Q.quantize(model.eval(), calibrate, exclude=Q.EXCLUDE[kind])
if kind == 'default':
    model.window_fuser.requires_grad_(False)
    model.tk_head.requires_grad_(False)
student = ColdDEYES(model, pyramid, cfg).to(DEV)
ema_model = copy.deepcopy(model).eval().requires_grad_(False)
ema = ColdDEYES(ema_model, pyramid, cfg).to(DEV).eval()
print(f'{kind}: {len(enabled)} quantizers; after calibration {monitor(student):+.4f} dB vs the float model', flush=True)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
student.train()
t0 = time.time()
for step, (x, ref) in enumerate(itertools.islice(crops(A.batch_size, A.seed), A.steps), 1):
    for g in opt.param_groups:
        g['lr'] = LR * min(1.0, step / WARMUP) * 0.5 * (1 + math.cos(math.pi * step / A.steps))
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with torch.no_grad():
            t = teacher(*x)
        o = student(*x)
        loss = smape(o, ref) + smape(o, t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    with torch.no_grad():
        for pe, pm in zip(ema_model.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - EMA)
        for be, bm in zip(ema_model.buffers(), model.buffers()):
            be.copy_(bm)
    if step % EVAL_EVERY == 0 or step == A.steps:
        raw, avg = monitor(student), monitor(ema)
        print(f'step {step}: loss {float(loss):.4f}, vs the float model {raw:+.4f} dB, EMA {avg:+.4f} dB ({time.time() - t0:.0f} s)', flush=True)
use_ema = avg > raw
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
Q.save_qat(A.out, (ema_model if use_ema else model).eval(), pyramid, cfg, dict(steps=A.steps, seed=A.seed, weights='ema' if use_ema else 'raw'))
print(f'wrote {A.out} ({"EMA" if use_ema else "raw"} weights)')
