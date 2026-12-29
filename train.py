#!/usr/bin/env python
"""Train a DEYES model on one GPU (48 GB with the released batch size; lower batch_size for less, see README.md).

  python train.py --config configs/default.yaml --data $NOISEBASE_DATA --exp-dir runs/default
  python train.py --config configs/interactive.yaml --data $NOISEBASE_DATA --exp-dir runs/interactive

Writes ckpt_last.pt (weights, EMA, optimizer) and train_log.jsonl; scripts/make_release_ckpt.py turns the former into an inference file."""
import argparse
import collections
import json
import math
import os
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--config', required=True)
ap.add_argument('--data', default=os.environ.get('NOISEBASE_DATA'), help='Noisebase root (contains sampleset_v1/train)')
ap.add_argument('--exp-dir', required=True)
ap.add_argument('--num-workers', type=int, default=32)
ap.add_argument('--prefetch-factor', type=int, default=2)
ap.add_argument('--resume', default='', help='ckpt_last.pt to continue from (the data order starts again from the beginning)')
ap.add_argument('--stop-at-step', type=int, default=0, help='stop early; the learning-rate schedule still spans `steps`')
ap.add_argument('--no-compile', action='store_true', help='do not torch.compile the network')
ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override recipe keys')
A = ap.parse_args()
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import bitsandbytes as bnb  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from deyes import temporal as T  # noqa: E402
from deyes.buffers import prepare  # noqa: E402
from deyes.build import build  # noqa: E402
from deyes.pyramid import denoise  # noqa: E402
from deyes.train.augment import Augment  # noqa: E402
from deyes.train.data import train_loader  # noqa: E402
from deyes.train.loss import Loss, smape  # noqa: E402
from deyes.window import WIN_K  # noqa: E402

DEV = torch.device('cuda')
BF16 = torch.bfloat16


def load_recipe():
    cfg = yaml.safe_load(open(A.config))
    for kv in A.set:
        k, v = kv.split('=', 1)
        assert k in cfg, f'--set: unknown recipe key {k}'
        cfg[k] = yaml.safe_load(v)
    assert cfg['global_batch_size'] % cfg['batch_size'] == 0 and 0 < cfg['warm_micro'] < cfg['global_batch_size'] // cfg['batch_size']
    return cfg


def rows(batch, lo, hi):
    return {k: rows(v, lo, hi) if isinstance(v, dict) else v[lo:hi] for k, v in batch.items()}


class EMA:
    def __init__(self, model, decay, start):
        self.params = dict(model.named_parameters())
        self.decay, self.start = decay, start
        self.avg = {k: v.detach().clone() for k, v in self.params.items()}

    @torch.no_grad()
    def update(self, step):
        t = step - self.start
        if t < 0:
            return
        src = [v.detach() for v in self.params.values()]
        if t == 0:
            torch._foreach_copy_(list(self.avg.values()), src)
        torch._foreach_lerp_(list(self.avg.values()), src, 1.0 - min(self.decay, (1.0 + t) / (10.0 + t)))


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg['seed'])
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        self.model, self.pyramid = build(cfg, pretrained=True, compile_tk=True)
        self.model.to(DEV, BF16).to(memory_format=torch.channels_last).float().train()
        self.pyramid.to(DEV)
        groups = self.model.param_groups()
        self.opt = bnb.optim.AdamW8bit(
            [dict(params=ps, lr_mult=cfg['enc_lr_mult'] if name == 'enc_trunk' else 1.0) for name, ps in groups.items()],
            lr=cfg['lr'], betas=tuple(cfg['betas']), eps=cfg['adam_eps'], weight_decay=cfg['weight_decay'])
        self.params = [p for ps in groups.values() for p in ps]
        self.ema = EMA(self.model, cfg['ema_decay'], cfg['ema_start'])
        self.step0 = 0
        if A.resume:
            ck = torch.load(A.resume, map_location='cpu', weights_only=True)
            self.model.load_state_dict(ck['trainable'])
            self.opt.load_state_dict(ck['optimizer'])
            for k, v in ck['emas'][f"{cfg['ema_decay']:g}"].items():
                self.ema.avg[k].copy_(v)
            self.step0 = ck['step']
        if not A.no_compile:
            import torch._functorch.config as fc
            fc.donated_buffer = False
            self.model.trunk_heads = torch.compile(self.model.trunk_heads, dynamic=False)
            self.pyramid = torch.compile(self.pyramid, dynamic=False)
        self.loss = Loss(cfg['smape_weight'], cfg['perceptual_weight']).to(DEV)
        self.over = torch.Generator().manual_seed(cfg['seed'] * 7919 + 23)
        self.augment = Augment(cfg, DEV)
        self.accum = cfg['global_batch_size'] // cfg['batch_size']
        n_warm = cfg['warm_micro'] * cfg['batch_size']
        self.batches = iter(train_loader(A.data, n_warm, cfg['global_batch_size'] - n_warm, cfg['spp_choices'], A.num_workers, A.prefetch_factor))
        self.state = [(None, None)] * cfg['warm_micro']        # recurrent state of the warm micro-batches
        self.window = collections.deque(maxlen=7)              # the last 7 warm batches; the centre one is trained

    def next_batch(self, step):
        return self.augment(next(self.batches), step)

    def forward(self, batch, warm, state, nbrs):
        """One micro-batch -> (loss, SMAPE, perceptual, new recurrent state)."""
        cfg = self.cfg
        b = batch['color'].shape[0]
        first = not warm or int(batch['frame_index'][0]) == 0
        if first:
            state = (None, None)
        keep = torch.full((b, 1, 1, 1), 0.0 if first else 1.0, device=DEV)
        # over-stated sample counts
        on = torch.rand(b, generator=self.over) < cfg['spp_over_p']
        over = torch.exp2(cfg['spp_over_oct'] * torch.rand(b, generator=self.over))
        spp = batch['effective_samples'] * torch.where(on, over, torch.ones(b))
        with torch.autocast('cuda', dtype=BF16):
            f = prepare(self.model, cfg, batch, spp, *state, keep, nbrs, dtype=BF16, present=batch['present'], compiled=True)
            acc = f.pop('acc_state')
            out, color = denoise(self.model, self.pyramid, dtype=BF16, **f)
            ref = T.buf(batch, 'reference', DEV)
            loss, s, p = self.loss(out, ref)
            if warm:
                loss = loss + cfg['smape_weight'] * cfg['slow_band_w'] * smape(out, ref, T.motion_band(batch, DEV))
        return loss, s, p, (acc.detach(), torch.cat([color, out], 1).detach())

    def micro_batches(self, batch):
        """-> (index, rows, warm, window neighbours)."""
        m, n_warm = self.cfg['batch_size'], self.cfg['warm_micro']
        if self.cfg['window_pm3']:
            self.window.append(rows(batch, 0, n_warm * m))
        for j in range(self.accum):
            lo, hi, nbrs = j * m, (j + 1) * m, None
            if j < n_warm and self.cfg['window_pm3']:
                if len(self.window) < 7:
                    continue
                centre = self.window[3]
                nbrs = {k: rows(self.window[3 + k], lo, hi) for k in WIN_K
                        if int(self.window[3 + k]['frame_index'][0]) == int(centre['frame_index'][0]) + k}
                yield j, rows(centre, lo, hi), True, nbrs
            else:
                yield j, rows(batch, lo, hi), j < n_warm, None

    def lr(self, step):
        c = self.cfg
        if step < c['warmup_steps']:
            return c['lr'] * (step + 1) / c['warmup_steps']
        return c['lr'] * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - c['warmup_steps']) / (c['steps'] - c['warmup_steps']))))

    def train_step(self, step, batch, last):
        """-> (log record, next batch)."""
        lr = self.lr(step)
        for g in self.opt.param_groups:
            g['lr'] = lr * g['lr_mult']
        tot = torch.zeros(3, dtype=torch.float64, device=DEV)
        for j, micro, warm, nbrs in self.micro_batches(batch):
            loss, s, p, state = self.forward(micro, warm, self.state[j] if warm else (None, None), nbrs)
            if warm:
                self.state[j] = state
            (loss / self.accum).backward()
            tot += torch.stack([loss.detach(), s, p]) / self.accum
        nxt = None if last else self.next_batch(step + 1)      # prepared while the GPU works
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg['grad_clip']))
        loss, s, p = tot.tolist()
        if math.isfinite(loss) and math.isfinite(gnorm):
            self.opt.step()
            for q in self.params:                              # the 8-bit optimizer may drop the memory format
                if q.dim() == 4 and not q.is_contiguous(memory_format=torch.channels_last):
                    q.data = q.data.contiguous(memory_format=torch.channels_last)
            self.ema.update(step)
        else:
            print(f'step {step}: non-finite loss or gradient, update skipped', flush=True)
        self.opt.zero_grad(set_to_none=True)
        return dict(step=step, loss=loss, smape=s, perceptual=p, grad_norm=gnorm, lr=lr), nxt

    def save(self, step):
        def cpu(d):
            return {k: v.detach().cpu() for k, v in d.items()}
        path = os.path.join(A.exp_dir, 'ckpt_last.pt')
        torch.save(dict(trainable=cpu(self.ema.params), emas={f"{self.cfg['ema_decay']:g}": cpu(self.ema.avg)}, optimizer=self.opt.state_dict(),
                        step=step, config=self.cfg), path + '.tmp')
        os.replace(path + '.tmp', path)

    def run(self):
        stop = A.stop_at_step or self.cfg['steps']
        os.makedirs(A.exp_dir, exist_ok=True)
        t0, n0, batch = time.time(), self.step0, self.next_batch(self.step0)
        with open(os.path.join(A.exp_dir, 'train_log.jsonl'), 'a') as log:
            for step in range(self.step0, stop):
                rec, batch = self.train_step(step, batch, last=step + 1 == stop)
                if step % self.cfg['log_every'] == 0:
                    rec['s_per_step'] = round((time.time() - t0) / (step + 1 - n0), 3)
                    t0, n0 = time.time(), step + 1
                    log.write(json.dumps(rec) + '\n')
                    log.flush()
                    print('  '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
                if (step + 1) % self.cfg['save_every'] == 0:
                    self.save(step + 1)
        self.save(stop)


if __name__ == '__main__':
    Trainer(load_recipe()).run()
