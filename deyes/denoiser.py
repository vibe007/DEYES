"""Streaming DEYES inference: one frame in, one frame out, the recurrent state carried across frames.

DEYES-default reads up to three future frames (+-3 frame window): `denoise_sequence` buffers them, so its output for frame i
is available once frame i+3 has arrived.  DEYES-interactive only uses the past."""
import contextlib

import torch
import torch.nn.functional as F

from . import buffers, temporal
from .build import load_checkpoint
from .pyramid import denoise
from .window import WIN_K

AMP = {None: None, 'none': None, 'bf16': torch.bfloat16, 'fp16': torch.float16}


def stream(step, frames, spp, window):
    """Drive step(frame, spp, neighbours) over an iterable of frames, buffering three frames ahead for the window model."""
    if not window:
        for i, f in enumerate(frames):
            yield i, step(f, spp)
        return
    it, buf, n_read, i = iter(frames), {}, 0, 0
    while True:
        while it is not None and n_read <= i + 3:
            try:
                buf[n_read] = next(it)
                n_read += 1
            except StopIteration:
                it = None
        if i not in buf:
            return
        yield i, step(buf[i], spp, {k: buf[i + k] for k in WIN_K if (i + k) in buf})
        buf.pop(i - 3, None)
        i += 1


class Denoiser:
    def __init__(self, ckpt, device='cuda', amp=None):
        """amp: None (fp32), 'bf16' or 'fp16' -> autocast around the network; everything else stays fp32."""
        self.device = torch.device(device)
        self.model, self.pyramid, self.cfg = load_checkpoint(ckpt, device=self.device)
        self.amp = AMP[amp]
        self.window = bool(self.cfg['window_pm3'])
        self.reset()

    def reset(self):
        """Forget all history (call at camera cuts and between shots)."""
        self.state = self.acc_state = None

    @torch.no_grad()
    def step(self, batch, spp, win_nb=None):
        """batch: one frame (see deyes.buffers), batch size 1; spp: its sample count; win_nb: {k: frame i+k} for the k in
        -3..3 that exist (DEYES-default).  Returns linear RGB [1,3,H,W]."""
        dev = self.device
        keep = torch.full((1, 1, 1, 1), float(self.state is not None), device=dev)
        f = buffers.prepare(self.model, self.cfg, batch, torch.full((1,), float(spp)), self.acc_state, self.state, keep, win_nb)
        self.acc_state = f.pop('acc_state')
        h, w = f['x'].shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32

        def pad(t):
            return F.pad(t, (0, pw, 0, ph), mode='reflect')
        tk_nb = f.pop('tk_nb')
        if tk_nb is not None:
            tk_nb = tuple(pad(t.flatten(1, 2)).view(*t.shape[:3], h + ph, w + pw) for t in tk_nb)
        with contextlib.nullcontext() if self.amp is None else torch.autocast(dev.type, dtype=self.amp):
            out, color = denoise(self.model, self.pyramid, tk_nb=tk_nb, **{k: pad(v) for k, v in f.items()})
        out = torch.nan_to_num(out[..., :h, :w], nan=0.0, posinf=0.0).clamp_min(0)
        self.state = torch.cat([color[..., :h, :w], out], dim=1)
        return out

    def denoise_sequence(self, frames, spp, render_hw=None):
        """frames: iterable of frames in order; yields (i, output).  render_hw: size of the full rendering the frames were
        cropped from (used to project with the camera matrices; Noisebase: 1080 x 1920)."""
        if render_hw is not None:
            temporal.set_render_size(render_hw)
        self.reset()
        yield from stream(self.step, frames, spp, self.window)
