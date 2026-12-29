"""Single-frame (cold) DEYES as one export-friendly nn.Module: render buffers in, denoised linear HDR out.

`ColdDEYES.forward(color, depth, normal, diffuse, spp_plane)` computes exactly what `deyes.denoiser.Denoiser.step`
computes on the first frame of a sequence (no history, no window neighbours), written without the recurrent
bookkeeping so that one graph serves every resolution:

  * the history slices of the network input are exact zeros on a cold frame (prev colour x validity 0, accumulator
    mask 0, previous AOVs 0, geometric validity 0, noise-correlation cue 0), so they are written as zeros;
  * DEYES-default's +-3 window fuser sees an all-zero window on a cold frame; its 1x1-conv output is the same
    constant at every pixel and is precomputed (`win_const`);
  * the colour blend `t * prev + (1 - t) * rad` has history validity 0, so the pyramid filters `rad` itself, and the
    pyramid's previous-frame splat is multiplied by t_mu = 0, so it is skipped;
  * the temporal-kernel (TK) head of the default model only mixes window neighbours, which a cold frame does not
    have: its output is unused and it is not evaluated;
  * `Tensor.unfold` (no dynamic-shape ONNX symbolic) is replaced by the same 7x7 / 5x5 sum written as shifted slices.

Inputs (float32, NCHW, batch 1, any H x W >= 16 x 16):
  color     [1,3,H,W] linear HDR noisy radiance (sample mean)
  depth     [1,1,H,W] log(1 + 1/d), d = distance to the camera (0 for background)
  normal    [1,3,H,W] camera-space (forward.n, right.n, up.n), forward = into the scene
  diffuse   [1,3,H,W] first-hit diffuse albedo, clipped to [0, 1]
  spp_plane [1,1,H,W] constant plane, value = spp_plane_value(spp, cfg) (see below)
Output: [1,3,H,W] linear HDR, nan -> 0, clamped >= 0.

Padding: the network needs H, W multiples of 32; the module reflect-pads bottom/right (as Denoiser.step does) and
crops back.  For H or W <= 16 a reflect pad of 32 - n >= n is impossible (Denoiser.step raises there); this module
reflect-pads n - 1 and replicates the rest, which is the identity change for every n > 16.
"""
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from deyes import buffers
from deyes.pyramid import upscale
from deyes.temporal import AOV_CH

PAD = 32


def spp_plane_value(spp, cfg):
    """Value of the sample-count plane for a frame rendered at `spp` samples per pixel:
    2 * log2(clamp(min(spp, spp_plane_max_train), 1, spp_cap)) / log2(spp_cap) - 1."""
    return float(buffers.spp_plane_value(torch.tensor(float(spp), dtype=torch.float64), cfg['spp_cap'], cfg['spp_plane_max_train']))


def splat_shift(img, kernel, size):
    """deyes.pyramid.splat without Tensor.unfold: out = sum_n pad(img)[shift n] * pad(kernel)[n, shift n]."""
    pad = (size - 1) // 2
    H, W = img.shape[-2], img.shape[-1]
    ip = F.pad(img, [pad] * 4)
    kp = F.pad(kernel, [pad] * 4)
    acc = None
    for n in range(size * size):
        dy, dx = n // size, n % size
        t = ip[:, :, dy:dy + H, dx:dx + W] * kp[:, n:n + 1, dy:dy + H, dx:dx + W]
        acc = t if acc is None else acc + t
    return acc


def smean(x, channels=True):
    """Mean over (H, W) [and C], keepdim, as a cascade of single-axis means: the same value as x.mean((1,2,3)), but every
    reduction sums at most max(H, W) terms, which keeps fp32 / fp16 backends accurate at 8K (33 M pixels)."""
    m = x.mean(3, keepdim=True).mean(2, keepdim=True)
    return m.mean(1, keepdim=True) if channels else m


def hdr_log(rad):
    """deyes.temporal.hdr_log with float literals (some converters reject int clamp bounds on float tensors)."""
    lum = rad.mean(1, keepdim=True).clamp_min(0.0)
    return torch.log2(lum.clamp_min(1e-12) / smean(lum, False).clamp_min(1e-08)).clamp(-16.0, 24.0) / 8.0


def hdr_gate(rendered, tau):
    """deyes.pyramid.hdr_gate."""
    hmin = -F.max_pool2d(-hdr_log(rendered.float()), 3, stride=1, padding=1)
    return ((hmin - tau) / 0.5).clamp(0.0, 1.0)


def _onehot(n, i, like):
    e = torch.zeros(1, n, 1, 1, dtype=like.dtype, device=like.device)
    e[:, i] = 1
    return e


def pyramid_graph(pyr, weights, rendered, previous=None, history_valid=None, compact=False):
    """PartitioningPyramid.forward without the TK step, in export-friendly operators; previous=None: a cold frame.
    compact: weights[0] holds only the channels a cold frame reads (fold_for_export): [level-0 kernel | partition | gate]."""
    w0, K, n0 = weights[0], pyr.K, pyr.N0
    pi, gi = (n0, n0 + K) if compact else (pyr.PART, pyr.GATE)
    part = F.softmax(w0[:, pi:pi + K], 1)
    k0 = F.softmax(w0[:, 0:n0], 1)
    g = None
    if pyr.hdr_tau:
        g = hdr_gate(rendered, pyr.hdr_tau).to(part.dtype)
        part = (1 - g) * part + g * _onehot(K, 0, part)             # constants (no input-shaped scatter in the graph)
        k0 = (1 - g.to(k0.dtype)) * k0 + g.to(k0.dtype) * _onehot(n0, n0 // 2, k0)
    partitions = part[:, :, None] * rendered[:, None]
    levels = [splat_shift(partitions[:, 0], k0, pyr.SIZE0)]
    for i in range(1, K):
        levels.append(splat_shift(F.avg_pool2d(partitions[:, i], 2 ** i, 2 ** i), F.softmax(weights[i][:, 0:25], 1), 5))
    out = levels[-1]
    for i in reversed(range(K - 1)):
        out = levels[i] + upscale(out, F.softmax(weights[i + 1][:, 25:41], 1) * 4)
    if previous is not None:
        prev = splat_shift(previous, F.softmax(w0[:, n0:n0 + pyr.N0P], 1), pyr.SIZE0_PREV)
        t_mu = torch.sigmoid(w0[:, pyr.T_MU, None]) * history_valid.to(out.dtype)
        if g is not None:
            t_mu = t_mu * (1 - g).to(t_mu)
        out = t_mu * prev + (1 - t_mu) * out
    a = torch.sigmoid(w0[:, gi, None])
    return rendered + a * (out - rendered)


def pad_to(t, m=PAD):
    """Reflect-pad bottom/right to a multiple of m; the part a reflect pad cannot reach (n <= m/2) is replicated.
    Written so that the legacy ONNX tracer records the pad amounts as graph arithmetic (dynamic H, W)."""
    h, w = t.shape[-2], t.shape[-1]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        rh, rw = torch.minimum(ph, h - 1), torch.minimum(pw, w - 1)
        t = F.pad(t, (0, rw, 0, rh), mode='reflect')
        return F.pad(t, (0, pw - rw, 0, ph - rh), mode='replicate')
    rh, rw = min(ph, h - 1), min(pw, w - 1)
    t = F.pad(t, (0, rw, 0, rh), mode='reflect')
    if ph - rh or pw - rw:
        t = F.pad(t, (0, pw - rw, 0, ph - rh), mode='replicate')
    return t


def install_fp16_range(model, folds=((3, 1024.0), (2, 16.0))):
    """Exact reparametrisation that keeps lat.2 / lat.3 inside the fp16 range: lat.i = Conv1x1 + channels-first LN, the
    conv output reaches ~6e4; conv W, b /= S and LN eps /= S^2 (S a power of two) gives LN(y/S; eps/S^2) == LN(y; eps).
    Needed by every fp16 backend."""
    with torch.no_grad():
        for i, S in folds:
            conv, ln = model.lat[i][0], model.lat[i][1]
            conv.weight.div_(S)
            conv.bias.div_(S)
            ln.eps = ln.eps / (S * S)
    return model


def compose_up_stem(up_ps, conv2, c_lo):
    """up_ps (3x3 conv -> PixelShuffle(r)) followed by a k=4 / s=4 / p=0 conv on channels [c_lo, c_lo + C) of the
    upsampled tensor, as ONE conv on the native-resolution input (float64 composition; the r-times upsampled tensor is
    never formed).  r = 4: 3x3 / s1 / p1;  r = 2: 4x4 / s2 / p1."""
    r = up_ps.r
    W1, b1 = up_ps.conv.weight.double(), up_ps.conv.bias.double()
    W2, b2 = conv2.weight.double(), conv2.bias.double()
    assert conv2.kernel_size == (4, 4) and conv2.stride == (4, 4) and conv2.padding == (0, 0) and up_ps.conv.padding == (1, 1)
    O, C = W2.shape[:2]
    K, s = 4 // r + 2, 4 // r
    Wc = torch.zeros(O, W1.shape[1], K, K, dtype=torch.float64, device=W1.device)
    bc = b2.clone()
    for a in range(4):
        for b in range(4):
            ch = (c_lo + torch.arange(C, device=W1.device)) * r * r + (a % r) * r + (b % r)
            Wc[:, :, a // r:a // r + 3, b // r:b // r + 3] += torch.einsum('oc,cikl->oikl', W2[:, :, a, b], W1[ch])
            bc += W2[:, :, a, b] @ b1[ch]
    conv = nn.Conv2d(W1.shape[1], O, K, stride=s, padding=1).to(W1.device)
    with torch.no_grad():
        conv.weight.copy_(Wc.float())
        conv.bias.copy_(bc.float())
    return conv


def _prune_in(conv, keep):
    with torch.no_grad():
        new = nn.Conv2d(len(keep), conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
        new = new.to(conv.weight.device)
        new.weight.copy_(conv.weight[:, keep])
        new.bias.copy_(conv.bias)
    return new


def _encoder_forward_folded(self, x):
    """Encoder.forward on the native-resolution input with the composed stems (fold_rgb / fold_aux)."""
    a = self.aux.stem[1:](self.fold_aux(x))
    adds = [self.aux.proj[0](a)]
    for down, proj in zip((self.aux.down8, self.aux.down16, self.aux.down32), self.aux.proj[1:]):
        a = down(a)
        adds.append(proj(a))
    h, feats = self.fold_rgb(x), []
    for i, stage in enumerate(self.stages):
        if i == 0:
            for m in (*stage.downsample_layers[1:], *stage.layers):
                h = m(h)
        else:
            h = stage(h)
        h = h + adds[i].to(h.dtype)
        feats.append(h)
    return feats


def fold_stems(m, keep=None):
    """Exact rewrite (in place): the encoder reads the native-resolution input through two composed convolutions and up_ps
    becomes the identity.  keep: optional list of input channels to keep (the others must be identically 0)."""
    enc = m.encoder
    enc.fold_rgb = compose_up_stem(m.up_ps, enc.stages[0].downsample_layers[0], 0)
    enc.fold_aux = compose_up_stem(m.up_ps, enc.aux.stem[0], 3)
    enc.forward = types.MethodType(_encoder_forward_folded, enc)
    m.up_ps = nn.Identity()
    if keep is not None:
        for name in ('fold_rgb', 'fold_aux'):
            setattr(enc, name, _prune_in(getattr(enc, name), keep))
        m.bypass1[0] = _prune_in(m.bypass1[0], keep)
        m.bypass2[0] = _prune_in(m.bypass2[0], keep)
    return m


class ColdDEYES(nn.Module):
    def __init__(self, model, pyramid, cfg):
        super().__init__()
        self.model, self.pyramid, self.cfg = model, pyramid, cfg
        self.mu = float(cfg['mu'])
        self.window, self.folded = bool(cfg['window_pm3']), False
        if self.window:
            fz = model.window_fuser
            with torch.no_grad():
                z = torch.zeros(1, fz[0].in_channels, 1, 1, device=fz[0].weight.device)
                self.register_buffer('win_const', fz(z).float(), persistent=False)

    def fold_for_export(self):
        """Exact (fp32-rounding) rewrites for deployment; call AFTER loading (QAT) weights: composed stems, no input channels that
        are identically zero on a cold frame, only the head-0 channels a cold frame reads.  The quantized trunk is untouched."""
        m, pyr = self.model, self.pyramid
        hdr = 18 + AOV_CH + 1                         # x: 17 base + history | spp | previous AOVs 7 | validity 1 | HDR log | ...
        keep = list(range(10)) + [17, hdr]
        if self.window:
            keep += list(range(hdr + 1, hdr + 1 + self.win_const.shape[1]))
        fold_stems(m, keep)
        c3 = m.heads[0].conv3
        rows = list(range(pyr.N0)) + list(range(pyr.PART, pyr.PART + pyr.K)) + [pyr.GATE]
        with torch.no_grad():
            new = nn.Conv2d(c3.in_channels, len(rows), c3.kernel_size, c3.stride, c3.padding).to(c3.weight.device)
            new.weight.copy_(c3.weight[rows])
            new.bias.copy_(c3.bias[rows])
        m.heads[0].conv3 = new
        self.folded = True
        return self

    def assemble(self, rad, depth, normal, diffuse, spp_plane):
        mean = smean(rad) + 1e-8
        tm = torch.log1p(self.mu * (rad / mean).clamp_min(0.0)) / math.log1p(self.mu)
        parts = [(tm / 0.5 - 1).clamp(-1.0, 3.0), depth, normal, diffuse * 2 - 1]
        z = torch.zeros_like(depth)
        if not self.folded:
            parts.append(z.expand(-1, 7, -1, -1))
        parts.append(spp_plane)
        if not self.folded:
            parts.append(z.expand(-1, AOV_CH + 1, -1, -1))
        parts.append(hdr_log(rad))
        if self.window:
            parts.append(z + self.win_const)
            if not self.folded:
                parts.append(z)
        return torch.cat(parts, 1)

    def forward(self, color, depth, normal, diffuse, spp_plane):
        h, w = color.shape[-2], color.shape[-1]
        x = self.assemble(color, depth, normal, diffuse, spp_plane)
        weights = [t.float() for t in self.model(pad_to(x), tk=False)]
        out = pyramid_graph(self.pyramid, weights, pad_to(color), compact=self.folded)
        out = out[:, :, :h, :w]
        return torch.nan_to_num(out, nan=0.0, posinf=0.0).clamp_min(0.0)


def freeze(model, pyramid):
    """fp16-safe rescaling + no gradients: the state every deployment graph starts from."""
    install_fp16_range(model)
    for p in [*model.parameters(), *pyramid.parameters()]:
        p.requires_grad_(False)
