"""Noise-correlation cue: does the current frame share its noise pattern with the neighbouring frames?

Local correlation (7x7) between the high-pass residuals of log albedo-demodulated luminance at the same SCREEN position in
frames t-1 / t / t+1.  Renderers that reuse random seeds across frames give values near 1, independent noise gives 0."""
import torch
import torch.nn.functional as F

from .temporal import cam, upload

LUMA = (0.2126, 0.7152, 0.0722)
WIN = 7


def _box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2)


def _log_luma(c, albedo, m=None):
    c = c.float().clamp_min(0) / (albedo + 0.02)
    lum = LUMA[0] * c[:, 0:1] + LUMA[1] * c[:, 1:2] + LUMA[2] * c[:, 2:3]
    m = lum.mean((1, 2, 3), keepdim=True).clamp_min(1e-06) if m is None else m
    return torch.log1p(lum / m), m


def _high_pass(y, v):
    return (y - _box(y * v, 3) / _box(v, 3).clamp_min(1e-06)) * v


def _screen_shift(t, crop, crop_k):
    """Align a neighbour's crop to the current crop in screen space -> (shifted, inside mask)."""
    b, _, h, w = t.shape
    out = torch.zeros_like(t)
    ok = torch.zeros(b, 1, h, w, device=t.device, dtype=t.dtype)
    for r, (dr, dc) in enumerate((crop - crop_k).tolist()):
        r0, r1, c0, c1 = max(0, dr), min(h, h + dr), max(0, dc), min(w, w + dc)
        if r1 > r0 and c1 > c0:
            out[r, :, r0 - dr:r1 - dr, c0 - dc:c1 - dc] = t[r, :, r0:r1, c0:c1]
            ok[r, :, r0 - dr:r1 - dr, c0 - dc:c1 - dc] = 1
    return out, ok


@torch.no_grad()
def cue(batch, nbrs, valid, rad_lin, device, present=None):
    """nbrs: {k: frame}; valid: {k: [B,1,H,W] window validity} -> [B,1,H,W] in [-1, 1], 0 where no neighbour is valid."""
    b, _, h, w = rad_lin.shape
    ks = [k for k in (-1, 1) if nbrs and nbrs.get(k) is not None]
    if not ks:
        return torch.zeros(b, 1, h, w, device=rad_lin.device)

    def get(f, key):
        t = upload(f[key], device)
        return (t.squeeze(-1) if t.dim() == 5 else t).float()

    def albedo(f):                              # a withheld albedo becomes 0.98, i.e. no demodulation
        a = get(f, 'diffuse')
        if present is not None:
            k = (present[:, 2] > 0.5).float().reshape(-1, 1, 1, 1)
            a = a * k + 0.98 * (1 - k)
        return a.clamp_min(0)
    y, m = _log_luma(rad_lin, albedo(batch))
    et = _high_pass(y, torch.ones_like(y))
    crop = cam(batch, 'crop_offset', device, b).round().long()
    te = tt = ee = n = 0
    for k in ks:
        ca, ok = _screen_shift(torch.cat([get(nbrs[k], 'color'), albedo(nbrs[k])], 1), crop,
                               cam(nbrs[k], 'crop_offset', device, b).round().long())
        e = _high_pass(_log_luma(ca[:, :3], ca[:, 3:6], m)[0], ok)
        u = valid[k].float() * ok
        te, tt, ee, n = te + _box(u * et * e, WIN), tt + _box(u * et * et, WIN), ee + _box(u * e * e, WIN), n + _box(u, WIN)
    return (te / torch.sqrt(tt * ee + 1e-12)).clamp(-1, 1) * (n > 0.5).float()
