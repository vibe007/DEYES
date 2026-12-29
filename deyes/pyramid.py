# Derived from NPPD (src/partitioning_pyramid.py, https://github.com/balintio/nppd), Apache-2.0, Copyright 2024 Martin Bálint; modified for DEYES. See NOTICE.
"""Partitioning kernel pyramid: filters the linear radiance with the kernels the network predicts."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal import clamp_eps


def splat(img, kernel, size):
    B, C, H, W = img.shape
    pad = (size - 1) // 2
    img_padded = F.pad(img, [pad] * 4)
    kernel_padded = F.pad(kernel, [pad] * 4)
    img_patches = img_padded.unfold(2, size, 1).unfold(3, size, 1)
    img_patches = img_patches.reshape(B, C, H, W, size * size).permute(0, 1, 4, 2, 3)
    kernel_diag = torch.stack([kernel_padded[:, n, n // size:n // size + H, n % size:n % size + W] for n in range(size * size)], dim=1)
    return (img_patches * kernel_diag.unsqueeze(1)).sum(dim=2)


def upscale(img, kernel):
    B, C, H, W = img.shape
    img = F.pad(img, (1, 1, 1, 1))
    kernel = F.pad(kernel, (1, 1, 1, 1))
    Hp, Wp = H + 2, W + 2
    img_exp = img.unsqueeze(2)

    def part(idx):
        return F.pixel_shuffle((img_exp * kernel[:, idx].unsqueeze(1)).reshape(B, C * 4, Hp, Wp), 2)
    tl, tr = part([0, 1, 4, 5]), part([2, 3, 6, 7])
    bl, br = part([8, 9, 12, 13]), part([10, 11, 14, 15])
    return tl[:, :, 3:-1, 3:-1] + tr[:, :, 3:-1, 1:-3] + bl[:, :, 1:-3, 3:-1] + br[:, :, 1:-3, 1:-3]


def hdr_gate(rendered, tau):
    """1 where a pixel and its 3x3 neighbourhood are far above the frame's mean luminance (sun discs, emitters), else 0."""
    with torch.no_grad():
        lum = rendered.float().mean(1, keepdim=True).clamp_min(0)
        m = clamp_eps(lum.mean((2, 3), keepdim=True), 1e-08)
        h = torch.log2(clamp_eps(lum, 1e-12) / m).clamp(-16, 24) / 8.0
        hmin = -F.max_pool2d(-h, 3, stride=1, padding=1)
        return ((hmin - tau) / 0.5).clamp(0, 1)


class PartitioningPyramid(nn.Module):
    """Head 0 channels: 7x7 kernel | 5x5 kernel of the previous output | t_mu | t_lambda | K partition weights | gate.
    Heads 1..5: 5x5 kernel (25) | 4x4 upscaling kernel (16)."""
    K = 6
    SIZE0, SIZE0_PREV = 7, 5
    N0, N0P = 49, 25
    T_MU, T_LAMBDA, PART, GATE = 74, 75, 76, 82
    CHANNELS = [83] + [41] * 5

    def __init__(self, hdr_tau=0.0, compile_tk=False):
        """hdr_tau > 0: very bright, flat regions pass through unfiltered (hdr_gate).  compile_tk: torch.compile the TK step."""
        super().__init__()
        self.hdr_tau = float(hdr_tau)
        self.compile_tk = compile_tk
        self._tk = None

    @torch.compiler.disable
    def apply_tk(self, denoised, tk, nb_rad, nb_v):
        if self._tk is None:
            self._tk = torch.compile(temporal_kernels, dynamic=False) if self.compile_tk else temporal_kernels
        return self._tk(denoised, tk, nb_rad, nb_v)

    def forward(self, weights, rendered, previous, history_valid, tk_nb=None):
        w0 = weights[0]
        part = F.softmax(w0[:, self.PART:self.PART + self.K], 1)
        kernel0 = F.softmax(w0[:, :self.N0], 1)
        g = None
        if self.hdr_tau:
            g = hdr_gate(rendered, self.hdr_tau).to(part.dtype)
            e0 = torch.zeros_like(part[:1, :, :1, :1])
            e0[:, 0] = 1
            part = (1 - g) * part + g * e0
            d = torch.zeros_like(kernel0[:1, :, :1, :1])
            d[:, self.N0 // 2] = 1
            kernel0 = (1 - g.to(kernel0.dtype)) * kernel0 + g.to(kernel0.dtype) * d
        partitions = part[:, :, None] * rendered[:, None]
        levels = [splat(partitions[:, 0], kernel0, self.SIZE0)]
        for i in range(1, self.K):
            levels.append(splat(F.avg_pool2d(partitions[:, i], 2 ** i, 2 ** i), F.softmax(weights[i][:, 0:25], 1), 5))
        denoised = levels[-1]
        for i in reversed(range(self.K - 1)):
            denoised = levels[i] + upscale(denoised, F.softmax(weights[i + 1][:, 25:41], 1) * 4)
        if tk_nb is not None:
            spatial = denoised
            denoised = self.apply_tk(denoised, weights[-1], *tk_nb)
            if g is not None:
                denoised = spatial + (1 - g).to(denoised.dtype) * (denoised - spatial)
        previous = splat(previous, F.softmax(w0[:, self.N0:self.N0 + self.N0P], 1), self.SIZE0_PREV)
        t_mu = torch.sigmoid(w0[:, self.T_MU, None])
        t_mu = t_mu * history_valid.to(t_mu)
        if g is not None:
            t_mu = t_mu * (1 - g).to(t_mu)
        output = t_mu * previous + (1 - t_mu) * denoised
        a = torch.sigmoid(w0[:, self.GATE, None])
        return rendered + a * (output - rendered)


def denoise(model, pyramid, x, rad_lin, prev_color, prev_output, history_valid, tk_nb=None, dtype=torch.float32):
    """Network + pyramid of one frame -> (output, colour); the pair is the recurrent state of the next frame."""
    weights = model(x)
    t_lambda = torch.sigmoid(weights[0][:, pyramid.T_LAMBDA, None].float()) * history_valid
    color = t_lambda * prev_color + (1 - t_lambda) * rad_lin
    out = pyramid(weights, color.to(dtype), prev_output.to(dtype), history_valid, tk_nb).float()
    return out, color.float()


def _splat_shifted(img, kernel, size):
    H, W = img.shape[-2:]
    pad = (size - 1) // 2
    ip = F.pad(img, [pad] * 4)
    kp = F.pad(kernel, [pad] * 4)
    acc = None
    for n in range(size * size):
        dy, dx = n // size, n % size
        t = (ip[:, :, dy:dy + H, dx:dx + W] * kp[:, n:n + 1, dy:dy + H, dx:dx + W]).float()
        acc = t if acc is None else acc + t
    return acc.to(img.dtype)


def temporal_kernels(denoised, tk, nb_rad, nb_v, taps=5):
    """TK: mix the window neighbours into the spatial result.  nb_rad [B,n,3,H,W] warped linear radiance, nb_v [B,n,1,H,W]
    validity.  output = denoised + gamma * sum_k a_k (splat(v_k rad_k, K_k) - denoised), with a = softmax over {current, frames}."""
    B, nk = nb_rad.shape[:2]
    t2 = taps * taps
    H, W = denoised.shape[-2:]
    gamma = tk[:, -1:]
    blk = tk[:, :-1].reshape(B, nk, t2 + 1, H, W)
    kern = F.softmax(blk[:, :, :t2], 2)
    x = (nb_rad * nb_v).to(denoised.dtype)
    f = torch.where(nb_v > 0, blk[:, :, t2:t2 + 1], -10000.0)
    nbk = _splat_shifted(x.reshape(B * nk, -1, H, W), kern.to(denoised.dtype).reshape(B * nk, t2, H, W), taps).reshape(B, nk, -1, H, W)
    a = F.softmax(torch.cat([torch.zeros_like(gamma)[:, None], f], 1).float(), 1)
    mix = (a[:, 1:].to(denoised.dtype) * (nbk - denoised[:, None])).sum(1)
    return denoised + gamma.to(denoised.dtype) * mix
