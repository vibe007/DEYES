"""The DEYES network: encoder at 2x / 4x the render resolution, a light decoder, and one kernel head per pyramid level."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import STAGE_CH, Encoder
from .pyramid import PartitioningPyramid as P

WIDTHS = (32, 48, 96, 128, 160, 192)


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-6

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Block(nn.Module):
    """ConvNeXt block."""

    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, 1)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        return x + self.gamma[:, None, None] * self.pwconv2(self.act(self.pwconv1(self.norm(self.dwconv(x)))))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)

    def forward(self, x, size):
        return self.conv(F.interpolate(x, size=size, mode='nearest'))


class Head(nn.Module):
    """Three 3x3 convolutions; the last one starts at zero."""

    def __init__(self, in_ch, out_ch, hidden=None):
        super().__init__()
        hidden = hidden or in_ch
        self.conv1 = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, x):
        return self.conv3(F.silu(self.conv2(F.silu(self.conv1(x)))))


class PixelShuffleUp(nn.Module):
    """Learned r-times upsampling, initialised to nearest-neighbour."""

    def __init__(self, ch, r):
        super().__init__()
        self.r = r
        self.conv = nn.Conv2d(ch, ch * r * r, 3, padding=1)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            for c in range(ch):
                self.conv.weight[c * r * r:(c + 1) * r * r, c, 1, 1] = 1.0
        self.ps = nn.PixelShuffle(r)

    def forward(self, x):
        return self.ps(self.conv(x))


@torch.no_grad()
def widen_inputs(conv, n):
    """Append n zero-initialised input channels to a convolution."""
    w = conv.weight.data
    conv.weight.data = torch.cat([w, w.new_zeros(w.shape[0], n, *w.shape[2:])], 1)
    conv.in_channels += n


def _lateral(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 1), LayerNorm2d(c_out))


class DeyesNet(nn.Module):
    """base_ch input channels with random initialisation + extra_ch channels whose input weights start at zero.

    upscale 4: the encoder's first stage runs at the render resolution; upscale 2: at half of it.
    window: {'in', 'cue', 'out', 'neighbours'} adds the +-3 frame fuser and the temporal-kernel (TK) head."""

    def __init__(self, base_ch, extra_ch, variant, upscale, pretrained=True, window=None):
        super().__init__()
        assert upscale in (2, 4), upscale
        W = WIDTHS
        self.in_ch = base_ch + extra_ch
        self.spp_unknown = nn.Parameter(torch.tensor(-3.0))      # value of the sample-count plane when it is withheld
        self.tk_head = None
        self.encoder = Encoder(base_ch, variant, pretrained)
        self.bypass1 = nn.Sequential(nn.Conv2d(base_ch, W[0], 3, padding=1), LayerNorm2d(W[0]), nn.Sequential(Block(W[0])))
        self.bypass2 = nn.Sequential(nn.Conv2d(base_ch, W[1], 2, stride=2), LayerNorm2d(W[1]), nn.Sequential(Block(W[1])))
        o = self.lat_level0 = 0 if upscale == 4 else 1           # decoder level of the encoder's first stage
        self.lat = nn.ModuleList([_lateral(STAGE_CH[i], W[i + o]) for i in range(4)])
        self.enc_down = nn.Conv2d(W[3 + o], W[4 + o], 2, stride=2)
        self.enc_down2 = nn.Conv2d(W[4], W[5], 2, stride=2) if o == 0 else None
        with torch.random.fork_rng(devices=[]):
            self.up_ps = PixelShuffleUp(self.in_ch, upscale)
        self.top = nn.Sequential(Block(W[5]))
        self.ups = nn.ModuleList([Up(W[i + 1], W[i]) for i in range(5)])
        self.dec = nn.ModuleList([nn.Sequential(Block(W[i])) for i in range(5)])
        self.heads = nn.ModuleList([Head(W[i], P.CHANNELS[i]) for i in range(P.K)])
        with torch.random.fork_rng(devices=[]):                  # level 0 uses a wider head (keeps the other heads' random init)
            self.heads[0] = Head(W[0], P.CHANNELS[0], hidden=64)
        with torch.no_grad():
            self.heads[0].conv3.bias[P.GATE] = 6.0               # start with the output fully denoised
        if window:
            self._add_window(**window)
        for conv in (self.encoder.aux.stem[0], self.bypass1[0], self.bypass2[0]):
            widen_inputs(conv, extra_ch)

    def _add_window(self, slices, cue, out, neighbours, taps=5):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1616)
            self.window_fuser = nn.Sequential(nn.Conv2d(slices, 32, 1), nn.GELU(), nn.Conv2d(32, out, 1))
            with torch.no_grad():
                self.window_fuser[2].weight.normal_(0.0, 0.01)
                self.window_fuser[2].bias.zero_()
        widen_inputs(self.window_fuser[0], cue)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1818)
            self.tk_head = Head(WIDTHS[0], neighbours * (taps * taps + 1) + 1)

    def trunk_heads(self, x, tk=True):
        lat = [m(f) for m, f in zip(self.lat, self.encoder(self.up_ps(x)))]
        o, levels = self.lat_level0, [None] * 6
        lat.append(self.enc_down(lat[3]))
        if o == 0:
            lat.append(self.enc_down2(lat[4]))
        d = levels[5] = self.top(lat[-1])
        for i in range(4, 1, -1):
            d = levels[i] = self.dec[i](self.ups[i](d, lat[i - o].shape[-2:]) + lat[i - o])
        b = self.bypass2(x)
        d = levels[1] = self.dec[1](self.ups[1](d, b.shape[-2:]) + b + lat[1 - o])
        b = self.bypass1(x)
        u = self.ups[0](d, b.shape[-2:]) + b
        levels[0] = self.dec[0](u + lat[0] if o == 0 else u)
        out = [h(v) for h, v in zip(self.heads, levels)]
        if tk and self.tk_head is not None:
            out.append(self.tk_head(levels[0]))
        return out

    def forward(self, x, tk=True):
        """x: the assembled input, H and W multiples of 32 -> one kernel-logit tensor per pyramid level (+ the TK head's)."""
        return self.trunk_heads(x, tk)

    def param_groups(self):
        """Optimizer groups (name -> parameters)."""
        mods = [self.bypass1, self.bypass2, self.lat, self.top, self.ups, self.dec, self.enc_down2, self.enc_down]
        g = {'enc_trunk': self.encoder.stages, 'enc_aux': self.encoder.aux, 'decoder': [m for m in mods if m is not None],
             'heads': self.heads, 'spp_sentinel': self.spp_unknown, 'up_ps': self.up_ps}
        if self.tk_head is not None:
            g.update(window=self.window_fuser, window_tk=self.tk_head)

        def params(m):
            return [m] if isinstance(m, nn.Parameter) else [p for x in m for p in x.parameters()] if isinstance(m, list) else list(m.parameters())
        return {k: params(m) for k, m in g.items()}
