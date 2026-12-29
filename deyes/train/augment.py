"""Training augmentation, applied to whole batches (warm rows first, then cold rows).

Cold rows draw new parameters every step.  Warm rows keep the parameters drawn at the first frame of their sequence, so that an
augmentation is consistent over time.  Every augmentation has its own random generator keyed by (seed, step, salt)."""
import math

import torch
import torch.nn.functional as F

LUMA = (0.2126, 0.7152, 0.0722)
SUN_CHROMA = (1.2606, 0.9698, 0.5314)
IMAGES = ('color', 'reference', 'diffuse', 'normal', 'depth', 'prev_depth', 'motion')
AOVS = ('diffuse', 'normal', 'depth', 'prev_depth')


def _luma(x, dim=1):
    r, g, b = x.unbind(dim)
    return LUMA[0] * r + LUMA[1] * g + LUMA[2] * b


def _to(t, dev):
    if t.device.type == 'cpu' and torch.device(dev).type == 'cuda':
        return t.pin_memory().to(dev, non_blocking=True)
    return t.to(dev)


def _norm(x):
    """Channel norm [1,H,W] of [C,H,W]."""
    if x.device.type != 'cpu':
        return x.norm(dim=0, keepdim=True)
    return torch.linalg.vector_norm(x.movedim(0, -1).contiguous(), dim=-1).unsqueeze(0)


def _renormalize(n, norm):
    return torch.where(norm > 1e-06, n / norm.clamp_min(1e-06), n)


def _replace_rows(batch, rows, new):
    batch = dict(batch)
    for k, v in new.items():
        t = batch[k].clone()
        t[_to(rows, t.device)] = v.to(t.device, t.dtype)
        batch[k] = t
    return batch


# ---------------------------------------------------------------------------------------------------- resampling (lens)
def _bilinear_taps(d, H, W):
    """Lookup at pixel + d ([B,2,H,W] rows, columns), clamped to the image -> four (flat index, weight)."""
    B = d.shape[0]
    ii = torch.arange(H, device=d.device, dtype=d.dtype).view(1, 1, H, 1)
    jj = torch.arange(W, device=d.device, dtype=d.dtype).view(1, 1, 1, W)
    sr, sc = (ii + d[:, 0:1]).clamp(0, H - 1), (jj + d[:, 1:2]).clamp(0, W - 1)
    r0, c0 = sr.floor(), sc.floor()
    fr, fc = sr - r0, sc - c0
    r0, c0 = r0.long(), c0.long()
    r1, c1 = (r0 + 1).clamp(max=H - 1), (c0 + 1).clamp(max=W - 1)
    idx = [(r * W + c).view(B, 1, H * W) for r, c in ((r0, c0), (r0, c1), (r1, c0), (r1, c1))]
    return idx, [(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc]


def _gather(x, idx, w):
    B, C, H, W = x.shape
    out = 0
    for i, wq in zip(idx, w):
        out = out + wq * x.reshape(B, C, H * W).gather(2, i.expand(B, C, H * W)).view(B, C, H, W)
    return out


def lens_blur(color, ref, depth, q, r90, n, aovs, u, rmax):
    """Depth of field: the reference is the disc average; colour and AOVs get one random lens sample, scaled to n samples per pixel."""
    B, _, H, W = ref.shape
    dev = ref.device
    disp = torch.expm1(depth.float().clamp_min(0))
    focus = torch.stack([torch.quantile(disp[i].flatten(), float(q[i])) for i in range(B)]).view(B, 1, 1, 1)
    a = (disp - focus).abs()
    a90 = torch.stack([torch.quantile(a[i].flatten(), 0.9) for i in range(B)]).view(B, 1, 1, 1).clamp_min(1e-06)
    r = (a / a90 * r90.view(B, 1, 1, 1).to(a)).clamp(max=rmax)                      # circle of confusion
    stack = torch.cat([ref.float()] + [v.float() for v in aovs.values()], 1)
    rm = float(r.amax())
    n_d = int(min(max(math.ceil(1.5 * rm * rm), 4), 48))
    k = torch.arange(n_d, device=dev, dtype=torch.float32)
    rad, th = torch.sqrt((k + 0.5) / n_d), k * 2.399963229728653                     # Vogel disc
    E = torch.zeros_like(stack)
    for o in torch.stack([rad * torch.sin(th), rad * torch.cos(th)], 1):
        E += _gather(stack, *_bilinear_taps((r * o.view(1, 2, 1, 1)).expand(B, 2, H, W), H, W))
    E /= n_d
    u = u.to(dev, torch.float32)
    rad, th = torch.sqrt(u[:, :1]), 2 * math.pi * u[:, 1:2]
    idx, w = _bilinear_taps(r * rad * torch.cat([torch.sin(th), torch.cos(th)], 1), H, W)
    G = _gather(stack, idx, w)
    noise = _gather(color.float() - ref.float(), idx, w) / torch.sqrt(sum(wq * wq for wq in w))
    sn = torch.sqrt(n.to(dev).view(B, 1, 1, 1).clamp_min(1.0))
    out, o = {'color': (E[:, :3] + (G[:, :3] - E[:, :3]) / sn + noise).clamp_min(0.0), 'reference': E[:, :3]}, 3
    for name, v in aovs.items():
        C = v.shape[1]
        f = E[:, o:o + C] + (G[:, o:o + C] - E[:, o:o + C]) / sn
        out[name] = f.clamp(0.0, 1.0) if name == 'diffuse' else f if name == 'normal' else f.clamp_min(0.0)
        o += C
    return out


# ---------------------------------------------------------------------------------------------------- participating media
def _draw_medium(B, H, W, g):
    m = F.interpolate(torch.randn(B, 1, 6, 6, generator=g), size=(H, W), mode='bicubic', align_corners=False)
    m = m / m.flatten(1).std(1).clamp_min(1e-06).view(B, 1, 1, 1)
    m = torch.sigmoid(4.0 * (m - (-0.3 + (0.6 - -0.3) * torch.rand(B, 1, 1, 1, generator=g))))
    A = 0.25 + 0.65 * torch.rand(B, 1, 1, 1, generator=g)
    emissive = torch.rand(B, generator=g) < 0.4
    alb = (0.3 + 0.6 * torch.rand(B, 1, 1, 1, generator=g)) * (1 + 0.15 * (torch.rand(B, 3, 1, 1, generator=g) - 0.5))
    scat = 0.5 + torch.rand(B, 1, 1, 1, generator=g)
    T = torch.rand(B, 1, 1, 1, generator=g)
    ecol = torch.cat([torch.ones_like(T), 0.35 + 0.5 * T, 0.05 + 0.4 * T * T], 1)
    egain = torch.exp(math.log(2.0) + (math.log(40.0) - math.log(2.0)) * torch.rand(B, 1, 1, 1, generator=g))
    dfrac = 0.3 + 0.6 * torch.rand(B, 1, 1, 1, generator=g)
    return dict(m=m, A=A, emissive=emissive.float().view(B, 1, 1, 1), alb=alb.clamp(0, 1), scat=scat, ecol=ecol, egain=egain, dfrac=dfrac)


def _blur(x, sigma=16.0, k=97):
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    w = torch.exp(-0.5 * (t / sigma) ** 2)
    w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='replicate'), w.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='replicate'), w.view(1, 1, k, 1))


def add_medium(color, ref, n, P, aovs, g):
    """Blend a smooth scattering or emissive medium in front of the scene; each sample hits it with probability alpha."""
    B, _, H, W = ref.shape
    dev = ref.device
    P = {k: _to(v, dev).float() for k, v in P.items()}
    n = n.view(B, 1, 1, 1).clamp_min(1.0)
    alpha = (P['A'] * P['m']).clamp(0, 0.999)
    r, em = ref.float(), P['emissive']
    lum = LUMA[0] * r[:, 0:1] + LUMA[1] * r[:, 1:2] + LUMA[2] * r[:, 2:3]
    Ls = P['alb'] * _blur(lum) * P['scat']
    Le = P['ecol'] * lum.mean((2, 3), keepdim=True) * P['egain'] * (0.3 + 0.7 * P['m'] ** 2)
    Lv = em * Le + (1 - em) * Ls
    nd, count = n.to(dev), n.expand(B, 1, H, W)
    hits = torch.distributions.Binomial(total_count=count, probs=alpha.cpu())
    beta = (hits.sample() / count).to(dev)
    z = torch.randn(B, 3, H, W, generator=g).to(dev)
    surface = r + (color.float() - r) / torch.sqrt((1 - beta).clamp_min(1.0 / nd))
    medium = Lv * (1 + 0.5 * z / torch.sqrt((beta * nd).clamp_min(1.0)))
    out = {'color': ((1 - beta) * surface + beta * medium).clamp_min(0.0), 'reference': (1 - alpha) * r + alpha * Lv}
    for k, v in aovs.items():
        x, b = v.float(), beta
        if k == 'diffuse':
            f = ((1 - em) * P['alb']).expand_as(x)
        elif k == 'normal':
            f = torch.tensor((-1.0, 0.0, 0.0), device=dev).view(1, 3, 1, 1).expand_as(x)
        else:
            f = torch.log1p(1.0 / (1.0 / torch.expm1(x.clamp_min(1e-06)) * P['dfrac']).clamp_min(1e-06))
        if k == 'prev_depth':
            b = (hits.sample() / count).to(dev)
        out[k] = (1 - b) * x + b * f
    return out


# ---------------------------------------------------------------------------------------------------- bright discs, screen-locked noise
def _disc_coverage(ya, yb, xa, xb, yc, xc, R):
    o = (torch.arange(4, dtype=torch.float32) + 0.5) / 4
    ys = (torch.arange(ya, yb, dtype=torch.float32)[:, None] + o[None]).reshape(-1)
    xs = (torch.arange(xa, xb, dtype=torch.float32)[:, None] + o[None]).reshape(-1)
    inside = (ys[:, None] - yc) ** 2 + (xs[None] - xc) ** 2 <= R * R
    return inside.float().reshape(yb - ya, 4, xb - xa, 4).mean((1, 3))


def _feather(H, W, y0, x0, h, w, sigma):
    def axis(n, lo, hi):
        p = torch.arange(n, dtype=torch.float32) + 0.5

        def z(q):
            return 0.5 * (1 + torch.erf(q / (sigma * math.sqrt(2.0))))
        return (z(p - lo) - z(p - hi)).clamp(0, 1)
    return axis(H, y0, y0 + h)[:, None] * axis(W, x0, x0 + w)[None]


def _relative_noise(color, ref):
    m = F.avg_pool2d(ref.float()[None], 5, 1, 2, count_include_pad=False)[0] + 0.001
    return (color.float() - ref.float()) / m, m


def _locked_pixels(seed, row0, col0, H, W, rho, device):
    """Fixed pseudo-random screen mask with density rho."""
    r = torch.arange(H, device=device, dtype=torch.int64).view(H, 1) + row0
    c = torch.arange(W, device=device, dtype=torch.int64).view(1, W) + col0
    x = ((r & 65535) * 65536 + (c & 65535) + seed * 2654435761 + 1013904242) & 0xFFFFFFFF
    x = (x ^ x >> 16) * 0x7FEB352D & 0xFFFFFFFF
    x = (x ^ x >> 15) * 0x846CA68B & 0xFFFFFFFF
    return ((x ^ x >> 16) & 0x7FFFFFFF).to(torch.float64) / 0x7FFFFFFF < rho


# ---------------------------------------------------------------------------------------------------- the augmenter
class Augment:
    """batch = augment(batch, step).  Adds batch['present'] [B,4]: 0 where depth / normal / albedo / sample count are withheld."""

    def __init__(self, cfg, device):
        self.c, self.dev, self.held = cfg, device, {}
        self.spps = torch.tensor([float(s) for s, n in cfg['clean_aug_spps'].items() for _ in range(n)], device=device)

    def __call__(self, batch, step):
        self.step, self.first = step, int(batch['frame_index'][0]) == 0
        self.b, (self.H, self.W) = batch['color'].shape[0], batch['color'].shape[-2:]
        self.cold = batch['cold'] > 0
        batch = self.clean(dict(batch))
        for f in (self.cutmix, self.sun, self.tint, self.albedo_noise, self.lens, self.medium, self.face_forward, self.screen_lock):
            batch = f(batch)
        batch['present'] = self.withhold()
        return batch

    def rng(self, salt=0):
        return torch.Generator().manual_seed((self.c['seed'] * 1000003 + self.step * 7919 + salt * 104729 + 12345) % 2 ** 63)

    def hold(self, name, fresh):
        """Cold rows: the fresh draw.  Warm rows: the draw of their first frame."""
        if self.first or name not in self.held:
            self.held[name] = fresh
        cold = self.cold.to(fresh[0].device)
        out = tuple(torch.where(cm, f, h) for f, h in zip(fresh, self.held[name])
                    for cm in (cold.view(-1, *[1] * (f.dim() - 1)),))
        return out

    def hold_seq(self, name, draw, salt_first, salt):
        """As hold, with separate generators for the held and the fresh draw."""
        if self.first or name not in self.held:
            self.held[name] = draw(self.rng(salt_first))
        return tuple(torch.where(self.cold.view(-1, *[1] * (f.dim() - 1)), f, h) for f, h in zip(draw(self.rng(salt)), self.held[name]))

    # ---- all rows
    def clean(self, batch):
        """color -> reference + (color - reference) * alpha: the noise level of a larger sample count."""
        c, dev = self.c, self.dev
        pick = torch.rand(self.b, device=dev) < c['clean_aug']
        src = batch['effective_samples'].to(dev).float()
        target = self.spps[torch.randint(len(self.spps), (self.b,), device=dev)]
        pick = pick & (src >= c['clean_aug_min_src'])
        alpha = torch.where(pick, (src / target).pow(0.5 * c['clean_aug_beta']), torch.ones_like(src))
        alpha, spp = self.hold('clean', (alpha, torch.where(pick, target, src)))
        if bool((alpha != 1).any()):
            ref = batch['reference'].to(dev, non_blocking=True).float()
            col = batch['color'].to(dev, non_blocking=True).float()
            batch['color'] = (ref + (col - ref) * alpha.view(-1, 1, 1, 1)).clamp_min(0)
            batch['effective_samples'] = spp.clamp(max=float(c['spp_cap'])).cpu()
        batch['effective_samples'] = batch['effective_samples'].float()
        return batch

    def tint(self, batch):
        g = self.rng()
        torch.rand(self.b, generator=g), torch.randn(self.b, 3, generator=g)
        u, z = torch.rand(self.b, generator=g), torch.randn(self.b, 3, generator=g)
        u, z = self.hold('tint', (u, z - z.mean(1, keepdim=True)))
        on = u < self.c['aug_tint_p']
        if bool(on.any()):
            gain = torch.where(on[:, None], 2.0 ** (self.c['aug_tint'] * z), torch.ones(self.b, 3)).to(self.dev)[:, :, None, None]
            for k in ('color', 'reference', 'diffuse'):
                batch[k] = batch[k].to(self.dev, non_blocking=True).float() * gain
            batch['diffuse'] = batch['diffuse'].clamp(0.0, 1.0)
        return batch

    def albedo_noise(self, batch):
        g = self.rng(83)
        u, ug, ur, whole, sh, sw, py, px, ry, rx = (torch.rand(self.b, generator=g) for _ in range(10))
        rows = torch.nonzero(u < self.c['aug_albcorr_p']).flatten().tolist()
        if not rows:
            return batch
        H, W = self.H, self.W
        x, col, ref = (batch[k].to(self.dev, non_blocking=True).float() for k in ('diffuse', 'color', 'reference'))
        w = torch.tensor(LUMA, device=self.dev).view(1, 3, 1, 1)
        Lc, Lr = (col * w).sum(1, keepdim=True), (ref * w).sum(1, keepdim=True)
        r = ((Lc - Lr) / (Lr + 0.05 * Lr.mean((1, 2, 3), keepdim=True).clamp_min(1e-06))).clamp(-1.0, 2.0)
        x = x.clone()
        for i in rows:
            y0, y1, x0, x1 = 0, H, 0, W
            if float(whole[i]) >= 0.5:
                h, ww = (max(1, int(round((0.25 + 0.5 * float(s[i])) * n))) for s, n in ((sh, H), (sw, W)))
                y0, x0 = int(float(py[i]) * (H - h + 1)), int(float(px[i]) * (W - ww + 1))
                y1, x1 = y0 + h, x0 + ww
            strength, rho = 0.05 * (0.5 / 0.05) ** float(ug[i]), 0.5 + 0.5 * float(ur[i])
            dy, dx = 8 + int(float(ry[i]) * max(H - 16, 1)), 8 + int(float(rx[i]) * max(W - 16, 1))
            noise = rho * r[i] + math.sqrt(max(1.0 - rho * rho, 0.0)) * torch.roll(r[i], shifts=(dy, dx), dims=(-2, -1))
            x[i, :, y0:y1, x0:x1] = (x[i, :, y0:y1, x0:x1] * (1.0 + strength * noise[:, y0:y1, x0:x1])).clamp(0.0, 1.0)
        batch['diffuse'] = x
        return batch

    def _rows(self, batch, rows):
        def get(k):
            return batch[k][_to(rows, batch[k].device)].to(self.dev)
        return get('color'), get('reference'), {k: get(k) for k in AOVS}, batch['effective_samples'].cpu()[rows]

    def lens(self, batch):
        c = self.c

        def draw(g):
            u, q, r = (torch.rand(self.b, generator=g) for _ in range(3))
            (qa, qb), (ra, rb) = c['aug_lens_q'], c['aug_lens_r90']
            return u, qa + (qb - qa) * q, torch.exp(math.log(ra) + (math.log(rb) - math.log(ra)) * r)
        u, q, r90 = self.hold_seq('lens', draw, 43, 47)
        rows = torch.nonzero(u < c['aug_lens_p']).flatten()
        if not len(rows):
            return batch
        col, ref, aovs, n = self._rows(batch, rows)
        u = torch.rand(len(rows), 2, self.H, self.W, generator=self.rng(53))
        return _replace_rows(batch, rows, lens_blur(col, ref, aovs['depth'], q[rows], r90[rows], n, aovs, u, c['aug_lens_rmax']))

    def medium(self, batch):
        names = []

        def draw(g):
            u, P = torch.rand(self.b, generator=g), _draw_medium(self.b, self.H, self.W, g)
            names[:] = P
            return (u, *P.values())
        u, *P = self.hold_seq('medium', draw, 59, 61)
        rows = torch.nonzero(u < self.c['aug_vol_p']).flatten()
        if not len(rows):
            return batch
        col, ref, aovs, n = self._rows(batch, rows)
        return _replace_rows(batch, rows, add_medium(col, ref, n, {k: v[rows] for k, v in zip(names, P)}, aovs, self.rng(67)))

    def face_forward(self, batch):
        u, = self.hold('flip', (torch.rand(self.b, generator=self.rng(17)),))
        rows, n = u < self.c['aug_nflip_p'], batch['normal']
        if bool(rows.any()):
            flip = (n[:, 0:1] > self.c['aug_nflip_thresh']) & rows.to(n.device).view(-1, 1, 1, 1)
            batch['normal'] = torch.where(flip, -n, n)
        return batch

    def withhold(self):
        """Keep all auxiliary inputs, or a random proper subset of them (bits: depth, normal, albedo, sample count)."""
        keep_all = torch.rand(self.b, device=self.dev) < self.c['aov_keep']
        bits = torch.where(keep_all, 15, torch.randint(15, (self.b,), device=self.dev))
        return self.hold('present', ((bits[:, None] >> torch.arange(4, device=self.dev)[None] & 1).float(),))[0]

    # ---- cold rows
    def cutmix(self, batch):
        """Paste a feathered rectangle of another cold row with the same sample count (from the same micro-batch)."""
        c, b, H, W = self.c, self.b, self.H, self.W
        g = self.rng(1)
        u = torch.rand(b, generator=g)
        area = 0.25 + 0.25 * torch.rand(b, generator=g)
        logr = (torch.rand(b, generator=g) * 2 - 1) * math.log(2.0)
        py, px, pick = (torch.rand(b, generator=g) for _ in range(3))
        spp, mb, src = batch['effective_samples'], c['batch_size'], dict(batch)
        for r in torch.nonzero(self.cold & (u < c['aug_cutmix_p'])).flatten().tolist():
            lo = r // mb * mb
            donors = [j for j in range(lo, min(lo + mb, b)) if j != r and bool(self.cold[j]) and float(spp[j]) == float(spp[r])]
            if not donors:
                continue
            d = donors[min(int(pick[r] * len(donors)), len(donors) - 1)]
            A, ar = float(area[r]) * H * W, math.exp(float(logr[r]))
            h = int(round(min(H, max(1, math.sqrt(A * ar)))))
            w = int(round(min(W, max(1, A / h))))
            al = _feather(H, W, int(float(py[r]) * (H - h + 1)), int(float(px[r]) * (W - w + 1)), h, w, c['aug_cutmix_feather'])[None]
            for k in IMAGES:
                if batch[k] is src[k]:
                    batch[k] = src[k].clone()
                a = _to(al, src[k].device)
                mixed = a * src[k][d] + (1 - a) * src[k][r]
                batch[k][r] = _renormalize(mixed, _norm(mixed)) if k == 'normal' else mixed
        return batch

    def sun(self, batch):
        """Paint small, very bright discs (sun, lamps) into colour (binomially sampled), reference and AOVs."""
        c, b, H, W, n_max = self.c, self.b, self.H, self.W, self.c['aug_sun_nmax']
        g = self.rng(2)
        u = torch.rand(b, generator=g)
        nd = torch.randint(1, n_max + 1, (b,), generator=g)
        cy, cx = torch.rand(b, n_max, generator=g) * H, torch.rand(b, n_max, generator=g) * W
        (r0, r1), (l0, l1) = c['aug_sun_radius'], c['aug_sun_log10']
        rad = r0 + (r1 - r0) * torch.rand(b, n_max, generator=g)
        ll = l0 + (l1 - l0) * torch.rand(b, n_max, generator=g)
        ext = 4 + 6 * torch.rand(b, n_max, generator=g)                 # width of the rim where only the AOVs change
        nrm = torch.randn(b, n_max, 3, generator=g)
        nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-06)
        # a fraction of the discs is cut by the image border
        g = self.rng(19)
        ue, e = torch.rand(b, n_max, generator=g), torch.randint(4, (b, n_max), generator=g)
        o = torch.maximum((torch.rand(b, n_max, generator=g) * 2 - 1) * rad, -rad + 0.5)
        t, on = torch.rand(b, n_max, generator=g), ue < c['aug_sun_edge_p']
        cy = torch.where(on, torch.where(e == 0, o, torch.where(e == 1, H - o, t * H)), cy)
        cx = torch.where(on, torch.where(e == 2, o, torch.where(e == 3, W - o, t * W)), cx)
        rows = torch.nonzero(self.cold & (u < c['aug_sun_p'])).flatten().tolist()
        if not rows:
            return batch
        keys = ('color', 'reference', 'diffuse', 'normal', 'depth')
        batch.update({k: batch[k].clone() for k in keys})
        gb = torch.Generator().manual_seed((c['seed'] * 7907 + self.step * 31 + 977) % 2 ** 63)
        for r in rows:
            mean = float(_luma(batch['reference'][r].float(), 0).mean().clamp_min(0.001))
            n = max(int(round(float(batch['effective_samples'][r]))), 1)
            for d in range(int(nd[r])):
                R, Ra, yc, xc = float(rad[r, d]), float(rad[r, d] + ext[r, d]), float(cy[r, d]), float(cx[r, d])
                ya, yb = max(0, int(math.floor(yc - Ra - 1))), min(H, int(math.ceil(yc + Ra + 1)))
                xa, xb = max(0, int(math.floor(xc - Ra - 1))), min(W, int(math.ceil(xc + Ra + 1)))
                if yb <= ya or xb <= xa:
                    continue
                cov, cov_a = _disc_coverage(ya, yb, xa, xb, yc, xc, R), _disc_coverage(ya, yb, xa, xb, yc, xc, Ra)
                if float(cov.sum()) <= 0:
                    continue
                L = (10.0 ** float(ll[r, d]) * mean * torch.tensor(SUN_CHROMA)).view(3, 1, 1)
                hit = torch.binomial(torch.full_like(cov, float(n)), cov.clamp(0, 1), generator=gb) / n
                for k, m, v in (('color', hit, L), ('reference', cov, L), ('diffuse', cov_a, None), ('normal', cov_a, nrm[r, d].view(3, 1, 1)),
                                ('depth', cov_a, None)):
                    p = batch[k][r, :, ya:yb, xa:xb]
                    m = _to(m[None], p.device)
                    new = (1 - m) * p if v is None else m * _to(v, p.device) + (1 - m) * p
                    batch[k][r, :, ya:yb, xa:xb] = _renormalize(new, new.norm(dim=0, keepdim=True)) if k == 'normal' else new
        return batch

    # ---- warm rows
    def screen_lock(self, batch):
        """Renderers that reuse random seeds: the relative noise of the sequence's first frame stays fixed on a fraction of the pixels."""
        col, ref = batch['color'], batch['reference'].to(batch['color'].device)
        crop = batch['crop_offset'].long().tolist()
        if self.first or 'lock' not in self.held:
            g = self.rng(29)
            u, ur = torch.rand(self.b, generator=g), torch.rand(self.b, generator=g)
            seeds = torch.randint(1, 2 ** 30, (self.b,), generator=g)
            lo, hi = self.c['aug_lock_rho']
            rho = lo + (hi - lo) * ur
            self.held['lock'] = {r: (int(seeds[r]), float(rho[r]), _relative_noise(col[r], ref[r])[0], crop[r])
                                 for r in torch.nonzero(~self.cold & (u < self.c['aug_lock_p'])).flatten().tolist()}
            return batch
        H, W, new = self.H, self.W, col.clone()
        for r, (seed, rho, noise, (y0, x0)) in self.held['lock'].items():
            dy, dx = crop[r][0] - y0, crop[r][1] - x0
            locked, known = torch.zeros_like(noise), torch.zeros(1, H, W, dtype=torch.bool, device=noise.device)
            ya, yb, xa, xb = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
            if ya < yb and xa < xb:
                locked[:, ya:yb, xa:xb] = noise[:, ya + dy:yb + dy, xa + dx:xb + dx]
                known[:, ya:yb, xa:xb] = True
            m = _relative_noise(col[r], ref[r])[1]
            sel = _locked_pixels(seed, *crop[r], H, W, rho, noise.device) & known
            new[r] = torch.where(sel, ref[r].float() + locked.to(m.device) * m, col[r].float()).clamp_min(0)
        batch['color'] = new
        return batch
