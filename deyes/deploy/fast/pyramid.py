"""Fused kernel pyramid: deyes.pyramid.denoise (everything after the network) as Triton kernels.

  t_lambda blend (colour) and HDR gate (torch.compile) -> partition softmax -> per-level box pools -> splat 7x7 (level 0) / 5x5 (levels
  1-5) -> 16-tap upscale chain -> temporal kernels (DEYES-default, warm) -> previous-output 5x5 splat -> t_mu blend -> strength gate
Normalised kernels are never materialised: pass 1 per level stores the per-source log-sum-exp (the splat is a scatter); pass 2 gathers
exp(w[n, q] - lse[q]) * img[q] over the taps that land on each target.  Logits are read through (c, y, x) strides: NCHW engine outputs
or TensorRT HWC8 views.  Numerics: inputs rounded to bf16, all arithmetic fp32."""
import torch
import triton
import triton.language as tl

from deyes.pyramid import hdr_gate


@triton.jit
def _bf(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _p0_kernel(W0, sc, sy, sx, COL, csc, GP, IMG0, IMGI, LSE0, LSEP, P, LG, H, W, COPY: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr):
    """Level-0 pass 1 on a TH x TW tile of full-resolution pixels; the /2 pools by in-register reshapes.
    Writes IMG0 / IMGI = the kernel-filtered / identity part of the gated level-0 partition x bf16(colour), LSE0 (49-tap splat lse),
    LSEP (25-tap previous-output lse), P[j-1] = 2x2 mean of p_j * bf16(colour) for j = 1..5.
    COPY: also write the 74 kernel logits planar fp16 to LG (for channels-last / HWC8 engine outputs)."""
    BM: tl.constexpr = TH * TW
    HW = H * W; H2 = H // 2; W2 = W // 2
    i = tl.arange(0, BM)
    y = tl.program_id(1) * TH + i // TW; x = tl.program_id(0) * TW + i % TW
    m = (y < H) & (x < W)
    base = y * sy + x * sx
    pix = y * W + x
    c64 = tl.arange(0, 64); c32 = tl.arange(0, 32); c8 = tl.arange(0, 8)
    r0 = tl.load(COL + pix, mask=m, other=0.0).to(tl.float32)
    r1 = tl.load(COL + csc + pix, mask=m, other=0.0).to(tl.float32)
    r2 = tl.load(COL + 2 * csc + pix, mask=m, other=0.0).to(tl.float32)
    b0 = _bf(r0); b1 = _bf(r1); b2 = _bf(r2)
    pm = m[:, None] & (c8[None, :] < 6)
    pl = _bf(tl.load(W0 + base[:, None] + (76 + c8[None, :]) * sc, mask=pm, other=float('-inf')).to(tl.float32))
    pl = tl.where(c8[None, :] < 6, pl, float('-inf'))
    pmax = tl.max(pl, 1)
    pe = tl.exp(pl - pmax[:, None])
    p = pe / tl.sum(pe, 1)[:, None]
    # HDR gate: partitions -> (1-g) p + g e0; level-0 kernel -> (1-g) softmax + g delta (split into IMG0 / IMGI)
    gq = tl.load(GP + pix, mask=m, other=0.0)
    p = (1 - gq)[:, None] * p + tl.where(c8[None, :] == 0, gq[:, None], 0.0)
    p0 = tl.sum(tl.where(c8[None, :] == 0, p, 0.0), 1)
    tl.store(IMGI + pix, gq * p0 * b0, mask=m); tl.store(IMGI + HW + pix, gq * p0 * b1, mask=m); tl.store(IMGI + 2 * HW + pix, gq * p0 * b2, mask=m)
    p0k = (1 - gq) * p0
    tl.store(IMG0 + pix, p0k * b0, mask=m); tl.store(IMG0 + HW + pix, p0k * b1, mask=m); tl.store(IMG0 + 2 * HW + pix, p0k * b2, mask=m)
    sm = m[:, None] & (c64[None, :] < 49)
    sraw = tl.load(W0 + base[:, None] + c64[None, :] * sc, mask=sm, other=float('-inf'))
    if COPY:
        tl.store(LG + c64[None, :] * HW + pix[:, None], sraw, mask=sm)
    sl = _bf(sraw.to(tl.float32))
    smax = tl.where(m, tl.max(sl, 1), 0.0)
    tl.store(LSE0 + pix, smax + tl.log(tl.sum(tl.exp(sl - smax[:, None]), 1)), mask=m)
    vm = m[:, None] & (c32[None, :] < 25)
    vraw = tl.load(W0 + base[:, None] + (49 + c32[None, :]) * sc, mask=vm, other=float('-inf'))
    if COPY:
        tl.store(LG + (49 + c32[None, :]) * HW + pix[:, None], vraw, mask=vm)
    vl = _bf(vraw.to(tl.float32))
    vmax = tl.where(m, tl.max(vl, 1), 0.0)
    tl.store(LSEP + pix, vmax + tl.log(tl.sum(tl.exp(vl - vmax[:, None]), 1)), mask=m)
    # /2 pools of p_j * colour, j = 1..5: pixel pairs along x are adjacent in i, row pairs TW apart
    H2W2 = H2 * W2
    for c in tl.static_range(3):
        bc = b0 if c == 0 else (b1 if c == 1 else b2)
        v = p * bc[:, None]                                       # [BM, 8]
        v = tl.sum(tl.reshape(v, [BM // 2, 2, 8]), 1)             # x pairs  -> [(r, c2), 8]
        v = tl.sum(tl.reshape(v, [TH // 2, 2, TW // 2, 8]), 1)    # y pairs  -> [r2, c2, 8]
        v = tl.reshape(v, [BM // 4, 8]) * 0.25
        k = tl.arange(0, BM // 4)
        y2 = tl.program_id(1) * (TH // 2) + k // (TW // 2); x2 = tl.program_id(0) * (TW // 2) + k % (TW // 2)
        m2 = (y2 < H2) & (x2 < W2)
        jm = m2[:, None] & (c8[None, :] >= 1) & (c8[None, :] < 6)
        tl.store(P + (c8[None, :] - 1) * (3 * H2W2) + c * H2W2 + (y2 * W2 + x2)[:, None], v, mask=jm)


@triton.jit
def _tkl_kernel(TK, tsc, tsy, tsx, H, W, XK, NBR, nbr_k, nbr_c, NBV, nbv_k, NK: tl.constexpr, T2: tl.constexpr, BM: tl.constexpr):
    """Temporal-kernel pass 1: per source pixel and neighbour k, XK = (bf16(r v), bf16(g v), bf16(b v), log-sum-exp of the k-th block's
    T2 tap logits), interleaved so that the gather reads 16 bytes per tap."""
    o = tl.program_id(0) * BM + tl.arange(0, BM)
    HW = H * W
    m = o < HW
    y = o // W; x = o % W
    base = y * tsy + x * tsx
    c32 = tl.arange(0, 32)
    for k in tl.static_range(NK):
        l = _bf(tl.load(TK + base[:, None] + (k * (T2 + 1) + c32[None, :]) * tsc, mask=m[:, None] & (c32[None, :] < T2), other=float('-inf')).to(tl.float32))
        mx = tl.where(m, tl.max(l, 1), 0.0)
        lse = mx + tl.log(tl.sum(tl.exp(l - mx[:, None]), 1))
        v = tl.load(NBV + k * nbv_k + o, mask=m, other=0.0).to(tl.float32)
        x0 = _bf(tl.load(NBR + k * nbr_k + o, mask=m, other=0.0).to(tl.float32) * v)
        x1 = _bf(tl.load(NBR + k * nbr_k + nbr_c + o, mask=m, other=0.0).to(tl.float32) * v)
        x2 = _bf(tl.load(NBR + k * nbr_k + 2 * nbr_c + o, mask=m, other=0.0).to(tl.float32) * v)
        c4 = tl.arange(0, 4)
        q4 = tl.where(c4[None, :] == 0, x0[:, None], tl.where(c4[None, :] == 1, x1[:, None], tl.where(c4[None, :] == 2, x2[:, None], lse[:, None])))
        tl.store(XK + (k * HW + o)[:, None] * 4 + c4[None, :], q4, mask=m[:, None])


@triton.jit
def _pi_kernel(WL, sc, sy, sx, LSES, LSEU, PSRC, IMG, Hl, Wl, R: tl.constexpr, POOL: tl.constexpr, BM: tl.constexpr):
    """Level i >= 1 pass 1: lse of the 25 splat taps (channels 0:25) and the 16 upscale taps (25:41); IMG = R x R mean of PSRC (the /2
    pooled partition of this level, [3, Hl*R, Wl*R]) when POOL."""
    o = tl.program_id(0) * BM + tl.arange(0, BM)
    m = o < Hl * Wl
    y = o // Wl; x = o % Wl
    base = y * sy + x * sx
    c32 = tl.arange(0, 32); c16 = tl.arange(0, 16)
    sl = _bf(tl.load(WL + base[:, None] + c32[None, :] * sc, mask=m[:, None] & (c32[None, :] < 25), other=float('-inf')).to(tl.float32))
    smax = tl.where(m, tl.max(sl, 1), 0.0)
    tl.store(LSES + o, smax + tl.log(tl.sum(tl.exp(sl - smax[:, None]), 1)), mask=m)
    ul = _bf(tl.load(WL + base[:, None] + (25 + c16[None, :]) * sc, mask=m[:, None], other=float('-inf')).to(tl.float32))
    umax = tl.where(m, tl.max(ul, 1), 0.0)
    tl.store(LSEU + o, umax + tl.log(tl.sum(tl.exp(ul - umax[:, None]), 1)), mask=m)
    if POOL:
        Ws = Wl * R; HWs = Hl * R * Ws; HWl = Hl * Wl
        a0 = tl.zeros([BM], tl.float32); a1 = tl.zeros([BM], tl.float32); a2 = tl.zeros([BM], tl.float32)
        for dy in range(R):
            for dx in range(R):
                q = (y * R + dy) * Ws + x * R + dx
                a0 += tl.load(PSRC + q, mask=m, other=0.0)
                a1 += tl.load(PSRC + HWs + q, mask=m, other=0.0)
                a2 += tl.load(PSRC + 2 * HWs + q, mask=m, other=0.0)
        inv = 1.0 / (R * R)
        tl.store(IMG + o, a0 * inv, mask=m); tl.store(IMG + HWl + o, a1 * inv, mask=m); tl.store(IMG + 2 * HWl + o, a2 * inv, mask=m)


@triton.jit
def _g_kernel(WL, sc, sy, sx, LSE, IMG, Hl, Wl,
              WU, usc, usy, usx, LSEU, DEN, Hu, Wu,
              OUT, SIZE: tl.constexpr, HAS_UP: tl.constexpr, LEVEL0: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
              W0=None, s0c=0, s0y=0, s0x=0, COLB=None, csc=0, PREV=None, prsc=0, LSEP=None, HV=None, GP=None, IMGI=None,
              TK=None, tsc=0, tsy=0, tsx=0, XK=None, NBV=None, nbv_k=0,
              HAS_TK: tl.constexpr = 0, NK: tl.constexpr = 6, TT: tl.constexpr = 5):
    """Pass 2 at one level: den = splat(IMG; WL[0:SIZE^2], LSE) + upscale(DEN of the coarser level; WU[25:41], LSEU).
    LEVEL0: out = gate(t_mu blend(den, splat5(PREV; W0[49:74], LSEP)), colour) -- the pyramid's epilogue."""
    BM: tl.constexpr = TH * TW
    PAD: tl.constexpr = (SIZE - 1) // 2
    i = tl.arange(0, BM)
    y = tl.program_id(1) * TH + i // TW; x = tl.program_id(0) * TW + i % TW
    m = (y < Hl) & (x < Wl)
    HWl = Hl * Wl
    a0 = tl.zeros([BM], tl.float32); a1 = tl.zeros([BM], tl.float32); a2 = tl.zeros([BM], tl.float32)
    for t in tl.static_range(SIZE * SIZE):
        qy = y + (t // SIZE - PAD); qx = x + (t % SIZE - PAD)
        ok = m & (qy >= 0) & (qy < Hl) & (qx >= 0) & (qx < Wl)
        q = qy * Wl + qx
        w = _bf(tl.load(WL + t * sc + qy * sy + qx * sx, mask=ok, other=0.0).to(tl.float32))
        k = tl.where(ok, tl.exp(w - tl.load(LSE + q, mask=ok, other=0.0)), 0.0)
        a0 += k * tl.load(IMG + q, mask=ok, other=0.0)
        a1 += k * tl.load(IMG + HWl + q, mask=ok, other=0.0)
        a2 += k * tl.load(IMG + 2 * HWl + q, mask=ok, other=0.0)
    if HAS_UP:
        # fine (Y, X) <- coarse (yc, xc) with tap r*4+s, r = Y + 1 - 2 yc in [0, 3] (as deyes.pyramid.upscale; zero padding outside)
        HWu = Hu * Wu
        yb = (y + 1) // 2; xb = (x + 1) // 2
        for jy in tl.static_range(2):
            for jx in tl.static_range(2):
                yc = yb - 1 + jy; xc = xb - 1 + jx
                r = y + 1 - 2 * yc; s = x + 1 - 2 * xc
                ok = m & (yc >= 0) & (yc < Hu) & (xc >= 0) & (xc < Wu)
                qc = yc * Wu + xc
                w = _bf(tl.load(WU + (25 + r * 4 + s) * usc + yc * usy + xc * usx, mask=ok, other=0.0).to(tl.float32))
                k = tl.where(ok, 4.0 * tl.exp(w - tl.load(LSEU + qc, mask=ok, other=0.0)), 0.0)
                a0 += k * tl.load(DEN + qc, mask=ok, other=0.0)
                a1 += k * tl.load(DEN + HWu + qc, mask=ok, other=0.0)
                a2 += k * tl.load(DEN + 2 * HWu + qc, mask=ok, other=0.0)
    pix = y * Wl + x
    if LEVEL0:
        # the identity part of the gated level-0 kernel: g * p0 * colour at the pixel itself
        gq = tl.load(GP + pix, mask=m, other=0.0)
        a0 += tl.load(IMGI + pix, mask=m, other=0.0); a1 += tl.load(IMGI + HWl + pix, mask=m, other=0.0); a2 += tl.load(IMGI + 2 * HWl + pix, mask=m, other=0.0)
        b0 = _bf(tl.load(COLB + pix, mask=m, other=0.0).to(tl.float32))
        b1 = _bf(tl.load(COLB + csc + pix, mask=m, other=0.0).to(tl.float32))
        b2 = _bf(tl.load(COLB + 2 * csc + pix, mask=m, other=0.0).to(tl.float32))
        base = y * s0y + x * s0x
        tmu = tl.sigmoid(_bf(tl.load(W0 + 74 * s0c + base, mask=m, other=0.0).to(tl.float32)))
        tmu = tmu * tl.load(HV + pix, mask=m, other=0.0).to(tl.float32)
        tmu = tmu * (1 - gq)
        if HAS_TK:    # deyes.pyramid.temporal_kernels: den += gamma * sum_k a_k (nb_k - den)
            T2: tl.constexpr = TT * TT
            TP: tl.constexpr = (TT - 1) // 2
            tbase = y * tsy + x * tsx
            gam = _bf(tl.load(TK + (NK * (T2 + 1)) * tsc + tbase, mask=m, other=0.0).to(tl.float32))
            fmax = tl.zeros([BM], tl.float32)          # the current frame's logit is 0
            for k in tl.static_range(NK):
                fk = _bf(tl.load(TK + (k * (T2 + 1) + T2) * tsc + tbase, mask=m, other=0.0).to(tl.float32))
                vk = tl.load(NBV + k * nbv_k + pix, mask=m, other=0.0).to(tl.float32)
                fk = tl.where(vk > 0, fk, -1e4)
                fmax = tl.maximum(fmax, fk)
            den_a = tl.exp(0.0 - fmax)                  # softmax denominator, current frame term
            m0 = tl.zeros([BM], tl.float32); m1 = tl.zeros([BM], tl.float32); m2 = tl.zeros([BM], tl.float32)
            for k in range(NK):          # runtime loop: unrolling 6 x 25 taps overflows the instruction cache
                fk = _bf(tl.load(TK + (k * (T2 + 1) + T2) * tsc + tbase, mask=m, other=0.0).to(tl.float32))
                vk = tl.load(NBV + k * nbv_k + pix, mask=m, other=0.0).to(tl.float32)
                ek = tl.exp(tl.where(vk > 0, fk, -1e4) - fmax)
                den_a += ek
                n0 = tl.zeros([BM], tl.float32); n1 = tl.zeros([BM], tl.float32); n2 = tl.zeros([BM], tl.float32)
                for t in tl.static_range(T2):
                    qy = y + (t // TT - TP); qx = x + (t % TT - TP)
                    ok = m & (qy >= 0) & (qy < Hl) & (qx >= 0) & (qx < Wl)
                    q = qy * Wl + qx
                    w = _bf(tl.load(TK + (k * (T2 + 1) + t) * tsc + qy * tsy + qx * tsx, mask=ok, other=0.0).to(tl.float32))
                    v4 = tl.load(XK + (k * HWl + q)[:, None] * 4 + tl.arange(0, 4)[None, :], mask=ok[:, None], other=0.0)
                    lo, hi = tl.split(tl.reshape(v4, [BM, 2, 2]))
                    x0_, x2_ = tl.split(lo); x1_, l_ = tl.split(hi)
                    kk = tl.where(ok, tl.exp(w - l_), 0.0)
                    n0 += kk * x0_; n1 += kk * x1_; n2 += kk * x2_
                m0 += ek * (n0 - a0); m1 += ek * (n1 - a1); m2 += ek * (n2 - a2)
            gam = gam * (1 - gq)              # no neighbour samples inside the gated region
            a0 = a0 + gam * (m0 / den_a); a1 = a1 + gam * (m1 / den_a); a2 = a2 + gam * (m2 / den_a)
        v0 = tl.zeros([BM], tl.float32); v1 = tl.zeros([BM], tl.float32); v2 = tl.zeros([BM], tl.float32)
        for t in tl.static_range(25):
            qy = y + (t // 5 - 2); qx = x + (t % 5 - 2)
            ok = m & (qy >= 0) & (qy < Hl) & (qx >= 0) & (qx < Wl)
            q = qy * Wl + qx
            w = _bf(tl.load(WL + (49 + t) * sc + qy * sy + qx * sx, mask=ok, other=0.0).to(tl.float32))
            k = tl.where(ok, tl.exp(w - tl.load(LSEP + q, mask=ok, other=0.0)), 0.0)
            v0 += k * _bf(tl.load(PREV + q, mask=ok, other=0.0).to(tl.float32))
            v1 += k * _bf(tl.load(PREV + prsc + q, mask=ok, other=0.0).to(tl.float32))
            v2 += k * _bf(tl.load(PREV + 2 * prsc + q, mask=ok, other=0.0).to(tl.float32))
        g = tl.sigmoid(_bf(tl.load(W0 + 82 * s0c + base, mask=m, other=0.0).to(tl.float32)))
        o0 = tmu * v0 + (1 - tmu) * a0
        o1 = tmu * v1 + (1 - tmu) * a1
        o2 = tmu * v2 + (1 - tmu) * a2
        a0 = b0 + g * (o0 - b0)
        a1 = b1 + g * (o1 - b1)
        a2 = b2 + g * (o2 - b2)
    tl.store(OUT + pix, a0, mask=m); tl.store(OUT + HWl + pix, a1, mask=m); tl.store(OUT + 2 * HWl + pix, a2, mask=m)


def _plane(t, W):
    """[1, C, H, W] view whose planes are row-contiguous (channel stride free) -> as is; otherwise a contiguous copy."""
    return t if (t.shape[0] == 1 and t.stride(3) == 1 and t.stride(2) == W) else t.contiguous()


def _s(t):
    """(c, y, x) element strides of a [1, C, H, W] tensor view (NCHW or an HWC8 channels-last view)."""
    return t.stride(1), t.stride(2), t.stride(3)


def _gate_prep(tl16, history_valid, prev_color, rad_lin, tau):
    """t_lambda blend and HDR gate.  tl16: the t_lambda logit, cast to bf16 by the caller (the compiler drops an fp16 -> bf16 -> fp32
    round trip inside a graph)."""
    tlam = torch.sigmoid(tl16.float())
    tlam = tlam * history_valid.to(tlam)
    color = (tlam * prev_color + (1 - tlam) * rad_lin).float().contiguous()
    return color, hdr_gate(color.to(torch.bfloat16), tau).to(torch.bfloat16).float().contiguous()


class KPyr:
    """The pyramid of one model; work buffers cached per (H, W).  Level-0 prep tile 2 x 64 (2 warps), gather rows 1 x 128 (4 warps)."""

    def __init__(self, hdr_tau):
        import torch._inductor.config as ic
        ic.emulate_precision_casts = True          # keep the bf16 round trips of _gate_prep
        self.tau = float(hdr_tau)
        self.gate_prep = torch.compile(_gate_prep, dynamic=False, mode='max-autotune-no-cudagraphs')
        self._buf = {}

    def bufs(self, H, W, dev):
        if (H, W) not in self._buf:
            f = dict(device=dev, dtype=torch.float32)
            b = dict(img0=torch.empty(3, H, W, **f), imgi=torch.empty(3, H, W, **f), lse0=torch.empty(H, W, **f), lsep=torch.empty(H, W, **f),
                     P=torch.empty(5, 3, H // 2, W // 2, **f), lg=torch.empty(1, 74, H, W, device=dev, dtype=torch.float16))
            for i in range(1, 6):
                Hi, Wi = H >> i, W >> i
                b[f'lses{i}'], b[f'lseu{i}'] = torch.empty(Hi, Wi, **f), torch.empty(Hi, Wi, **f)
                b[f'img{i}'] = b['P'][0] if i == 1 else torch.empty(3, Hi, Wi, **f)
                b[f'den{i}'] = torch.empty(3, Hi, Wi, **f)
            self._buf[H, W] = b
        return self._buf[H, W]

    def __call__(self, weights, rad_lin, prev_color, prev_output, history_valid, tk_nb=None):
        """weights: the engine's outputs (level 0..5 logits, then the TK head's); everything [1, C, H, W], H and W multiples of 32.
        -> (output, colour), fp32."""
        w0 = weights[0]
        _, C0, H, W = w0.shape
        assert C0 == 83 and len(weights) in (6, 7) and H % 32 == 0 and W % 32 == 0 and rad_lin.shape[0] == 1
        b = self.bufs(H, W, w0.device)
        hv, prev = _plane(history_valid.float(), W), _plane(prev_output, W)
        color, gate = self.gate_prep(w0[:, 75:76].to(torch.bfloat16), hv, prev_color, rad_lin, self.tau)
        out = torch.empty(1, 3, H, W, device=w0.device, dtype=torch.float32)
        copy = w0.stride(1) == 1
        _p0_kernel[(triton.cdiv(W, 64), triton.cdiv(H, 2))](w0, *_s(w0), color, color.stride(1), gate, b['img0'], b['imgi'], b['lse0'], b['lsep'],
                                                            b['P'], b['lg'], H, W, COPY=copy, TH=2, TW=64, num_warps=2)
        for i in range(1, 6):
            Hi, Wi = H >> i, W >> i
            _pi_kernel[(triton.cdiv(Hi * Wi, 128),)](weights[i], *_s(weights[i]), b[f'lses{i}'], b[f'lseu{i}'], b['P'][i - 1], b[f'img{i}'],
                                                     Hi, Wi, R=1 << (i - 1), POOL=i > 1, BM=128, num_warps=4)
        for i in range(5, 0, -1):
            wi, Hi, Wi = weights[i], H >> i, W >> i
            up = i < 5
            wu = weights[i + 1] if up else wi
            _g_kernel[(triton.cdiv(Wi, 128), Hi)](
                wi, *_s(wi), b[f'lses{i}'], b[f'img{i}'], Hi, Wi,
                wu, *_s(wu), b[f'lseu{i + 1}'] if up else b['lse0'], b[f'den{i + 1}'] if up else b['lse0'], Hi // 2, Wi // 2,
                b[f'den{i}'], SIZE=5, HAS_UP=up, LEVEL0=False, TH=1, TW=128, num_warps=4)
        tk = {}
        if tk_nb is not None:
            nbr, nbv = (t if (t.stride(4) == 1 and t.stride(3) == W) else t.contiguous() for t in tk_nb)
            wt, nk = weights[6], nbr.shape[1]
            assert wt.shape[1] == nk * 26 + 1, (wt.shape, nbr.shape)
            if 'xk' not in b:
                b['xk'] = torch.empty(nk, H, W, 4, device=w0.device, dtype=torch.float32)
            _tkl_kernel[(triton.cdiv(H * W, 128),)](wt, *_s(wt), H, W, b['xk'], nbr, nbr.stride(1), nbr.stride(2), nbv, nbv.stride(1),
                                                    NK=nk, T2=25, BM=128, num_warps=4)
            ts = _s(wt)
            tk = dict(TK=wt, tsc=ts[0], tsy=ts[1], tsx=ts[2], XK=b['xk'], NBV=nbv, nbv_k=nbv.stride(1), HAS_TK=1, NK=nk, TT=5)
        wl, w1, s0 = b['lg'] if copy else w0, weights[1], _s(w0)
        _g_kernel[(triton.cdiv(W, 128), H)](
            wl, *_s(wl), b['lse0'], b['img0'], H, W, w1, *_s(w1), b['lseu1'], b['den1'], H // 2, W // 2, out,
            SIZE=7, HAS_UP=True, LEVEL0=True, TH=1, TW=128, W0=w0, s0c=s0[0], s0y=s0[1], s0x=s0[2], COLB=color, csc=color.stride(1),
            PREV=prev, prsc=prev.stride(1), LSEP=b['lsep'], HV=hv, GP=gate, IMGI=b['imgi'], num_warps=4, **tk)
        return out, color
