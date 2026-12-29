"""DEYES-default's +-3 frame window as Triton kernels: deyes.window.window_slices + deyes.noisecorr.cue + the window fuser.

  pass 1 (_window_kernel): per neighbour k: reproject frame t's pixels into frame k (camera-relative, fp32), bilinear gather of
         [rgb, depth, normal, albedo] with the 4-tap geometric validity, tonemap -> 11 slices; the fuser's first 1x1 convolution is
         accumulated on tensor cores (h = sum_k W1_k . slices_k, fp32, before the bias); the warped linear radiance x validity and the
         validity are written for the temporal kernels;
  cue    (_kmean .. _kv): the noise-correlation cue;
  pass 2 (_finish_kernel): h += W1_cue . bf16(cue), + b1 -> bf16 -> GELU -> bf16 -> W2 + b2 -> bf16, written into the bf16 slice buffer
         [previous AOVs 7 | validity 1 | HDR log 1 | fused 8 | cue 1].
Same rounding points as the torch fuser run in bf16; the summation order is the tensor cores'."""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from deyes import temporal as T
from deyes.window import NDOT, TOL, WIN_CH, WIN_K


@triton.jit
def _window_kernel(src_t, s0, s1, s2, s3, s4, s5, prm, qt, mean_ptr, w1p, rad_out, v_out, hout, H, W, HW, lmu, mu, tol, ndot,
                   NBMASK: tl.constexpr, BLOCK: tl.constexpr, HID: tl.constexpr, HF: tl.constexpr, WF: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)[:, None]
    pm = offs < HW
    ii = offs // W
    jj = offs - ii * W
    hf = HF
    wf = WF
    # ---- frame t: ray, distance, camera-relative point r, normal
    dc = tl.load(src_t + 3 * HW + offs, mask=pm, other=0.0)
    nc0_ = tl.load(src_t + 4 * HW + offs, mask=pm, other=0.0)
    nc1_ = tl.load(src_t + 5 * HW + offs, mask=pm, other=0.0)
    nc2_ = tl.load(src_t + 6 * HW + offs, mask=pm, other=0.0)
    co0 = tl.load(qt + 16); co1 = tl.load(qt + 17)
    yi_f = ii.to(tl.float32) + co0 + 0.5
    xj_f = jj.to(tl.float32) + co1 + 0.5
    xn = (xj_f - wf / 2) / (wf / 2)
    yn = -(yi_f - hf / 2) / (hf / 2)
    q00 = tl.load(qt + 0); q01 = tl.load(qt + 1); q02 = tl.load(qt + 2); q03 = tl.load(qt + 3)
    q10 = tl.load(qt + 4); q11 = tl.load(qt + 5); q12 = tl.load(qt + 6); q13 = tl.load(qt + 7)
    q20 = tl.load(qt + 8); q21 = tl.load(qt + 9); q22 = tl.load(qt + 10); q23 = tl.load(qt + 11)
    q30 = tl.load(qt + 12); q31 = tl.load(qt + 13); q32 = tl.load(qt + 14); q33 = tl.load(qt + 15)
    w0 = xn * q00 + yn * q10 + (0.5 * q20 + q30)
    w1 = xn * q01 + yn * q11 + (0.5 * q21 + q31)
    w2_ = xn * q02 + yn * q12 + (0.5 * q22 + q32)
    w3 = xn * q03 + yn * q13 + (0.5 * q23 + q33)
    d0 = w0 / w3; d1 = w1 / w3; d2 = w2_ / w3
    dn = tl.maximum(tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2), 1e-12)
    dist = 1.0 / tl.maximum(libdevice.expm1(dc), 1e-8)
    r0 = dist * (d0 / dn); r1 = dist * (d1 / dn); r2 = dist * (d2 / dn)
    ncn = tl.maximum(tl.sqrt(nc0_ * nc0_ + nc1_ * nc1_ + nc2_ * nc2_), 1e-6)
    n0 = nc0_ / ncn; n1 = nc1_ / ncn; n2 = nc2_ / ncn
    ncz = (tl.abs(nc0_) + tl.abs(nc1_) + tl.abs(nc2_)) < 1e-6
    dcz = dc < 1e-6
    mean = tl.load(mean_ptr)
    hid = tl.arange(0, HID)
    c16 = tl.arange(0, 16)
    cc = c16[None, :]
    h = tl.zeros([BLOCK, HID], dtype=tl.float32)
    for kk in tl.static_range(6):
        if (NBMASK >> kk) & 1:
            if kk == 0: src = s0
            elif kk == 1: src = s1
            elif kk == 2: src = s2
            elif kk == 3: src = s3
            elif kk == 4: src = s4
            else: src = s5
            P = prm + kk * 32
            m00 = tl.load(P + 0); m01 = tl.load(P + 1); m02 = tl.load(P + 2); m03 = tl.load(P + 3)
            m10 = tl.load(P + 4); m11 = tl.load(P + 5); m12 = tl.load(P + 6); m13 = tl.load(P + 7)
            m20 = tl.load(P + 8); m21 = tl.load(P + 9); m22 = tl.load(P + 10); m23 = tl.load(P + 11)
            m30 = tl.load(P + 12); m31 = tl.load(P + 13); m32 = tl.load(P + 14); m33 = tl.load(P + 15)
            cx = tl.load(P + 16); cy = tl.load(P + 17); cz = tl.load(P + 18)
            ck0 = tl.load(P + 19); ck1 = tl.load(P + 20)
            ra = tl.load(P + 21); rb = tl.load(P + 22); rc = tl.load(P + 23)
            rd = tl.load(P + 24); re = tl.load(P + 25); rf = tl.load(P + 26)
            rg = tl.load(P + 27); rh = tl.load(P + 28); ri = tl.load(P + 29)
            c0 = r0 * m00 + r1 * m10 + r2 * m20 + m30
            c1 = r0 * m01 + r1 * m11 + r2 * m21 + m31
            ww = r0 * m03 + r1 * m13 + r2 * m23 + m33
            ww = tl.where(tl.abs(ww) < 1e-12, 1e-12, ww)
            col = (c0 / ww) * (wf / 2) + wf / 2 - ck1
            row = -(c1 / ww) * (hf / 2) + hf / 2 - ck0
            px = col - 0.5
            py = row - 0.5
            ex = r0 + cx; ey = r1 + cy; ez = r2 + cz
            exp_d = tl.sqrt(ex * ex + ey * ey + ez * ez)
            expc = tl.maximum(exp_d, 1e-6)
            x0f = tl.floor(px); y0f = tl.floor(py)
            fx = px - x0f; fy = py - y0f
            x0 = x0f.to(tl.int32); y0 = y0f.to(tl.int32)
            a0 = tl.zeros([BLOCK, 1], dtype=tl.float32); a1 = tl.zeros([BLOCK, 1], dtype=tl.float32)
            a2 = tl.zeros([BLOCK, 1], dtype=tl.float32); a3 = tl.zeros([BLOCK, 1], dtype=tl.float32)
            a4 = tl.zeros([BLOCK, 1], dtype=tl.float32); a5 = tl.zeros([BLOCK, 1], dtype=tl.float32)
            a6 = tl.zeros([BLOCK, 1], dtype=tl.float32); a7 = tl.zeros([BLOCK, 1], dtype=tl.float32)
            a8 = tl.zeros([BLOCK, 1], dtype=tl.float32); a9 = tl.zeros([BLOCK, 1], dtype=tl.float32)
            cov = tl.zeros([BLOCK, 1], dtype=tl.float32)
            ok = tl.zeros([BLOCK, 1], dtype=tl.float32)
            for t in tl.static_range(4):
                dy = t // 2
                dx = t % 2
                xi = x0 + dx; yi = y0 + dy
                inb = (xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)
                inbf = inb.to(tl.float32)
                idx = tl.minimum(tl.maximum(yi, 0), H - 1) * W + tl.minimum(tl.maximum(xi, 0), W - 1)
                lm = pm
                v0 = tl.load(src + idx, mask=lm, other=0.0) * inbf
                v1 = tl.load(src + HW + idx, mask=lm, other=0.0) * inbf
                v2 = tl.load(src + 2 * HW + idx, mask=lm, other=0.0) * inbf
                v3 = tl.load(src + 3 * HW + idx, mask=lm, other=0.0) * inbf
                v4 = tl.load(src + 4 * HW + idx, mask=lm, other=0.0) * inbf
                v5 = tl.load(src + 5 * HW + idx, mask=lm, other=0.0) * inbf
                v6 = tl.load(src + 6 * HW + idx, mask=lm, other=0.0) * inbf
                v7 = tl.load(src + 7 * HW + idx, mask=lm, other=0.0) * inbf
                v8 = tl.load(src + 8 * HW + idx, mask=lm, other=0.0) * inbf
                v9 = tl.load(src + 9 * HW + idx, mask=lm, other=0.0) * inbf
                if dx == 1:
                    wx = fx
                else:
                    wx = 1 - fx
                if dy == 1:
                    wy = fy
                else:
                    wy = 1 - fy
                wt = (wx * wy) * inbf
                a0 = a0 + wt * v0; a1 = a1 + wt * v1; a2 = a2 + wt * v2; a3 = a3 + wt * v3; a4 = a4 + wt * v4
                a5 = a5 + wt * v5; a6 = a6 + wt * v6; a7 = a7 + wt * v7; a8 = a8 + wt * v8; a9 = a9 + wt * v9
                cov = cov + wt
                rel = tl.abs(1.0 / tl.maximum(libdevice.expm1(v3), 1e-8) - exp_d) / expc
                dok = (rel < tol) | (dcz & (v3 < 1e-6))
                nr0 = ra * v4 + rb * v5 + rc * v6
                nr1 = rd * v4 + re * v5 + rf * v6
                nr2 = rg * v4 + rh * v5 + ri * v6
                nrn = tl.maximum(tl.sqrt(nr0 * nr0 + nr1 * nr1 + nr2 * nr2), 1e-6)
                nok = (((nr0 / nrn) * n0 + (nr1 / nrn) * n1 + (nr2 / nrn) * n2) > ndot) | ncz
                ok = tl.maximum(ok, (dok & nok).to(tl.float32) * inbf)
            v = tl.minimum(tl.maximum(cov, 0.0), 1.0) * ok
            # rgb: / mean -> tonemap -> affine
            g0 = a0 / mean; g1 = a1 / mean; g2 = a2 / mean
            g0 = tl.minimum(tl.maximum((libdevice.log1p(mu * tl.maximum(g0, 0.0)) / lmu) / 0.5 - 1, -1.0), 3.0)
            g1 = tl.minimum(tl.maximum((libdevice.log1p(mu * tl.maximum(g1, 0.0)) / lmu) / 0.5 - 1, -1.0), 3.0)
            g2 = tl.minimum(tl.maximum((libdevice.log1p(mu * tl.maximum(g2, 0.0)) / lmu) / 0.5 - 1, -1.0), 3.0)
            m0 = ra * a4 + rb * a5 + rc * a6
            m1 = rd * a4 + re * a5 + rf * a6
            m2 = rg * a4 + rh * a5 + ri * a6
            F = tl.where(cc == 0, g0 * v, tl.where(cc == 1, g1 * v, tl.where(cc == 2, g2 * v, tl.where(cc == 3, a3 * v,
                tl.where(cc == 4, m0 * v, tl.where(cc == 5, m1 * v, tl.where(cc == 6, m2 * v, tl.where(cc == 7, a7 * v,
                tl.where(cc == 8, a8 * v, tl.where(cc == 9, a9 * v, tl.where(cc == 10, v, 0.0)))))))))))
            wk = tl.load(w1p + kk * 16 * HID + c16[:, None] * HID + hid[None, :])
            tl.store(rad_out + (3 * kk) * HW + offs, a0 * v, mask=pm)
            tl.store(rad_out + (3 * kk + 1) * HW + offs, a1 * v, mask=pm)
            tl.store(rad_out + (3 * kk + 2) * HW + offs, a2 * v, mask=pm)
            tl.store(v_out + kk * HW + offs, v, mask=pm)
            h = tl.dot(F.to(tl.bfloat16), wk, h)
    tl.store(hout + hid[None, :] * HW + offs, h, mask=pm)


class _FuserWeights:
    """The bf16 window fuser's weights, laid out for the kernels."""

    def __init__(self, fuser):
        c1, c2 = fuser[0], fuser[2]
        n, HID, OUT = WIN_CH * len(WIN_K), c1.out_channels, c2.out_channels
        w1 = c1.weight.detach().view(HID, c1.in_channels).to(torch.bfloat16)
        self.w1p = torch.zeros(6, 16, HID, device=w1.device, dtype=torch.bfloat16)
        for k in range(6):
            self.w1p[k, :WIN_CH] = w1[:, k * WIN_CH:(k + 1) * WIN_CH].t()
        self.w1c = w1[:, n:].t().float().contiguous()           # [1, HID]: the cue's column
        self.b1 = c1.bias.detach().float().contiguous()
        self.w2p = torch.zeros(HID, 16, device=w1.device, dtype=torch.bfloat16)
        self.w2p[:, :OUT] = c2.weight.detach().view(OUT, HID).t().to(torch.bfloat16)
        self.b2p = torch.zeros(16, device=w1.device)
        self.b2p[:OUT] = c2.bias.detach().float()
        self.hid, self.out = HID, OUT


@triton.jit
def _finish_kernel(hin, cue, w1c, b1, w2p, b2p, gx, HW, OFF: tl.constexpr, BLOCK: tl.constexpr, HID: tl.constexpr, OUT: tl.constexpr):
    """Pass 2: the fused slices into gx[OFF:OFF+OUT], bf16(cue) into gx[OFF+OUT]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)[:, None]
    pm = offs < HW
    hid = tl.arange(0, HID)
    c16 = tl.arange(0, 16)
    cc = c16[None, :]
    h = tl.load(hin + hid[None, :] * HW + offs, mask=pm, other=0.0)
    cb = tl.load(cue + offs, mask=pm, other=0.0).to(tl.bfloat16)
    tl.store(gx + (OFF + OUT) * HW + offs, cb, mask=pm)
    h += cb.to(tl.float32) * tl.load(w1c + hid)[None, :]
    h = (h + tl.load(b1 + hid)[None, :]).to(tl.bfloat16).to(tl.float32)
    g = (0.5 * h * (1.0 + libdevice.erf(h * 0.7071067811865476))).to(tl.bfloat16)
    w2 = tl.load(w2p + hid[:, None] * 16 + c16[None, :])
    y = tl.dot(g, w2) + tl.load(b2p + c16)[None, :]
    tl.store(gx + (OFF + cc) * HW + offs, y.to(tl.bfloat16), mask=pm & (cc < OUT))


@triton.jit
def _source_kernel(col, dep, nrm, dif, out, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    for c in tl.static_range(3):
        tl.store(out + c * HW + offs, tl.load(col + c * HW + offs, mask=pm).to(tl.float32), mask=pm)
    tl.store(out + 3 * HW + offs, tl.load(dep + offs, mask=pm).to(tl.float32), mask=pm)
    for c in tl.static_range(3):
        tl.store(out + (4 + c) * HW + offs, tl.load(nrm + c * HW + offs, mask=pm).to(tl.float32), mask=pm)
    for c in tl.static_range(3):
        tl.store(out + (7 + c) * HW + offs, tl.load(dif + c * HW + offs, mask=pm).to(tl.float32) * 2.0 - 1.0, mask=pm)



# ------------------------------------------------------------------------------------------------ frame parameters
_PIN = {'i': 0, 'bufs': None}


def _np64(cam, key):
    t = cam[key]
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    return t.astype(np.float64)


def frame_params(batch, nbrs, device):
    """Per frame: [18] = (clip -> camera-relative world 4x4 | crop offset 2) and [6, 32] = per neighbour (camera-relative position -> its
    clip space 4x4 | camera offset 3 | crop offset 2 | normal rotation 3x3); composed in fp64 on the host, one pinned copy.
    -> (both on the device, bit mask of the neighbours present)."""
    pv = _np64(batch, 'view_proj_mat').reshape(4, 4)
    pos = _np64(batch, 'camera_position').reshape(3)
    co = _np64(batch, 'crop_offset').reshape(2).astype(np.float32)
    Tm = np.eye(4)
    Tm[3, :3] = -pos
    Q = (np.linalg.inv(pv) @ Tm).astype(np.float32).reshape(16)

    def bas(c):
        return np.stack([_np64(c, 'camera_forward').reshape(3), _np64(c, 'camera_left').reshape(3),
                          _np64(c, 'camera_up').reshape(3)]).astype(np.float32)
    bt = bas(batch)
    arr = np.zeros(18 + 6 * 32, np.float32)
    arr[:16] = Q
    arr[16:18] = co
    mask = 0
    Tp = np.eye(4)
    Tp[3, :3] = pos
    for i, k in enumerate(WIN_K):
        nb = nbrs.get(k)
        if nb is None:
            continue
        mask |= 1 << i
        o = 18 + 32 * i
        arr[o:o + 16] = (Tp @ _np64(nb, 'view_proj_mat').reshape(4, 4)).astype(np.float32).reshape(16)
        arr[o + 16:o + 19] = (pos - _np64(nb, 'camera_position').reshape(3)).astype(np.float32)
        arr[o + 19:o + 21] = _np64(nb, 'crop_offset').reshape(2).astype(np.float32)
        arr[o + 21:o + 30] = np.einsum('ij,kj->ik', bt, bas(nb)).astype(np.float32).reshape(9)
    if _PIN['bufs'] is None:
        _PIN['bufs'] = [torch.empty(arr.size, dtype=torch.float32).pin_memory() for _ in range(8)]
    hb = _PIN['bufs'][_PIN['i'] % 8]
    _PIN['i'] += 1
    hb.numpy()[:] = arr
    g = hb.to(device, non_blocking=True)
    return g[:18], g[18:].view(6, 32), mask


# ------------------------------------------------------------------------------------------------ noise-correlation cue


@triton.jit
def _lum(c0, c1, c2, a0, a1, a2):
    r = libdevice.div_rn(tl.maximum(c0, 0.0), tl.maximum(a0, 0.0) + 0.02)
    g = libdevice.div_rn(tl.maximum(c1, 0.0), tl.maximum(a1, 0.0) + 0.02)
    b = libdevice.div_rn(tl.maximum(c2, 0.0), tl.maximum(a2, 0.0) + 0.02)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@triton.jit
def _kmean(c, a, part, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    L = _lum(tl.load(c + offs, mask=pm, other=0.0).to(tl.float32), tl.load(c + HW + offs, mask=pm, other=0.0).to(tl.float32),
             tl.load(c + 2 * HW + offs, mask=pm, other=0.0).to(tl.float32), tl.load(a + offs, mask=pm, other=0.0).to(tl.float32),
             tl.load(a + HW + offs, mask=pm, other=0.0).to(tl.float32), tl.load(a + 2 * HW + offs, mask=pm, other=0.0).to(tl.float32))
    tl.store(part + pid, tl.sum(tl.where(pm, L, 0.0), axis=0))


@triton.jit
def _shift(crop, k):
    dr = (libdevice.rint(tl.load(crop + 0)) - libdevice.rint(tl.load(crop + 2 * k))).to(tl.int32)
    dc = (libdevice.rint(tl.load(crop + 1)) - libdevice.rint(tl.load(crop + 2 * k + 1))).to(tl.int32)
    return dr, dc


@triton.jit
def _ynb(c, a, ii, jj, dr, dc, H, W, HW, pm, m):
    si = ii + dr
    sj = jj + dc
    ok = (si >= 0) & (si < H) & (sj >= 0) & (sj < W) & pm
    q = tl.minimum(tl.maximum(si, 0), H - 1) * W + tl.minimum(tl.maximum(sj, 0), W - 1)
    L = _lum(tl.load(c + q, mask=ok, other=0.0).to(tl.float32), tl.load(c + HW + q, mask=ok, other=0.0).to(tl.float32),
             tl.load(c + 2 * HW + q, mask=ok, other=0.0).to(tl.float32), tl.load(a + q, mask=ok, other=0.0).to(tl.float32),
             tl.load(a + HW + q, mask=ok, other=0.0).to(tl.float32), tl.load(a + 2 * HW + q, mask=ok, other=0.0).to(tl.float32))
    return tl.where(ok, libdevice.log1p(libdevice.div_rn(L, m)), 0.0)


@triton.jit
def _ky(ct, at, cm, am, cp, ap, crop, msum, Y, H, W, HW, HASM: tl.constexpr, HASP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    ii = offs // W
    jj = offs - ii * W
    m = tl.maximum(libdevice.div_rn(tl.load(msum), HW.to(tl.float32)), 1e-6)
    L = _lum(tl.load(ct + offs, mask=pm, other=0.0).to(tl.float32), tl.load(ct + HW + offs, mask=pm, other=0.0).to(tl.float32),
             tl.load(ct + 2 * HW + offs, mask=pm, other=0.0).to(tl.float32), tl.load(at + offs, mask=pm, other=0.0).to(tl.float32),
             tl.load(at + HW + offs, mask=pm, other=0.0).to(tl.float32), tl.load(at + 2 * HW + offs, mask=pm, other=0.0).to(tl.float32))
    tl.store(Y + offs, libdevice.log1p(libdevice.div_rn(L, m)), mask=pm)
    if HASM:
        dr, dc = _shift(crop, 1)
        tl.store(Y + HW + offs, _ynb(cm, am, ii, jj, dr, dc, H, W, HW, pm, m), mask=pm)
    if HASP:
        dr, dc = _shift(crop, 2)
        tl.store(Y + 2 * HW + offs, _ynb(cp, ap, ii, jj, dr, dc, H, W, HW, pm, m), mask=pm)


@triton.jit
def _okat(i, j, dr, dc, H, W):
    """validity of the screen-shifted neighbour at pixel (i, j), 0 outside the image (zero padding of the 3x3 box)."""
    inside = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    return inside & (i + dr >= 0) & (i + dr < H) & (j + dc >= 0) & (j + dc < W)


@triton.jit
def _ek(Yk, ii, jj, yc, dr, dc, H, W, pm):
    s = tl.zeros_like(yc)
    n = tl.zeros_like(yc)
    for t in tl.static_range(9):
        i = ii + (t // 3 - 1)
        j = jj + (t % 3 - 1)
        okq = _okat(i, j, dr, dc, H, W) & pm
        s += tl.load(Yk + i * W + j, mask=okq, other=0.0)
        n += okq.to(tl.float32)
    ok = _okat(ii, jj, dr, dc, H, W)
    e = (yc - libdevice.div_rn(libdevice.div_rn(s, 9.0), tl.maximum(libdevice.div_rn(n, 9.0), 1e-6))) * ok.to(tl.float32)
    return e, ok.to(tl.float32)


@triton.jit
def _kp(Y, vo, crop, P, H, W, HW, HASM: tl.constexpr, HASP: tl.constexpr, IM: tl.constexpr, IP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    ii = offs // W
    jj = offs - ii * W
    yt = tl.load(Y + offs, mask=pm, other=0.0)
    s = tl.zeros_like(yt)
    n = tl.zeros_like(yt)
    for t in tl.static_range(9):
        i = ii + (t // 3 - 1)
        j = jj + (t % 3 - 1)
        okq = (i >= 0) & (i < H) & (j >= 0) & (j < W) & pm
        s += tl.load(Y + i * W + j, mask=okq, other=0.0)
        n += okq.to(tl.float32)
    et = yt - libdevice.div_rn(libdevice.div_rn(s, 9.0), tl.maximum(libdevice.div_rn(n, 9.0), 1e-6))
    p0 = tl.zeros_like(yt); p1 = tl.zeros_like(yt); p2 = tl.zeros_like(yt); p3 = tl.zeros_like(yt)
    if HASM:
        dr, dc = _shift(crop, 1)
        e, ok = _ek(Y + HW, ii, jj, tl.load(Y + HW + offs, mask=pm, other=0.0), dr, dc, H, W, pm)
        u = tl.load(vo + IM * HW + offs, mask=pm, other=0.0) * ok
        p0 += u * et * e; p1 += u * et * et; p2 += u * e * e; p3 += u
    if HASP:
        dr, dc = _shift(crop, 2)
        e, ok = _ek(Y + 2 * HW, ii, jj, tl.load(Y + 2 * HW + offs, mask=pm, other=0.0), dr, dc, H, W, pm)
        u = tl.load(vo + IP * HW + offs, mask=pm, other=0.0) * ok
        p0 += u * et * e; p1 += u * et * et; p2 += u * e * e; p3 += u
    tl.store(P + offs, p0, mask=pm); tl.store(P + HW + offs, p1, mask=pm)
    tl.store(P + 2 * HW + offs, p2, mask=pm); tl.store(P + 3 * HW + offs, p3, mask=pm)


@triton.jit
def _kh(P, Q, H, W, HW, R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    ii = offs // W
    jj = offs - ii * W
    for c in tl.static_range(4):
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for d in tl.static_range(2 * R + 1):
            j = jj + (d - R)
            acc += tl.load(P + c * HW + ii * W + j, mask=pm & (j >= 0) & (j < W), other=0.0)
        tl.store(Q + c * HW + offs, acc, mask=pm)


@triton.jit
def _kv(Q, out, H, W, HW, R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pm = offs < HW
    ii = offs // W
    jj = offs - ii * W
    a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32)
    a2 = tl.zeros([BLOCK], dtype=tl.float32); a3 = tl.zeros([BLOCK], dtype=tl.float32)
    for d in tl.static_range(2 * R + 1):
        i = ii + (d - R)
        mk = pm & (i >= 0) & (i < H)
        q = i * W + jj
        a0 += tl.load(Q + q, mask=mk, other=0.0); a1 += tl.load(Q + HW + q, mask=mk, other=0.0)
        a2 += tl.load(Q + 2 * HW + q, mask=mk, other=0.0); a3 += tl.load(Q + 3 * HW + q, mask=mk, other=0.0)
    nn: tl.constexpr = (2 * R + 1) * (2 * R + 1)
    a0 = libdevice.div_rn(a0, nn * 1.0); a1 = libdevice.div_rn(a1, nn * 1.0); a2 = libdevice.div_rn(a2, nn * 1.0); a3 = libdevice.div_rn(a3, nn * 1.0)
    rho = libdevice.div_rn(a0, tl.sqrt_rn(a1 * a2 + 1e-12))
    r = tl.minimum(tl.maximum(rho, -1.0), 1.0) * (a3 > 0.5).to(tl.float32)
    tl.store(out + offs, r, mask=pm)


_BUF = {}


def _flat(t, h, w):
    t = t.squeeze(-1) if t.dim() == 5 else t
    assert t.shape[-2:] == (h, w) and t.shape[0] == 1, (t.shape, h, w)
    return t.contiguous()


def cue(batch, nbrs, valid, rad_lin, crops, block=1024, num_warps=4):
    """deyes.noisecorr.cue.  valid [1,6,1,H,W]: the window validity (WIN_K order); crops [3,2]: crop offsets of frames t, t-1, t+1."""
    _, _, H, W = rad_lin.shape
    HW, dev = H * W, rad_lin.device
    if (H, W) not in _BUF:
        _BUF[H, W] = (torch.empty(triton.cdiv(HW, block), device=dev, dtype=torch.float32),
                      *(torch.empty(c, H, W, device=dev, dtype=torch.float32) for c in (3, 4, 4)))
    part, Y, P, Q = _BUF[H, W]
    out = torch.empty(1, 1, H, W, device=dev, dtype=torch.float32)
    hm, hp = -1 in nbrs, 1 in nbrs
    if not (hm or hp):
        return out.zero_()
    ct, at = _flat(rad_lin, H, W), _flat(batch['diffuse'], H, W)
    cm, am = (_flat(nbrs[-1][k], H, W) for k in ('color', 'diffuse')) if hm else (ct, at)
    cp, ap = (_flat(nbrs[1][k], H, W) for k in ('color', 'diffuse')) if hp else (ct, at)
    grid = (triton.cdiv(HW, block),)
    _kmean[grid](ct, at, part, HW, BLOCK=block, num_warps=num_warps)
    msum = part.sum()
    _ky[grid](ct, at, cm, am, cp, ap, crops, msum, Y, H, W, HW, HASM=hm, HASP=hp, BLOCK=block, num_warps=num_warps)
    _kp[grid](Y, valid, crops, P, H, W, HW, HASM=hm, HASP=hp, IM=2, IP=3, BLOCK=block, num_warps=num_warps)
    _kh[grid](P, Q, H, W, HW, R=3, BLOCK=block, num_warps=num_warps)
    _kv[grid](Q, out, H, W, HW, R=3, BLOCK=block, num_warps=num_warps)
    return out


def frame_src(batch):
    """A frame's packed window source [rgb | depth | normal | 2 * albedo - 1], [1,10,H,W] fp32.  batch: device tensors, fp32."""
    ts = [_flat(batch[k], *batch['color'].shape[2:4]) for k in ('color', 'depth', 'normal', 'diffuse')]
    H, W = ts[0].shape[-2:]
    out = torch.empty(1, 10, H, W, device=ts[0].device, dtype=torch.float32)
    _source_kernel[(triton.cdiv(H * W, 1024),)](*ts, out, H * W, BLOCK=1024, num_warps=4)
    return out


class WindowBranch:
    """fuser: the model's window fuser in bf16."""

    def __init__(self, fuser, mu):
        self.fuser, self.w, self.mu = fuser, _FuserWeights(fuser), float(mu)
        self.lmu = float(torch.log1p(torch.tensor(self.mu, dtype=torch.float32)).item())
        self._src, self._h, self._cold = {}, {}, {}

    def _sources(self, frames):
        """Each frame is packed once, when it first enters the window."""
        live = {}
        for f in frames:
            ent = self._src.get(id(f['color']))
            live[id(f['color'])] = ent if ent is not None and ent[0] is f['color'] else (f['color'], frame_src(f))
        self._src = live
        return [live[id(f['color'])][1] for f in frames]

    def cold(self, geo):
        """No neighbours: the fuser's response to an all-zero window, and a zero cue."""
        b, _, h, w = geo.shape
        if (h, w) not in self._cold:
            z = torch.zeros(b, self.fuser[0].in_channels, h, w, device=geo.device, dtype=torch.bfloat16)
            self._cold[h, w] = torch.cat([self.fuser(z).float(), geo.new_zeros(b, 1, h, w)], 1)
        return torch.cat([geo, self._cold[h, w]], 1), None

    def __call__(self, batch, rad_lin, geo, nbrs, host, block=128, num_warps=4):
        """geo [1,9,H,W]: deyes.temporal.geometry_slices; nbrs: {k: device frame}; host: (frame, {k: frame}) whose camera data are read on
        the CPU.  -> (geo | fused 8 | cue 1, bf16), (neighbour radiance x validity [1,6,3,H,W], validity [1,6,1,H,W])."""
        if not nbrs:
            return self.cold(geo)
        fz, dev = self.w, rad_lin.device
        _, n0, H, W = geo.shape
        HW = H * W
        Q, prm, mask = frame_params(*(host or (batch, nbrs)), dev)
        srcs = self._sources([batch, *nbrs.values()])
        src_t, srcs = srcs[0], dict(zip(nbrs, srcs[1:]))
        mean = rad_lin.float().mean(dim=(1, 2, 3), keepdim=True) + 1e-8
        if (H, W) not in self._h:
            self._h[H, W] = torch.empty(fz.hid, H, W, device=dev, dtype=torch.float32)
        h = self._h[H, W]
        gx = torch.empty(1, n0 + fz.out + 1, H, W, device=dev, dtype=torch.bfloat16)
        gx[:, :n0].copy_(geo)
        alloc = torch.empty if mask == 63 else torch.zeros       # absent neighbours stay zero
        nb_rad = alloc(1, 6, 3, H, W, device=dev, dtype=torch.float32)
        nb_v = alloc(1, 6, 1, H, W, device=dev, dtype=torch.float32)
        grid = (triton.cdiv(HW, block),)
        hf, wf = (float(v) for v in T.RENDER_HW)
        _window_kernel[grid](src_t, *(srcs.get(k, src_t) for k in WIN_K), prm, Q, mean.reshape(1), fz.w1p, nb_rad, nb_v, h, H, W, HW, self.lmu, self.mu,
                             TOL, NDOT, NBMASK=mask, BLOCK=block, HID=fz.hid, HF=hf, WF=wf, num_warps=num_warps)
        crops = torch.stack([Q[16:18], prm[2, 19:21], prm[3, 19:21]])
        c = cue(batch, nbrs, nb_v, rad_lin, crops)
        _finish_kernel[grid](h, c, fz.w1c, fz.b1, fz.w2p, fz.b2p, gx, HW, OFF=n0, BLOCK=block, HID=fz.hid, OUT=fz.out, num_warps=num_warps)
        return gx, (nb_rad, nb_v)
