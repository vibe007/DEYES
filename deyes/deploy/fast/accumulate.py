"""The input accumulator with its geometry test (deyes.temporal.accumulate) as one Triton kernel.

Per pixel (fp32): bilinear warp of the previous state [accumulated colour 3 | second moment 1 | AOVs 7], in-frame coverage, the 4-tap
geometric test (depth against prev_depth, normals rotated into the current camera), and the blend A_t = w warp(A) + (1 - w) colour."""
import torch
import triton
import triton.language as tl


@triton.jit
def _accumulate_kernel(st, mot, sig, aov, pdep, par, o_state, o_pw, o_mg, H, W, alpha, tol, ndot, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    N = H * W
    msk = offs < N
    # backproject_pixel_centers: row = i + motion[0] + (crop - prev_crop)[0], col = j + motion[1] + (...)[1]; grid_sample's unnormalised
    # coordinate for align_corners=False is exactly that col / row
    ii = offs // W; jj = offs % W
    # par (device, no host sync): [crop_y, crop_x, prev_crop_y, prev_crop_x, rot 3x3 row-major]
    coffy = tl.load(par + 0); coffx = tl.load(par + 1); poffy = tl.load(par + 2); poffx = tl.load(par + 3)
    r00 = tl.load(par + 4); r01 = tl.load(par + 5); r02 = tl.load(par + 6)
    r10 = tl.load(par + 7); r11 = tl.load(par + 8); r12 = tl.load(par + 9)
    r20 = tl.load(par + 10); r21 = tl.load(par + 11); r22 = tl.load(par + 12)
    # same fp32 op order as backproject_pixel_centers(as_grid) followed by grid_sample's unnormalise (bit-faithful coordinates)
    colp = jj.to(tl.float32) + tl.load(mot + N + offs, mask=msk, other=0.0) - poffx + coffx
    rowp = ii.to(tl.float32) + tl.load(mot + offs, mask=msk, other=0.0) - poffy + coffy
    Wf = W.to(tl.float32); Hf = H.to(tl.float32)
    gx = tl.math.div_rn(colp + 0.5, Wf) * 2.0 - 1.0          # IEEE division (Triton's default fp32 '/' is approximate)
    gy = tl.math.div_rn(rowp + 0.5, Hf) * 2.0 - 1.0
    px = ((gx + 1.0) * Wf - 1.0) * 0.5
    py = ((gy + 1.0) * Hf - 1.0) * 0.5
    x0f = tl.floor(px); y0f = tl.floor(py)
    wx1 = px - x0f; wy1 = py - y0f
    wx0 = 1.0 - wx1; wy0 = 1.0 - wy1
    x0 = x0f.to(tl.int32); y0 = y0f.to(tl.int32)
    # current-frame quantities
    s0 = tl.load(sig + offs, mask=msk, other=0.0); s1 = tl.load(sig + N + offs, mask=msk, other=0.0); s2 = tl.load(sig + 2 * N + offs, mask=msk, other=0.0)
    lum = (s0 + s1 + s2) * 0.3333333432674408    # torch mean: sum * float32(1/3)
    dc = tl.load(aov + offs, mask=msk, other=0.0)
    n0 = tl.load(aov + N + offs, mask=msk, other=0.0); n1 = tl.load(aov + 2 * N + offs, mask=msk, other=0.0); n2 = tl.load(aov + 3 * N + offs, mask=msk, other=0.0)
    nn = tl.maximum(tl.sqrt(n0 * n0 + n1 * n1 + n2 * n2), 1e-6)
    c0 = n0 / nn; c1 = n1 / nn; c2 = n2 / nn
    nc0 = (tl.abs(n0) + tl.abs(n1) + tl.abs(n2)) < 1e-6
    ed = tl.load(pdep + offs, mask=msk, other=0.0)
    exp_d = 1.0 / tl.maximum(tl.exp(ed) - 1.0, 1e-8)
    cov = tl.zeros([BLOCK], tl.float32); ok = tl.zeros([BLOCK], tl.float32)
    a0 = tl.zeros([BLOCK], tl.float32); a1 = tl.zeros([BLOCK], tl.float32); a2 = tl.zeros([BLOCK], tl.float32); am = tl.zeros([BLOCK], tl.float32)
    p0 = tl.zeros([BLOCK], tl.float32); p1 = tl.zeros([BLOCK], tl.float32); p2 = tl.zeros([BLOCK], tl.float32); p3 = tl.zeros([BLOCK], tl.float32)
    p4 = tl.zeros([BLOCK], tl.float32); p5 = tl.zeros([BLOCK], tl.float32); p6 = tl.zeros([BLOCK], tl.float32)
    for t in tl.static_range(4):
        dx = t % 2; dy = t // 2
        xi = x0 + dx; yi = y0 + dy
        wt = (wx1 if dx == 1 else wx0) * (wy1 if dy == 1 else wy0)
        inb = msk & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        q = yi * W + xi
        v0 = tl.load(st + q, mask=inb, other=0.0); v1 = tl.load(st + N + q, mask=inb, other=0.0); v2 = tl.load(st + 2 * N + q, mask=inb, other=0.0)
        v3 = tl.load(st + 3 * N + q, mask=inb, other=0.0)
        d4 = tl.load(st + 4 * N + q, mask=inb, other=0.0)
        e5 = tl.load(st + 5 * N + q, mask=inb, other=0.0); e6 = tl.load(st + 6 * N + q, mask=inb, other=0.0); e7 = tl.load(st + 7 * N + q, mask=inb, other=0.0)
        f8 = tl.load(st + 8 * N + q, mask=inb, other=0.0); f9 = tl.load(st + 9 * N + q, mask=inb, other=0.0); f10 = tl.load(st + 10 * N + q, mask=inb, other=0.0)
        wv = tl.where(inb, wt, 0.0)
        cov += wv
        a0 += wv * v0; a1 += wv * v1; a2 += wv * v2; am += wv * v3
        p0 += wv * d4; p1 += wv * e5; p2 += wv * e6; p3 += wv * e7; p4 += wv * f8; p5 += wv * f9; p6 += wv * f10
        # geometric test at this tap (nearest read = the tap's own value)
        rel = tl.abs(1.0 / tl.maximum(tl.exp(d4) - 1.0, 1e-8) - exp_d) / tl.maximum(exp_d, 1e-6)
        dok = (rel < tol) | ((dc < 1e-6) & (d4 < 1e-6))
        m0 = r00 * e5 + r01 * e6 + r02 * e7; m1 = r10 * e5 + r11 * e6 + r12 * e7; m2_ = r20 * e5 + r21 * e6 + r22 * e7
        mn = tl.maximum(tl.sqrt(m0 * m0 + m1 * m1 + m2_ * m2_), 1e-6)
        dot = (m0 * c0 + m1 * c1 + m2_ * c2) / mn
        nok = (dot > ndot) | nc0
        ok = tl.maximum(ok, tl.where(dok & nok & inb, 1.0, 0.0))
    cov = tl.minimum(tl.maximum(cov, 0.0), 1.0)
    mg = cov * ok
    wgt = alpha * mg
    f0 = wgt * a0 + (1.0 - wgt) * s0; f1 = wgt * a1 + (1.0 - wgt) * s1; f2 = wgt * a2 + (1.0 - wgt) * s2
    m2v = wgt * am + (1.0 - wgt) * lum * lum
    tl.store(o_state + offs, f0, mask=msk); tl.store(o_state + N + offs, f1, mask=msk); tl.store(o_state + 2 * N + offs, f2, mask=msk)
    tl.store(o_state + 3 * N + offs, m2v, mask=msk)
    tl.store(o_state + 4 * N + offs, dc, mask=msk)
    tl.store(o_state + 5 * N + offs, n0, mask=msk); tl.store(o_state + 6 * N + offs, n1, mask=msk); tl.store(o_state + 7 * N + offs, n2, mask=msk)
    da = tl.load(aov + 4 * N + offs, mask=msk, other=0.0); db = tl.load(aov + 5 * N + offs, mask=msk, other=0.0); dd = tl.load(aov + 6 * N + offs, mask=msk, other=0.0)
    tl.store(o_state + 8 * N + offs, da, mask=msk); tl.store(o_state + 9 * N + offs, db, mask=msk); tl.store(o_state + 10 * N + offs, dd, mask=msk)
    tl.store(o_pw + offs, p0, mask=msk); tl.store(o_pw + N + offs, p1, mask=msk); tl.store(o_pw + 2 * N + offs, p2, mask=msk); tl.store(o_pw + 3 * N + offs, p3, mask=msk)
    tl.store(o_pw + 4 * N + offs, p4, mask=msk); tl.store(o_pw + 5 * N + offs, p5, mask=msk); tl.store(o_pw + 6 * N + offs, p6, mask=msk)
    tl.store(o_mg + offs, mg, mask=msk)


@triton.jit
def _first_frame_kernel(sig, aov, o_state, o_pw, o_mg, N, BLOCK: tl.constexpr):
    """No history: state = [colour | luma^2 | AOVs]; previous AOVs and validity = 0."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < N
    r = tl.load(sig + offs, mask=msk, other=0.0); g = tl.load(sig + N + offs, mask=msk, other=0.0); b = tl.load(sig + 2 * N + offs, mask=msk, other=0.0)
    lum = (r + g + b) * 0.3333333432674408        # mean over channels
    tl.store(o_state + offs, r, mask=msk); tl.store(o_state + N + offs, g, mask=msk); tl.store(o_state + 2 * N + offs, b, mask=msk)
    tl.store(o_state + 3 * N + offs, lum * lum, mask=msk)
    z = tl.zeros([BLOCK], tl.float32)
    for c in tl.static_range(7):
        tl.store(o_state + (4 + c) * N + offs, tl.load(aov + c * N + offs, mask=msk, other=0.0), mask=msk)
        tl.store(o_pw + c * N + offs, z, mask=msk)
    tl.store(o_mg + offs, z, mask=msk)


def _f(t):
    t = t.squeeze(-1) if t.dim() == 5 else t
    return t if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()


def accumulate(state, batch, rad_lin, aov, alpha, tol, ndot):
    """batch: device tensors, with prev_depth unless state is None.
    -> (accumulated colour [1,3,H,W], validity [1,1,H,W], new state [1,11,H,W], warped previous AOVs [1,7,H,W])."""
    h, w = rad_lin.shape[-2:]
    n, dev = h * w, rad_lin.device
    sig, av = _f(rad_lin), _f(aov)
    ns, pw, mg = [torch.empty(1, c, h, w, device=dev) for c in (11, 7, 1)]
    if state is None:
        _first_frame_kernel[(triton.cdiv(n, 1024),)](sig, av, ns, pw, mg, n, BLOCK=1024, num_warps=4)
        return rad_lin, mg, ns, pw

    def dv(c, k):
        return torch.as_tensor(c[k]).to(dev, non_blocking=True).float().reshape(-1)

    def basis(c):
        return torch.stack([dv(c, 'camera_forward'), dv(c, 'camera_left'), dv(c, 'camera_up')], 0)
    prev = batch['prev_camera']
    par = torch.cat([dv(batch, 'crop_offset'), dv(prev, 'crop_offset'), (basis(batch) @ basis(prev).T).reshape(9)])
    _accumulate_kernel[(triton.cdiv(n, 256),)](_f(state), _f(batch['motion']), sig, av, _f(batch['prev_depth']), par, ns, pw, mg, h, w,
                                               float(alpha), float(tol), float(ndot), BLOCK=256, num_warps=4)
    return ns[:, :3], mg, ns, pw
