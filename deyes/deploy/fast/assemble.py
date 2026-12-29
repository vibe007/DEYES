"""Network input assembly (deyes.buffers.assemble + validity, sample-count and geometry / window planes) as one Triton kernel that writes
x [1,C,H,W] in bf16.  Same rounding points as the torch form (IEEE divisions, libdevice log1p); only the summation order of the frame
mean differs."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from deyes.buffers import spp_plane_value


@triton.jit
def _tonemap(v, mean, MU: tl.constexpr, LMU: tl.constexpr):
    y = tl.math.div_rn(libdevice.log1p(MU * tl.maximum(tl.math.div_rn(v, mean), 0.0)), LMU)
    return tl.minimum(tl.maximum(tl.math.div_rn(y, 0.5) - 1.0, -1.0), 3.0)


@triton.jit
def _assemble_kernel(rad, prev, dep, nrm, dif, val, geo, out, sums, N, fac_j, fac_r, keep, spp_v,
                     NP: tl.constexpr, NG: tl.constexpr, MU: tl.constexpr, LMU: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    odt = out.dtype.element_ty
    s_r = tl.load(sums + 1)
    mj = (tl.load(sums + 0) + s_r) * fac_j + 1e-8        # joint mean of the frame and its history
    mr = s_r * fac_r + 1e-8
    for c in tl.static_range(3):
        r = tl.load(rad + c * N + offs, mask=m, other=0.0).to(tl.float32)
        y = _tonemap(r, mj, MU, LMU) * keep + _tonemap(r, mr, MU, LMU) * (1.0 - keep)
        tl.store(out + c * N + offs, y.to(odt), mask=m)
    tl.store(out + 3 * N + offs, tl.load(dep + offs, mask=m, other=0.0).to(tl.float32).to(odt), mask=m)
    for c in tl.static_range(3):
        q = tl.load(nrm + c * N + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out + (4 + c) * N + offs, q.to(odt), mask=m)
    for c in tl.static_range(3):
        q = tl.load(dif + c * N + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out + (7 + c) * N + offs, (q * 2.0 - 1.0).to(odt), mask=m)
    for c in tl.static_range(NP):
        q = tl.load(prev + c * N + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out + (10 + c) * N + offs, (_tonemap(q, mj, MU, LMU) * keep).to(odt), mask=m)
    tl.store(out + (10 + NP) * N + offs, tl.load(val + offs, mask=m, other=0.0).to(odt), mask=m)
    tl.store(out + (11 + NP) * N + offs, tl.zeros([BLOCK], tl.float32).to(odt) + spp_v.to(odt), mask=m)
    for c in tl.static_range(NG):
        q = tl.load(geo + c * N + offs, mask=m, other=0.0)
        tl.store(out + (12 + NP + c) * N + offs, q.to(odt), mask=m)


def _f32(v):
    return float(torch.tensor(v, dtype=torch.float32).item())


_SPP = {}


def _spp(spp, cap, k_max):
    key = (float(spp), cap, k_max)
    if key not in _SPP:
        _SPP[key] = float(spp_plane_value(torch.tensor(key[0]), cap, k_max).to(torch.bfloat16))
    return _SPP[key]


def assemble(batch, rad_lin, prev_color, keep, valid, spp, geo, cfg):
    """batch: device tensors; prev_color [1,6,H,W] = accumulated | previous colour; keep: 1.0 with history, else 0.0; valid [1,1,H,W];
    geo [1,G,H,W]: geometry (and window) slices."""
    H, W = rad_lin.shape[-2:]
    N, NP, NG = H * W, prev_color.shape[1], geo.shape[1]
    out = torch.empty(1, 12 + NP + NG, H, W, device=rad_lin.device, dtype=torch.bfloat16)

    def c(t):
        return (t.squeeze(-1) if t.dim() == 5 else t).contiguous()
    rad, prev = c(rad_lin), c(prev_color.float())
    sums = torch.stack([prev.sum(), rad.sum()])
    mu = float(cfg['mu'])
    _assemble_kernel[(triton.cdiv(N, 1024),)](
        rad, prev, c(batch['depth']), c(batch['normal']), c(batch['diffuse']), c(valid), c(geo), out, sums, N, _f32(1.0 / ((NP + 3) * N)),
        _f32(1.0 / (3 * N)), float(keep), _spp(spp, cfg['spp_cap'], cfg['spp_plane_max_train']), NP=NP, NG=NG, MU=mu,
        LMU=float(torch.log1p(torch.tensor(mu, dtype=torch.float32)).item()), BLOCK=1024, num_warps=4)
    return out
