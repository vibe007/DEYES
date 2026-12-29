"""The +-3 frame window of DEYES-default: neighbouring frames reprojected through world space into the current frame.

All projections are camera-relative, so fp32 is enough for any scene size."""
import torch
import torch.nn.functional as F

from . import temporal as T

WIN_K = (-3, -2, -1, 1, 2, 3)
WIN_CH = 11                     # tonemapped colour 3 | log-depth 1 | normal 3 | 2 * albedo - 1 3 | validity 1
WIN_OUT = 8                     # fuser output channels
TOL, NDOT = 0.05, 0.8           # relative distance and normal agreement of a valid tap


def translate(c, sign):
    b = c.shape[0]
    m = torch.eye(4, dtype=c.dtype, device=c.device).expand(b, 4, 4).clone()
    m[:, 3, :3] = sign * c
    return m


def frame_source(f, device):
    """[B,10,H,W] = colour 3 | AOVs 7."""
    return torch.cat([T.buf(f, 'color', device), T.aov_planes(f, device)], 1)


def neighbour_params(pos, nb, device, b):
    """(current camera-relative position -> neighbour clip space, camera offset, crop offset), composed in fp64."""
    m = (translate(pos, 1.0) @ T.cam(nb, 'view_proj_mat', pos.device, b, torch.float64)).float().to(device)
    return m, (pos - T.cam(nb, 'camera_position', pos.device, b, torch.float64)).float().to(device), T.cam(nb, 'crop_offset', device, b)


def camera_relative_points(batch, device, h, w):
    """World points of the current frame relative to its camera [B,3,H,W], and the camera position (fp64)."""
    b = batch['color'].shape[0]
    pos = T.cam(batch, 'camera_position', T.fp64_device(device), b, torch.float64)
    co = T.cam(batch, 'crop_offset', device, b)
    hf, wf = T.RENDER_HW
    ii = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1) + co[:, 0].view(b, 1, 1) + 0.5
    jj = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w) + co[:, 1].view(b, 1, 1) + 0.5
    xn = ((jj - wf / 2) / (wf / 2)).expand(b, h, w)
    yn = (-(ii - hf / 2) / (hf / 2)).expand(b, h, w)
    inv = torch.linalg.inv(T.cam(batch, 'view_proj_mat', pos.device, b, torch.float64))
    q = (inv @ translate(pos, -1.0)).float().to(device).view(b, 4, 4, 1, 1, 1)
    wh = [xn[:, None] * q[:, 0, j] + yn[:, None] * q[:, 1, j] + (0.5 * q[:, 2, j] + q[:, 3, j]) for j in range(4)]
    d = torch.cat(wh[:3], 1) / wh[3]
    return T.dist_of_logdepth(T.buf(batch, 'depth', device)) * F.normalize(d, dim=1), pos


def _project(X, params, hf, wf):
    """-> continuous source index (px, py) [B,h,w] in the neighbour's crop and the distance to its camera [B,1,h,w]."""
    b = X.shape[0]
    M, c, co = params
    M = M.view(b, 4, 4, 1, 1, 1)
    clip = [X[:, 0:1] * M[:, 0, j] + X[:, 1:2] * M[:, 1, j] + X[:, 2:3] * M[:, 2, j] + M[:, 3, j] for j in range(4)]
    ww = clip[3]
    ww = torch.where(ww.abs() < 1e-12, torch.full_like(ww, 1e-12), ww)
    col = clip[0] / ww * (wf / 2) + wf / 2 - co[:, 1].view(b, 1, 1, 1)
    row = -(clip[1] / ww) * (hf / 2) + hf / 2 - co[:, 0].view(b, 1, 1, 1)
    return col[:, 0] - 0.5, row[:, 0] - 0.5, (X + c.view(b, 3, 1, 1)).norm(dim=1, keepdim=True)


def _rotate(rot, n):
    r = rot.view(rot.shape[0], 3, 3, 1, 1, 1)
    return [r[:, i, 0] * n[:, 0:1] + r[:, i, 1] * n[:, 1:2] + r[:, i, 2] * n[:, 2:3] for i in range(3)]


def _sample(aov, src, px, py, exp_d, rot, present):
    """Bilinear lookup of src [B,10,H,W] -> (values, validity = coverage x any tap agrees in depth and normal)."""
    b, C, H, W = src.shape
    h, w = aov.shape[-2:]
    dc, nc = aov[:, 0:1], aov[:, 1:4]
    ncn = F.normalize(nc, dim=1, eps=1e-06)
    nc0 = nc.abs().sum(1, keepdim=True) < 1e-06
    x0f, y0f = px.floor(), py.floor()
    fx, fy = px - x0f, py - y0f
    x0, y0 = x0f.long(), y0f.long()
    flat = src.reshape(b, C, H * W)
    s = cov = 0.0
    ok = torch.zeros_like(dc)
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            inb = ((xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)).unsqueeze(1)
            idx = (yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1)).view(b, 1, h * w)
            val = torch.gather(flat, 2, idx.expand(b, C, h * w)).view(b, C, h, w) * inb
            wt = ((fx if dx else 1 - fx) * (fy if dy else 1 - fy)).unsqueeze(1) * inb
            s = s + wt * val
            cov = cov + wt
            dn = val[:, 3:4]
            dok = ((T.dist_of_logdepth(dn) - exp_d).abs() / exp_d.clamp_min(1e-06) < TOL) | (dc < 1e-06) & (dn < 1e-06)
            nr = _rotate(rot, val[:, 4:7])
            nrn = torch.sqrt(nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]).clamp_min(1e-06)
            nok = (nr[0] / nrn * ncn[:, 0:1] + nr[1] / nrn * ncn[:, 1:2] + nr[2] / nrn * ncn[:, 2:3] > NDOT) | nc0
            if present is not None:
                dok = dok | (present[:, 0] < 0.5).view(-1, 1, 1, 1)
                nok = nok | (present[:, 1] < 0.5).view(-1, 1, 1, 1)
            ok = torch.maximum(ok, (dok & nok).float() * inb)
    return s, cov.clamp(0, 1) * ok


def _slices(X, aov, mean, params, rots, srcs, present, mu, hw):
    b, _, h, w = aov.shape
    out, nb_rad, nb_v = [], [], []
    for p, rot, src in zip(params, rots, srcs):
        if src is None:
            out.append(aov.new_zeros(b, WIN_CH, h, w))
            nb_rad.append(aov.new_zeros(b, 3, h, w))
            nb_v.append(aov.new_zeros(b, 1, h, w))
            continue
        px, py, exp_d = _project(X, p, *hw)
        s, v = _sample(aov, src, px, py, exp_d, rot, present)
        x = s[:, 0:3] / mean
        rgb = torch.log1p(mu * x.clamp_min(0)) / torch.log1p(torch.tensor(mu, device=x.device, dtype=x.dtype))
        rgb = (rgb / 0.5 - 1).clamp(-1, 3)
        sl = torch.cat([rgb, s[:, 3:4], torch.cat(_rotate(rot, s[:, 4:7]), 1), s[:, 7:10]], 1) * v
        if present is not None:
            pp = present
            sl = sl * torch.cat([torch.ones_like(pp[:, :1]).expand(-1, 3), pp[:, 0:1], pp[:, 1:2].expand(-1, 3), pp[:, 2:3].expand(-1, 3)], 1)[..., None, None]
        out.append(torch.cat([sl, v], 1))
        nb_rad.append(s[:, 0:3] * v)
        nb_v.append(v)
    return torch.cat(out, 1), torch.stack(nb_rad, 1), torch.stack(nb_v, 1)


_COMPILED = {}


@T.no_autocast
def window_slices(batch, nbrs, device, rad_lin, mu, present=None, compiled=False):
    """nbrs: {k: frame t+k} -> (slices [B,66,H,W], neighbour radiance x validity [B,6,3,H,W], validity [B,6,1,H,W]).
    Missing neighbours give zeros; without any neighbour the last two are None."""
    b, _, h, w = rad_lin.shape
    if not nbrs or all(nbrs.get(k) is None for k in WIN_K):
        return torch.zeros(b, WIN_CH * len(WIN_K), h, w, device=rad_lin.device), None, None
    X, pos = camera_relative_points(batch, device, h, w)
    mean = rad_lin.float().mean(dim=(1, 2, 3), keepdim=True) + 1e-08
    here = T.basis(batch, device, b)
    params, rots, srcs = [], [], []
    for k in WIN_K:
        nb = nbrs.get(k)
        params.append(None if nb is None else neighbour_params(pos, nb, device, b))
        rots.append(None if nb is None else torch.einsum('bij,bkj->bik', here, T.basis(nb, device, b)))
        srcs.append(None if nb is None else frame_source(nb, device))
    hw = tuple(T.RENDER_HW)
    fn = _slices_fn(mu, hw)
    if compiled:
        key = (tuple(s is None for s in srcs), mu, hw)
        if key not in _COMPILED:
            _COMPILED[key] = torch.compile(fn, dynamic=False)
        fn = _COMPILED[key]
    return fn(X, T.aov_planes(batch, device), mean, tuple(params), tuple(rots), tuple(srcs), present)


def _slices_fn(mu, hw):
    def fn(X, aov, mean, params, rots, srcs, present):
        return _slices(X, aov, mean, params, rots, srcs, present, mu, hw)
    return fn
