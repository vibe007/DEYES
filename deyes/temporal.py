"""Recurrent state: motion reprojection, the geometry-checked accumulator of the noisy input, and the extra input slices."""
import functools

import torch
import torch.nn.functional as F

from .projective import backproject_pixel_centers

AOV_CH = 7                      # log-depth 1 | normal 3 | 2 * albedo - 1 3
BASE_CH = 10 + 3 + 1 + 3 + 1    # tonemapped colour + AOVs 10 | accumulated colour 3 | its validity 1 | previous colour 3 | sample count 1
RENDER_HW = (1080, 1920)        # full rendering size (H, W); Noisebase crops are cut out of it


def set_render_size(hw):
    """Full rendering size of the frames; needed wherever pixels are projected with the camera matrices."""
    global RENDER_HW
    RENDER_HW = tuple(hw)


def no_autocast(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        with torch.autocast('cuda', enabled=False), torch.autocast('cpu', enabled=False):
            return fn(*a, **k)
    return w


# ---------------------------------------------------------------------------------------------------- frame access
def buf(batch, key, device):
    t = upload(batch[key], device)
    return (t.squeeze(-1) if t.dim() == 5 else t).float()


def aov_planes(batch, device):
    return torch.cat([buf(batch, 'depth', device), buf(batch, 'normal', device), buf(batch, 'diffuse', device) * 2 - 1], dim=1)


def cam(camera, key, device, b, dtype=torch.float32):
    t = upload(torch.as_tensor(camera[key]), device).to(dtype)
    if key == 'view_proj_mat':
        t = t.reshape(-1, 4, 4)
        return t.expand(b, 4, 4) if t.shape[0] == 1 else t
    t = t.reshape(-1, 2 if key == 'crop_offset' else 3)
    return t.expand(b, t.shape[1]) if t.shape[0] == 1 else t


def is_mps(device):
    return torch.device(device).type == 'mps'


def upload(t, device):
    """Asynchronous on CUDA only: on MPS, non_blocking copies of CPU tensors corrupt frames."""
    return t.to(device, non_blocking=not is_mps(device))


def clamp_eps(x, eps):
    """x.clamp_min(eps) for tiny eps.  On MPS (torch 2.9.1), clamp_min(1e-8) after clamp_min(0) on the same shape clamps to 0;
    a tensor bound is not affected."""
    return x.clamp(min=x.new_tensor(eps)) if is_mps(x.device) else x.clamp_min(eps)


def fp64_device(device):
    """Where to do the fp64 camera-matrix math: MPS has no fp64."""
    return torch.device('cpu') if is_mps(device) else device


def basis(camera, device, b):
    return torch.stack([cam(camera, 'camera_forward', device, b), cam(camera, 'camera_left', device, b),
                        cam(camera, 'camera_up', device, b)], 1)


def dist_of_logdepth(ld):
    return 1.0 / clamp_eps(torch.expm1(ld.float()), 1e-08)


# ---------------------------------------------------------------------------------------------------- reprojection
def reproject_grid(batch, device):
    motion = upload(batch['motion'], device)
    if motion.dim() == 5:
        motion = motion.mean(-1)
    crop = upload(batch['crop_offset'], device)
    prev_crop = upload(batch['prev_camera']['crop_offset'], device)
    return backproject_pixel_centers(motion.float(), crop, prev_crop, as_grid=True)


def warp(t, grid):
    return F.grid_sample(t.float(), grid.float(), mode='bilinear', padding_mode='zeros', align_corners=False).to(t.dtype)


def validity_mask(grid):
    ones = torch.ones(grid.shape[0], 1, *grid.shape[1:3], device=grid.device, dtype=torch.float32)
    return warp(ones, grid).clamp(0, 1)


def reproject(state, batch, device):
    """state [B,6,H,W] = (pre-filter colour, output) of the previous frame -> the same in this frame, and the sampling grid."""
    grid = reproject_grid(batch, device)
    return warp(state, grid), grid


def zeros_state(rad_lin):
    b, _, h, w = rad_lin.shape
    return torch.zeros(b, 6, h, w, device=rad_lin.device)


@no_autocast
def _expected_distance(batch, device, depth):
    """Distance of this frame's surfaces to the previous camera: exact with `prev_depth`, else assuming static geometry."""
    if 'prev_depth' in batch:
        return dist_of_logdepth(buf(batch, 'prev_depth', device))
    b, _, h, w = depth.shape
    if is_mps(device):                          # no fp64: camera-relative fp32, as in window.py
        from .window import camera_relative_points
        X, pos = camera_relative_points(batch, device, h, w)
        shift = pos - cam(batch['prev_camera'], 'camera_position', pos.device, b, torch.float64)
        return (X + shift.float().to(device).view(b, 3, 1, 1)).norm(dim=1, keepdim=True)
    pos = cam(batch, 'camera_position', device, b)
    co = cam(batch, 'crop_offset', device, b)
    hf, wf = RENDER_HW
    ii = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1) + co[:, 0].view(b, 1, 1) + 0.5
    jj = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w) + co[:, 1].view(b, 1, 1) + 0.5
    xn = ((jj - wf / 2) / (wf / 2)).expand(b, h, w)
    yn = (-(ii - hf / 2) / (hf / 2)).expand(b, h, w)
    clip = torch.stack([xn, yn, torch.full_like(xn, 0.5), torch.ones_like(xn)], -1).double()
    wh = torch.einsum('bhwi,bij->bhwj', clip, torch.linalg.inv(cam(batch, 'view_proj_mat', device, b).double())).float()
    ray = F.normalize(wh[..., :3] / wh[..., 3:4] - pos.view(b, 1, 1, 3), dim=-1).permute(0, 3, 1, 2)
    world = (pos.double().view(-1, 3, 1, 1) + dist_of_logdepth(depth).double() * ray.double()).float()
    pos_prev = cam(batch['prev_camera'], 'camera_position', device, b).view(-1, 3, 1, 1)
    return (world - pos_prev).norm(dim=1, keepdim=True)


def _tap_grids(grid, h, w):
    """The four nearest-tap grids of a bilinear lookup and their in-bounds masks."""
    px = ((grid[..., 0] + 1) * w - 1) / 2
    py = ((grid[..., 1] + 1) * h - 1) / 2
    x0, y0 = px.floor(), py.floor()
    out = []
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            inb = ((xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)).unsqueeze(1).float()
            out.append((torch.stack([(2 * xi + 1) / w - 1, (2 * yi + 1) / h - 1], -1), inb))
    return out


@no_autocast
def geo_validity(batch, device, aov, prev_aov, grid, cov, tol, ndot, present=None):
    """Coverage x (any of the four taps agrees with the current surface in depth and normal)."""
    dc, nc = aov[:, 0:1], aov[:, 1:4]
    h, w = dc.shape[-2:]
    b = dc.shape[0]
    exp_d = _expected_distance(batch, device, dc)
    ncn = F.normalize(nc, dim=1, eps=1e-06)
    nc0 = nc.abs().sum(1, keepdim=True) < 1e-06
    ok = torch.zeros_like(dc)
    for g, inb in _tap_grids(grid.float(), h, w):
        r = F.grid_sample(prev_aov[:, :4].float(), g, mode='nearest', padding_mode='zeros', align_corners=False)
        dp = r[:, 0:1]
        rot = torch.einsum('bij,bkj->bik', basis(batch, device, b), basis(batch['prev_camera'], device, b))
        n_prev = torch.einsum('bik,bkhw->bihw', rot, r[:, 1:4])
        dok = ((dist_of_logdepth(dp) - exp_d).abs() / exp_d.clamp_min(1e-06) < tol) | (dc < 1e-06) & (dp < 1e-06)
        nok = ((F.normalize(n_prev, dim=1, eps=1e-06) * ncn).sum(1, keepdim=True) > ndot) | nc0
        if present is not None:                 # a withheld AOV cannot reject history
            dok = dok | ~(present[:, 0].view(-1, 1, 1, 1) > 0.5)
            nok = nok | ~(present[:, 1].view(-1, 1, 1, 1) > 0.5)
        ok = torch.maximum(ok, (dok & nok).float() * inb)
    return cov * ok


@no_autocast
def accumulate(state, batch, rad_lin, device, aov, alpha, tol, ndot, keep=None, present=None):
    """Exponential average of the noisy input colour along the motion vectors, cut where the geometry disagrees.

    state: [B,11,H,W] = accumulated colour 3 | second moment of its luminance 1 | AOVs 7 of the previous frame, or None.
    -> (colour [B,3,H,W], validity [B,1,H,W], new state, warped previous AOVs [B,7,H,W])."""
    lum = rad_lin.mean(1, keepdim=True)
    b, _, h, w = rad_lin.shape
    if state is None:
        zeros = torch.zeros(b, AOV_CH, h, w, device=rad_lin.device, dtype=torch.float32)
        return rad_lin, torch.zeros_like(lum), torch.cat([rad_lin, lum * lum, aov.float()], dim=1), zeros
    grid = reproject_grid(batch, device)
    keep = torch.ones(b, 1, 1, 1, device=rad_lin.device) if keep is None else keep.to(rad_lin).reshape(-1, 1, 1, 1)
    prev_raw = state[:, 4:4 + AOV_CH].float()
    prev_aov = warp(prev_raw, grid) * keep
    valid = geo_validity(batch, device, aov, prev_raw, grid, validity_mask(grid), tol, ndot, present)
    wgt = alpha * valid * keep
    a_t = wgt * warp(state[:, :3], grid) + (1 - wgt) * rad_lin
    m2 = wgt * warp(state[:, 3:4], grid) + (1 - wgt) * lum * lum
    return a_t, valid * keep, torch.cat([a_t, m2, aov.float()], dim=1), prev_aov


# ---------------------------------------------------------------------------------------------------- extra input slices
@no_autocast
def hdr_log(rad_lin):
    """log2(luminance / frame mean) / 8: the contrast that the clipped tonemapped colour cannot show."""
    lum = rad_lin.float().mean(1, keepdim=True).clamp_min(0)
    m = clamp_eps(lum.mean((2, 3), keepdim=True), 1e-08)
    return torch.log2(clamp_eps(lum, 1e-12) / m).clamp(-16, 24) / 8.0


def geometry_slices(prev_aov, valid, rad_lin, present=None):
    """[previous AOVs 7 | accumulator validity 1 | HDR log 1]."""
    if present is not None:
        p = present.to(prev_aov)
        prev_aov = prev_aov * torch.cat([p[:, 0:1], p[:, 1:2].expand(-1, 3), p[:, 2:3].expand(-1, 3)], 1)[..., None, None]
    return torch.cat([prev_aov, valid, hdr_log(rad_lin)], 1)


def motion_band(batch, device, lo=0.25, hi=8.0):
    """1 where the screen-space motion to the previous frame is in [lo, hi) pixels."""
    g = reproject_grid(batch, device).float()
    _, H, W, _ = g.shape
    px = ((g[..., 0] + 1) * W - 1) / 2 - torch.arange(W, device=g.device, dtype=torch.float32)[None, None, :]
    py = ((g[..., 1] + 1) * H - 1) / 2 - torch.arange(H, device=g.device, dtype=torch.float32)[None, :, None]
    mag = torch.nan_to_num(torch.hypot(px, py), nan=1e9, posinf=1e9)
    return ((mag >= lo) & (mag < hi)).float()[:, None]
