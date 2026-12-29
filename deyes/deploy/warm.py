"""Recurrent (warm) DEYES-interactive as one export-friendly nn.Module: one frame + the carried state in, output + new
state out.  Computes exactly `deyes.denoiser.Denoiser.step` for the causal interactive recipe (no +-3 window).

  out, state, astate = WarmDEYES(...)(color, depth, normal, diffuse, spp_plane, motion, prev_depth, rot, state, astate, hist)

Per-frame inputs (float32, batch 1, H x W dynamic):
  color, depth, normal, diffuse, spp_plane   as the cold graph (deyes/deploy/cold.py)
  motion     [1,2,H,W]  (d_row, d_col) in pixels = previous - current position of the surface seen at each pixel
  prev_depth [1,1,H,W]  log(1 + 1/d) of the same surface measured from the PREVIOUS camera (pass `depth` if unknown)
  rot        [1,3,3]    R = B_cur @ B_prev^T, B = rows (forward, right, up) of the camera basis in world space
                        (rotates previous-frame camera-space normals into the current camera frame)
State carried by the caller (outputs of the previous call; zeros + hist = 0 on the first frame / after a cut):
  state      [1,6,H,W]  (pyramid input colour, denoised output) of the previous frame
  astate     [1,11,H,W] (accumulated radiance 3, luma second moment 1, AOVs: log-depth 1, normal 3, 2*albedo-1 3)
  hist       [1]        1.0 if the previous call's state belongs to this shot, else 0.0 (first frame, camera cut,
                        resolution change).  With hist = 0 the output equals the cold graph's.
Outputs: out [1,3,H,W] (linear HDR), state [1,6,H,W], astate [1,11,H,W].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from deyes.buffers import tonemap
from deyes.deploy.cold import fold_stems, hdr_log, pad_to, pyramid_graph, smean
from deyes.temporal import AOV_CH


def _dist(ld):
    """deyes.temporal.dist_of_logdepth = 1 / expm1(ld), with expm1 by Kahan's identity expm1(x) = (u - 1) x / log(u),
    u = exp(x) (accurate to a few ulp; ONNX has no Expm1)."""
    ld = ld.float()
    u = torch.exp(ld)
    em1 = torch.where(u == 1.0, ld, (u - 1.0) * ld / torch.log(u))
    return 1.0 / em1.clamp_min(1e-08)


def _wh(t):
    h, w = t.shape[-2], t.shape[-1]
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return torch.stack([torch.as_tensor(w), torch.as_tensor(h)]).to(t.dtype)
    return torch.tensor([w, h], dtype=t.dtype, device=t.device)


def reproject_grid(motion):
    """deyes.projective.backproject_pixel_centers(motion, 0, 0, as_grid=True) with the size division traced."""
    h, w = motion.shape[2], motion.shape[3]
    ys = torch.arange(0, h, dtype=motion.dtype, device=motion.device)
    xs = torch.arange(0, w, dtype=motion.dtype, device=motion.device)
    grid = torch.stack(torch.meshgrid(ys, xs, indexing='ij'))[None]
    pos = grid + motion
    xy = torch.permute(torch.flip(pos, (1,)), (0, 2, 3, 1)) + 0.5
    return xy / _wh(motion) * 2 - 1


def _sample(t, grid, mode='bilinear'):
    return F.grid_sample(t.float(), grid.float(), mode=mode, padding_mode='zeros', align_corners=False)


def geo_validity(depth, normal, prev_depth, rot, prev_raw, grid, cov, tol, ndot):
    """deyes.temporal.geo_validity (with prev_depth)."""
    dc, nc = depth, normal
    h, w = dc.shape[-2], dc.shape[-1]
    exp_d = _dist(prev_depth)
    ncn = F.normalize(nc, dim=1, eps=1e-06)
    nc0 = nc.abs().sum(1, keepdim=True) < 1e-06
    ok = torch.zeros_like(dc)
    px = ((grid[..., 0] + 1) * w - 1) / 2
    py = ((grid[..., 1] + 1) * h - 1) / 2
    x0, y0 = px.floor(), py.floor()
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            inb = ((xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)).unsqueeze(1).float()
            g = torch.stack([(2 * xi + 1) / w - 1, (2 * yi + 1) / h - 1], -1)
            r = _sample(prev_raw[:, :4], g, 'nearest')
            dp, np_ = r[:, 0:1], r[:, 1:4]
            rel = (_dist(dp) - exp_d).abs() / exp_d.clamp_min(1e-06)
            dok = (rel < tol) | (dc < 1e-06) & (dp < 1e-06)
            n_cur = torch.einsum('bik,bkhw->bihw', rot, np_)
            dot = (F.normalize(n_cur, dim=1, eps=1e-06) * ncn).sum(1, keepdim=True)
            nok = (dot > ndot) | nc0
            ok = torch.maximum(ok, (dok & nok).float() * inb)
    return cov * ok


class WarmDEYES(nn.Module):
    def __init__(self, model, pyramid, cfg):
        super().__init__()
        assert not cfg['window_pm3'], 'warm export: DEYES-interactive only (DEYES-default needs +-3 frames)'
        self.model, self.pyramid, self.cfg = model, pyramid, cfg
        self.mu, self.alpha, self.tol, self.ndot = (float(cfg[k]) for k in ('mu', 'acc_alpha', 'geo_tol', 'geo_ndot'))

    def fold_for_export(self):
        """Composed stems (exact to fp32 rounding); the encoder trunk is untouched."""
        fold_stems(self.model)
        return self

    def forward(self, color, depth, normal, diffuse, spp_plane, motion, prev_depth, rot, state, astate, hist):
        keep = hist.reshape(-1, 1, 1, 1).to(color.dtype)
        rad = color
        aov = torch.cat([depth, normal, diffuse * 2 - 1], 1)
        # 1. accumulator (deyes.temporal.accumulate)
        grid = reproject_grid(motion)
        lum = rad.mean(1, keepdim=True)
        cov = _sample(torch.ones_like(lum), grid).clamp(0, 1)
        prev_raw = astate[:, 4:4 + AOV_CH]
        prev_aov = _sample(prev_raw, grid) * keep
        valid = geo_validity(depth, normal, prev_depth, rot, prev_raw, grid, cov, self.tol, self.ndot)
        wgt = self.alpha * valid * keep
        a_t = wgt * _sample(astate[:, :3], grid) + (1 - wgt) * rad
        m2 = wgt * _sample(astate[:, 3:4], grid) + (1 - wgt) * lum * lum
        valid = valid * keep
        # 2. previous output
        reproj, history_valid = _sample(state, grid), cov * keep
        prev_color, prev_output = reproj[:, :3] * history_valid, reproj[:, 3:6] * history_valid
        # 3. input assembly (deyes.buffers.assemble)
        joint = torch.cat([a_t, prev_color, rad], 1)
        joint = tonemap(joint / (smean(joint) + 1e-8), self.mu)
        rgb = joint[:, 6:] * keep + tonemap(rad / (smean(rad) + 1e-8), self.mu) * (1 - keep)
        x = torch.cat([rgb, aov, joint[:, :6] * keep, valid, spp_plane, prev_aov, valid, hdr_log(rad)], 1)
        # 4. pad, network, pyramid
        h, w = rad.shape[-2], rad.shape[-1]
        weights = [t.float() for t in self.model(pad_to(x))]
        hvp = pad_to(history_valid)
        t_lambda = torch.sigmoid(weights[0][:, self.pyramid.T_LAMBDA, None]) * hvp
        col = t_lambda * pad_to(prev_color) + (1 - t_lambda) * pad_to(rad)
        out = pyramid_graph(self.pyramid, weights, col, pad_to(prev_output), hvp)
        out = torch.nan_to_num(out[:, :, :h, :w], nan=0.0, posinf=0.0).clamp_min(0.0)
        return out, torch.cat([col[:, :, :h, :w], out], 1), torch.cat([a_t, m2, aov], 1)
