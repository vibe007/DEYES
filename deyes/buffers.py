"""Render buffers -> network input (Noisebase conventions).

A frame is a dict of batch-first tensors:
  color    [B,3,H,W(,1)] linear HDR radiance, sample mean
  depth    [B,1,H,W(,1)] log(1 + 1/d), d = Euclidean distance to the camera, background ~ 0
  normal   [B,3,H,W(,1)] camera space (forward.n, right.n, up.n), forward = into the scene
  diffuse  [B,3,H,W(,1)] first-hit diffuse albedo in [0, 1]
  motion   [B,2,H,W(,1)] (d_row, d_col) in pixels = previous - current position (zeros on the first frame)
  prev_depth  optional: this pixel's surface log-depth seen from the previous camera (exact for moving geometry)
  view_proj_mat, camera_position, camera_forward, camera_up, camera_left, crop_offset, and the same under 'prev_camera'.
"""
import math

import torch

from . import noisecorr
from . import temporal as T
from . import window as W

MU = 16.0


def tonemap(x, mu=MU):
    """mu-law tonemap of mean-normalised radiance, scaled to [-1, 3]."""
    t = torch.log1p(mu * x.clamp_min(0)) / torch.log1p(torch.tensor(mu, device=x.device, dtype=x.dtype))
    return (t / 0.5 - 1).clamp(-1, 3)


def normalize_radiance(x):
    """-> (x / per-image mean, mean)."""
    mean = x.mean(dim=(1, 2, 3), keepdim=True) + 1e-8
    return x / mean, mean


def spp_plane_value(spp, cap, k_max=None):
    """Sample count (tensor) -> value of its input plane: 1..cap maps log-linearly to -1..1."""
    spp = spp if k_max is None else spp.clamp(max=float(k_max))
    return 2.0 * torch.log2(spp.clamp(1, cap)) / math.log2(cap) - 1.0


def assemble(batch, device, prev_color, prev_valid, mu=MU, dtype=torch.float32):
    """-> [B,16,H,W] = [tonemapped colour 3 | log-depth 1 | normal 3 | 2 * albedo - 1 3 | tonemapped history colours 6].

    The current frame and the history are normalised by their joint mean, so the network sees their relative brightness;
    prev_valid [B,1,1,1] = 0 switches a row to its own mean and zero history."""
    rad = T.buf(batch, 'color', device)
    n_prev = prev_color.shape[1]
    joint = tonemap(normalize_radiance(torch.cat([prev_color.float(), rad], dim=1))[0], mu)
    prev_rgb, rgb = joint[:, :n_prev], joint[:, n_prev:]
    v = prev_valid.to(rgb).reshape(rgb.shape[0], 1, 1, 1)
    rgb = rgb * v + tonemap(normalize_radiance(rad)[0], mu) * (1 - v)
    return torch.cat([rgb, T.aov_planes(batch, device), prev_rgb * v], dim=1).to(dtype)


def prepare(model, cfg, batch, spp, acc_state, out_state, keep, nbrs=None, dtype=torch.float32, present=None, compiled=False):
    """Everything that happens before the network, for training and inference.

    spp: samples per pixel [B]; acc_state / out_state: recurrent state (None at the start of a sequence); keep [B,1,1,1]: 0
    drops a row's history; nbrs: {k: frame t+k} (window model); present [B,4]: 0 withholds depth / normal / albedo / spp.
    -> dict(x, rad_lin, prev_color, prev_output, history_valid, tk_nb, acc_state)."""
    dev, mu = keep.device, cfg['mu']
    rad_lin = T.buf(batch, 'color', dev)
    # 1. accumulator of the noisy input, with the geometric consistency test
    a_t, valid, acc_state, prev_aov = T.accumulate(acc_state, batch, rad_lin, dev, T.aov_planes(batch, dev), cfg['acc_alpha'],
                                                   cfg['geo_tol'], cfg['geo_ndot'], keep, present)
    # 2. previous output
    reproj, grid = T.reproject(T.zeros_state(rad_lin) if out_state is None else out_state, batch, dev)
    history_valid = T.validity_mask(grid) * keep.float()
    prev_color, prev_output = reproj[:, :3] * history_valid, reproj[:, 3:] * history_valid
    # 3. geometry slices, and the frame window with its noise-correlation cue
    extra, tk_nb = [T.geometry_slices(prev_aov, valid, rad_lin, present)], None
    if cfg['window_pm3']:
        sl, nb_rad, nb_v = W.window_slices(batch, nbrs, dev, rad_lin, mu, present, compiled)
        near = {} if nb_v is None else {k: nb_v[:, W.WIN_K.index(k)] for k in (-1, 1)}
        cue = noisecorr.cue(batch, nbrs if near else None, near, rad_lin, dev, present)
        extra += [model.window_fuser(torch.cat([sl, cue], 1)).float(), cue]
        if nb_v is not None:
            tk_nb = (nb_rad.to(dtype), nb_v.to(dtype))
    # 4. assembly
    x = assemble(batch, dev, torch.cat([a_t, prev_color], 1), keep, mu, dtype)
    x = torch.cat([x, valid.to(dtype)], 1)
    spp = spp_plane_value(T.upload(spp, dev).float().reshape(-1), cfg['spp_cap'], cfg['spp_plane_max_train']).to(dtype)
    plane = spp[:, None, None, None].expand(-1, 1, *x.shape[-2:])
    if present is not None:
        m = torch.ones(x.shape[0], x.shape[1], 1, 1, device=dev, dtype=dtype)
        for j, (a, e) in enumerate(((3, 4), (4, 7), (7, 10))):
            m[:, a:e] = present[:, j].view(-1, 1, 1, 1).to(dtype)
        x = x * m
        plane = torch.where((present[:, 3] < 0.5).view(-1, 1, 1, 1), model.spp_unknown.to(dtype), plane)
    x = torch.cat([x, plane, torch.cat(extra, 1).to(dtype)], 1)
    return dict(x=x, rad_lin=rad_lin, prev_color=prev_color, prev_output=prev_output, history_valid=history_valid, tk_nb=tk_nb,
                acc_state=acc_state)
