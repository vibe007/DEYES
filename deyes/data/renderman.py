"""RenderMan test set (8 scenes x 96 frames, 1024x576, 1 to 512 spp) as DEYES frames, and its metrics.

Layout: <root>/<S>/noisy/<rung:04d>/<w:04d>.exr (beauty R,G,B,A; P, Nn camera space; Z; albedo; motionBack) and
<root>/<S>/gt/<w:04d>.exr (reference = mean of two independent halves).

Conversion:
  colour = beauty; depth = log(1 + 1/|P|) (0 on background, A <= 0); normal = Nn rotated into (forward, right, up);
  diffuse = albedo clipped to [0, 1]; background pixels: normal = -view ray, albedo 0 (Noisebase convention);
  motion (warm) = (motionBack.y, motionBack.x) px (previous - current), zero at a sequence's first frame;
  cameras: the EXRs carry none.  Warm runs use the per-frame poses in rm_poses.npy, recovered from the 512-spp rung's P + motionBack by a trimmed
  Kabsch fit (`camera_poses`); projection = (p00, p11) fitted to P; RM camera -> Blender-style camera
  basis via Mx = diag(1, 1, -1).  Cold runs use identity cameras and zero motion (no history, no window).
  No `prev_depth`: the temporal consistency test falls back to the static-geometry expectation.
Metrics (per frame): display = ACES(k * x) + gamma 2.2 with a per-scene exposure k (rm_exposure.json);
  psnr / l1 on the display image, LPIPS (AlexNet) on the display image, SMAPE on linear radiance, worst 32-px tile PSNR;
  tPSNR / tRMAE on the 8-bit display frames of a sequence.
"""
import json
import os

import numpy as np
import torch

H_DEFAULT, W_DEFAULT = 576, 1024
MX = np.diag([1.0, 1.0, -1.0])
SCENES = ('s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8')
_EXPOSURE = json.load(open(os.path.join(os.path.dirname(__file__), 'rm_exposure.json')))['k']
_CH = ['R', 'G', 'B', 'A', 'P.x', 'P.y', 'P.z', 'Nn.x', 'Nn.y', 'Nn.z', 'Z', 'albedo.r', 'albedo.g', 'albedo.b', 'motionBack.x',
       'motionBack.y']


def p_noisy(root, S, rung, w):
    return f'{root}/{S}/noisy/{rung:04d}/{w:04d}.exr'


def p_gt(root, S, w):
    return f'{root}/{S}/gt/{w:04d}.exr'


def read_channels(path, chans):
    """float32 [H, W] per channel (half channels widen exactly)."""
    import Imath
    import OpenEXR
    f = OpenEXR.InputFile(str(path))
    h = f.header()
    dw = h['dataWindow']
    w_, h_ = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    names = [c for c in chans if c in h['channels']]
    return {c: np.frombuffer(b, np.float32).reshape(h_, w_) for c, b in
            zip(names, f.channels(names, Imath.PixelType(Imath.PixelType.FLOAT)))}


def read_rgb(path):
    import OpenEXR
    ch = OpenEXR.InputFile(path).header()['channels']
    names = ('R', 'G', 'B') if 'R' in ch else ('Ci.r', 'Ci.g', 'Ci.b')
    d = read_channels(path, list(names))
    return np.nan_to_num(np.stack([d[c].copy() for c in names], -1))


def fit_proj(r, W, H):
    fg = (r['A'] > 0) & (r['P.z'] > 1e-4)
    j = np.arange(W)[None, :] + 0.5
    i = np.arange(H)[:, None] + 0.5
    xn = np.broadcast_to(j / W * 2 - 1, (H, W))[fg]
    yn = np.broadcast_to(1 - i / H * 2, (H, W))[fg]
    u = r['P.x'][fg] / r['P.z'][fg]
    v = r['P.y'][fg] / r['P.z'][fg]
    return float(np.dot(u, xn) / np.dot(u, u)), float(np.dot(v, yn) / np.dot(v, v))


def _proj(p00, p11, H, HP):
    n, f = 0.01, 1000.0
    return [[p00, 0, 0, 0], [0, p11 * H / HP, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]]


# ---------------------------------------------------------------------------------------------- camera poses
def _kabsch(a, b, w=None):
    if w is None:
        w = np.ones(len(a))
    w = w / w.sum()
    ma, mb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
    Hm = ((a - ma) * w[:, None]).T @ (b - mb)
    U, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mb - R @ ma


def _fit_step(cur, prev, max_pts=200000, seed=0):
    H, W = cur['A'].shape
    i, j = np.mgrid[0:H, 0:W]
    pi = np.rint(i + cur['motionBack.y']).astype(int)
    pj = np.rint(j + cur['motionBack.x']).astype(int)
    ok = (cur['A'] > 0) & (cur['P.z'] > 1e-4) & (pi >= 0) & (pi < H) & (pj >= 0) & (pj < W)
    pi, pj = np.clip(pi, 0, H - 1), np.clip(pj, 0, W - 1)
    ok &= (prev['A'][pi, pj] > 0) & (prev['P.z'][pi, pj] > 1e-4)
    a = np.stack([cur['P.' + q][ok] for q in 'xyz'], 1)
    b = np.stack([prev['P.' + q][pi[ok], pj[ok]] for q in 'xyz'], 1)
    if len(a) > max_pts:
        sel = np.random.default_rng(seed).choice(len(a), max_pts, replace=False)
        a, b = a[sel], b[sel]
    if len(a) < 1000:
        return np.eye(3), np.zeros(3)
    z = a[:, 2]
    rel = lambda R, c: np.linalg.norm(a @ R.T + c - b, axis=1) / np.maximum(z, 1e-6)  # noqa: E731
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(a), min(20000, len(a)), replace=False)
    asub, bsub, zsub = a[sub], b[sub], z[sub]
    score = lambda R, c: float(np.quantile(np.linalg.norm(asub @ R.T + c - bsub, axis=1) / np.maximum(zsub, 1e-6), 0.3))  # noqa: E731
    best = (score(np.eye(3), np.zeros(3)), np.eye(3), np.zeros(3))
    for _ in range(300):
        idx = rng.choice(len(asub), 3, replace=False)
        if np.linalg.matrix_rank(asub[idx] - asub[idx].mean(0), tol=1e-4) < 2:
            continue
        Rh, ch = _kabsch(asub[idx], bsub[idx])
        sc = score(Rh, ch)
        if sc < best[0]:
            best = (sc, Rh, ch)
    R, c = best[1], best[2]
    for _ in range(3):
        res = rel(R, c)
        m = res <= max(2 * np.quantile(res, 0.3), 1e-5)
        R2, c2 = _kabsch(a[m], b[m])
        if score(R2, c2) > score(R, c):
            break
        R, c = R2, c2
    return R, c


def _rotvec(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _rotmat(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def camera_poses(paths, smooth=4):
    """cam(RM) -> world (= camera 0) 4x4 per frame from consecutive frames' P + motionBack (static pixels, trimmed Kabsch),
    each step's (rotation vector, translation) median-smoothed over +-smooth frames."""
    def rd(p):
        r = read_channels(p, ['A', 'P.x', 'P.y', 'P.z', 'motionBack.x', 'motionBack.y'])
        return {k: np.nan_to_num(v.astype(np.float64)) for k, v in r.items()}
    steps, prev = [], rd(paths[0])
    for p in paths[1:]:
        cur = rd(p)
        R, c = _fit_step(cur, prev)
        steps.append((_rotvec(R), c))
        prev = cur
    rv, tc = np.array([s[0] for s in steps]), np.array([s[1] for s in steps])
    if smooth:
        n = len(steps)
        rv = np.array([np.median(rv[max(0, i - smooth):i + smooth + 1], 0) for i in range(n)])
        tc = np.array([np.median(tc[max(0, i - smooth):i + smooth + 1], 0) for i in range(n)])
    C = [np.eye(4)]
    for i in range(len(steps)):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rotmat(rv[i]), tc[i]
        C.append(C[-1] @ T)
    return np.stack(C)


def scene_poses(root, S, n_frames=96, recompute=False):
    if recompute:                       # needs the 512-spp frames
        return camera_poses([p_noisy(root, S, 512, w) for w in range(n_frames)])
    return np.load(os.path.join(os.path.dirname(__file__), 'rm_poses.npy'))[SCENES.index(S), :n_frames]


# ---------------------------------------------------------------------------------------------- frames
class _Cams:
    def __init__(self, frames, H, W):
        self.f, self.H, self.W = frames, H, W

    def mw(self, f):
        return np.array(self.f[f]['matrix_world'], dtype=np.float64)

    def proj(self, f):
        return np.array(self.f[f]['projection'], dtype=np.float64)

    def basis(self, f):
        m = self.mw(f)
        r = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0, keepdims=True)
        return -r[:, 2], r[:, 0], r[:, 1], m[:3, 3]          # forward, right, up, position

    def fields(self, f):
        fw, rt, up, pos = self.basis(f)
        pv = (self.proj(f) @ np.linalg.inv(self.mw(f))).T
        return {'view_proj_mat': pv.astype(np.float32), 'camera_position': pos.astype(np.float32),
                'camera_forward': fw.astype(np.float32), 'camera_up': up.astype(np.float32),
                'camera_left': rt.astype(np.float32), 'crop_offset': np.array([0, 0], dtype=np.int32)}

    def bg_view_normal(self, f):
        P = self.proj(f)
        H, W = self.H, self.W
        xn = (np.arange(W) + 0.5) / W * 2 - 1
        yn = 1 - (np.arange(H) + 0.5) / H * 2
        X = (xn[None, :] + P[0, 2]) / P[0, 0]
        Y = (yn[:, None] + P[1, 2]) / P[1, 1]
        v = np.stack([np.ones((H, W)), np.broadcast_to(X, (H, W)), np.broadcast_to(Y, (H, W))], 0)
        return (-v / np.linalg.norm(v, axis=0, keepdims=True)).astype(np.float32)


class RMSequence(torch.utils.data.Dataset):
    """One (scene, rung) sequence. warm: poses (from `scene_poses`) and motion vectors; cold: identity cameras, no motion."""

    def __init__(self, root, S, spp, frames=range(96), poses=None):
        self.root, self.S, self.spp, self.fids = root, S, spp, list(frames)
        self.warm = poses is not None
        self.exrs = [p_noisy(root, S, spp, w) for w in self.fids]
        import OpenEXR
        dw = OpenEXR.InputFile(self.exrs[0]).header()['dataWindow']
        self.H, self.W = dw.max.y - dw.min.y + 1, dw.max.x - dw.min.x + 1
        assert self.H % 32 == 0, 'RenderMan frames are 576 rows'
        cam, self.rot, self.tr = {}, {}, {}
        for k, e in enumerate(self.exrs):
            r = read_channels(e, ['A', 'P.x', 'P.y', 'P.z'])
            p00, p11 = fit_proj(r, self.W, self.H)
            m = np.eye(4)
            if self.warm:
                Ct = poses[self.fids[k]]
                m[:3, :3] = MX @ Ct[:3, :3] @ MX
                m[:3, 3] = MX @ Ct[:3, 3]
            self.rot[k], self.tr[k] = m[:3, :3], m[:3, 3]
            cam[k] = {'matrix_world': m.tolist(), 'projection': _proj(p00, p11, self.H, self.H)}
        self.cams = _Cams(cam, self.H, self.W)
        self.render_hw = (self.H, self.W)

    def __len__(self):
        return len(self.exrs)

    def _buffers(self, k):
        r = read_channels(self.exrs[k], _CH)
        r = {kk: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for kk, v in r.items()}
        Rw, tw = self.rot[k], self.tr[k]
        Pw = (np.einsum('ij,jhw->ihw', Rw @ MX, np.stack([r['P.' + q] for q in 'xyz'])) + tw[:, None, None]).astype(np.float32)
        Nw = np.einsum('ij,jhw->ihw', Rw @ MX, np.stack([r['Nn.' + q] for q in 'xyz']))
        bg_a = r['A'] <= 0
        normal_w = np.where(bg_a, 0.0, Nw).astype(np.float32)
        zbuf = np.where(bg_a, 1e10, r['Z']).astype(np.float32)
        color = np.stack([r[q] for q in 'RGB'], 0).astype(np.float32)
        albedo = np.stack([r['albedo.' + c] for c in 'rgb'], 0).astype(np.float32)
        if self.warm:
            vx, vy = r['motionBack.x'].astype(np.float32), (-r['motionBack.y']).astype(np.float32)
        else:
            vx = vy = np.zeros((self.H, self.W), np.float32)
        # Noisebase-convention planes
        bg = zbuf > 1e9
        fw, rt, up, c = self.cams.basis(k)
        d = np.linalg.norm(Pw - c[:, None, None], axis=0)
        depth = np.log1p(1.0 / np.maximum(d, 1e-6))
        depth[bg] = 0.0
        depth = depth[None].astype(np.float32)
        normal = np.einsum('ij,jhw->ihw', np.stack([fw, rt, up], 0), normal_w).astype(np.float32)
        albedo = np.clip(albedo, 0, 1)
        if bg.any():
            normal[:, bg] = self.cams.bg_view_normal(k)[:, bg]
            albedo[:, bg] = 0.0
        motion = np.stack([-1.0 * vy, 1.0 * vx], 0).astype(np.float32)
        if k == 0:
            motion = np.zeros_like(motion)
        return color, depth, normal, albedo, motion

    def __getitem__(self, k):
        color, depth, normal, albedo, motion = self._buffers(k)
        fr = self.cams.fields(k)
        if k > 0:
            fr['prev_camera'] = self.cams.fields(k - 1)
        else:
            fr['prev_camera'] = dict(fr)
            motion = np.zeros_like(motion)
        fr['frame_index'] = np.array((self.fids[k],), dtype=np.int32)
        for nm, a in (('color', color), ('normal', normal), ('depth', depth), ('diffuse', albedo), ('motion', motion)):
            fr[nm] = np.ascontiguousarray(a[..., None], dtype=np.float32)
        fr['reference'] = np.ascontiguousarray(color, dtype=np.float32)     # placeholder; scoring reads the GT separately
        return fr


# ---------------------------------------------------------------------------------------------- metrics
_ACES_A = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
_ACES_B = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])


def exposure_k(S):
    return _EXPOSURE[S]


def display(rgb, S):
    """HWC linear -> ACES(k x) + gamma 2.2, float32 in [0, 1]."""
    v = (exposure_k(S) * np.maximum(np.nan_to_num(rgb[..., :3]), 0)) @ _ACES_A.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    return (np.clip(v @ _ACES_B.T, 0, 1) ** (1 / 2.2)).astype(np.float32)


def display8(rgb, S):
    """the 8-bit display frames of the temporal metrics."""
    from deyes.metrics import aces
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].clamp_min(0) * exposure_k(S)
    d = aces(t)[0].permute(1, 2, 0).clamp(0, 1).numpy()
    return (d * 255 + .5).astype(np.uint8)


_LP = {}


def _lpips_alex(dx, dr):
    if 'm' not in _LP:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        _LP['m'] = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).eval()
    t = lambda z: torch.from_numpy(np.ascontiguousarray(np.transpose(z, (2, 0, 1))))[None].float().clamp(0, 1)  # noqa: E731
    with torch.no_grad():
        return float(_LP['m'](t(dx), t(dr)))


def frame_metrics(x, gt, S):
    """x, gt: HWC linear float32.  Metrics of one frame."""
    dx, dr = display(x, S), display(gt, S)
    T = 32
    e = ((dx - dr) ** 2).mean(-1)
    Hh, Ww = e.shape
    t = e[:Hh // T * T, :Ww // T * T].reshape(Hh // T, T, Ww // T, T).mean((1, 3))
    worst = float(10 * np.log10(1.0 / max(float(t.max()), 1e-20)))
    sm = float((np.abs(x - gt) / (np.abs(x) + np.abs(gt) + 0.01)).mean())
    return dict(psnr=round(float(10 * np.log10(1.0 / max(float(((dx - dr) ** 2).mean()), 1e-20))), 4), worst_tile=round(worst, 4),
                l1=round(float(np.abs(dx - dr).mean()), 6), lpips=round(_lpips_alex(dx, dr), 5), smape=round(sm, 6))


class Temporal:
    """tPSNR / tRMAE on consecutive-frame differences of 8-bit display frames (test vs reference)."""

    def __init__(self):
        self.prev, self.n, self.sp, self.sr = None, 0, 0.0, 0.0

    def feed(self, x8, r8):
        x = torch.from_numpy(x8).permute(2, 0, 1)[None].float() / 255
        r = torch.from_numpy(r8).permute(2, 0, 1)[None].float() / 255
        if self.prev is not None:
            dx, dr = x - self.prev[0], r - self.prev[1]
            self.sp += float(10 * np.log10(1 / float(torch.mean((dx - dr) ** 2))))
            self.sr += float(torch.mean(torch.abs(dx - dr) / (torch.abs(dr) + 0.01))) / 3
            self.n += 1
        self.prev = (x, r)

    def result(self):
        return (self.sp / self.n, self.sr / self.n) if self.n else (0.0, 0.0)
