#!/usr/bin/env python
"""Denoise the renders of render.py with both DEYES models and compare them with Blender's OIDN and OptiX.

  python demo/blender/compare.py --render renders --spps 1 4 16

Writes the denoised frames to RENDER/spp{N}/deyes_{default,interactive}_####.exr, one side-by-side PNG per sample count, and prints
PSNR / SSIM / LPIPS against RENDER/ref (ACES + gamma 2.2, mean over the frames)."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from deyes.denoiser import Denoiser  # noqa: E402
from deyes.io import read_exr_channels, read_exr_rgb, write_exr_rgb  # noqa: E402
from deyes.metrics import Metrics, aces  # noqa: E402

LAYER = 'ViewLayer.'


def channels(exr, name, n):
    return np.stack([exr[f'{LAYER}{name}.{c}'] for c in 'XYZW'[:n]])


def albedo(exr):
    """Denoising Albedo as in Blender 4.5, where it includes rough reflections (GGX alpha > 0.075); 5.x has them in a pass of their own."""
    a = channels(exr, 'Denoising Albedo', 3)
    if f'{LAYER}Denoising Specular Albedo.X' in exr:
        a = a + channels(exr, 'Denoising Specular Albedo', 3) * (exr[f'{LAYER}Denoising Roughness.X'] ** 2 > 0.075)
    return np.clip(a, 0, 1)


class BlenderFrames(torch.utils.data.Dataset):
    """Cycles passes -> DEYES frames (conventions: deyes/buffers.py).

    color       Noisy Image
    depth       log(1 + 1/distance), an AOV that make_scene.py adds to every material
    normal      Normal pass (world space) rotated into the camera's (forward, right, up)
    diffuse     Denoising Albedo
    motion      Vector pass: x, y = previous - current position, y up -> (row, column) = (-y, x)
    prev_depth  the hit point (Position) moved back by its object's rigid motion, seen from the previous camera"""

    def __init__(self, root, spp):
        self.dir = os.path.join(root, f'spp{spp}')
        self.frames = sorted(int(n[6:10]) for n in os.listdir(self.dir) if n.startswith('frame_'))
        self.scene = {int(f): v for f, v in json.load(open(os.path.join(root, 'scene.json'))).items()}

    def __len__(self):
        return len(self.frames)

    def camera(self, f):
        m = np.array(self.scene[f]['camera'])
        r = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0, keepdims=True)
        cam = {'view_proj_mat': (np.array(self.scene[f]['projection']) @ np.linalg.inv(m)).T, 'camera_position': m[:3, 3],
               'camera_forward': -r[:, 2], 'camera_up': r[:, 1], 'camera_left': r[:, 0]}
        return {**{k: torch.tensor(v, dtype=torch.float32) for k, v in cam.items()}, 'crop_offset': torch.zeros(2, dtype=torch.int32)}, \
            np.stack([-r[:, 2], r[:, 0], r[:, 1]]), m[:3, 3]

    def depth_change(self, f, position, index):
        """log-depth of every hit point at frame f-1, minus the one at frame f."""
        now = position.reshape(3, -1).astype(np.float64)
        before, index = now.copy(), index.reshape(-1)
        for i in np.unique(index[index > 0]):
            t = np.array(self.scene[f - 1]['objects'][str(i)]) @ np.linalg.inv(np.array(self.scene[f]['objects'][str(i)]))
            before[:, index == i] = t[:3, :3] @ now[:, index == i] + t[:3, 3:4]

        def log_depth(p, cam):
            return np.log1p(1.0 / np.maximum(np.linalg.norm(p - cam[:, None], axis=0), 1e-6))
        return (log_depth(before, self.camera(f - 1)[2]) - log_depth(now, self.camera(f)[2])).reshape(position.shape[1:])

    def __getitem__(self, k):
        f = self.frames[k]
        exr = read_exr_channels(os.path.join(self.dir, f'frame_{f:04d}.exr'))
        cam, basis, _ = self.camera(f)
        depth = exr[f'{LAYER}nb_logdepth.X'][None]
        out = {'color': channels(exr, 'Noisy Image', 3), 'depth': depth, 'normal': np.einsum('ij,jhw->ihw', basis, channels(exr, 'Normal', 3)),
               'diffuse': albedo(exr), 'motion': np.zeros((2, *depth.shape[1:])), 'prev_depth': depth}
        prev = cam
        if k > 0:
            v = channels(exr, 'Vector', 2)
            index = exr[f'{LAYER}IndexOB.X' if f'{LAYER}IndexOB.X' in exr else f'{LAYER}Object Index.X']      # 4.5, 5.x
            change = self.depth_change(f, channels(exr, 'Position', 3), index.round().astype(np.int64))
            change[exr[f'{LAYER}Depth.Z'] >= 1e9] = 0                     # background
            out['motion'], out['prev_depth'] = np.stack([-v[1], v[0]]), depth + change.astype(np.float32)
            prev = self.camera(self.frames[k - 1])[0]
        return {**{n: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for n, x in out.items()}, **cam, 'prev_camera': prev}


def tensor(path):
    return torch.from_numpy(read_exr_rgb(path)[..., :3]).permute(2, 0, 1)[None]


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--render', required=True)
ap.add_argument('--weights', default=os.path.join(HERE, '..', '..', 'weights'))
ap.add_argument('--spps', type=int, nargs='+', default=[1, 4, 16])
A = ap.parse_args()
MPS = not torch.cuda.is_available() and torch.backends.mps.is_available()       # Mac
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if MPS else 'cpu'

for model in ('interactive', 'default'):
    den = Denoiser(os.path.join(A.weights, f'deyes_{model}.pt'), device=DEVICE, amp={'mps': 'fp16', 'cuda': 'bf16'}.get(DEVICE))
    for spp in A.spps:
        data = BlenderFrames(A.render, spp)
        loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=0 if MPS else 4)
        size = data[0]['color'].shape[-2:]
        for i, out in den.denoise_sequence(loader, spp, render_hw=size):
            write_exr_rgb(os.path.join(data.dir, f'deyes_{model}_{data.frames[i]:04d}.exr'), out)
del den

METHODS = {'Noisy': None, 'OIDN': 'oidn', 'OptiX': 'optix', 'DEYES interactive': 'deyes_interactive', 'DEYES default': 'deyes_default'}
if not os.path.exists(os.path.join(A.render, f'spp{A.spps[0]}', f'optix_{BlenderFrames(A.render, A.spps[0]).frames[0]:04d}.exr')):
    del METHODS['OptiX']
metrics = Metrics('cuda' if DEVICE == 'cuda' else 'cpu')
print(f'{"spp":>4s} {"method":18s}   PSNR    SSIM   LPIPS')
for spp in A.spps:
    data, scores, strip = BlenderFrames(A.render, spp), {m: [] for m in METHODS}, []
    for f in data.frames:
        ref = tensor(os.path.join(A.render, 'ref', f'frame_{f:04d}.exr'))
        for m, prefix in METHODS.items():
            if prefix:
                x = tensor(os.path.join(data.dir, f'{prefix}_{f:04d}.exr'))
            else:
                x = torch.from_numpy(channels(read_exr_channels(os.path.join(data.dir, f'frame_{f:04d}.exr')), 'Noisy Image', 3))[None]
            scores[m].append(metrics(x, ref))
            if f == data.frames[-1]:
                strip.append(x)
    for m, s in scores.items():
        print(f'{spp:4d} {m:18s} ' + ' '.join(f'{np.mean([v[k] for v in s]):7.{d}f}' for k, d in (('PSNR', 2), ('SSIM', 4), ('LPIPS', 4))))
    import imageio.v3 as iio
    img = aces(torch.cat(strip + [ref], -1)).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    iio.imwrite(os.path.join(A.render, f'compare_{spp}spp.png'), (img * 255 + 0.5).astype(np.uint8))        # methods left to right, then the reference
