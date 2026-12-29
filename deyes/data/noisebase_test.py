"""Noisebase test sequences (test8 / test32) as DEYES frames: per-pixel sample means plus `prev_depth`.

Data layout: <root>/sampleset_v1/test8/<seq>/frameNNNN.zip,
<root>/sampleset_v1/test32/<seq>/frameNNNN.zip."""
import os

import numpy as np
import torch

from .nbproj import compute_camera, screen_space_normal, motion_vectors, log_depth, decompress_RGBE

TEST8 = {'sequences': [('bistro1', 160), ('bistro2', 160), ('bistro3', 160), ('bistro1-day', 160), ('bistro2-day', 160),
                       ('measure7', 160), ('bedroom', 80), ('dining-room', 80), ('kitchen', 80)],
         'samples': 8, 'files': 'sampleset_v1/test8/{name}/frame{index:04d}.zip'}
TEST32 = {'sequences': [('bistro1', 40), ('bistro2', 40), ('bistro3', 40), ('bistro1-day', 40), ('bedroom', 40),
                        ('dining-room', 40), ('kitchen', 40)],
          'samples': 32, 'files': 'sampleset_v1/test32/{name}/frame{index:04d}.zip'}
RENDER_HW = (1080, 1920)        # the frames are cropped to 1024 rows (offset 28)


def test_set_for(spp):
    """2 / 4 / 8 spp subsample the 8-spp test8 renders; 32 spp reads test32."""
    return TEST32 if spp > 8 else TEST8


def _open(path):
    import zarr
    from zarr.storage import ZipStore
    return zarr.open_group(ZipStore(path, mode='r'), mode='r')


class NoisebaseTestSequence(torch.utils.data.Dataset):
    def __init__(self, root, name, spp, frames=None):
        src = test_set_for(spp)
        n = dict(src['sequences'])[name] if frames is None else frames
        self.files = [os.path.join(root, src['files'].format(name=name, index=i)) for i in range(n)]
        self.spp = spp

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _camera(ds):
        fw, up, left, pos = compute_camera(np.array(ds['camera_target']), np.array(ds['camera_up']),
                                           np.array(ds['camera_position']))
        return {'view_proj_mat': np.array(ds['view_proj_mat']), 'camera_position': pos, 'camera_forward': fw,
                'camera_up': up, 'camera_left': left, 'crop_offset': np.array([28, 0], dtype=np.int32)}

    def __getitem__(self, idx):
        s, (H, W) = self.spp, RENDER_HW
        ds = _open(self.files[idx])
        frame = self._camera(ds)
        if idx > 0:
            pds = _open(self.files[idx - 1])
            frame['prev_camera'] = self._camera(pds)
            pds.store.close()
        else:
            frame['prev_camera'] = frame.copy()
        frame['frame_index'] = np.array((idx,), dtype=np.int32)
        fw, up, left, pos = (frame[k] for k in ('camera_forward', 'camera_up', 'camera_left', 'camera_position'))
        w_normal = ds['normal'][..., 28:-28, :, 0:s].astype(np.float32)
        frame['normal'] = screen_space_normal(w_normal, fw, up, left)
        w_position = ds['position'][..., 28:-28, :, 0:s]
        w_motion = ds['motion'][..., 28:-28, :, 0:s]
        if idx > 0:
            frame['motion'] = np.clip(motion_vectors(w_position, w_motion, frame['view_proj_mat'],
                                                     frame['prev_camera']['view_proj_mat'], H, W), -5e3, 5e3)
        else:
            frame['motion'] = np.zeros_like(w_motion[0:2])
        frame['depth'] = log_depth(w_position, pos)
        frame['prev_depth'] = (log_depth(w_position.astype(np.float32) + w_motion.astype(np.float32),
                                         frame['prev_camera']['camera_position']) if idx > 0 else frame['depth'].copy())
        frame['color'] = decompress_RGBE(ds['color'][..., 28:-28, :, 0:s], np.array(ds['exposure']))
        frame['diffuse'] = ds['diffuse'][..., 28:-28, :, 0:s].astype(np.float32)
        frame['reference'] = np.array(ds['reference'][:, 28:-28, :])
        ds.store.close()
        for k in ('normal', 'motion', 'depth', 'prev_depth', 'color', 'diffuse'):
            frame[k] = frame[k].mean(axis=-1, keepdims=True)
        return frame


def sequences(root, spp, names=None, num_workers=4):
    """Yield (name, DataLoader over the sequence's frames, batch size 1)."""
    import torch.utils.data as tud
    for name, _ in test_set_for(spp)['sequences']:
        if names and name not in names:
            continue
        ds = NoisebaseTestSequence(root, name, spp)
        yield name, tud.DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
