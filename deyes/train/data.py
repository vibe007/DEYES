# Adapted from Noisebase (noisebase/loaders/torch/training_sample_v1.py, projective.py, torch/misc.py,
# https://github.com/balintio/noisebase), Apache-2.0, Copyright 2024 Martin Bálint; modified for DEYES. See NOTICE.
"""Noisebase training set (sampleset_v1/train: 1024 sequences of 64 frames, 256 x 256 crops, 32 samples per pixel).

A batch = warm rows (64-frame sequences played in order, all rows at the same frame index) followed by cold rows (independent random
frames without history).  Every row gets a random orientation (8 flips / rotations, consistent over a sequence) and a random subset
of the 32 samples.  All randomness is keyed by (epoch, sequence) or by the running number of the cold draw."""
import json
import os
import zipfile
from collections import OrderedDict

import numpy as np
import torch
import torch.utils.data as tud

from deyes.data.nbproj import compute_camera, decompress_RGBE, screen_space_normal

SEQUENCES, FRAMES, CROP, SAMPLES = 1024, 64, 256, 32
RENDER_H, RENDER_W = 1080, 1920
HELD_OUT = 51                   # sequences kept out of training
SPLIT_SEED = 42
COLD_SEED, WARM_SEED, COLD_SPP_SEED, COLD_ORIENT_SEED = 991012, 991013, 715249, 715250


# ---------------------------------------------------------------------------------------------------- reader
class ZipSequence:
    """Reads single chunks of a zarr-v2 sequence stored as a zip file."""
    _codecs = {}

    def __init__(self, path):
        self.zf = zipfile.ZipFile(path)
        self.meta, self.small = {}, {}

    def close(self):
        self.zf.close()

    def _meta(self, name):
        if name not in self.meta:
            m = self.meta[name] = json.loads(self.zf.read(f'{name}/.zarray'))
            assert not m.get('filters') and m.get('order', 'C') == 'C', name
        return self.meta[name]

    def _chunk(self, name, idx):
        m = self._meta(name)
        try:
            raw = self.zf.read(f'{name}/' + '.'.join(map(str, idx)))
        except KeyError:
            return np.full(m['chunks'], m.get('fill_value', 0), dtype=m['dtype'])
        if m['compressor'] is not None:
            key = json.dumps(m['compressor'], sort_keys=True)
            if key not in self._codecs:
                import numcodecs
                self._codecs[key] = numcodecs.get_codec(m['compressor'])
            raw = self._codecs[key].decode(raw)
        return np.frombuffer(raw, dtype=m['dtype']).reshape(m['chunks'])

    def frame(self, name, f, samples=None):
        """Frame f of an array; samples: indices into the last axis of a per-sample buffer [F,C,H,W,S]."""
        m = self._meta(name)
        shape, chunks = m['shape'], m['chunks']
        if samples is not None:
            (C, H, W, S), (cC, cH, cW, cS) = shape[1:], chunks[1:]
            assert chunks[0] == 1 and cH >= H and cW >= W, name
            samples = _aligned_samples(samples, S, cS)
            used = np.unique(samples // cS)
            out = np.empty((C, H, W, cS * len(used)), dtype=m['dtype'])
            for j in range(-(-C // cC)):
                hi = min((j + 1) * cC, C)
                for k, s in enumerate(used):
                    out[j * cC:hi, :, :, k * cS:(k + 1) * cS] = self._chunk(name, (f, j, 0, 0, s))[0, :hi - j * cC, :H, :W]
            return out[..., np.searchsorted(used, samples // cS) * cS + samples % cS]
        if len(shape) == 4:                     # [F,C,H,W]
            return self._chunk(name, (f, 0, 0, 0))[0][tuple(slice(0, s) for s in shape[1:])]
        if name not in self.small:              # cameras, exposure
            out = np.empty(shape, dtype=m['dtype'])
            for idx in np.ndindex(*(-(-s // c) for s, c in zip(shape, chunks))):
                sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, shape))
                out[sl] = self._chunk(name, idx)[tuple(slice(0, x.stop - x.start) for x in sl)]
            self.small[name] = out
        return self.small[name][f]


def _aligned_samples(idx, S, cS):
    """Replace a random sample subset by one that touches as few sample chunks as possible (the samples are exchangeable)."""
    k, n = len(idx), S // cS
    need = -(-k // cS)
    if need >= n:
        return idx
    rng = np.random.default_rng(np.asarray(idx, dtype=np.uint64) + 0x9E3779B9)
    pool = np.concatenate([np.arange(c * cS, (c + 1) * cS) for c in rng.choice(n, need, replace=False)])
    return np.sort(rng.choice(pool, k, replace=False))


# ---------------------------------------------------------------------------------------------------- one frame
class FlipRotate:
    """One of the 8 orientations of a crop, applied to images and cameras."""

    def __init__(self, orientation):
        self.o = orientation

    def camera(self, seq, f):
        target, up, pos, proj, offset = (seq.frame(k, f) for k in ('camera_target', 'camera_up', 'camera_position', 'proj_mat', 'crop_offset'))
        offset = np.array(offset)
        W, V, U, pos = compute_camera(target, up, pos)
        if self.o % 2 < 1:
            U = -U
            offset[1] = RENDER_W - offset[1] - CROP
        if self.o % 4 < 2:
            V = -V
            offset[0] = RENDER_H - offset[0] - CROP
        if self.o < 4:
            U, V = V, U
            offset = (RENDER_H + RENDER_W) // 2 - CROP - np.flip(offset)
        view_basis = np.pad(np.stack([U, V, W], 0), [[0, 1], [0, 1]]) + np.diag([0.0, 0.0, 0.0, 1.0])
        view_translate = np.pad(-pos[:, np.newaxis], [[0, 1], [3, 0]]) + np.diag([1.0, 1.0, 1.0, 1.0])
        pv = np.matmul(np.matmul(view_basis, view_translate).T, proj.T).astype(np.float32)
        return {'view_proj_mat': pv, 'camera_position': pos, 'camera_forward': W, 'camera_up': V, 'camera_left': U, 'crop_offset': offset}

    def image(self, x):
        if self.o % 2 < 1:
            x = np.flip(x, 2)
        if self.o % 4 < 2:
            x = np.flip(x, 1)
        if self.o < 4:
            x = np.flip(np.transpose(x, [0, 2, 1] + list(range(3, x.ndim))), (1, 2))
        return np.ascontiguousarray(x)


def _mean(x, axis=0):
    return np.mean(x, axis=axis, dtype=np.float32)


def _log_depth(p, pos):
    """p [S,3,H,W] world positions -> sample mean of log(1 + 1 / distance), [1,H,W]."""
    return _mean(np.log(1.0 + 1.0 / np.linalg.norm(p - np.reshape(pos, (1, 3, 1, 1)).astype(p.dtype), axis=1)))[np.newaxis]


def _motion(position, motion, pv, prev_pv):
    """Sample mean of the screen-space motion (row, column), previous - current."""
    def project(x, m):
        p = np.einsum('ij, sihw -> sjhw', m, np.concatenate((x, np.ones_like(x[:, 0:1])), axis=1))
        p = np.divide(p[:, 0:2], p[:, 3:4], out=np.zeros_like(p[:, 0:2]), where=p[:, 3:4] != 0)
        p = p * np.reshape([0.5 * RENDER_W, -0.5 * RENDER_H], (1, 2, 1, 1)).astype(np.float32) \
            + np.reshape([RENDER_W / 2, RENDER_H / 2], (1, 2, 1, 1)).astype(np.float32)
        return np.flip(p, 1)
    return _mean(np.clip(project(position + motion, prev_pv) - project(position, pv), -5000.0, 5000.0))


class TrainingFrames(tud.Dataset):
    """Items are (kind, key, epoch, sequence, frame): see BatchSampler."""

    def __init__(self, root, sequences, spp_choices, shuffler):
        self.root, self.sequences, self.choices, self.shuffler = root, sequences, spp_choices, shuffler
        self._open = OrderedDict()

    def _sequence(self, i):
        if i not in self._open:
            self._open[i] = ZipSequence(os.path.join(self.root, f'sampleset_v1/train/scene{i:04d}.zip'))
            if len(self._open) > 16:
                self._open.popitem(last=False)[1].close()
        self._open.move_to_end(i)
        return self._open[i]

    def __getitem__(self, item):
        kind, key, epoch, s, f = item
        cold = kind == 'cold'
        if cold:
            orientation = np.random.default_rng([COLD_ORIENT_SEED, key]).integers(0, 8)
            rng = np.random.default_rng([COLD_SPP_SEED, key])
        else:
            orientation = self.shuffler.derive(epoch).integers(s, 0, 8)
            rng = np.random.default_rng([epoch, key])
        rng.random()
        spp = int(rng.choice(self.choices))
        idx = np.sort(rng.choice(SAMPLES, spp, replace=False))
        t, seq = FlipRotate(int(orientation)), self._sequence(int(self.sequences[s]))

        def samples(name):                      # [S,C,H,W]
            return np.moveaxis(seq.frame(name, f, idx), -1, 0)
        out = t.camera(seq, f)
        has_prev = not cold and f > 0
        prev = t.camera(seq, f - 1) if has_prev else dict(out)
        out['prev_camera'] = prev
        normal, position = _mean(samples('normal')), samples('position')
        out['normal'] = screen_space_normal(t.image(normal)[..., np.newaxis], out['camera_forward'], out['camera_up'], out['camera_left'])[..., 0]
        out['depth'] = t.image(_log_depth(position, out['camera_position']))
        if has_prev:
            motion = samples('motion')
            out['motion'] = t.image(_motion(position, motion, out['view_proj_mat'], prev['view_proj_mat']))
            out['prev_depth'] = t.image(_log_depth(position.astype(np.float32) + motion.astype(np.float32), prev['camera_position']))
        else:
            out['motion'] = np.zeros((2, CROP, CROP), np.float32)
            out['prev_depth'] = out['depth'].copy()
        out['color'] = np.mean(decompress_RGBE(t.image(seq.frame('color', f, idx)), seq.frame('exposure', f)), axis=-1)
        out['diffuse'] = t.image(_mean(samples('diffuse')))
        out['reference'] = t.image(seq.frame('reference', f))
        out.update(effective_samples=spp, frame_index=0 if cold else f, cold=np.float32(cold))
        return out


# ---------------------------------------------------------------------------------------------------- batches
class Shuffler:
    def __init__(self, seed):
        self.seed = np.random.default_rng(seed=seed).integers(2 ** 31)

    def shuffle(self, seed, sequence):
        np.random.default_rng(seed=self.seed + seed).shuffle(sequence)

    def integers(self, seed, *args):
        return np.random.default_rng(seed=self.seed + seed).integers(*args)

    def derive(self, seed):
        return Shuffler(self.seed + seed)


class Stream:
    """Endless index stream made of successive permutations; without_repeat: no index twice in one draw across a boundary."""

    def __init__(self, seed, n, without_repeat=False):
        self.seed, self.n, self.without_repeat = seed, n, without_repeat
        self.cycle = self.cursor = 0
        self.perm = self._perm()

    def _perm(self):
        return np.random.default_rng([self.seed, self.cycle]).permutation(self.n)

    def take(self, k):
        out = self.perm[self.cursor:self.cursor + k]
        self.cursor += len(out)
        if len(out) < k:
            self.cycle += 1
            self.cursor = 0
            self.perm = self._perm()
            if self.without_repeat:
                dup = np.isin(self.perm, out)
                self.perm = np.concatenate([self.perm[~dup], self.perm[dup]])
            out = np.concatenate([out, self.take(k - len(out))])
        return out


class BatchSampler:
    """Endless batches: n_warm sequences played frame by frame + n_cold random frames."""

    def __init__(self, n_sequences, n_warm, n_cold):
        self.n, self.n_warm, self.n_cold = n_sequences, n_warm, n_cold

    def __iter__(self):
        warm, cold, n_drawn, epoch = Stream(WARM_SEED, self.n, True), Stream(COLD_SEED, self.n * FRAMES), 0, 0
        while True:
            for _ in range(max(1, self.n // (self.n_warm + self.n_cold))):
                seqs = warm.take(self.n_warm)
                for f in range(FRAMES):
                    batch = [('warm', int(s), epoch, int(s), f) for s in seqs]
                    for j, g in enumerate(cold.take(self.n_cold)):
                        batch.append(('cold', n_drawn + j, epoch, *divmod(int(g), FRAMES)))
                    n_drawn += self.n_cold
                    yield batch
            epoch += 1


def _worker_init(_):
    torch.set_num_threads(1)
    from numcodecs import blosc
    blosc.set_nthreads(1)


def train_loader(root, n_warm, n_cold, spp_choices, num_workers=8, prefetch_factor=2):
    """Endless loader of [n_warm + n_cold] rows (warm rows first).  spp_choices: {samples per pixel: weight}."""
    shuffler, order = Shuffler(SPLIT_SEED), np.arange(SEQUENCES)
    shuffler.shuffle(-1, order)
    choices = [spp for spp, n in spp_choices.items() for _ in range(n)]
    data = TrainingFrames(root, order[HELD_OUT:], choices, shuffler)
    return tud.DataLoader(data, batch_sampler=BatchSampler(len(data.sequences), n_warm, n_cold), num_workers=num_workers, pin_memory=True,
                          worker_init_fn=_worker_init, prefetch_factor=prefetch_factor if num_workers else None)
