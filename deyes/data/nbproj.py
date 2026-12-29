# Adapted from Noisebase (noisebase/projective.py, noisebase/compression.py, https://github.com/balintio/noisebase), Apache-2.0, Copyright 2024 Martin Bálint; modified for DEYES. See NOTICE.
"""Projective helpers for Noisebase data (numpy).  Adapted from noisebase (Apache-2.0,
https://github.com/balintio/noisebase): noisebase/projective.py and noisebase/compression.py."""
import numpy as np


def normalize(v):
    return v / np.linalg.norm(v, axis=0, keepdims=True)


def compute_camera(target, up, pos):
    """-> forward W, up V, right U (Noisebase calls it 'left'), position."""
    W = normalize(target - pos)
    U = normalize(np.cross(W, up))
    V = normalize(np.cross(U, W))
    return W, V, U, pos


def screen_space_normal(w_normal, W, V, U):
    """3HWS world normals -> (forward.n, right.n, up.n)."""
    return np.einsum('ij, ihws -> jhws', np.stack([W, U, V], axis=1), w_normal)


def screen_space_position(w_position, pv, height, width):
    """3HWS world positions -> 2HWS pixel coordinates (row, col); pv is a ROW-vector view-projection matrix."""
    homogeneous = np.concatenate((w_position, np.ones_like(w_position)[0:1]))
    projected = np.einsum('ij, ihws -> jhws', pv, homogeneous)
    projected = np.divide(projected[0:2], projected[3], out=np.zeros_like(projected[0:2]), where=projected[3] != 0)
    projected = projected * np.reshape([0.5 * width, -0.5 * height], (2, 1, 1, 1)).astype(np.float32) \
        + np.reshape([width / 2, height / 2], (2, 1, 1, 1)).astype(np.float32)
    return np.flip(projected, 0)


def motion_vectors(w_position, w_motion, pv, prev_pv, height, width):
    """Per-sample screen-space motion (pixels, previous - current, (row, col))."""
    current = screen_space_position(w_position, pv, height, width)
    prev = screen_space_position(w_position + w_motion, prev_pv, height, width)
    return prev - current


def log_depth(w_position, pos):
    d = np.linalg.norm(w_position - np.reshape(pos, (3, 1, 1, 1)), axis=0, keepdims=True)
    return np.log(1 + 1 / d)


def decompress_RGBE(color, exposures):
    exponents = (color.astype(np.float32)[3] + 1) / 256
    exposures = exposures.astype(np.float32)
    exponents = np.exp(exponents * (exposures[1] - exposures[0]) + exposures[0])
    return color.astype(np.float32)[:3] / 255 * exponents[np.newaxis]
