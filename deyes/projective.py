# Adapted from Noisebase (noisebase/torch/projective.py, https://github.com/balintio/noisebase), Apache-2.0, Copyright 2024 Martin Bálint; modified for DEYES. See NOTICE.
"""Backprojection of pixel centres through screen-space motion vectors.

Adapted from noisebase (`noisebase/torch/projective.py`, Apache-2.0, https://github.com/balintio/noisebase).
Conventions (Noisebase): motion is [B, 2, H, W] = (d_row, d_col) in pixels, previous - current position, rows grow
down; crop offsets are the (row, col) offset of the crop inside the full rendering.
"""
import torch


def backproject_pixel_centers(motion, crop_offset, prev_crop_offset, as_grid=False):
    height, width = motion.shape[2], motion.shape[3]
    dtype, device = motion.dtype, motion.device
    pixel_grid = torch.stack(torch.meshgrid(torch.arange(0, height, dtype=dtype, device=device),
                                            torch.arange(0, width, dtype=dtype, device=device), indexing='ij'))
    pixel_pos = pixel_grid + motion - prev_crop_offset[..., None, None] + crop_offset[..., None, None]
    if as_grid:
        pixel_pos_xy = torch.permute(torch.flip(pixel_pos, (1,)), (0, 2, 3, 1)) + 0.5
        image_pos = pixel_pos_xy / torch.tensor([width, height], dtype=pixel_pos.dtype, device=pixel_pos.device)
        return image_pos * 2 - 1
    return pixel_pos
