# The perceptual term is derived from NPPD (src/loss/loss.py, https://github.com/balintio/nppd), Apache-2.0, Copyright 2024 Martin Bálint;
# modified for DEYES. See NOTICE.
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from deyes.buffers import normalize_radiance

FEATURES = os.path.join(os.path.dirname(__file__), '..', '..', 'weights', 'perceptual_segm.pt')


def smape(a, b, w=None):
    """Symmetric relative error; w [B,1,H,W]: mean over the selected pixels only."""
    e = (a - b).abs().div(a.abs() + b.abs() + 0.001)
    return e.mean() if w is None else (e * w).sum() / (w.sum() * a.shape[1]).clamp_min(1.0)


class Loss(nn.Module):
    """smape_weight * SMAPE + perceptual_weight * L1 between three convolution layers of a small segmentation network, both on radiance
    divided by the reference's mean."""

    def __init__(self, smape_weight, perceptual_weight, features=None):
        super().__init__()
        self.smape_weight, self.perceptual_weight = smape_weight, perceptual_weight
        sd = torch.load(features or os.environ.get('DEYES_PERCEPTUAL', FEATURES), map_location='cpu', weights_only=True)
        for i in range(3):
            self.register_buffer(f'w{i}', sd[f'model.ds_path.{i}.0.weight'])
            self.register_buffer(f'b{i}', sd[f'model.ds_path.{i}.0.bias'])

    def features(self, x):
        f0 = F.conv2d(torch.log(x.clamp_min(0) + 1), self.w0, self.b0, padding='same')
        f1 = F.conv2d(F.avg_pool2d(F.leaky_relu(f0), 2), self.w1, self.b1, padding='same')
        return f0, f1, F.conv2d(F.avg_pool2d(F.leaky_relu(f1), 2), self.w2, self.b2, padding='same')

    def forward(self, pred, ref):
        """-> (loss, SMAPE, perceptual)."""
        ref, mean = normalize_radiance(ref.float())
        pred = pred.float() / mean
        s = smape(pred, ref)
        p = sum((r - q).abs().mean() for r, q in zip(self.features(ref), self.features(pred)))
        return self.smape_weight * s + self.perceptual_weight * p, s.detach(), p.detach()
