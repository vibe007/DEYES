"""DINOv3 ConvNeXt encoder with a parallel auxiliary tower for the non-colour inputs."""
import os

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VARIANTS = {'tiny': 'dinov3-convnext-tiny-pretrain-lvd1689m', 'small': 'dinov3-convnext-small-pretrain-lvd1689m'}
STAGE_CH = (96, 192, 384, 768)
AUX_CH = 64


def load_dinov3_convnext(variant, pretrained=True):
    """pretrained=False: the architecture only (inference: the DEYES checkpoint holds every weight)."""
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel
    name = VARIANTS[variant]
    if not pretrained:
        path = os.path.join(os.path.dirname(__file__), 'dinov3_configs', name + '.json')
        return DINOv3ConvNextModel(DINOv3ConvNextConfig.from_json_file(path)).float()
    local = os.path.join(os.environ.get('DINOV3_CACHE', os.path.expanduser('~/dinov3_cache')), name)
    return DINOv3ConvNextModel.from_pretrained(local if os.path.isdir(local) else f'facebook/{name}', dtype=torch.float32)


class AuxEncoder(nn.Module):
    """Small convolutional tower over all inputs but the colour; its zero-initialised projections are added to the encoder stages."""

    def __init__(self, in_ch):
        super().__init__()
        c = AUX_CH
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c, 4, 4), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.down8 = nn.Sequential(nn.Conv2d(c, c, 2, 2), nn.GELU())
        self.down16 = nn.Sequential(nn.Conv2d(c, c, 2, 2), nn.GELU())
        self.down32 = nn.Sequential(nn.Conv2d(c, c, 2, 2), nn.GELU())
        self.proj = nn.ModuleList([nn.Conv2d(c, s, 1) for s in STAGE_CH])
        for p in self.proj:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, x):
        out = []
        for down, proj in zip((self.stem, self.down8, self.down16, self.down32), self.proj):
            x = down(x)
            out.append(proj(x))
        return out


class Encoder(nn.Module):
    def __init__(self, in_ch, variant, pretrained=True):
        super().__init__()
        self.stages = load_dinov3_convnext(variant, pretrained).stages
        self.aux = AuxEncoder(in_ch - 3)
        self._fold_imagenet(self.stages[0].downsample_layers[0])

    @staticmethod
    @torch.no_grad()
    def _fold_imagenet(conv):
        """Fold the ImageNet input normalisation into the stem convolution."""
        w = conv.weight
        m = torch.tensor(IMAGENET_MEAN, dtype=w.dtype, device=w.device)
        s = torch.tensor(IMAGENET_STD, dtype=w.dtype, device=w.device)
        w.div_(s.view(1, -1, 1, 1))
        conv.bias.sub_((w * m.view(1, -1, 1, 1)).sum(dim=(1, 2, 3)))

    def forward(self, x):
        h, feats = x[:, :3], []
        for stage, a in zip(self.stages, self.aux(x[:, 3:])):
            h = stage(h)
            h = h + a.to(h.dtype)
            feats.append(h)
        return feats
