"""Model construction from a recipe (configs/*.yaml; stored in every checkpoint as `config`)."""
import torch

from . import temporal as T
from . import window as W
from .network import DeyesNet
from .pyramid import PartitioningPyramid


def build(cfg, pretrained=True, compile_tk=False):
    """-> (model, pyramid).  cfg keys used: cnx_variant ('small' | 'tiny'), cnx_enc_upscale (4 | 2), window_pm3 (the +-3 frame
    window; DEYES-default only) and l0_hdr_identity.  pretrained=True starts the encoder from the DINOv3 weights (training)."""
    extra, window = T.AOV_CH + 2, None                       # previous AOVs | accumulator validity | HDR log
    if cfg['window_pm3']:
        window = dict(slices=W.WIN_CH * len(W.WIN_K), cue=1, out=W.WIN_OUT, neighbours=len(W.WIN_K))
        extra += W.WIN_OUT + 1
    model = DeyesNet(T.BASE_CH, extra, cfg['cnx_variant'], cfg['cnx_enc_upscale'], pretrained, window)
    return model, PartitioningPyramid(cfg['l0_hdr_identity'], compile_tk)


def load_checkpoint(path, device='cpu'):
    """-> (model, pyramid, cfg) with the released (EMA) weights, fp32, eval mode."""
    try:
        blob = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:
        raise RuntimeError(f'{path}: not loadable with torch.load(weights_only=True) ({e}); DEYES release files always are. '
                           'Slim a checkpoint you trained yourself with scripts/make_release_ckpt.py first.') from e
    cfg = blob['config']
    model, pyramid = build(cfg, pretrained=False)
    model.load_state_dict(blob['emas']['0.9999'], strict=True)
    return model.to(device).eval(), pyramid.to(device).eval(), cfg
