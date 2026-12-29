"""EXR I/O (OpenEXR >= 3.3 python bindings)."""
import numpy as np


def read_exr_rgb(path):
    """First part's RGB (or Y, or the first) channel group -> float32 HxWxC, non-finite -> 0."""
    import OpenEXR
    with OpenEXR.File(str(path)) as f:
        ch = f.parts[0].channels
        if 'RGB' in ch:
            a = ch['RGB'].pixels
        elif 'Y' in ch:
            a = ch['Y'].pixels
        elif all(c in ch for c in 'RGB'):
            a = np.stack([ch[c].pixels for c in 'RGB'], axis=-1)
        else:
            a = list(ch.values())[0].pixels
    return np.ascontiguousarray(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)


def read_exr_channels(path):
    """All channels of every part -> {name: float32 HxW}."""
    import OpenEXR
    out = {}
    with OpenEXR.File(str(path)) as f:
        for p in f.parts:
            for k, c in p.channels.items():
                a = np.asarray(c.pixels)
                if a.ndim == 3:
                    for i, s in enumerate('RGBA'[:a.shape[-1]] if k.endswith(('RGB', 'RGBA')) else 'XYZW'[:a.shape[-1]]):
                        out[f'{k}.{s}'] = a[..., i].astype(np.float32)
                else:
                    out[k] = a.astype(np.float32)
    return out


def write_exr_rgb(path, chw):
    """[1,3,H,W] or [3,H,W] tensor / array -> float32 RGB EXR (ZIP)."""
    import OpenEXR
    a = chw.detach().float().cpu().numpy() if hasattr(chw, 'detach') else np.asarray(chw)
    if a.ndim == 4:
        a = a[0]
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION},
                 {'RGB': np.ascontiguousarray(np.transpose(a, (1, 2, 0)), dtype=np.float32)}).write(str(path))
