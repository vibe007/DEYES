"""INT8 quantization of the DEYES encoder (NVIDIA ModelOpt fake-quant).

Quantized: the ConvNeXt encoder trunk only -- every block's depthwise 7x7 conv and its two pointwise linears
(`encoder.stages.*.layers.*.{depthwise_conv,pointwise_conv1,pointwise_conv2}`), weights INT8 per output channel
(axis 0), inputs INT8 per tensor, symmetric (zero-point 0), max calibration.  Everything else stays floating point:
input assembly, stems, decoder, heads, laterals and the kernel pyramid (they are either tiny, full-resolution and
memory-bound, or numerically sensitive: the pyramid's softmax kernels, the lat.3 output reaching ~6e4).

Excluded trunk units (kept in floating point; chosen by a per-unit sensitivity scan):
  default (ConvNeXt-S)     : stage 0 (enc.s0.l00-l02)
  interactive (ConvNeXt-T) : stage 0, enc.s1.l00, enc.s1.l01, enc.s3.l01, enc.s3.l02
"""
import fnmatch

import torch

TRUNK = ['encoder.stages.*.layers.*.pointwise_conv1', 'encoder.stages.*.layers.*.pointwise_conv2',
         'encoder.stages.*.layers.*.depthwise_conv']
EXCLUDE = {'default': ['enc.s0.l00', 'enc.s0.l01', 'enc.s0.l02'],
           'interactive': ['enc.s0.l00', 'enc.s0.l01', 'enc.s0.l02', 'enc.s3.l02', 'enc.s3.l01', 'enc.s1.l01', 'enc.s1.l00']}
QCFG = {'quant_cfg': {'*weight_quantizer': {'num_bits': 8, 'axis': 0}, '*input_quantizer': {'num_bits': 8, 'axis': None},
                      '*output_quantizer': {'enable': False}, 'default': {'enable': False}}, 'algorithm': 'max'}


def kind_of(cfg):
    return 'default' if cfg['window_pm3'] else 'interactive'


def unit_of(name):
    """'encoder.stages.2.layers.7.pointwise_conv1' -> 'enc.s2.l07' (other names unchanged)."""
    p = name.split('.')
    if p[:2] == ['encoder', 'stages'] and len(p) > 4 and p[3] == 'layers':
        return f'enc.s{p[2]}.l{int(p[4]):02d}'
    return name


def quantize(model, forward_loop=None, exclude=(), patterns=TRUNK):
    """mtq.quantize the DeyesNet `model` in place-ish (returns the quantized model); quantizers outside `patterns` or
    in `exclude` units are disabled.  forward_loop(model) runs calibration (None: leave amax unset, for restore)."""
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.nn import TensorQuantizer
    model = mtq.quantize(model, QCFG, forward_loop=forward_loop)
    excl, on = set(exclude), []
    for n, q in model.named_modules():
        if isinstance(q, TensorQuantizer):
            mod = n.rsplit('.', 1)[0]
            if unit_of(mod) not in excl and any(fnmatch.fnmatch(mod, p) for p in patterns):
                if q.is_enabled:
                    on.append(n)
            else:
                q.disable()
    return model, on


def quantizer_table(model):
    """{quantizer name: dict(enabled, amax, scale, axis, bits, zero_point=0)} with scale = amax / 127 (symmetric INT8)."""
    from modelopt.torch.quantization.nn import TensorQuantizer
    out = {}
    for n, q in model.named_modules():
        if not isinstance(q, TensorQuantizer) or not q.is_enabled:
            continue
        a = q.amax
        a = a.detach().float().cpu().reshape(-1) if a is not None else None
        out[n] = {'axis': q.axis, 'bits': q.num_bits, 'zero_point': 0, 'amax': None if a is None else a.tolist(),
                  'scale': None if a is None else (a / (2 ** (q.num_bits - 1) - 1)).tolist()}
    return out


def save_qat(path, model, pyramid, cfg, spec):
    """FP32 checkpoint with the QAT state: DeyesNet weights (fine-tuned) + every quantizer buffer (_amax), the
    modelopt restore state, and a plain {quantizer: amax} table, so any target can re-export without modelopt."""
    import modelopt.torch.opt as mto
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'format': 'deyes-qat-v1', 'config': cfg, 'model': sd, 'pyramid': pyramid.state_dict(),
                'modelopt_state': mto.modelopt_state(model), 'quantizers': quantizer_table(model), 'spec': spec}, path)


def load_qat(path, device='cpu', fake_quant=True):
    """-> (model, pyramid, cfg, blob).  fake_quant=True: a modelopt fake-quant model with the saved scales;
    False: the plain float DeyesNet with the QAT-fine-tuned weights (the `_fp32.onnx` / FP16 source)."""
    from deyes.build import build
    # weights_only=False: a QAT file carries the ModelOpt restore state (not loadable as plain tensors).
    # Only load QAT files from a source you trust (the DEYES release, or your own scripts/qat.py output).
    blob = torch.load(path, map_location='cpu', weights_only=False)
    assert blob.get('format') == 'deyes-qat-v1', path
    cfg = blob['config']
    model, pyramid = build(cfg, pretrained=False)
    sd = blob['model']
    if fake_quant:
        import modelopt.torch.opt as mto
        model = mto.restore_from_modelopt_state(model, blob['modelopt_state'])
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys and not [k for k in res.missing_keys if 'quantizer' not in k], res
        # quantizers that were disabled at save time are disabled in the restored state already
    else:
        plain = {k: v for k, v in sd.items() if 'quantizer' not in k}
        res = model.load_state_dict(plain, strict=False)
        assert not res.unexpected_keys and not res.missing_keys, res
    model = model.to(device).eval()
    pyramid = pyramid.to(device).eval()
    for p in list(model.parameters()) + list(pyramid.parameters()):
        p.requires_grad_(False)
    return model, pyramid, cfg, blob
