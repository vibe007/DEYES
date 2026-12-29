"""QAT checkpoint -> ONNX of the DEYES network with Q/DQ nodes.

The graph is the network only: input `x` [1,C,H,W] (assembled as in `deyes.buffers.prepare`), outputs `w0..w5` (kernel-pyramid
weights per level) and `w6` (temporal kernels, default model).  Everything around it runs in Triton kernels (runtime.py).

Every quantized conv / linear of the trunk becomes a twin with torch.fake_quantize_* on its input (per tensor) and weight (per output
channel); the exporter turns them into QuantizeLinear / DequantizeLinear pairs.  Input ranges come from the checkpoint,
weight ranges are max |W| of the final weights.  ModelOpt is not needed here.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from deyes.deploy import quant as Q


class QDQ(nn.Module):
    """Exportable fake-quant twin of a Conv2d / Linear."""

    def __init__(self, mod, in_amax):
        super().__init__()
        self.conv = isinstance(mod, nn.Conv2d)
        self.weight = nn.Parameter(mod.weight.detach().clone(), requires_grad=False)
        self.bias = None if mod.bias is None else nn.Parameter(mod.bias.detach().clone(), requires_grad=False)
        if self.conv:
            self.args = mod.stride, mod.padding, mod.dilation, mod.groups
        self.register_buffer('s_in', (torch.tensor(float(in_amax)) / 127.0).clamp_min(1e-12))
        w_amax = self.weight.float().abs().reshape(self.weight.shape[0], -1).amax(1)
        self.register_buffer('s_w', (w_amax / 127.0).clamp_min(1e-12))

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, float(self.s_in), 0, -128, 127)
        w = torch.fake_quantize_per_channel_affine(self.weight, self.s_w, torch.zeros_like(self.s_w, dtype=torch.int32), 0, -128, 127)
        return F.conv2d(x, w, self.bias, *self.args) if self.conv else F.linear(x, w, self.bias)


def qdq_model(model, table):
    """Copy of `model` with every quantized layer of the checkpoint's {quantizer name: range} table replaced by QDQ."""
    m = copy.deepcopy(model)
    names = sorted({k.rsplit('.', 1)[0] for k in table})
    for name in names:
        parent, leaf = name.rsplit('.', 1)
        setattr(m.get_submodule(parent), leaf, QDQ(m.get_submodule(name), table[name + '.input_quantizer']['amax'][0]))
    return m, len(names)


class _Wrap(nn.Module):
    """forward(x) -> (w0, .., w5[, w6]); the module is named `m` so ONNX node names read /m/<module path>/...."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return tuple(self.m(x))


def export(qat_path, out_path):
    """Write the ONNX graph (dynamic H, W, multiples of 32); returns the model kind ('default' | 'interactive')."""
    model, _, cfg, blob = Q.load_qat(qat_path, device='cpu', fake_quant=False)
    qdq, n = qdq_model(model.float().eval(), blob['quantizers'])
    net = _Wrap(qdq.float().eval())
    x = torch.randn(1, model.in_ch, 256, 256, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        outs = [f'w{i}' for i in range(len(net(x)))]
        torch.onnx.export(net, (x,), out_path, input_names=['x'], output_names=outs, opset_version=17, dynamo=False, do_constant_folding=False,
                          dynamic_axes={'x': {2: 'H', 3: 'W'}, **{o: {2: f'H{o[1]}', 3: f'W{o[1]}'} for o in outs}})
    print(f'wrote {out_path}: {n} quantized layers, {model.in_ch} input channels, {len(outs)} outputs', flush=True)
    return Q.kind_of(cfg)
