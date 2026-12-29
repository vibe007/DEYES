#!/usr/bin/env python
"""Export DEYES as one ONNX graph for any frame size (opset 17): render buffers in, denoised linear radiance out.

  python scripts/export_onnx.py --ckpt weights/deyes_interactive.pt --out onnx/deyes_interactive_cold_fp32.onnx     # fp32
  python scripts/export_onnx.py --qat weights/deyes_interactive_qat.pt --out onnx/deyes_interactive_cold_qdq.onnx  # INT8 (Q/DQ nodes)

Single frames without history by default; --warm adds motion and the recurrent state (interactive model).  Inputs and state:
docs/onnx.md.  --check HxW,... compares ONNX Runtime (CPU) with PyTorch at these sizes."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='', help='released DEYES checkpoint -> float graph')
ap.add_argument('--qat', default='', help='QAT checkpoint (scripts/qat.py) -> INT8 graph')
ap.add_argument('--out', required=True)
ap.add_argument('--check', default='', help='comma list of HxW to compare ORT-CPU vs torch, e.g. 17x23,1080x1920')
ap.add_argument('--warm', action='store_true', help='the recurrent (warm) interactive graph: + motion, prev_depth, rot, state, astate, hist')
A = ap.parse_args()
assert bool(A.ckpt) != bool(A.qat)

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402
from onnx import numpy_helper  # noqa: E402

from deyes.build import load_checkpoint  # noqa: E402
from deyes.deploy.cold import ColdDEYES, freeze  # noqa: E402
from deyes.deploy.warm import WarmDEYES  # noqa: E402

torch.set_num_threads(8)
NAMES = ['color', 'depth', 'normal', 'diffuse', 'spp_plane']
OUTS = ['out']
if A.warm:
    NAMES += ['motion', 'prev_depth', 'rot', 'state', 'astate', 'hist']
    OUTS += ['state_out', 'astate_out']


def build():
    if A.ckpt:
        model, pyramid, cfg = load_checkpoint(A.ckpt)
    else:
        from deyes.deploy.quant import load_qat
        model, pyramid, cfg, _ = load_qat(A.qat, fake_quant=True)
    freeze(model, pyramid)
    return (WarmDEYES if A.warm else ColdDEYES)(model, pyramid, cfg).eval().fold_for_export()


def sample(H, W, seed=0, spp_plane=-0.3):
    g = torch.Generator().manual_seed(seed)
    c = torch.rand(1, 3, H, W, generator=g) ** 3 * 8                     # HDR-ish
    n = torch.nn.functional.normalize(torch.randn(1, 3, H, W, generator=g), dim=1)
    x = (c, torch.rand(1, 1, H, W, generator=g), n, torch.rand(1, 3, H, W, generator=g), torch.full((1, 1, H, W), spp_plane))
    if not A.warm:
        return x
    ang = 0.05
    rot = torch.tensor([[[1.0, 0, 0], [0, float(np.cos(ang)), -float(np.sin(ang))], [0, float(np.sin(ang)), float(np.cos(ang))]]])
    st = torch.cat([c * 0.9, c * 0.7], 1)
    ast = torch.cat([c * 0.95, c.mean(1, keepdim=True) ** 2, x[1], n, x[3] * 2 - 1], 1)
    return x + ((torch.rand(1, 2, H, W, generator=g) - 0.5) * 6, x[1] * 0.98, rot, st, ast, torch.ones(1))


def fold_weight_q(m):
    """QuantizeLinear(float initializer W) -> int8 initializer; a following Transpose of the DQ output (Linear as MatMul)
    is folded into the initializer as well (DQ axis remapped).  Returns the number of folded weights."""
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    consts = {n.output[0]: n for n in g.node if n.op_type == 'Constant'}

    def const(name):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        if name in consts:
            return numpy_helper.to_array(consts[name].attribute[0].t)
        return None
    drop, folded = [], 0
    for q in [n for n in g.node if n.op_type == 'QuantizeLinear']:
        w = const(q.input[0])
        if w is None or w.ndim < 2:
            continue
        s, zp = const(q.input[1]), const(q.input[2]) if len(q.input) > 2 else None
        axis = next((a.i for a in q.attribute if a.name == 'axis'), 1)
        assert zp is None or not np.any(zp), 'symmetric quantization expected'
        shp = [1] * w.ndim
        if s.ndim:
            shp[axis] = -1
        qw = np.clip(np.rint(w / s.reshape(shp)), -128, 127).astype(np.int8)      # rint = round half to even (ONNX)
        dqs = cons[q.output[0]]
        assert len(dqs) == 1 and dqs[0].op_type == 'DequantizeLinear', [d.op_type for d in dqs]
        dq = dqs[0]
        nxt = cons.get(dq.output[0], [])
        if len(nxt) == 1 and nxt[0].op_type == 'Transpose' and qw.ndim == 2:
            perm = list(next(a.ints for a in nxt[0].attribute if a.name == 'perm'))
            qw = np.ascontiguousarray(qw.transpose(perm))
            new_axis = perm.index(axis)
            for a in dq.attribute:
                if a.name == 'axis':
                    a.i = new_axis
            if not any(a.name == 'axis' for a in dq.attribute):
                dq.attribute.append(onnx.helper.make_attribute('axis', new_axis))
            for c in cons.get(nxt[0].output[0], []):
                for k, inp in enumerate(c.input):
                    if inp == nxt[0].output[0]:
                        c.input[k] = dq.output[0]
            drop.append(nxt[0])
        wname = q.input[0] + '_int8'
        g.initializer.append(numpy_helper.from_array(qw, wname))
        zname = wname + '_zp'
        g.initializer.append(numpy_helper.from_array(np.zeros(s.shape, np.int8), zname))
        dq.input[0] = wname
        if len(dq.input) > 2:
            dq.input[2] = zname
        else:
            dq.input.append(zname)
        drop.append(q)
        folded += 1
    for n in drop:
        g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    for i in list(g.initializer):
        if i.name not in used:
            g.initializer.remove(i)
    for n in [n for n in g.node if n.op_type == 'Constant' and n.output[0] not in used]:
        g.node.remove(n)
    return folded


cm = build()
inp = sample(96, 160)
da = {n: {2: 'H', 3: 'W'} for n in NAMES + OUTS if n not in ('rot', 'hist')}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
qdq = bool(A.qat)
with torch.no_grad():
    torch.onnx.export(cm, inp, A.out, input_names=NAMES, output_names=OUTS, opset_version=17, dynamo=False,
                      do_constant_folding=True, dynamic_axes=da)
m = onnx.load(A.out)
nf = fold_weight_q(m) if qdq else 0
cfg = cm.cfg
meta = {'model': 'default' if cfg['window_pm3'] else 'interactive', 'precision': 'int8' if qdq else 'fp32', 'mode': 'warm' if A.warm else 'cold',
        'spp_plane': f"2*log2(clamp(min(spp,{cfg['spp_plane_max_train']}),1,{cfg['spp_cap']}))/log2({cfg['spp_cap']})-1"}
for k, v in meta.items():
    e = m.metadata_props.add()
    e.key, e.value = k, str(v)
onnx.checker.check_model(m)
onnx.save(m, A.out)
print(f'wrote {A.out}: {len(m.graph.node)} nodes, {os.path.getsize(A.out) / 2 ** 20:.0f} MB, {nf} INT8 weights', flush=True)
if A.check:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    s = ort.InferenceSession(A.out, so, providers=['CPUExecutionProvider'])
    for k, hw in enumerate(A.check.split(',')):
        h, w = (int(v) for v in hw.split('x'))
        x = sample(h, w, seed=k + 1, spp_plane=float(np.linspace(-1, 1, 7)[k % 7]))
        with torch.no_grad():
            r = cm(*x)
            r = (r[0] if A.warm else r).numpy()
        o = s.run(None, {n: t.numpy() for n, t in zip(NAMES, x)})[0]
        rel = float(np.sqrt(np.mean((o - r) ** 2) / np.mean(r ** 2)))
        print(f'{hw}: relative RMSE {rel:.2e}, max difference {np.abs(o - r).max():.3g}', flush=True)
