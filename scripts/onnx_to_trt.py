#!/usr/bin/env python
"""Exported ONNX graph (scripts/export_onnx.py) -> TensorRT engine for one frame size.  Needs TensorRT >= 10.16: 10.13 miscompiles the
kernel pyramid of this graph (the fast path, scripts/fast_build.py, keeps it outside the engine).

  python scripts/onnx_to_trt.py --onnx onnx/deyes_interactive_cold_qdq.onnx --engine engines/interactive_onnx.plan --hw 1088x1920

INT8 layers are fixed by the Q/DQ nodes; everything else runs in FP16."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from deyes.deploy.fast.trt import trt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--onnx', required=True)
ap.add_argument('--engine', required=True)
ap.add_argument('--hw', default='1088x1920')
A = ap.parse_args()
h, w = map(int, A.hw.split('x'))
log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
net = builder.create_network(0)
parser = trt.OnnxParser(net, log)
assert parser.parse_from_file(A.onnx), [str(parser.get_error(i)) for i in range(parser.num_errors)]
cfg = builder.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_flag(trt.BuilderFlag.INT8)
profile = builder.create_optimization_profile()
for i in range(net.num_inputs):
    t = net.get_input(i)
    profile.set_shape(t.name, *[(1, t.shape[1], h, w)] * 3)
cfg.add_optimization_profile(profile)
engine = builder.build_serialized_network(net, cfg)
assert engine is not None, 'build failed'
os.makedirs(os.path.dirname(os.path.abspath(A.engine)), exist_ok=True)
with open(A.engine, 'wb') as f:
    f.write(engine)
print(f'wrote {A.engine}: {engine.nbytes / 2 ** 20:.0f} MB, TensorRT {trt.__version__}')
