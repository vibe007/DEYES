#!/usr/bin/env python
"""QAT checkpoint -> INT8 TensorRT engines of the fast path (deyes/deploy/fast), one per frame size.

  python scripts/fast_build.py --qat weights/deyes_interactive_qat.pt --out engines --name interactive --hw 1024x1920

Writes OUT/NAME_<H>x<W>.plan (H, W padded to a multiple of 32) with its plugin weights NAME_<H>x<W>.plan.k7w/, and for the default model
also NAME_cold_<H>x<W>.plan, used for frames without history.  Intermediate ONNX graphs go to OUT/onnx/.  An engine only works with
the GPU, driver and TensorRT version it was built with."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import onnx  # noqa: E402

from deyes.deploy.fast import surgery  # noqa: E402
from deyes.deploy.fast.export import export  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--qat', required=True)
ap.add_argument('--out', default='engines')
ap.add_argument('--name', required=True)
ap.add_argument('--hw', nargs='+', default=['1024x1920'], help='frame sizes HxW')
ap.add_argument('--onnx-only', action='store_true')
A = ap.parse_args()

onnx_dir = os.path.join(A.out, 'onnx')
store = os.path.join(onnx_dir, 'k7w')
os.makedirs(onnx_dir, exist_ok=True)
qdq = os.path.join(onnx_dir, f'{A.name}_qdq.onnx')
kind = export(A.qat, qdq)
for suffix in ('', '_cold') if kind == 'default' else ('',):
    graph = os.path.join(onnx_dir, f'{A.name}{suffix}.onnx')
    onnx.save(surgery.deploy_graph(onnx.load(qdq), kind, store, cold=bool(suffix)), graph)
    if A.onnx_only:
        continue
    from deyes.deploy.fast.build import build
    for hw in A.hw:
        h, w = (-(-int(v) // 32) * 32 for v in hw.split('x'))
        build(graph, os.path.join(A.out, f'{A.name}{suffix}_{h}x{w}.plan'), store, (h, w))
