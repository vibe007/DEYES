"""ONNX (after surgery.py) -> TensorRT engine:
  * FP16 + INT8 (the Q/DQ nodes fix the INT8 layers, everything else is FP16); /m/lat.3/ pinned to FP32 (range of its conv output);
  * FP16 inputs and outputs; every build re-times its tactics (no timing cache);
  * one fixed frame size per engine.
The plugin weights the graph references are copied to `<engine>.k7w/`; keep that directory next to the engine."""
import os
import shutil
import time

import onnx

from . import plugin
from . import surgery as S
from .trt import trt


FP32_LAYERS = '/m/lat.3/'


def build(onnx_path, engine_path, store, hw):
    """hw: (H, W) of the engine, multiples of 32; store: the plugin-weight store the ONNX was written with."""
    kid_list = S.kids(onnx.load(onnx_path, load_external_data=False))
    plugin.set_store(store)
    plugin.warmup(store, kid_list)              # compile the Triton kernels before TensorRT times the plugin formats
    lg = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(lg)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, lg)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError('ONNX parse failed: ' + '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 24 << 30)
    cfg.builder_optimization_level = 3
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.INT8)
    for i in range(net.num_inputs):
        net.get_input(i).dtype = trt.float16
    for i in range(net.num_outputs):
        net.get_output(i).dtype = trt.float16
    skip = (trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.SHUFFLE, trt.LayerType.SLICE, trt.LayerType.CONCATENATION,
            trt.LayerType.GATHER)
    for i in range(net.num_layers):
        L = net.get_layer(i)
        if FP32_LAYERS not in L.name or L.type in skip:
            continue
        if not all(L.get_output_type(j) in (trt.float32, trt.float16, trt.bfloat16) for j in range(L.num_outputs)):
            continue
        L.precision = trt.float32
        for j in range(L.num_outputs):
            L.set_output_type(j, trt.float32)
    cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    prof = builder.create_optimization_profile()
    for i in range(net.num_inputs):
        t = net.get_input(i)
        prof.set_shape(t.name, *[(1, t.shape[1], *hw)] * 3)
    cfg.add_optimization_profile(prof)
    cfg.set_timing_cache(cfg.create_timing_cache(b''), ignore_mismatch=False)
    t1 = time.time()
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError('TensorRT build failed')
    bt = time.time() - t1
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, 'wb') as f:
        f.write(ser)
    ks = engine_path + '.k7w'
    os.makedirs(ks, exist_ok=True)
    for k in kid_list:
        shutil.copy2(os.path.join(store, f'{k}.npz'), os.path.join(ks, f'{k}.npz'))
    print(f'wrote {engine_path}: {ser.nbytes / 1e6:.0f} MB, built in {bt:.0f} s, TensorRT {trt.__version__}', flush=True)
