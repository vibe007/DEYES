"""The TensorRT Python module.  DEYES_TRT_PATH (colon list) goes first on sys.path, to use another TensorRT than the environment's."""
import os
import sys

if os.environ.get('DEYES_TRT_PATH'):
    _front = [p for p in os.environ['DEYES_TRT_PATH'].split(':') if p]
    sys.path[:] = _front + [p for p in sys.path if p not in _front]      # first, even if already on sys.path later
try:
    import tensorrt_bindings as trt  # noqa: F401
except ImportError:
    import tensorrt as trt  # noqa: F401
