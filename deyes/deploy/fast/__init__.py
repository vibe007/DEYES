"""Fast path (optional, NVIDIA only): INT8 TensorRT engine of the network with Triton plugin layers, plus Triton kernels for everything
around it (temporal reprojection, input assembly, window, kernel pyramid), driven from PyTorch.

  export.py    QAT checkpoint -> Q/DQ ONNX of the network
  surgery.py   ONNX rewrites
  plugin.py    the K7Blk TensorRT plugin (Python, Triton kernels)
  build.py     ONNX -> engine
  accumulate.py, assemble.py, window.py, pyramid.py    Triton kernels
  runtime.py   FastDenoiser

Versions it was validated with: requirements-deploy.txt."""
