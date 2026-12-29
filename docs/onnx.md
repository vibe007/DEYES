# ONNX graphs

`scripts/export_onnx.py` writes one opset-17 graph per model and precision. It takes any frame size (`H`, `W` >= 16, batch 1, NCHW
float32) and pads to a multiple of 32 internally. The INT8 graph stores the encoder as Q/DQ nodes, which TensorRT (>= 10.16), ONNX Runtime
and OpenVINO turn into INT8 kernels. Not covered: DEYES-default with history (it reads three future frames; use the PyTorch `Denoiser`
or the fast path).

## Single frame

| input | shape | content |
|---|---|---|
| `color` | [1,3,H,W] | linear radiance, mean of the samples; no exposure, no tonemap |
| `depth` | [1,1,H,W] | log(1 + 1/d), d = distance from the camera to the first hit; 0 for background |
| `normal` | [1,3,H,W] | first-hit normal along the camera's forward (into the scene), right and up axes |
| `diffuse` | [1,3,H,W] | first-hit albedo in [0, 1] |
| `spp_plane` | [1,1,H,W] | constant 2 * log2(min(spp, 128)) / 9 - 1 |

Output `out` [1,3,H,W]: denoised linear radiance.

## With history (`--warm`, DEYES-interactive)

| input | shape | content |
|---|---|---|
| `motion` | [1,2,H,W] | (row, column) in pixels, previous minus current position |
| `prev_depth` | [1,1,H,W] | log(1 + 1/d) of the same surface point seen from the previous camera (`depth` if unknown) |
| `rot` | [1,3,3] | B_now B_prev^T, B = rows forward, right, up of the camera in world space |
| `state` | [1,6,H,W] | `state_out` of the previous frame |
| `astate` | [1,11,H,W] | `astate_out` of the previous frame |
| `hist` | [1] | 1; 0 on the first frame, after a cut or a change of size (then the states may be zero) |

The additional outputs `state_out` and `astate_out` go into the next call.
