"""Fast-path runtime: per-frame DEYES inference with the TensorRT engine of the network and Triton kernels around it.

  TrtEngine      a serialized engine on torch's current stream: persistent per-shape I/O buffers, one device-memory buffer shared by all
                 engines, HWC8 outputs exposed as NCHW views
  FastDenoiser   same interface as deyes.denoiser.Denoiser: one frame in, one frame out, recurrent state carried across frames

Precisions: the assembled input is bf16 (cast to the engine's fp16 input), the network runs INT8 / FP16, the pyramid computes in fp32 on
bf16-rounded inputs, the recurrent state and the accumulator are fp32."""
import ctypes
import os

import torch
import torch.nn.functional as F

from deyes import temporal as T
from deyes.build import load_checkpoint
from deyes.denoiser import stream

from . import plugin
from .accumulate import accumulate
from .assemble import assemble
from .pyramid import KPyr
from .trt import trt

_LOG = trt.Logger(trt.Logger.WARNING)
_T2T = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16, trt.int8: torch.int8, trt.int32: torch.int32}
_MEM = {'buf': None, 'ctxs': []}


def _shared_mem(ctx, size):
    b = _MEM['buf']
    if b is None or b.numel() < size:      # grow: re-point every context at the new buffer
        _MEM['buf'] = b = torch.empty(max(size, 256), dtype=torch.uint8, device='cuda')
        for c in _MEM['ctxs']:
            c.device_memory = b.data_ptr()
    ctx.device_memory = b.data_ptr()
    _MEM['ctxs'].append(ctx)


class TrtEngine:
    """A network engine (input `x` [1,C,H,W], outputs w0..w5 (+ w6, the TK head)).  Call: engine(x) -> list of outputs
    (fp16 NCHW tensors or HWC8 views; valid until the next call with the same shape)."""

    def __init__(self, path):
        store = f'{path}.k7w'                  # plugin weights, written next to the engine by build.py
        if os.path.isdir(store):
            plugin.set_store(store)
        self.path = str(path)
        self.rt = trt.Runtime(_LOG)
        with open(path, 'rb') as f:
            self.eng = self.rt.deserialize_cuda_engine(f.read())
        assert self.eng is not None, f'cannot deserialise {path} (TensorRT {trt.__version__}; plugin weights {store})'
        # one device-memory (scratch) buffer shared by every engine (they run in sequence on one stream)
        self.ctx = self.eng.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        _shared_mem(self.ctx, self.eng.device_memory_size_v2)
        # TensorRT 10.13 aborts (invalid free in ~PyIPluginV3Impl) when a context or engine with Python plugins is destroyed: an extra
        # reference keeps both until the process ends
        for x in (self.ctx, self.eng):
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(x))
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.inputs = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dt = {n: _T2T[self.eng.get_tensor_dtype(n)] for n in names}
        # On the default stream TensorRT runs the engine on an internal stream but hands Python plugins stream 0, which does not wait
        # for it -> run on a private stream joined by events both ways
        self._stream = torch.cuda.Stream()
        self._buf = {}

    def _bufs(self, shapes):
        key = tuple(shapes)
        if key not in self._buf:
            self._buf.clear()           # keep only the current shape's I/O buffers
        if key not in self._buf:
            for n, s in zip(self.inputs, shapes):
                self.ctx.set_input_shape(n, s)
            ins = [torch.empty(s, dtype=self.dt[n], device='cuda') for n, s in zip(self.inputs, shapes)]
            outs, raws = [], []
            for n in self.outputs:
                shp = tuple(self.ctx.get_tensor_shape(n))
                if self.eng.get_tensor_format(n) == trt.TensorFormat.HWC8:
                    # an HWC8 output (fp16, channels padded to 8) is [N, H, W, Cpad] in memory; the caller gets the NCHW view
                    B_, C_, H_, W_ = shp
                    Cp = (C_ + 7) // 8 * 8
                    raw = torch.empty(B_, H_, W_, Cp, dtype=self.dt[n], device='cuda')
                    raws.append(raw)
                    outs.append(raw[..., :C_].permute(0, 3, 1, 2))
                else:
                    t = torch.empty(shp, dtype=self.dt[n], device='cuda')
                    raws.append(t)
                    outs.append(t)
            self._buf[key] = (ins, outs, raws)
        ins, outs, raws = self._buf[key]
        for n, s, t in zip(self.inputs, shapes, ins):
            self.ctx.set_input_shape(n, s)
            self.ctx.set_tensor_address(n, t.data_ptr())
        for n, t in zip(self.outputs, raws):
            self.ctx.set_tensor_address(n, t.data_ptr())
        return ins, outs

    def run(self, *tensors):
        ins, outs = self._bufs([tuple(t.shape) for t in tensors])
        for n, b, t in zip(self.inputs, ins, tensors):
            if t.dtype == self.dt[n] and t.is_contiguous():
                self.ctx.set_tensor_address(n, t.data_ptr())     # bind the producer's tensor (no copy); TRT reads it on this stream
            else:
                self.ctx.set_tensor_address(n, b.data_ptr())
                b.copy_(t)
        cur = torch.cuda.current_stream()
        if cur.cuda_stream == 0:
            s = self._stream
            s.wait_stream(cur)
            ok = self.ctx.execute_async_v3(s.cuda_stream)
            cur.wait_stream(s)
        else:
            ok = self.ctx.execute_async_v3(cur.cuda_stream)
        assert ok, 'execute_async_v3 failed'
        return outs

    def __call__(self, x):
        return self.run(x)


class FastDenoiser:
    def __init__(self, ckpt, engine, engine_cold=None, device='cuda'):
        """ckpt: the checkpoint the engine was built from, or the released FP32 one (recipe and window fuser; the network's weights are
        inside the engine).  engine_cold: DEYES-default's `_cold` engine for frames without neighbours."""
        self.device = torch.device(device)
        model, pyramid, self.cfg = load_checkpoint(ckpt, device=self.device)
        self.engine = TrtEngine(engine)
        self.engine_cold = TrtEngine(engine_cold) if engine_cold else self.engine
        self.reproject = torch.compile(T.reproject, dynamic=False, mode='max-autotune-no-cudagraphs')
        self.pyramid = KPyr(pyramid.hdr_tau)
        self.window = None
        if self.cfg['window_pm3']:
            from .window import WindowBranch
            self.window = WindowBranch(model.window_fuser.to(torch.bfloat16), self.cfg['mu'])
        self.reset()

    def reset(self):
        """Forget all history (call at camera cuts and between shots)."""
        self.state = self.acc_state = None

    @torch.no_grad()
    def step(self, batch, spp, win_nb=None, host=None, cold=False, ev=None):
        """batch: one frame (see deyes.buffers), batch size 1; spp: its sample count; win_nb: {k: frame i+k} for the k in -3..3 that exist
        (DEYES-default; device tensors, kept by the caller while they are in the window); cold=True: reset first and use engine_cold.
        host: (frame, {k: frame}) with CPU camera data, avoids a device sync.  ev: four torch.cuda.Event, recorded at the start, after
        the host-to-device copy, before and after network + pyramid.  Returns linear RGB [1,3,H,W]."""
        cfg, dev = self.cfg, self.device
        if cold:
            self.reset()
        rec = (lambda i: ev[i].record()) if ev is not None else (lambda i: None)
        rec(0)
        batch = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        rad_lin = T.buf(batch, 'color', dev).contiguous()
        rec(1)
        a_t, valid, self.acc_state, prev_aov = accumulate(self.acc_state, batch, rad_lin, T.aov_planes(batch, dev), cfg['acc_alpha'],
                                                          cfg['geo_tol'], cfg['geo_ndot'])
        geo, tk_nb = T.geometry_slices(prev_aov, valid, rad_lin), None
        if self.window is not None:
            nbrs = {} if cold else {k: v for k, v in (win_nb or {}).items() if v is not None}
            geo, tk_nb = self.window(batch, rad_lin, geo, nbrs, host)
        keep = float(self.state is not None)
        reproj, grid = self.reproject(T.zeros_state(rad_lin) if self.state is None else self.state, batch, dev)
        history_valid = T.validity_mask(grid) * keep
        prev_color, prev_output = reproj[:, :3] * history_valid, reproj[:, 3:] * history_valid
        x = assemble(batch, rad_lin, torch.cat([a_t, prev_color], 1), keep, valid, spp, geo, cfg)
        h, w = rad_lin.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        rad = rad_lin

        def pad(t):
            return F.pad(t, (0, pw, 0, ph), mode='reflect')
        if ph or pw:
            x, rad, prev_color, prev_output, history_valid = (pad(t) for t in (x, rad, prev_color, prev_output, history_valid))
        rec(2)
        if tk_nb is not None and (ph or pw):
            tk_nb = tuple(pad(t.flatten(1, 2)).view(*t.shape[:3], h + ph, w + pw) for t in tk_nb)
        weights = (self.engine_cold if cold else self.engine)(x)
        out, color = self.pyramid(weights, rad, prev_color, prev_output, history_valid, tk_nb)
        self.state = torch.cat([color[..., :h, :w], out[..., :h, :w]], dim=1)
        rec(3)
        return self.state[:, 3:6]

    def denoise_sequence(self, frames, spp, render_hw=None):
        """As deyes.denoiser.Denoiser.denoise_sequence."""
        if render_hw is not None:
            T.set_render_size(render_hw)
        self.reset()

        def on_device():
            for f in frames:
                yield {k: v.to(self.device) if torch.is_tensor(v) and v.dim() >= 4 else v for k, v in f.items()}
        yield from stream(self.step, on_device(), spp, self.window is not None)
