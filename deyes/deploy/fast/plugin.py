"""K7Blk: the fused ConvNeXt MLP half-block as a TensorRT IPluginV3 written in Python, whose enqueue launches a Triton kernel.

    out = r + gamma * (pw2(GELU(pw1(LN_c(y)))) + b2)        y = depthwise-conv output, r = block input (residual)

One plugin op type `K7Blk` (namespace "", version "1") with four modes, chosen by the weights it carries:
  * MLP   (inputs y, r):    the half-block above (LN fp32 statistics -> fp16 -> tensor-core pw1 (fp32 acc) + b1 -> erf-GELU -> fp16
                            -> pw2 (fp32 acc) + b2 -> gamma -> + r -> fp16);
  * MLPA  (inputs y, r, a): MLP followed by a separate fp16 add, out = fp16(fp16(block) + a) (folds the stage-0 + aux-tap Add);
  * DW    (input x):        depthwise 7x7 conv (fp16-rounded output, as TensorRT's conv) + MLP, NHWC only (narrow decoder blocks);
  * LN    (input x):        channel LayerNorm on NCHW/NHWC without permutes (stems, laterals, bypass norms).
ONNX nodes of op type K7Blk (written by `surgery.k7_blocks`) become plugin layers once this module is imported (import registers the
creator).  Formats: fp16, LINEAR (NCHW) or HWC8 (NHWC for C % 8 == 0); TensorRT picks the combination; one kernel serves both through
(row, col) strides.

Weights cannot travel as plugin fields: TensorRT 10.13's Python `PluginField.data` getter returns the first element repeated for
arrays.  They live in a content-addressed weight store next to the engine (`<engine>.k7w/<kid>.npz`, written by the builder); the only
field is the scalar int32 `kid`.  Call `set_store(dir)` (or set DEYES_K7_STORE) BEFORE building or deserialising an engine; the
engine runtime (`runtime.TrtEngine`) does this from the engine path.
"""
import os

import numpy as np
import torch
import triton
import triton.language as tl

from .trt import trt

NAME, VERSION, NS = 'K7Blk', '1', ''
# per-C launch config (BM, HC, warps, stages) of the MLP kernels
CFG = {32: (64, 128, 4, 2), 48: (64, 64, 4, 2), 96: (32, 64, 4, 2)}
DWCFG = {32: (32, 2, 64, 4, 2), 24: (32, 2, 64, 4, 2), 16: (32, 2, 64, 4, 2), 48: (16, 4, 64, 4, 2)}   # (TW, TH, HC, warps, stages)
_STORE = {'dir': os.environ.get('DEYES_K7_STORE', '')}


def set_store(path):
    """Directory of the K7 weight store (<kid>.npz) used by every plugin created from now on (build or deserialise)."""
    _STORE['dir'] = str(path)


def store():
    return _STORE['dir']


class _P:
    """duck-typed device pointer for Triton (data_ptr + dtype)."""
    __slots__ = ('p', 'dtype')

    def __init__(self, p, dtype=torch.float16):
        self.p = int(p)
        self.dtype = dtype

    def data_ptr(self):
        return self.p


# ------------------------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _mlp_kernel(y, xres, out, lnw, lnb, w1, b1, w2, b2, gam, N, SR, SC, C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr,
                HC: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, CP)
    rm = rows < N
    cm = cols < C
    m2 = rm[:, None] & cm[None, :]
    v = tl.load(y + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    mean = tl.sum(v, 1) / C
    d = tl.where(m2, v - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    xn = d * (1.0 / tl.sqrt(var + EPS))[:, None]
    xn = xn * tl.load(lnw + cols, mask=cm, other=0.0)[None, :] + tl.load(lnb + cols, mask=cm, other=0.0)[None, :]
    xn = xn.to(tl.float16)
    acc = tl.zeros([BM, CP], tl.float32)
    hc = tl.arange(0, HC)
    for c0 in tl.static_range(0, HID, HC):
        wa = tl.load(w1 + cols[:, None] * HID + (c0 + hc)[None, :], mask=cm[:, None], other=0.0)          # [CP, HC] (W1^T)
        h = tl.dot(xn, wa) + tl.load(b1 + c0 + hc)[None, :]
        h = (0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))).to(tl.float16)
        wb = tl.load(w2 + (c0 + hc)[:, None] * C + cols[None, :], mask=cm[None, :], other=0.0)            # [HC, CP] (W2^T)
        acc = tl.dot(h, wb, acc)
    acc = acc + tl.load(b2 + cols, mask=cm, other=0.0)[None, :]
    r = tl.load(xres + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    o = r + tl.load(gam + cols, mask=cm, other=0.0)[None, :] * acc
    tl.store(out + rows[:, None] * SR + cols[None, :] * SC, o.to(tl.float16), mask=m2)


@triton.jit
def _mlpa_kernel(y, xres, xadd, out, lnw, lnb, w1, b1, w2, b2, gam, N, SR, SC, C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr,
                 HC: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    """_mlp_kernel + a third input added AFTER the block output is rounded to fp16 (exactly the separate fp16 Add the engine ran)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, CP)
    rm = rows < N
    cm = cols < C
    m2 = rm[:, None] & cm[None, :]
    v = tl.load(y + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    mean = tl.sum(v, 1) / C
    d = tl.where(m2, v - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    xn = d * (1.0 / tl.sqrt(var + EPS))[:, None]
    xn = xn * tl.load(lnw + cols, mask=cm, other=0.0)[None, :] + tl.load(lnb + cols, mask=cm, other=0.0)[None, :]
    xn = xn.to(tl.float16)
    acc = tl.zeros([BM, CP], tl.float32)
    hc = tl.arange(0, HC)
    for c0 in tl.static_range(0, HID, HC):
        wa = tl.load(w1 + cols[:, None] * HID + (c0 + hc)[None, :], mask=cm[:, None], other=0.0)
        h = tl.dot(xn, wa) + tl.load(b1 + c0 + hc)[None, :]
        h = (0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))).to(tl.float16)
        wb = tl.load(w2 + (c0 + hc)[:, None] * C + cols[None, :], mask=cm[None, :], other=0.0)
        acc = tl.dot(h, wb, acc)
    acc = acc + tl.load(b2 + cols, mask=cm, other=0.0)[None, :]
    r = tl.load(xres + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    o = (r + tl.load(gam + cols, mask=cm, other=0.0)[None, :] * acc).to(tl.float16).to(tl.float32)
    a = tl.load(xadd + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    tl.store(out + rows[:, None] * SR + cols[None, :] * SC, (o + a).to(tl.float16), mask=m2)


@triton.jit
def _ln_kernel(x, out, lnw, lnb, N, SR, SC, C: tl.constexpr, CP: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    """per-pixel LayerNorm over C channels (fp32 statistics, fp16 out), (row, col) strides as _mlp_kernel."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, CP)
    rm = rows < N
    cm = cols < C
    m2 = rm[:, None] & cm[None, :]
    v = tl.load(x + rows[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    mean = tl.sum(v, 1) / C
    d = tl.where(m2, v - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    y = d * (1.0 / tl.sqrt(var + EPS))[:, None]
    y = y * tl.load(lnw + cols, mask=cm, other=0.0)[None, :] + tl.load(lnb + cols, mask=cm, other=0.0)[None, :]
    tl.store(out + rows[:, None] * SR + cols[None, :] * SC, y.to(tl.float16), mask=m2)


@triton.jit
def _dwmlp_kernel(x, out, dww, dwb, lnw, lnb, w1, b1, w2, b2, gam, H, W, SR, SC, C: tl.constexpr, CP: tl.constexpr,
                  HID: tl.constexpr, HC: tl.constexpr, TW: tl.constexpr, TH: tl.constexpr, EPS: tl.constexpr):
    """fused depthwise 7x7 + LN + MLP + gamma + residual over a TH x TW pixel tile, all C channels."""
    BM: tl.constexpr = TH * TW
    tx = tl.program_id(0)
    ty = tl.program_id(1)
    i = tl.arange(0, BM)
    py = ty * TH + i // TW
    px = tx * TW + i % TW
    cols = tl.arange(0, CP)
    cm = cols < C
    rm = (py < H) & (px < W)
    acc = tl.zeros([BM, CP], tl.float32)
    for t in tl.static_range(49):
        qy = py + (t // 7 - 3)
        qx = px + (t % 7 - 3)
        ok = rm & (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
        v = tl.load(x + (qy * W + qx)[:, None] * SR + cols[None, :] * SC, mask=ok[:, None] & cm[None, :], other=0.0).to(tl.float32)
        acc += v * tl.load(dww + t * CP + cols)[None, :]
    acc += tl.load(dwb + cols)[None, :]
    m2 = rm[:, None] & cm[None, :]
    v = acc.to(tl.float16).to(tl.float32)                     # the engine's dw output is fp16
    v = tl.where(m2, v, 0.0)
    mean = tl.sum(v, 1) / C
    d = tl.where(m2, v - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    xn = d * (1.0 / tl.sqrt(var + EPS))[:, None]
    xn = xn * tl.load(lnw + cols, mask=cm, other=0.0)[None, :] + tl.load(lnb + cols, mask=cm, other=0.0)[None, :]
    xn = xn.to(tl.float16)
    o = tl.zeros([BM, CP], tl.float32)
    hc = tl.arange(0, HC)
    for c0 in tl.static_range(0, HID, HC):
        wa = tl.load(w1 + cols[:, None] * HID + (c0 + hc)[None, :], mask=cm[:, None], other=0.0)
        h = tl.dot(xn, wa) + tl.load(b1 + c0 + hc)[None, :]
        h = (0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))).to(tl.float16)
        wb = tl.load(w2 + (c0 + hc)[:, None] * C + cols[None, :], mask=cm[None, :], other=0.0)
        o = tl.dot(h, wb, o)
    o = o + tl.load(b2 + cols, mask=cm, other=0.0)[None, :]
    pix = py * W + px
    r = tl.load(x + pix[:, None] * SR + cols[None, :] * SC, mask=m2, other=0.0).to(tl.float32)
    res = r + tl.load(gam + cols, mask=cm, other=0.0)[None, :] * o
    tl.store(out + pix[:, None] * SR + cols[None, :] * SC, res.to(tl.float16), mask=m2)


# ------------------------------------------------------------------------------------------------------------------ plugin
class K7Plugin(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
    def __init__(self, fc=None, phase=None):
        trt.IPluginV3.__init__(self)
        trt.IPluginV3OneCore.__init__(self)
        trt.IPluginV3OneBuild.__init__(self)
        trt.IPluginV3OneRuntime.__init__(self)
        self.num_outputs = 1
        self.plugin_namespace = NS
        self.plugin_name = NAME
        self.plugin_version = VERSION
        self.f = {}
        self.kid = None
        self.dev = None
        self.shape = None
        self.fmt = None
        if fc is not None:
            for x in fc:
                if x.name == 'kid':
                    self.kid = int(np.array(x.data).ravel()[0])
            assert self.kid is not None, 'K7Blk: no kid field'
            path = os.path.join(_STORE['dir'], f'{self.kid}.npz')
            assert os.path.exists(path), f'K7Blk: weight store entry {path} missing (set_store / DEYES_K7_STORE)'
            z = np.load(path)
            self.f = {k: z[k].astype(np.float32) for k in z.files}
        self._kid_arr = np.array([self.kid if self.kid is not None else 0], dtype=np.int32)     # kept alive for serialisation

    # ---- core / build
    def get_capability_interface(self, type):
        return self

    def get_output_data_types(self, input_types):
        return [input_types[0]]

    def get_output_shapes(self, inputs, shape_inputs, expr_builder):
        return [trt.DimsExprs(inputs[-1])]      # MLP: [y, r(, a)] -> r's shape (a has it too); DW / LN: [x] -> x's shape

    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([trt.PluginField('kid', self._kid_arr, trt.PluginFieldType.INT32)])

    def configure_plugin(self, inp, out):
        pass

    def supports_format_combination(self, pos, in_out, num_inputs):
        d = in_out[pos].desc
        if d.type != trt.DataType.HALF:
            return False
        if d.format not in (trt.TensorFormat.LINEAR, trt.TensorFormat.HWC8):
            return False
        if pos > 0 and d.format != in_out[0].desc.format:
            return False
        if 'dww' in self.f and d.format != trt.TensorFormat.HWC8:      # DW mode: NHWC only (NCHW dw in Triton is 3x slower)
            return False
        return True

    def get_workspace_size(self, inp, out):
        return 0

    def get_valid_tactics(self):
        return []

    def set_tactic(self, tactic):
        pass

    # ---- runtime
    def on_shape_change(self, inp, out):
        self.shape = tuple(inp[-1].dims)
        self.fmt = inp[0].format

    def attach_to_context(self, context):
        return self.clone()

    def clone(self):
        c = K7Plugin()
        c.f = self.f
        c.kid = self.kid
        c._kid_arr = self._kid_arr
        c.dev = None
        c.shape, c.fmt = self.shape, self.fmt
        return c

    def _weights(self):
        if self.dev is None:
            def g(k):
                return torch.from_numpy(self.f[k]).cuda()
            C = self.f['lnw'].size
            if 'b1' not in self.f:      # LN mode
                self.dev = dict(lnw=g('lnw'), lnb=g('lnb'), ln=True)
                torch.cuda.synchronize()
                self.C, self.HID, self.eps = C, 0, float(self.f['eps'][0])
                return self.dev
            HID = self.f['b1'].size
            self.dev = dict(lnw=g('lnw'), lnb=g('lnb'), w1t=g('w1t').view(C, HID).half().contiguous(), b1=g('b1'),
                            w2t=g('w2t').view(HID, C).half().contiguous(), b2=g('b2'), gam=g('gam'))
            torch.cuda.synchronize()
            self.C, self.HID, self.eps = C, HID, float(self.f['eps'][0])
            if 'dww' in self.f:
                CP = triton.next_power_of_2(C)
                w = torch.zeros(49, CP, device='cuda')
                w[:, :C] = g('dww').view(C, 49).t().half().float()
                b = torch.zeros(CP, device='cuda')
                b[:C] = g('dwb').half().float()
                self.dev['dww'], self.dev['dwb'] = w.contiguous(), b
                torch.cuda.synchronize()
        return self.dev

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        P = self._weights()
        B, C, H, W = tuple(input_desc[-1].dims)
        assert B == 1 and C == self.C, ((B, C, H, W), self.C)
        N = H * W
        if input_desc[0].format == trt.TensorFormat.HWC8:
            assert C % 8 == 0
            SR, SC = C, 1
        else:
            SR, SC = 1, N
        BM, HC, wp, sg = CFG.get(C, (32, 64, 4, 2))
        HC = min(HC, max(self.HID, 16))
        while self.HID and self.HID % HC:      # the hidden loop needs HC | HID
            HC //= 2
        CP = triton.next_power_of_2(C)
        with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
            if 'ln' in P:
                BM, wp = (64 if C <= 64 else 32, 4)
                _ln_kernel[(triton.cdiv(N, BM),)](_P(inputs[0]), _P(outputs[0]), P['lnw'], P['lnb'], N, SR, SC, C=C, CP=CP,
                                                  BM=BM, EPS=self.eps, num_warps=wp)
            elif 'dww' in P:
                TW, TH, HCd, wpd, sgd = DWCFG.get(C, (32, 2, 64, 4, 2))
                HCd = min(HCd, self.HID)
                while self.HID % HCd:
                    HCd //= 2
                _dwmlp_kernel[(triton.cdiv(W, TW), triton.cdiv(H, TH))](
                    _P(inputs[0]), _P(outputs[0]), P['dww'], P['dwb'], P['lnw'], P['lnb'], P['w1t'], P['b1'], P['w2t'], P['b2'],
                    P['gam'], H, W, SR, SC, C=C, CP=CP, HID=self.HID, HC=HCd, TW=TW, TH=TH, EPS=self.eps, num_warps=wpd, num_stages=sgd)
            elif len(input_desc) == 3:      # MLPA: [y, r, a] -> out = fp16(fp16(block) + a)
                _mlpa_kernel[(triton.cdiv(N, BM),)](_P(inputs[0]), _P(inputs[1]), _P(inputs[2]), _P(outputs[0]), P['lnw'], P['lnb'],
                                                    P['w1t'], P['b1'], P['w2t'], P['b2'], P['gam'], N, SR, SC, C=C, CP=CP, HID=self.HID,
                                                    HC=HC, BM=BM, EPS=self.eps, num_warps=wp, num_stages=sg)
            else:
                _mlp_kernel[(triton.cdiv(N, BM),)](_P(inputs[0]), _P(inputs[1]), _P(outputs[0]), P['lnw'], P['lnb'], P['w1t'], P['b1'],
                                                   P['w2t'], P['b2'], P['gam'], N, SR, SC, C=C, CP=CP, HID=self.HID, HC=HC, BM=BM,
                                                   EPS=self.eps, num_warps=wp, num_stages=sg)
        return 0


class K7Creator(trt.IPluginCreatorV3One):
    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.name = NAME
        self.plugin_namespace = NS
        self.plugin_version = VERSION
        self.field_names = trt.PluginFieldCollection([trt.PluginField('kid', np.array([], dtype=np.int32), trt.PluginFieldType.INT32)])

    def create_plugin(self, name, fc, phase):
        return K7Plugin(fc, phase)


_CREATOR = None


def register():
    global _CREATOR
    if _CREATOR is None:
        _CREATOR = K7Creator()
        trt.get_plugin_registry().register_creator(_CREATOR, NS)
    return _CREATOR


register()


def warmup(store_dir, kids, shapes=((32, 32), (32, 40), (40, 32), (40, 40))):
    """JIT-compile every Triton kernel variant the K7 plugins of an engine can launch, before TensorRT times them.

    TensorRT picks the plugin's I/O format (LINEAR vs HWC8) by timing enqueue(); a kernel compiled for the first time inside that
    timing makes the format look slow, which changes the engine (extra reformats; up to +15 ms per frame).  Triton specialises integer arguments on divisibility by 16 and == 1, so each mode is launched for both formats at sizes
    covering every (H % 16, W % 16) pattern."""
    set_store(store_dir)
    n = 0
    for kid in kids:
        p = K7Plugin()
        z = np.load(os.path.join(store_dir, f'{kid}.npz'))
        p.f = {k: z[k].astype(np.float32) for k in z.files}
        P = p._weights()
        C = p.C
        for (H, W) in shapes:
            N = H * W
            for hwc in ((True, False) if C % 8 == 0 else (False,)):
                if 'dww' in P and not hwc:
                    continue
                SR, SC = (C, 1) if hwc else (1, N)
                t = [torch.randn(1, C, H, W, device='cuda').half() for _ in range(4)]
                BM, HC, wp, sg = CFG.get(C, (32, 64, 4, 2))
                HC = min(HC, max(p.HID, 16))
                while p.HID and p.HID % HC:
                    HC //= 2
                CP = triton.next_power_of_2(C)
                if 'ln' in P:
                    BMl, wpl = (64 if C <= 64 else 32, 4)
                    _ln_kernel[(triton.cdiv(N, BMl),)](t[0], t[1], P['lnw'], P['lnb'], N, SR, SC, C=C, CP=CP, BM=BMl, EPS=p.eps, num_warps=wpl)
                elif 'dww' in P:
                    TW, TH, HCd, wpd, sgd = DWCFG.get(C, (32, 2, 64, 4, 2))
                    HCd = min(HCd, p.HID)
                    while p.HID % HCd:
                        HCd //= 2
                    _dwmlp_kernel[(triton.cdiv(W, TW), triton.cdiv(H, TH))](t[0], t[1], P['dww'], P['dwb'], P['lnw'], P['lnb'], P['w1t'], P['b1'],
                                                                            P['w2t'], P['b2'], P['gam'], H, W, SR, SC, C=C, CP=CP, HID=p.HID, HC=HCd,
                                                                            TW=TW, TH=TH, EPS=p.eps, num_warps=wpd, num_stages=sgd)
                else:
                    a = (P['lnw'], P['lnb'], P['w1t'], P['b1'], P['w2t'], P['b2'], P['gam'], N, SR, SC)
                    kw = dict(C=C, CP=CP, HID=p.HID, HC=HC, BM=BM, EPS=p.eps, num_warps=wp, num_stages=sg)
                    _mlp_kernel[(triton.cdiv(N, BM),)](t[0], t[1], t[2], *a, **kw)
                    _mlpa_kernel[(triton.cdiv(N, BM),)](t[0], t[1], t[2], t[3], *a, **kw)
                n += 1
    torch.cuda.synchronize()
    return n
