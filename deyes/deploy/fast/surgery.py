"""ONNX graph rewrites between export.py and the TensorRT build (node names /m/<module>/...).

  fold_up      the upsampling 3x3 conv -> PixelShuffle -> the two stride-4 stem convs become one conv each on the native input
               (exact, composed in float64; the upsampled tensor is never formed)
  drop_tk      the variant for cold frames: no temporal-kernel output (exact, a cold frame has no neighbours)
  k7_blocks    MLP half-blocks and LayerNorms -> K7Blk plugin nodes (plugin.py); their weights go to a content-addressed store
  fp16_range   lat.3 conv weights / 1024 and lat.2 / 16 with the LayerNorm eps / S^2 (exact; keeps the LayerNorm inputs in fp16 range)
  gelu_tanh    erf-GELU -> tanh-GELU (TensorRT fuses the latter; a small numerical change)
  k7_add       the addition after encoder stage 0 becomes a third input of the last stage-0 K7Blk (default model)"""
import hashlib
import os

import numpy as np
import onnx
from onnx import helper, numpy_helper

# The blocks that become K7Blk nodes: encoder stage 0 (3 blocks), dec0 / byp1 as fused depthwise + MLP, dec1 / byp2 / dec2 as MLP, and
# six LayerNorms
BLOCKS = 's0,dec0dw,byp1dw,dec1,byp2,dec2,ln_stem,ln_s1ds,ln_b1,ln_b2,ln_l0,ln_l1'
LN_SITES = {'ln_stem': ('hf', '/m/encoder/stages.0/downsample_layers.1/'), 'ln_s1ds': ('hf', '/m/encoder/stages.1/downsample_layers.0/'),
            'ln_b1': ('2d', '/m/bypass1/bypass1.1/'), 'ln_b2': ('2d', '/m/bypass2/bypass2.1/'), 'ln_l0': ('2d', '/m/lat.0/lat.0.1/'),
            'ln_l1': ('2d', '/m/lat.1/lat.1.1/')}


def _log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------------------------ stem fold
def fold_up(m, log=_log):
    g = m.graph
    node = {n.name: n for n in g.node}
    init = {t.name: t for t in g.initializer}

    def W(name):
        return numpy_helper.to_array(init[name]).astype(np.float64)
    up = node['/m/up_ps/conv/Conv']
    d2s = node['/m/up_ps/ps/DepthToSpace']
    s0, s1 = node['/m/encoder/Slice'], node['/m/encoder/Slice_1']
    dn, st = node['/m/encoder/stages.0/downsample_layers.0/Conv'], node['/m/encoder/aux/stem/stem.0/Conv']

    def att(n):
        return {a.name: helper.get_attribute_value(a) for a in n.attribute}
    BS = att(d2s).get('blocksize')
    assert BS in (2, 4) and att(d2s).get('mode', b'DCR') in (b'CRD', 'CRD'), att(d2s)
    for n in (dn, st):
        a = att(n)
        assert list(a['kernel_shape']) == [4, 4] and list(a['strides']) == [4, 4] and not any(a.get('pads', [0])), a
    au = att(up)
    assert list(au['kernel_shape']) == [3, 3] and list(au['strides']) == [1, 1], au
    assert dn.input[0] == s0.output[0] and st.input[0] == s1.output[0] and s0.input[0] == d2s.output[0] and s1.input[0] == d2s.output[0]
    Wu, bu = W(up.input[1]), W(up.input[2])
    Cin = Wu.shape[1]
    Cu = Wu.shape[0] // (BS * BS)
    KD = 4
    ST = KD // BS
    KF = ST + 2                 # folded conv on x: kernel KF, stride ST, pad 1 (up4: 3x3 s1; up2: 4x4 s2)

    def fold(Wd, bd, c0):
        O, C = Wd.shape[:2]
        Wf = np.zeros((O, Cin, KF, KF))
        bf = bd.copy()
        for c in range(C):
            for i in range(KD):
                for j in range(KD):
                    ch = BS * BS * (c0 + c) + BS * (i % BS) + (j % BS)
                    Wf[:, :, i // BS:i // BS + 3, j // BS:j // BS + 3] += Wd[:, c, i, j][:, None, None, None] * Wu[ch][None]
                    bf += Wd[:, c, i, j] * bu[ch]
        return Wf, bf
    Wd, bd = W(dn.input[1]), W(dn.input[2])
    Ws, bs = W(st.input[1]), W(st.input[2])
    assert Wd.shape[1] == 3 and Ws.shape[1] == Cu - 3, (Wd.shape, Ws.shape)
    Wfd, bfd = fold(Wd, bd, 0)
    Wfs, bfs = fold(Ws, bs, 3)
    # numeric check of the identity in float64 on a small random image
    import torch
    import torch.nn.functional as F
    x = torch.randn(1, Cin, 12, 20, dtype=torch.float64)
    u = F.pixel_shuffle(F.conv2d(x, torch.from_numpy(Wu), torch.from_numpy(bu), padding=1), BS)
    ref_d = F.conv2d(u[:, :3], torch.from_numpy(Wd), torch.from_numpy(bd), stride=4)
    ref_s = F.conv2d(u[:, 3:], torch.from_numpy(Ws), torch.from_numpy(bs), stride=4)
    got_d = F.conv2d(x, torch.from_numpy(Wfd), torch.from_numpy(bfd), stride=ST, padding=1)
    got_s = F.conv2d(x, torch.from_numpy(Wfs), torch.from_numpy(bfs), stride=ST, padding=1)
    e = max(float((ref_d - got_d).abs().max() / ref_d.abs().max()), float((ref_s - got_s).abs().max() / ref_s.abs().max()))
    assert e < 1e-10, e
    log(f'[fold] float64 identity check: rel {e:.1e}')

    def f32(a, n):
        return numpy_helper.from_array(a.astype(np.float32), n)
    pads = list(au.get('pads', [1, 1, 1, 1]))
    new_init = [f32(Wfd, 'fold.down0.weight'), f32(bfd, 'fold.down0.bias'), f32(Wfs, 'fold.stem0.weight'), f32(bfs, 'fold.stem0.bias')]
    new_nodes = [helper.make_node('Conv', [up.input[0], 'fold.down0.weight', 'fold.down0.bias'], [dn.output[0]],
                                  name='/m/encoder/stages.0/downsample_layers.0/Conv', kernel_shape=[KF, KF], pads=pads, strides=[ST, ST]),
                 helper.make_node('Conv', [up.input[0], 'fold.stem0.weight', 'fold.stem0.bias'], [st.output[0]],
                                  name='/m/encoder/aux/stem/stem.0/Conv', kernel_shape=[KF, KF], pads=pads, strides=[ST, ST])]
    drop = {up.name, d2s.name, s0.name, s1.name, dn.name, st.name}
    nodes = []
    for n in g.node:
        if n.name == up.name:
            nodes += new_nodes
        if n.name not in drop:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep + new_init)
    _prune_dead(g)
    onnx.checker.check_model(m)
    log(f'[fold] up_ps conv ({Wu.shape[0]} ch) + DepthToSpace({BS}) + 2 slices + 2 stride-4 convs -> 2 convs {KF}x{KF}/s{ST}')
    return m


def _prune_dead(g):
    while True:
        used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)


# ------------------------------------------------------------------------------------------------------------------ cold twin
def drop_tk(m, log=_log):
    g = m.graph
    keep_out = [o for o in g.output if o.name != 'w6']
    assert len(keep_out) == len(g.output) - 1, 'no w6 (TK) output'
    del g.output[:]
    g.output.extend(keep_out)
    need = {o.name for o in g.output}
    live = []
    for n in reversed(list(g.node)):
        if any(o in need for o in n.output):
            live.append(n)
            need.update(i for i in n.input if i)
    live.reverse()
    dead = len(g.node) - len(live)
    del g.node[:]
    g.node.extend(live)
    inits = [i for i in g.initializer if i.name in need]
    nd = len(g.initializer) - len(inits)
    del g.initializer[:]
    g.initializer.extend(inits)
    log(f'[cold] removed w6, {dead} nodes, {nd} initializers')
    return m


# ------------------------------------------------------------------------------------------------------------------ K7
def _kid_store(store, W_, salt=b''):
    kid = int(hashlib.sha1(salt + b''.join(W_[k].tobytes() for k in sorted(W_))).hexdigest()[:7], 16)       # content address (< 2^28)
    os.makedirs(store, exist_ok=True)
    p = os.path.join(store, f'{kid}.npz')
    if not os.path.exists(p):
        np.savez(p, **W_)
    return kid


def k7_blocks(m, store, blocks=BLOCKS, log=_log):
    g = m.graph
    ini = {t.name: t for t in g.initializer}

    def arr(k):
        return numpy_helper.to_array(ini[k]).astype(np.float32)
    const = {}
    for n in g.node:
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.name == 'value':
                    const[n.output[0]] = numpy_helper.to_array(a.t)
    specs = []
    for key in blocks.split(','):
        specs += [f's0.{i}' for i in range(3)] if key == 's0' else [key]

    def _spec(key):
        if key.startswith('s0.'):
            i = int(key[3:])
            P = f'/m/encoder/stages.0/layers.{i}/'
            return dict(P=P, keep=P + 'depthwise_conv/', y=P + 'depthwise_conv/Conv_output_0', out=P + 'Add_output_0',
                        W=f'm.encoder.stages.0.layers.{i}.', enc=True)
        if key.startswith('dec'):
            i = int(key[3:])
            P, W = f'/m/dec.{i}/dec.{i}.0/', f'm.dec.{i}.0.'
        elif key in ('byp1', 'byp2'):
            b = key[-1]
            P, W = f'/m/bypass{b}/bypass{b}.2/bypass{b}.2.0/', f'm.bypass{b}.2.0.'
        else:
            raise ValueError(f'unknown block {key}')
        return dict(P=P, keep=P + 'dwconv/', y=P + 'dwconv/Conv_output_0', out=P + 'Add_output_0', W=W, enc=False)

    def spec(key):
        dwm = key.endswith('dw')
        s = _spec(key[:-2] if dwm else key)
        s['dw'] = dwm
        if dwm:
            s['keep'] = '//nothing//'
        return s

    nodes = list(g.node)

    def resolver(nodes):
        prod = {o: n for n in nodes for o in n.output}

        def val(t):      # a constant through Unsqueeze/Reshape/Identity chains
            if t in ini:
                return arr(t)
            if t in const:
                return np.asarray(const[t], dtype=np.float32)
            n = prod[t]
            assert n.op_type in ('Unsqueeze', 'Reshape', 'Identity', 'Squeeze'), (t, n.op_type)
            return val(n.input[0])
        return val

    def ln_site(key, nodes):
        kind, P = LN_SITES[key]
        val = resolver(nodes)
        if kind == 'hf':
            tr0 = [n for n in nodes if n.name == P + 'Transpose'][0]
            ln = [n for n in nodes if n.name == P + 'LayerNormalization'][0]
            tr1 = [n for n in nodes if n.name == P + 'Transpose_1'][0]
            drop = [tr0, ln, tr1]
            X, Y = tr0.input[0], tr1.output[0]
            eps = [helper.get_attribute_value(a) for a in ln.attribute if a.name == 'epsilon']
            eps = float(eps[0]) if eps else 1e-5
            lnw, lnb = val(ln.input[1]).ravel(), val(ln.input[2]).ravel()
            cons = [n for n in nodes if tr0.output[0] in n.input or ln.output[0] in n.input]
            assert all(n in drop for n in cons), (key, 'intermediate consumed elsewhere')
        else:
            drop = [n for n in nodes if n.name.startswith(P)]
            rm = [n for n in drop if n.name == P + 'ReduceMean'][0]
            X, Y = rm.input[0], P + 'Add_1_output_0'
            byname = {n.name[len(P):]: n for n in drop}

            def other(nm, known):
                n = byname[nm]
                o = [i for i in n.input if i != known]
                assert len(o) == 1, (nm, list(n.input))
                return o[0]
            eps = float(val(other('Add', byname['ReduceMean_1'].output[0])).ravel()[0])
            lnw = val(other('Mul', byname['Div'].output[0])).ravel()
            lnb = val(other('Add_1', byname['Mul'].output[0])).ravel()
            outs = {o for n in drop for o in n.output}
            ext = [i for n in nodes if n not in drop for i in n.input if i in outs and i != Y]
            assert not ext, (key, 'intermediate consumed elsewhere', ext[:2])
        W_ = dict(lnw=np.asarray(lnw, np.float32), lnb=np.asarray(lnb, np.float32), eps=np.array([eps], np.float32))
        kid = _kid_store(store, W_, b'ln')
        node = helper.make_node('K7Blk', [X], [Y], name=P + 'K7LN', kid=kid)
        last = max(nodes.index(n) for n in drop)
        out = []
        for i, n in enumerate(nodes):
            if n in drop:
                if i == last:
                    out.append(node)
                continue
            out.append(n)
        log(f'[k7] {key}: K7LN C {lnw.size} eps {eps:g} kid {kid}; dropped {len(drop)} nodes')
        return out

    for key in specs:
        if key in LN_SITES:
            nodes = ln_site(key, nodes)
            continue
        s = spec(key)
        drop = [n for n in nodes if n.name.startswith(s['P']) and not n.name.startswith(s['keep'])]
        assert drop, key
        bad = [n.name for n in drop if 'Quantize' in n.op_type]
        assert not bad, f'{key}: Q/DQ inside the block ({bad[:2]}): only float blocks are eligible'
        add = [n for n in drop if n.output[0] == s['out']]
        assert len(add) == 1 and add[0].op_type == 'Add', key
        r = [i for i in add[0].input if not i.startswith(s['P'])]
        assert len(r) == 1, (key, list(add[0].input))
        if s['dw']:
            dwn = [n for n in drop if n.op_type == 'Conv' and n.name.endswith(('dwconv/Conv', 'depthwise_conv/Conv'))]
            assert len(dwn) == 1 and dwn[0].input[0] == r[0], (key, 'dw input must be the residual')
        W = s['W']
        val = resolver(nodes)
        if s['enc']:
            ln = [n for n in drop if n.op_type == 'LayerNormalization'][0]
            eps = [helper.get_attribute_value(a) for a in ln.attribute if a.name == 'epsilon']
            eps = float(eps[0]) if eps else 1e-5

            def lin(sub):      # Linear weight as [out, in]: a Transpose of the initializer, or a pre-transposed initializer
                mm = [n for n in drop if n.op_type == 'MatMul' and f'/{sub}/' in n.name][0]
                src = mm.input[1]
                if src in ini:
                    return arr(src).T
                tr = [n for n in drop if n.output[0] == src][0]
                assert tr.op_type == 'Transpose', tr.op_type
                return arr(tr.input[0])
            w1, w2 = lin('pointwise_conv1'), lin('pointwise_conv2')
            lnw, lnb = arr(W + 'layer_norm.weight'), arr(W + 'layer_norm.bias')
            b1, b2 = arr(W + 'pointwise_conv1.bias'), arr(W + 'pointwise_conv2.bias')
            gam = arr(W + 'gamma').ravel()
        else:
            byname = {n.name[len(s['P']):]: n for n in drop}

            def other(nm, known):
                n = byname[nm]
                o = [i for i in n.input if i != known]
                assert len(o) == 1, (nm, list(n.input))
                return o[0]
            eps = float(val(other('norm/Add', byname['norm/ReduceMean_1'].output[0])).ravel()[0])
            lnw = val(other('norm/Mul', byname['norm/Div'].output[0])).ravel()
            lnb = val(other('norm/Add_1', byname['norm/Mul'].output[0])).ravel()
            c1, c2 = byname['pwconv1/Conv'], byname['pwconv2/Conv']
            w1, b1 = val(c1.input[1]), val(c1.input[2]).ravel()
            w2, b2 = val(c2.input[1]), val(c2.input[2]).ravel()
            w1 = w1.reshape(w1.shape[0], -1)
            w2 = w2.reshape(w2.shape[0], -1)
            gam = val(other('Mul', c2.output[0])).ravel()
        HID, C = w1.shape
        assert w2.shape == (C, HID) and lnw.shape == (C,) and gam.shape == (C,), (key, w1.shape, w2.shape)
        W_ = dict(lnw=lnw, lnb=lnb, w1t=np.ascontiguousarray(w1.T).ravel(), b1=b1, w2t=np.ascontiguousarray(w2.T).ravel(), b2=b2, gam=gam,
                  eps=np.array([eps], np.float32))
        if s['dw']:
            W_['dww'] = val(dwn[0].input[1]).reshape(-1)
            W_['dwb'] = val(dwn[0].input[2]).reshape(-1)
        W_ = {k: np.asarray(v, np.float32) for k, v in W_.items()}
        kid = _kid_store(store, W_)
        node = helper.make_node('K7Blk', [r[0]] if s['dw'] else [s['y'], r[0]], [s['out']],
                                name=s['P'] + ('K7BlkDW' if s['dw'] else 'K7Blk'), kid=kid)
        keep = [n for n in nodes if n not in drop or n is add[0]]
        nodes = [node if n is add[0] else n for n in keep]
        log(f'[k7] {key}: C {C} HID {HID} eps {eps:g} kid {kid}; dropped {len(drop)} nodes')
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input}
    kept = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(kept)
    return m


def kids(m):
    """The K7 weight-store ids an ONNX graph references."""
    return sorted({int(helper.get_attribute_value(a)) for n in m.graph.node if n.op_type == 'K7Blk' for a in n.attribute
                   if a.name == 'kid'})


# ------------------------------------------------------------------------------------------------------------------ fp16 range
def fp16_range(m, folds=((3, 1024.0), (2, 16.0)), log=_log):
    g = m.graph
    init = {i.name: i for i in g.initializer}
    for li, S in folds:
        assert S == 2 ** round(np.log2(S)), S
        conv = [n for n in g.node if n.name == f'/m/lat.{li}/lat.{li}.0/Conv'][0]
        for nm in conv.input[1:3]:
            a = numpy_helper.to_array(init[nm]).astype(np.float32) / np.float32(S)
            init[nm].CopyFrom(numpy_helper.from_array(a, nm))
        cst = [n for n in g.node if n.name == f'/m/lat.{li}/lat.{li}.1/Constant_1'][0]
        eps = numpy_helper.to_array(cst.attribute[0].t)
        assert abs(float(eps) - 1e-6) < 1e-9, eps
        cst.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array(float(eps) / (S * S), dtype=eps.dtype)))
        log(f'[range] lat.{li}: conv W, b / {S:g}; LN eps {float(eps):g} -> {float(eps) / S / S:g}')
    return m


# ------------------------------------------------------------------------------------------------------------------ GELU
def gelu_tanh(m, log=_log):
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    drop, add_before = set(), {}
    ng = 0
    for n in g.node:
        if n.op_type == 'Erf':
            div = prod[n.input[0]]
            add = cons[n.output[0]][0]
            mul = cons[add.output[0]][0]
            mul1 = cons[mul.output[0]][0]
            assert div.op_type == 'Div' and add.op_type == 'Add' and mul.op_type == 'Mul' and mul1.op_type == 'Mul', n.name
            x = div.input[0]
            b = n.name.rsplit('/', 1)[0] + '/tanh_gelu'

            def cst(nm, v, b=b):
                return numpy_helper.from_array(np.array(v, dtype=np.float32), b + nm)
            g.initializer.extend([cst('_c3', 0.044715), cst('_k', 0.7978845608028654), cst('_one', 1.0), cst('_half', 0.5)])
            new = [helper.make_node('Mul', [x, x], [b + '_x2'], name=b + '_x2'),
                   helper.make_node('Mul', [b + '_x2', x], [b + '_x3'], name=b + '_x3'),
                   helper.make_node('Mul', [b + '_x3', b + '_c3'], [b + '_cx3'], name=b + '_cx3'),
                   helper.make_node('Add', [x, b + '_cx3'], [b + '_in'], name=b + '_in'),
                   helper.make_node('Mul', [b + '_in', b + '_k'], [b + '_kin'], name=b + '_kin'),
                   helper.make_node('Tanh', [b + '_kin'], [b + '_th'], name=b + '_th'),
                   helper.make_node('Add', [b + '_th', b + '_one'], [b + '_1p'], name=b + '_1p'),
                   helper.make_node('Mul', [x, b + '_1p'], [b + '_xm'], name=b + '_xm'),
                   helper.make_node('Mul', [b + '_xm', b + '_half'], [mul1.output[0]], name=b + '_out')]
            drop |= {id(div), id(n), id(add), id(mul), id(mul1)}
            add_before[id(div)] = new
            ng += 1
    out = []
    for n in g.node:
        if id(n) in add_before:
            out += add_before[id(n)]
        if id(n) in drop:
            continue
        out.append(n)
    del g.node[:]
    g.node.extend(out)
    log(f'[gelu] erf-GELU -> tanh-GELU: {ng}')
    return m


# ------------------------------------------------------------------------------------------------------------------ stage-0 add
def k7_add(m, adds=('/m/encoder/Add',), log=_log):
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    outs = {o.name for o in g.output}
    for an in adds:
        add = [n for n in g.node if n.name == an and n.op_type == 'Add']
        assert len(add) == 1, f'no Add {an}'
        add = add[0]
        k = None
        for j, i in enumerate(add.input):
            p = prod.get(i)
            if p is not None and p.op_type == 'K7Blk' and len(p.input) == 2 and len(cons.get(i, [])) == 1 and i not in outs:
                k, other = p, add.input[1 - j]
                break
        assert k is not None, f'{an}: no single-consumer 2-input K7Blk producer'
        k.input.append(other)
        k.output[0] = add.output[0]
        g.node.remove(add)
        log(f'[k7a] {an}: folded into {k.name}')
    # topological re-sort (the K7Blk now consumes the addend, which may be produced later in the original order)
    avail = {i.name for i in g.input} | {i.name for i in g.initializer} | {''}
    nodes, rest = [], list(g.node)
    while rest:
        nxt = [n for n in rest if all(i in avail for i in n.input)]
        assert nxt, 'cycle / undefined input'
        for n in nxt:
            nodes.append(n)
            avail.update(n.output)
        rest = [n for n in rest if n not in nxt]
    del g.node[:]
    g.node.extend(nodes)
    return m


# ------------------------------------------------------------------------------------------------------------------ all steps
def deploy_graph(m, kind, store, cold=False, log=_log):
    """All rewrites of an export.py graph (in place; returns m).  cold: the variant without temporal kernels (default model)."""
    fold_up(m, log=log)
    if cold:
        drop_tk(m, log=log)
    k7_blocks(m, store, log=log)
    fp16_range(m, log=log)
    gelu_tanh(m, log=log)
    if kind == 'default':
        k7_add(m, log=log)
    return m
