# ggan.py GGUF [max_rows] [type filter]: per-type, per-field entropy study of GGUF block-quantised weights.
# Fields are a bijection of the block bytes; entropies in bits per field symbol, summed to bits per weight.
# Needs numpy + the gguf package (llama.cpp gguf-py). Env LSTRIDE=k: read every k-th row only (memory).
import sys, collections, math
import numpy as np
import gguf

U8, U16, U32 = np.uint8, np.uint16, np.uint32


def nib(a):  # [nb, n] bytes -> [nb, 2n] low, high interleaved per byte
    return np.stack([a & 15, a >> 4], -1).reshape(a.shape[0], -1)


def bits_le(a):
    return np.unpackbits(a, axis=1, bitorder='little')


def u16(B, o):
    return B[:, o:o + 2].copy().view('<u2')[:, 0]


# each type -> list of fields: (name, sym [nb, n], nbits, sub [n] sub-block (scale) index per symbol or None,
#                               col [n] first column of the symbol inside the block, kind)
def fields(t, B):
    nb = B.shape[0]
    F = []
    if t == 'Q8_0':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        F.append(('q', B[:, 2:34], 8, np.zeros(32, int), np.arange(32), 'q'))
    elif t == 'Q4_K':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        F.append(('dmin', u16(B, 2)[:, None], 16, None, np.array([0]), 'd'))
        q = B[:, 4:16].astype(U16)
        sc = np.zeros((nb, 8), U16); mn = np.zeros((nb, 8), U16)
        for j in range(8):
            if j < 4:
                sc[:, j] = q[:, j] & 63; mn[:, j] = q[:, j + 4] & 63
            else:
                sc[:, j] = (q[:, j + 4] & 15) | ((q[:, j - 4] >> 6) << 4)
                mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
        F.append(('sc', sc, 6, np.arange(8), np.arange(8) * 32, 's'))
        F.append(('mn', mn, 6, np.arange(8), np.arange(8) * 32, 's'))
        qs = B[:, 16:144].reshape(nb, 4, 32)
        codes = np.concatenate([np.stack([qs[:, j] & 15, qs[:, j] >> 4], 1).reshape(nb, 64) for j in range(4)], 1)
        F.append(('q', codes, 4, np.arange(256) // 32, np.arange(256), 'q'))
    elif t == 'Q2_K':
        sc = B[:, 0:16]
        F.append(('sc', sc & 15, 4, np.arange(16), np.arange(16) * 16, 's'))
        F.append(('mn', sc >> 4, 4, np.arange(16), np.arange(16) * 16, 's'))
        qs = B[:, 16:80]
        codes = np.zeros((nb, 256), U8)
        for n in range(2):
            q = qs[:, 32 * n:32 * n + 32]
            for j in range(4):
                codes[:, 128 * n + 32 * j:128 * n + 32 * j + 32] = (q >> (2 * j)) & 3
        F.append(('q', codes, 2, np.arange(256) // 16, np.arange(256), 'q'))
        F.append(('d', u16(B, 80)[:, None], 16, None, np.array([0]), 'd'))
        F.append(('dmin', u16(B, 82)[:, None], 16, None, np.array([0]), 'd'))
    elif t == 'IQ2_XXS':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        g = B[:, 2:66].reshape(nb, 8, 8)
        F.append(('idx', g[:, :, 0:4].reshape(nb, 32), 8, np.arange(32) // 4, np.arange(32) * 8, 'q'))
        a = g[:, :, 4:8].copy().view('<u4')[:, :, 0]  # [nb, 8]
        sg = np.stack([(a >> (7 * l)) & 127 for l in range(4)], -1).reshape(nb, 32)
        F.append(('sgn7', sg.astype(U16), 7, np.arange(32) // 4, np.arange(32) * 8, 'g'))
        F.append(('sc', (a >> 28).astype(U16), 4, np.arange(8), np.arange(8) * 32, 's'))
    elif t == 'IQ2_XS':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        q = B[:, 2:66].copy().view('<u2')
        F.append(('idx', q & 511, 9, np.arange(32) // 2, np.arange(32) * 8, 'q'))
        F.append(('sgn7', q >> 9, 7, np.arange(32) // 2, np.arange(32) * 8, 'g'))
        F.append(('sc', nib(B[:, 66:74]), 4, np.arange(16), np.arange(16) * 16, 's'))
    elif t == 'IQ2_S':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        qs = B[:, 2:34].astype(U16)
        qh = B[:, 66:74]
        hi = np.stack([(qh >> (2 * l)) & 3 for l in range(4)], -1).reshape(nb, 32).astype(U16)
        F.append(('idx', qs | (hi << 8), 10, np.arange(32) // 2, np.arange(32) * 8, 'q'))
        F.append(('sgn8', B[:, 34:66], 8, np.arange(32) // 2, np.arange(32) * 8, 'g'))
        F.append(('sc', nib(B[:, 74:82]), 4, np.arange(16), np.arange(16) * 16, 's'))
    elif t == 'IQ3_XXS':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        F.append(('idx', B[:, 2:66], 8, np.arange(64) // 8, np.arange(64) * 4, 'q'))
        a = B[:, 66:98].copy().view('<u4')
        sg = np.stack([(a >> (7 * l)) & 127 for l in range(4)], -1).reshape(nb, 32)
        F.append(('sgn7', sg.astype(U16), 7, np.arange(32) // 4, np.arange(32) * 8, 'g'))
        F.append(('sc', (a >> 28).astype(U16), 4, np.arange(8), np.arange(8) * 32, 's'))
    elif t == 'IQ3_S':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        hb = bits_le(B[:, 66:74]).astype(U16)
        F.append(('idx', B[:, 2:66].astype(U16) | (hb << 8), 9, np.arange(64) // 8, np.arange(64) * 4, 'q'))
        F.append(('sgn8', B[:, 74:106], 8, np.arange(32) // 4, np.arange(32) * 8, 'g'))
        F.append(('sc', nib(B[:, 106:110]), 4, np.arange(8), np.arange(8) * 32, 's'))
    elif t == 'IQ4_XS':
        F.append(('d', u16(B, 0)[:, None], 16, None, np.array([0]), 'd'))
        sh = u16(B, 2).astype(U16)
        sl = nib(B[:, 4:8]).astype(U16)
        ls = np.stack([sl[:, ib] | (((sh >> (2 * ib)) & 3) << 4) for ib in range(8)], -1)
        F.append(('sc', ls, 6, np.arange(8), np.arange(8) * 32, 's'))
        qs = B[:, 8:136].reshape(nb, 8, 16)
        codes = np.concatenate([qs & 15, qs >> 4], 2).reshape(nb, 256)
        F.append(('q', codes, 4, np.arange(256) // 32, np.arange(256), 'q'))
    elif t == 'IQ1_M':
        qs = B[:, 0:32].astype(U16)
        qh = B[:, 32:48]
        hi = np.stack([qh & 7, (qh >> 4) & 7], -1).reshape(nb, 32).astype(U16)
        F.append(('idx', qs | (hi << 8), 11, np.arange(32) // 2, np.arange(32) * 8, 'q'))
        F.append(('dsg', np.stack([(qh >> 3) & 1, (qh >> 7) & 1], -1).reshape(nb, 32), 1, np.arange(32) // 2,
                  np.arange(32) * 8, 'g'))
        sc = B[:, 48:56].copy().view('<u2')  # [nb, 4]
        s3 = np.stack([(sc >> (3 * k)) & 7 for k in range(4)], -1).reshape(nb, 16)
        F.append(('sc', s3, 3, np.arange(16), np.arange(16) * 16, 's'))
        F.append(('d', ((sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xf0) | ((sc[:, 2] >> 4) & 0xf00) | (sc[:, 3] & 0xf000))[:, None],
                  16, None, np.array([0]), 'd'))
    else:
        return None
    return F


def H(counts):
    c = counts[counts > 0].astype(np.float64)
    n = c.sum()
    return float(-(c * np.log2(c / n)).sum()), int((counts > 0).sum())


def cond_H(sym, ctx, nsym):
    # total bits of sym given ctx (both int arrays, same shape), plus a model cost of ~8 bits per nonzero table entry
    key = ctx.astype(np.int64) * nsym + sym.astype(np.int64)
    cnt = np.bincount(key.ravel())
    nctx = int(ctx.max()) + 1
    tot = 0.0; nz = 0
    cnt = np.pad(cnt, (0, nctx * nsym - cnt.size)).reshape(nctx, nsym)
    for r in cnt:
        if r.sum():
            h, z = H(r); tot += h; nz += z
    return tot, nz


def quant_bucket(v, k):
    # rank-quantile bucket of v (float array) into k classes
    qs = np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(qs, v)


def analyse(t, data, R, K, grids):
    ti = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t]]
    blk, bsz = ti
    bpr = K // blk
    B = np.frombuffer(data, U8).reshape(R * bpr, bsz)
    F = fields(t, B)
    nb = B.shape[0]
    res = {}
    scale_of = {}
    for (name, sym, nbits, sub, col, kind) in F:
        if kind == 's':
            scale_of[name] = sym
    sc = scale_of.get('sc')
    for (name, sym, nbits, sub, col, kind) in F:
        sym = sym.astype(np.int64)
        n = sym.size
        nsym = 1 << nbits
        r = {'n': n, 'raw': n * nbits}
        h0, nz0 = H(np.bincount(sym.ravel(), minlength=nsym))
        r['H0'] = h0 + nz0 * 8
        if kind in ('q', 'g') and sub is not None and sc is not None:
            ctx = sc[:, sub].astype(np.int64)
            r['H|sc'] = sum(cond_H(sym, ctx, nsym)) if False else (lambda a: a[0] + a[1] * 8)(cond_H(sym, ctx, nsym))
        if kind in ('q', 'g'):
            # column structure: class of the symbol's column position by the mean "energy" of its symbols over rows
            per = sym.reshape(R, bpr, -1)
            if kind == 'q':
                e = grids[t](per) if t in grids else per.astype(np.float64)
                if t in ('Q8_0',):
                    e = np.abs(per.astype(np.int8).astype(np.float64))
            else:
                e = per.astype(np.float64)
            colmean = e.reshape(R, -1).mean(0)
            for kcls in (4, 16):
                cls = quant_bucket(colmean, kcls).reshape(1, bpr, -1)
                ctx = np.broadcast_to(cls, per.shape)
                a = cond_H(per, ctx, nsym)
                r['H|col%d' % kcls] = a[0] + a[1] * 8 + colmean.size * math.log2(kcls)
            if sc is not None and sub is not None:
                cls = quant_bucket(colmean, 4).reshape(1, bpr, -1)
                s = sc[:, sub].reshape(R, bpr, -1).astype(np.int64)
                ctx = np.broadcast_to(cls, per.shape) * 64 + s
                a = cond_H(per, ctx, nsym)
                r['H|col4,sc'] = a[0] + a[1] * 8 + colmean.size * 2
            # previous symbol in the same block (order 1), by energy bucket of the previous symbol
            if per.shape[2] > 1 and kind == 'q':
                ee = e if e.shape == per.shape else per
                eb = quant_bucket(ee.ravel().astype(np.float64) + 1e-9 * np.random.rand(ee.size), 8).reshape(per.shape)
                prev = np.concatenate([np.zeros_like(eb[:, :, :1]) + 8, eb[:, :, :-1]], 2)
                a = cond_H(per, prev, nsym)
                r['H|prev'] = a[0] + a[1] * 8
            # row above, same position (energy bucket)
            if R > 1 and kind == 'q':
                ee = e if e.shape == per.shape else per
                eb = quant_bucket(ee.ravel().astype(np.float64) + 1e-9 * np.random.rand(ee.size), 8).reshape(per.shape)
                up = np.concatenate([np.zeros_like(eb[:1]) + 8, eb[:-1]], 0)
                a = cond_H(per, up, nsym)
                r['H|up'] = a[0] + a[1] * 8
            if kind == 'g':
                # per-column sign bias: each sign bit separately per column position
                bits = np.unpackbits(per.astype(U8)[..., None], axis=-1, bitorder='little')[..., :nbits]
                p = bits.reshape(R, -1).mean(0).clip(1e-9, 1 - 1e-9)
                hb = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
                r['H|colbit'] = float(hb.sum() * R + p.size * 6)
        if kind == 's':
            per = sym.reshape(R, bpr, -1).reshape(R, -1).astype(np.int64)
            prev = np.concatenate([np.full((R, 1), nsym), per[:, :-1]], 1)
            a = cond_H(per, prev, nsym + 1)
            r['H|prev'] = a[0] + a[1] * 8
        if kind == 'd':
            per = sym.reshape(R, bpr).astype(np.int64)
            hi = per >> 8; lo = per & 255
            h1, z1 = H(np.bincount(hi.ravel(), minlength=256))
            a = cond_H(lo, hi, 256)
            r['H_hi+lo|hi'] = h1 + z1 * 8 + a[0] + a[1] * 8
            prevhi = np.concatenate([np.full((R, 1), 256), hi[:, :-1]], 1)
            a2 = cond_H(hi, prevhi, 256)
            r['H_hi|prevhi+lo|hi'] = a2[0] + a2[1] * 8 + a[0] + a[1] * 8
        res[name] = r
    return res


def main():
    path = sys.argv[1]
    max_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    rd = gguf.GGUFReader(path)
    # grid energies for the IQ types (sum of squares of the grid point magnitudes)
    from gguf import quants as Q
    grids = {}
    for n in ('IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ3_XXS', 'IQ3_S', 'IQ1_M'):
        c = getattr(Q, n); c.init_grid()
        g = c.grid.reshape(-1, c.grid.shape[-1]).astype(np.float64)
        E = (g * g).sum(1)
        grids[n] = (lambda E: lambda per: E[per])(E)
    kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)
    grids['IQ4_XS'] = lambda per: (kv * kv)[per]
    agg = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
    wts = collections.defaultdict(int)
    tbytes = collections.defaultdict(int)
    for ti_ in rd.tensors:
        t = ti_.tensor_type.name
        if only and t not in only:
            continue
        if t in ('F32', 'F16', 'BF16'):
            continue
        import os
        stride = int(os.environ.get('LSTRIDE', '1'))
        if ti_.name.startswith('blk.') and int(ti_.name.split('.')[1]) % stride:
            continue
        shape = [int(x) for x in ti_.shape]  # ggml order: innermost first
        K = shape[0]; R = int(np.prod(shape[1:]))
        blk, bsz = gguf.GGML_QUANT_SIZES[ti_.tensor_type]
        rb = K // blk * bsz
        tbytes[t] += R * rb
        Rs = min(R, max_rows)
        if Rs < R:  # rows spread over the tensor
            sel = np.linspace(0, R - Rs, 8).astype(int)
            chunks = [np.asarray(ti_.data).reshape(R, rb)[s:s + Rs // 8] for s in sel]
            data = np.concatenate(chunks, 0)
            Rs = data.shape[0]
        else:
            data = np.asarray(ti_.data).reshape(R, rb)
        res = analyse(t, np.ascontiguousarray(data).tobytes(), Rs, K, grids)
        if res is None:
            continue
        wts[t] += Rs * K
        for f, r in res.items():
            for k, v in r.items():
                agg[t][f][k] += v
        print('%-40s %-8s %6d x %6d' % (ti_.name, t, R, K), ' '.join(
            '%s:%.3f' % (f, min(v for k, v in r.items() if k.startswith('H')) / r['raw']) for f, r in res.items()),
            flush=True)
    tot_all = sum(tbytes.values())
    print('\n==== per type (bits per weight; field: raw -> best; [each estimate])')
    for t in sorted(agg, key=lambda t: -tbytes[t]):
        W = wts[t]
        raw = sum(r['raw'] for r in agg[t].values()) / W
        best = sum(min(v for k, v in r.items() if k.startswith('H')) for r in agg[t].values()) / W
        h0 = sum(r['H0'] for r in agg[t].values()) / W
        print('%-8s %5.1f%% of file  raw %.3f bpw  H0 %.3f (%.1f%%)  best %.3f (%.1f%%)' % (
            t, 100 * tbytes[t] / tot_all, raw, h0, 100 * h0 / raw, best, 100 * best / raw))
        for f, r in agg[t].items():
            print('    %-6s raw %.3f bpw  ' % (f, r['raw'] / W) + '  '.join(
                '%s %.4f' % (k, v / r['raw']) for k, v in r.items() if k.startswith('H')))


main()
