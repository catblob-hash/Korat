"""Trace-driven model of the DeepSeek-V4.1 expert data path (decode, batch 1).

  ds4_sim.py <route.npy> [--vram N] [--ram-gb G[,G2..]] [--warm T] [--layers L]

Replays routing (route.npy [layers, T, 6] from ds4_ref.py --trace) token by token, layer by layer, through two cache
tiers and prices every token with the measured link limits of the box:
  NVMe 12.5 GB/s (O_DIRECT), H2D 52 GB/s, RAM 67 GB/s shared by DMA + CPU, GPU decode of compressed experts,
  GPU dense time per layer.
Policies:
  incl-raw   VRAM LRU + RAM LRU holding raw experts; RAM keeps a copy of what is in VRAM (no D2H)
  incl-mx4   same, RAM holds compressed blobs (more experts fit, H2D carries fewer bytes, GPU decodes on promotion)
  excl-raw   one LRU stack: top Cv experts in VRAM, next Cr in RAM; a VRAM eviction is written back to RAM (D2H)
Effective bandwidth = raw expert bytes the tokens used / modelled time.
"""
import argparse
from collections import OrderedDict
import numpy as np

RAW = 18.8e6         # bytes per expert (MXFP4 codes + scales)
NV, H2D, RAMBW = 12.5e9, 52e9, 67e9


def run(R, policy, cv, cr, warm, ratio, dec_bw, dense_ms):
    L, T, k = R.shape
    vr, rm = OrderedDict(), OrderedDict()
    stack = OrderedDict()
    tot = dict(v=0, r=0, n=0, d2h=0)
    times, usedb = [], []
    for t in range(T):
        hv = hr = hn = d2h = 0
        for l in range(L):
            for e in set(R[l, t].tolist()):
                key = l * 512 + e
                if policy == 'excl-raw':
                    if key in stack:
                        depth = 0
                        # depth from the MRU end: count is O(n); use position tracking instead
                        pos = stack[key]
                        del stack[key]
                        d = rank(stack, pos)
                        if d < cv: hv += 1
                        else: hr += 1; d2h += 1  # promotion pushes the VRAM tail to RAM
                    else:
                        hn += 1; d2h += 1 if len(stack) >= cv else 0
                    stack[key] = next_id()
                    while len(stack) > cv + cr: stack.popitem(last=False)
                else:
                    if key in vr:
                        hv += 1; vr.move_to_end(key)
                        if key in rm: rm.move_to_end(key)
                    elif key in rm:
                        hr += 1; rm.move_to_end(key); vr[key] = 1
                    else:
                        hn += 1; vr[key] = 1; rm[key] = 1
                    while len(vr) > cv: vr.popitem(last=False)
                    while len(rm) > cr: rm.popitem(last=False)
        if t < warm:
            continue
        blob = RAW * (ratio if policy == 'incl-mx4' else 1.0)
        nvme_b = hn * RAW * ratio           # the store on NVMe is compressed in every policy
        h2d_b = hr * blob + hn * (RAW * ratio if policy != 'excl-raw' else RAW * ratio)
        d2h_b = d2h * RAW if policy == 'excl-raw' else 0
        ram_b = h2d_b + nvme_b + d2h_b      # DMA reads + NVMe writes + write-backs
        dec_b = (hr * RAW if policy == 'incl-mx4' else 0) + hn * RAW  # raw bytes the GPU decodes
        gpu_s = dense_ms * 1e-3 * L / 40 + (hv + hr + hn) * RAW / 400e9 + dec_b / dec_bw
        tt = max(nvme_b / NV, h2d_b / H2D, ram_b / RAMBW, gpu_s)
        times.append(tt)
        usedb.append((hv + hr + hn) * RAW)
        tot['v'] += hv; tot['r'] += hr; tot['n'] += hn; tot['d2h'] += d2h
    n = sum(tot[x] for x in 'vrn')
    eff = sum(usedb) / sum(times)
    return tot['v'] / n, tot['r'] / n, tot['n'] / n, eff, np.mean(times)


_id = [0]


def next_id():
    _id[0] += 1
    return _id[0]


def rank(stack, pos):
    # number of entries more recent than pos (stack values are increasing ids)
    c = 0
    for v in reversed(stack.values()):
        if v <= pos: break
        c += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route')
    ap.add_argument('--vram', type=int, default=290)
    ap.add_argument('--ram-gb', default='8,12,16,20')
    ap.add_argument('--warm', type=int, default=128)
    ap.add_argument('--ratio', type=float, default=0.87)
    ap.add_argument('--dec-gbs', type=float, default=110)
    ap.add_argument('--dense-ms', type=float, default=30)
    ap.add_argument('--policies', default='incl-raw,incl-mx4,excl-raw')
    a = ap.parse_args()
    R = np.load(a.route)
    L = R.shape[0]
    # capacities scale with the layers present (the real cache holds 40 layers' worth)
    f = L / 40
    cv = max(6, int(a.vram * f))
    print(f'{a.route}: {L} layers, {R.shape[1]} tokens; VRAM {a.vram} experts (x {f:.3f} for {L} layers -> {cv})')
    print(f'{"policy":9s} {"RAM GB":>6s} {"RAM exp":>7s} {"VRAM%":>6s} {"RAM%":>6s} {"NVMe%":>6s} {"eff GB/s":>8s} {"ms/tok(40L)":>11s}')
    for gb in [float(v) for v in a.ram_gb.split(',')]:
        for pol in a.policies.split(','):
            per = RAW * (a.ratio if pol == 'incl-mx4' else 1.0)
            cr = max(6, int(gb * 1e9 / per * f))
            hv, hr, hn, eff, ms = run(R, pol, cv, cr, a.warm, a.ratio, a.dec_gbs * 1e9, a.dense_ms)
            print(f'{pol:9s} {gb:6.1f} {int(gb * 1e9 / per):7d} {100 * hv:6.1f} {100 * hr:6.1f} {100 * hn:6.1f} {eff / 1e9:8.1f} {ms * 1e3 / f:11.1f}')




# ---------------------------------------------------------------------------------------------- policy study
def policy_miss(R, cap, policy, warm, lam=0.9):
    """global cache of `cap` experts over all layers (exclusive tiers = one capacity); returns NVMe miss rate"""
    import heapq
    L, T, k = R.shape
    acc = [[l * 512 + e for e in sorted(set(R[l, t].tolist()))] for t in range(T) for l in range(L)]
    step_tok = [t for t in range(T) for l in range(L)]
    miss = n = 0
    if policy == 'lru':
        c = OrderedDict()
        for i, s in enumerate(acc):
            for key in s:
                hit = key in c
                if hit: c.move_to_end(key)
                else: c[key] = 1
                if step_tok[i] >= warm: n += 1; miss += not hit
            while len(c) > cap: c.popitem(last=False)
    elif policy == 'lrfu':
        # score = sum over uses of lam^(age in tokens); evict the smallest (lazy heap)
        sc, ts, cache = {}, {}, set()
        for i, s in enumerate(acc):
            t = step_tok[i]
            for key in s:
                hit = key in cache
                old = sc.get(key, 0.0) * lam ** (t - ts.get(key, t))
                sc[key], ts[key] = old + 1.0, t
                cache.add(key)
                if t >= warm: n += 1; miss += not hit
            if len(cache) > cap:
                cur = sorted(cache, key=lambda q: sc[q] * lam ** (t - ts[q]))
                for q in cur[:len(cache) - cap]: cache.discard(q)
    elif policy == 'arc':
        T1, T2, B1, B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
        p = 0
        for i, s in enumerate(acc):
            for key in s:
                t = step_tok[i]
                hit = key in T1 or key in T2
                if t >= warm: n += 1; miss += not hit
                if key in T1: del T1[key]; T2[key] = 1; continue
                if key in T2: T2.move_to_end(key); continue
                def replace(in_b2):
                    nonlocal p
                    if T1 and (len(T1) > p or (in_b2 and len(T1) == p)):
                        q, _ = T1.popitem(last=False); B1[q] = 1
                    elif T2:
                        q, _ = T2.popitem(last=False); B2[q] = 1
                if key in B1:
                    p = min(cap, p + max(len(B2) // max(len(B1), 1), 1)); replace(False); del B1[key]; T2[key] = 1
                elif key in B2:
                    p = max(0, p - max(len(B1) // max(len(B2), 1), 1)); replace(True); del B2[key]; T2[key] = 1
                else:
                    if len(T1) + len(B1) == cap:
                        if len(T1) < cap: B1.popitem(last=False); replace(False)
                        else: T1.popitem(last=False)
                    elif len(T1) + len(B1) < cap and len(T1) + len(T2) + len(B1) + len(B2) >= cap:
                        if len(T1) + len(T2) + len(B1) + len(B2) == 2 * cap: B2.popitem(last=False)
                        replace(False)
                    T1[key] = 1
    elif policy == 'belady':
        nxt = [None] * len(acc)
        fut = {}
        for i in range(len(acc) - 1, -1, -1):
            nxt[i] = {key: fut.get(key, 1 << 40) for key in acc[i]}
            for key in acc[i]: fut[key] = i
        cache = {}
        for i, s in enumerate(acc):
            for key in s:
                hit = key in cache
                if step_tok[i] >= warm: n += 1; miss += not hit
                cache[key] = nxt[i][key]
            if len(cache) > cap:
                for q, _ in sorted(cache.items(), key=lambda kv: -kv[1])[:len(cache) - cap]: del cache[q]
    return miss / max(n, 1)


def policy_study(path, caps_per_layer, warm, policies):
    R = np.load(path)
    L = R.shape[0]
    print(f'{path}: {L} layers, {R.shape[1]} tokens; global cache, capacity given per layer (x {L} layers)')
    print('cap/layer ' + ' '.join(f'{p:>8s}' for p in policies))
    for c in caps_per_layer:
        row = [policy_miss(R, c * L, p, warm) for p in policies]
        print(f'{c:9d} ' + ' '.join(f'{100 * m:7.1f}%' for m in row))


def tier_sim(R, cv, cr, mode, lam=0.97, warm=256):
    """two tiers with LRFU scores. mode: incl (RAM keeps copies of VRAM experts, plain lowest-score eviction),
    shadow (RAM evicts copies of VRAM-resident experts first), excl (ideal exclusive: VRAM evictions written back to
    RAM for free). Returns (vram hit, ram hit, nvme miss) fractions of expert uses."""
    L, T, k = R.shape
    sc, ts = {}, {}
    V, Rm = set(), set()
    hv = hr = hn = 0
    def score(key, t):
        return sc.get(key, 0.0) * lam ** (t - ts.get(key, t))
    for t in range(T):
        for l in range(L):
            for e in set(R[l, t].tolist()):
                key = l * 512 + e
                inV, inR = key in V, key in Rm
                if t >= warm:
                    if inV: hv += 1
                    elif inR: hr += 1
                    else: hn += 1
                sc[key] = score(key, t) + 1.0; ts[key] = t
                if not inV:
                    V.add(key)
                    if mode != 'excl': Rm.add(key)
                    elif inR: Rm.discard(key)
                    if len(V) > cv:
                        cand = [q for q in V if q != key]
                        q = min(cand, key=lambda q: score(q, t))
                        V.discard(q)
                        if mode == 'excl': Rm.add(q)
                    while len(Rm) > cr:
                        if mode == 'shadow':
                            sh = [q for q in Rm if q in V and q != key]
                            pool = sh if sh else [q for q in Rm if q != key]
                        else:
                            pool = [q for q in Rm if q != key]
                        q = min(pool, key=lambda q: score(q, t))
                        Rm.discard(q)
    n = hv + hr + hn
    return hv / n, hr / n, hn / n


def tier_study(path, cv40, cr40_list, lam):
    R = np.load(path)
    L = R.shape[0]
    f = L / 40
    print(f'{path}: {L} layers, {R.shape[1]} tokens; VRAM {cv40} experts, RAM in experts (40-layer budgets, scaled x {f:.3f})')
    print(f'{"RAM":>6s} ' + ' '.join(f'{m:>22s}' for m in ('incl', 'shadow', 'excl')))
    for cr40 in cr40_list:
        row = []
        for m in ('incl', 'shadow', 'excl'):
            hv, hr, hn = tier_sim(R, max(6, int(cv40 * f)), max(6, int(cr40 * f)), m, lam)
            row.append(f'{100*hv:5.1f}/{100*hr:5.1f}/{100*hn:5.1f}%')
        print(f'{cr40:6d} ' + ' '.join(f'{x:>22s}' for x in row))


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'tiers':
        tier_study(sys.argv[2], int(sys.argv[3]), [int(v) for v in sys.argv[4].split(',')], float(sys.argv[5]) if len(sys.argv) > 5 else 0.97)
    elif len(sys.argv) > 1 and sys.argv[1] == 'policies':
        caps = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '16,24,32,48,64').split(',')]
        pols = (sys.argv[4] if len(sys.argv) > 4 else 'lru,lrfu,arc,belady').split(',')
        policy_study(sys.argv[2], caps, 256, pols)
    else:
        main()

