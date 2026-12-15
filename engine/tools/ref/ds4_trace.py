"""Routing-trace analysis for the DeepSeek-V4.1 MoE data path.

  ds4_trace.py <route.npy> [more route.npy ...] [--caps 8,16,32,64,96,128] [--warm N]

route.npy [layers, T, k] (ds4_ref.py --trace). Tokens are visited in decode order (token by token, layer by layer).
Reports per layer: experts per token k, mean overlap with the previous token, reuse-distance quantiles, and hit rates
of per-layer caches of c experts under LRU, windowed LFU and Belady (optimal, offline). The first --warm tokens are
excluded from the hit statistics (cold start).
"""
import argparse
import numpy as np
from collections import OrderedDict


def lru_hits(seq, cap):
    """seq: list of sets (experts used per step). hits counted per (step, expert)."""
    c = OrderedDict()
    h = []
    for s in seq:
        hs = 0
        for e in s:
            if e in c:
                hs += 1
                c.move_to_end(e)
        for e in s:
            if e not in c:
                c[e] = True
                if len(c) > cap:
                    # evict the least recent that is not used in this step
                    for k in c:
                        if k not in s:
                            del c[k]
                            break
        h.append(hs)
    return np.array(h)


def lfu_hits(seq, cap, window=256):
    """keep the cap experts with the most uses in the last `window` steps (ties: most recent)"""
    from collections import deque, Counter
    cnt = Counter()
    last = {}
    q = deque()
    cache = set()
    h = []
    for t, s in enumerate(seq):
        h.append(sum(e in cache for e in s))
        for e in s:
            cnt[e] += 1
            last[e] = t
        q.append(s)
        if len(q) > window:
            for e in q.popleft():
                cnt[e] -= 1
        cand = sorted(cnt, key=lambda e: (cnt[e], last[e]), reverse=True)[:cap]
        cache = set(cand)
    return np.array(h)


def belady_hits(seq, cap):
    T = len(seq)
    nxt = [dict() for _ in range(T)]
    future = {}
    for t in range(T - 1, -1, -1):
        for e in seq[t]:
            nxt[t][e] = future.get(e, 10 ** 9)
        for e in seq[t]:
            future[e] = t
    cache = {}
    h = []
    for t, s in enumerate(seq):
        h.append(sum(e in cache for e in s))
        for e in s:
            cache[e] = nxt[t][e]
        if len(cache) > cap:
            keep = sorted(cache.items(), key=lambda kv: kv[1])[:cap]
            cache = dict(keep)
    return np.array(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('routes', nargs='+')
    ap.add_argument('--caps', default='8,16,32,48,64,96,128')
    ap.add_argument('--warm', type=int, default=64)
    ap.add_argument('--belady', action='store_true')
    ap.add_argument('--lfu', action='store_true')
    a = ap.parse_args()
    caps = [int(v) for v in a.caps.split(',')]
    for path in a.routes:
        R = np.load(path)
        L, T, k = R.shape
        print(f'== {path}: {L} layers, {T} tokens, top-{k}')
        tot = {c: [0, 0] for c in caps}
        totb = {c: [0, 0] for c in caps}
        totf = {c: [0, 0] for c in caps}
        for l in range(L):
            seq = [set(R[l, t].tolist()) for t in range(T)]
            ov = np.mean([len(seq[t] & seq[t - 1]) / k for t in range(1, T)])
            # reuse distance (tokens since the previous use of the same expert in this layer)
            lastu = {}
            dist = []
            for t, s in enumerate(seq):
                for e in s:
                    if e in lastu:
                        dist.append(t - lastu[e])
                    lastu[e] = t
            dist = np.array(dist)
            q = np.quantile(dist, [0.25, 0.5, 0.75, 0.9]) if len(dist) else [0] * 4
            used = len(lastu)
            line = f'layer {l:2d}: overlap(t,t-1) {ov:.3f}  reuse dist q25/50/75/90 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}  experts used {used}'
            hits = []
            for c in caps:
                h = lru_hits(seq, c)[a.warm:]
                tot[c][0] += h.sum(); tot[c][1] += (T - a.warm) * k
                hits.append(f'{c}:{h.sum() / ((T - a.warm) * k):.2f}')
                if a.belady:
                    hb = belady_hits(seq, c)[a.warm:]
                    totb[c][0] += hb.sum(); totb[c][1] += (T - a.warm) * k
                if a.lfu:
                    hf = lfu_hits(seq, c)[a.warm:]
                    totf[c][0] += hf.sum(); totf[c][1] += (T - a.warm) * k
            print(line + '  LRU ' + ' '.join(hits))
        print('all layers, per-layer cache of c experts: hit rate')
        print('  c       ' + ' '.join(f'{c:6d}' for c in caps))
        print('  LRU     ' + ' '.join(f'{tot[c][0] / tot[c][1]:6.3f}' for c in caps))
        if a.lfu:
            print('  LFU256  ' + ' '.join(f'{totf[c][0] / totf[c][1]:6.3f}' for c in caps))
        if a.belady:
            print('  Belady  ' + ' '.join(f'{totb[c][0] / totb[c][1]:6.3f}' for c in caps))


if __name__ == '__main__':
    main()
