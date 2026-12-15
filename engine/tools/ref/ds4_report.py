"""Expert data-path report for DeepSeek-V4.1-Flash on this box, from routing traces.

  ds4_report.py <route.npy> [more ...] [--vram 255] [--ram-gb 12,16,20,24] [--lam 0.97]

Per trace: per-layer locality, miss curves (LRU / LRFU / Belady) of a global cache, shadow-first two-tier results for
the given RAM budgets, and a per-token decode time model calibrated with the engine's measured constants:
  NVMe 11.5 GB/s effective (12.9 peak, gaps between layers), compressed blob 0.871 x 18.8 MB, non-expert work
  0.85 ms per layer (attention, mHC, router, shared expert), promotion (H2D + GPU decode + compute) 0.40 ms per
  layer with misses, idle-window prefetch hiding ~half of one miss per layer at 50 % precision.
Effective bandwidth = raw expert bytes the token uses (40 x 6 x 18.8 MB = 4.51 GB) / modelled token time.
"""
import argparse, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds4_sim as S

RAW = 18.8e6
BLOB = 0.871 * RAW
NV = 11.5e9
NONEXP_MS = 0.85
PROMO_MS = 0.40


def time_model(miss_per_token, L, misses_per_layer_frac):
    nv_ms = miss_per_token * BLOB / NV * 1e3
    hide = 0.5 * 0.5 * BLOB / NV * 1e3 * L * misses_per_layer_frac  # idle-window prefetch
    return nv_ms - hide + L * NONEXP_MS + L * PROMO_MS * misses_per_layer_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('routes', nargs='+')
    ap.add_argument('--vram', type=int, default=255)
    ap.add_argument('--ram-gb', default='12,16,20,24,32,48')
    ap.add_argument('--lam', type=float, default=0.97)
    a = ap.parse_args()
    for path in a.routes:
        R = np.load(path)
        L, T, k = R.shape
        print(f'\n=== {path}: {L} layers, {T} tokens')
        ov = [np.mean([len(set(R[l, t]) & set(R[l, t - 1])) / k for t in range(1, T)]) for l in range(L)]
        print('token-to-token expert overlap per layer:', ' '.join(f'{v:.2f}' for v in ov))
        print('global cache miss rate (capacity per layer):')
        print('  cap  ' + ' '.join(f'{p:>7s}' for p in ('lru', 'lrfu', 'belady')))
        for c in (16, 24, 32, 48, 64, 96):
            row = [S.policy_miss(R, c * L, p, 256) for p in ('lru', 'lrfu', 'belady')]
            print(f'  {c:3d}  ' + ' '.join(f'{100 * m:6.1f}%' for m in row))
        print(f'two tiers, LRFU {a.lam} shadow-first, VRAM {a.vram} experts (40-layer budget, scaled to {L} layers):')
        f = L / 40
        print('  RAM GB  RAM experts   VRAM%   RAM%  NVMe%   ms/token(40L)   effective GB/s')
        for gb in [float(v) for v in a.ram_gb.split(',')]:
            cr = int(gb * 1e9 / (BLOB * 1.027))  # 4 KiB-aligned slots of the largest blob
            hv, hr, hn = S.tier_sim(R, max(6, int(a.vram * f)), max(6, int(cr * f)), 'shadow', a.lam)
            miss40 = hn * 40 * 6
            frac = min(1.0, hn * 6)  # share of layers with at least one miss (approx.)
            ms = time_model(miss40, 40, frac)
            eff = 40 * 6 * RAW / (ms * 1e-3) / 1e9
            print(f'  {gb:6.1f}  {cr:11d}  {100 * hv:6.1f} {100 * hr:6.1f} {100 * hn:6.1f}   {ms:13.1f}   {eff:14.1f}')
        # what miss rate would 52 GB/s need?
        target_ms = 40 * 6 * RAW / 52e9 * 1e3
        base = 40 * NONEXP_MS
        print(f'52 GB/s needs {target_ms:.1f} ms/token: non-expert work alone is {base:.1f} ms, leaving '
              f'{target_ms - base:.1f} ms for {max(0, (target_ms - base) / (BLOB / NV * 1e3 + PROMO_MS)):.0f} misses '
              f'(= {100 * max(0, (target_ms - base) / (BLOB / NV * 1e3 + PROMO_MS)) / 240:.1f}% of 240 expert uses)')


if __name__ == '__main__':
    main()
