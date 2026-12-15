"""Engine routing trace (korat-ds4 --trace: records int32 pos, int32 layer, int16 experts[6]) -> route.npy
[layers, T, 6] for ds4_trace.py / ds4_sim.py. Prefill rows are dropped unless --keep-prefill.

  ds4_trace_conv.py <trace.bin> <out_route.npy> [--from POS] [--keep-prefill]
"""
import argparse
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('trace'); ap.add_argument('out'); ap.add_argument('--from', dest='frm', type=int, default=0)
a = ap.parse_args()
raw = np.fromfile(a.trace, np.uint8)
rec = 8 + 12
n = raw.size // rec
r = raw[:n * rec].reshape(n, rec)
pos = r[:, 0:4].copy().view(np.int32)[:, 0]
lay = r[:, 4:8].copy().view(np.int32)[:, 0]
ex = r[:, 8:20].copy().view(np.int16)
L = lay.max() + 1
keep = pos >= a.frm
pos, lay, ex = pos[keep], lay[keep], ex[keep]
ps = np.unique(pos)
out = np.zeros((L, len(ps), 6), np.int16)
idx = {p: i for i, p in enumerate(ps)}
for p, l, e in zip(pos, lay, ex):
    out[l, idx[p]] = e
np.save(a.out, out)
print(a.out, out.shape)
