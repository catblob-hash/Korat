#!/usr/bin/env python3
"""Compare engine logits with reference logits: llm_cmp.py <ref.f32> <test.f32> <vocab> [split]"""
import sys
import numpy as np

ref = np.fromfile(sys.argv[1], dtype=np.float32)
tst = np.fromfile(sys.argv[2], dtype=np.float32)
V = int(sys.argv[3])
split = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ref = ref.reshape(-1, V).astype(np.float64)
tst = tst.reshape(-1, V).astype(np.float64)
n = min(len(ref), len(tst))
ref, tst = ref[:n], tst[:n]


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


lr, lt = lsm(ref), lsm(tst)
kl = (np.exp(lr) * (lr - lt)).sum(1)
cos = (ref * tst).sum(1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(tst, axis=1)
top1 = ref.argmax(1) == tst.argmax(1)
mad = np.abs(ref - tst).max(1)
for name, sl in (("prefill", slice(0, split)), ("decode", slice(split, n)), ("all", slice(0, n))):
    if sl.stop - sl.start <= 0:
        continue
    print(f"{name:8s} rows {sl.stop - sl.start:4d}  cos min {cos[sl].min():.6f} mean {cos[sl].mean():.6f}  "
          f"KL mean {kl[sl].mean():.2e} max {kl[sl].max():.2e}  top1 {top1[sl].mean() * 100:.1f}%  max|d| {mad[sl].max():.3f}")
