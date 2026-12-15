#!/usr/bin/env python3
"""Compare two fp32 dumps of hidden states: dump_cmp.py <ref.f32> <test.f32> <row width>"""
import sys
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.float32).astype(np.float64)
b = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
W = int(sys.argv[3])
a = a.reshape(-1, W); b = b.reshape(-1, W)
n = min(len(a), len(b)); a, b = a[:n], b[:n]
cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)
print(f"rows {n}: cos min {cos.min():.6f} mean {cos.mean():.6f}  rel err max {rel.max():.2e} mean {rel.mean():.2e}  |ref| {np.abs(a).mean():.4f}")
