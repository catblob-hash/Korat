"""Compare DiT velocity outputs against the official reference: dit_cmp.py dir file [file ...]

Prints cosine similarity and relative L2 error of each <dir>/<file> against <dir>/ref_v.f32.
"""
import sys

import numpy as np

d = sys.argv[1]
ref = np.fromfile(f"{d}/ref_v.f32", np.float32).astype(np.float64)
for name in sys.argv[2:]:
    v = np.fromfile(f"{d}/{name}", np.float32).astype(np.float64)
    if v.shape != ref.shape:
        print(f"{name:32s} shape mismatch {v.shape} vs {ref.shape}")
        continue
    cos = float((v * ref).sum() / np.linalg.norm(v) / np.linalg.norm(ref))
    rel = float(np.linalg.norm(v - ref) / np.linalg.norm(ref))
    print(f"{name:32s} cos {cos:.6f}  rel_err {rel:.4f}  nan {int(np.isnan(v).sum())}")
