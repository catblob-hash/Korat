# Second reference for the CPU ggml dequantisation (core/gguf.cpp): gguf-py's numpy dequantize on the random blocks
# that `gguf_test types` writes to /dev/shm/gg_blocks/<TYPE>.{bin,f32} (200 rows of 768 values each).
# usage: PYTHONPATH=<llama.cpp>/gguf-py python3 gguf_ref.py [dir]
import os, sys
import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf.quants import dequantize

d = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/gg_blocks"
bad = 0
for f in sorted(os.listdir(d)):
    if not f.endswith(".bin"):
        continue
    name = f[:-4]
    if name not in Q.__members__:
        print(f"{name:8s} not in this gguf-py")
        continue
    raw = np.fromfile(os.path.join(d, f), dtype=np.uint8)
    ours = np.fromfile(os.path.join(d, name + ".f32"), dtype=np.float32).reshape(200, -1)
    try:
        ref = dequantize(raw.reshape(200, -1), Q[name]).astype(np.float32).reshape(200, -1)
    except NotImplementedError:
        print(f"{name:8s} gguf-py has no dequantize")
        continue
    same = (ours == ref) | (np.isnan(ours) & np.isnan(ref))
    n = int((~same).sum())
    bad += n > 0
    rel = np.abs(ours - ref).max() / max(np.abs(ref).max(), 1e-30)
    print(f"{name:8s} {'bit-exact' if n == 0 else f'{n} of {same.size} differ (max rel {rel:.3g})'}")
sys.exit(1 if bad else 0)
