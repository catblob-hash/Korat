"""Compare the engine's KORAT_VIDU_DUMP stage dumps with vidu_e2e_ref.py's (and a floor run's, if given).

  vidu_e2e_cmp.py <engine dump dir> <official dir> [<official floor dir>]

Per stage: rel L2 (and per chunk / window), cosine, and the same numbers for official vs floor.
"""
import os
import sys

import numpy as np

eng, off = sys.argv[1], sys.argv[2]
floor = sys.argv[3] if len(sys.argv) > 3 else None


def ld(d, n):
    p = os.path.join(d, n)
    return np.fromfile(p, np.float32).astype(np.float64) if os.path.exists(p) else None


def stat(a, b):
    if a is None or b is None:
        return "-"
    if a.size != b.size:
        return f"size {a.size} vs {b.size}"
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
    cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)
    return f"rel {rel:.3e} cos {cos:.6f}"


names = ["px.f32", "hr_px.f32", "audio_feat.f32", "source.f32", "hr_ref.f32"]
names += sorted((n for n in os.listdir(off) if n.startswith(("low_", "refined_"))),
                key=lambda n: (n.split("_")[0], int(n.split("_")[1].split(".")[0])))
print(f"{'stage':16s} {'engine vs official':34s} official vs floor")
for n in names:
    o = ld(off, n)
    if o is None:
        continue
    print(f"{n:16s} {stat(ld(eng, n), o):34s} {stat(ld(floor, n), o) if floor else ''}")
