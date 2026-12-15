# Value-mode round trip check: ORIG vs UNPACKED may differ only by cleared sign bits of zeros (-0 -> +0), i.e. every
# differing byte has orig ^ new in {0x80, 0x08, 0x88 (both fp4 nibbles of a byte)} and new has those bits clear.
# Prints the number of cleared sign bits (= canonicalised elements).
#   python zdiff.py ORIG UNPACKED
import sys
import numpy as np

a, b = sys.argv[1], sys.argv[2]
n = bad = 0
with open(a, "rb") as fa, open(b, "rb") as fb:
    while True:
        x = fa.read(1 << 26)
        y = fb.read(1 << 26)
        if len(x) != len(y):
            print("size differs")
            sys.exit(1)
        if not x:
            break
        u = np.frombuffer(x, np.uint8)
        v = np.frombuffer(y, np.uint8)
        d = u != v
        if d.any():
            xo = u[d] ^ v[d]
            ok = ((xo == 0x80) | (xo == 0x08) | (xo == 0x88)) & ((v[d] & xo) == 0)
            n += int(ok.sum()) + int((ok & (xo == 0x88)).sum())
            bad += int((~ok).sum())
print(f"cleared sign bits {n}, other differences {bad}")
sys.exit(1 if bad else 0)
