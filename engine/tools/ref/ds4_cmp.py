"""Compare engine dumps (h{l}.f32 [T][4][5120] fp32) / logits.f32 with ds4_ref.py outputs (h{l}.npy, logits.npy).

  ds4_cmp.py <ref_dir> <eng_dir> [--layers N]
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('ref'); ap.add_argument('eng'); ap.add_argument('--layers', type=int, default=40)
a = ap.parse_args()
D = 5120
for l in range(a.layers):
    rp, ep = os.path.join(a.ref, f'h{l}.npy'), os.path.join(a.eng, f'h{l}.f32')
    if not (os.path.exists(rp) and os.path.exists(ep)):
        continue
    r = np.load(rp).reshape(-1, 4 * D).astype(np.float64)
    e = np.fromfile(ep, np.float32).reshape(-1, 4 * D).astype(np.float64)
    n = min(len(r), len(e))
    r, e = r[:n], e[:n]
    cos = (r * e).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(e, axis=1) + 1e-30)
    d = np.abs(r - e)
    rel = d.max(1) / (np.abs(r).max(1) + 1e-30)
    exact = (r == e).mean()
    print(f'layer {l:2d}: rows {n}  cos min {cos.min():.7f} mean {cos.mean():.7f}  max|d|/max|r| worst {rel.max():.2e}  '
          f'bit-equal {100 * exact:.2f}%  worst row {int(cos.argmin())}')
rp, ep = os.path.join(a.ref, 'logits.npy'), os.path.join(a.eng, 'logits.f32')
if os.path.exists(rp) and os.path.exists(ep):
    r = np.load(rp).astype(np.float64)
    V = r.shape[-1]
    e = np.fromfile(ep, np.float32).reshape(-1, V).astype(np.float64)
    n = min(len(r), len(e))
    r, e = r[:n], e[:n]
    def lsm(x):
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))
    lr, le = lsm(r), lsm(e)
    kl = (np.exp(lr) * (lr - le)).sum(1)
    top = (r.argmax(1) == e.argmax(1)).mean()
    print(f'logits: rows {n}  KL(ref||eng) mean {kl.mean():.2e} max {kl.max():.2e}  top-1 agree {100 * top:.1f}%  '
          f'max|d| {np.abs(r - e).max():.4f}')
