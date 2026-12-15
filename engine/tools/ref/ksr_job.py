"""Run a Kandinsky ImageSR 2.0 job through the engine and compare with a reference PNG.

usage: ksr_job.py <engine> <dit> <vae> <in.png> <scale> <creativity | t=0.15> <out_dir> [ref.png] [key=value ...]
keys: dit=<activation> dit_weights=<storage> attn=bf16|int8 overlap=0.25
Writes <out_dir>/out.png; with ref.png prints the PSNR of ours vs the reference (8-bit RGB).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

eng, dit, vae, inp, scale, cr, out = sys.argv[1:8]
rest = sys.argv[8:]
ref = rest.pop(0) if rest and "=" not in rest[0] else None
kv = dict(a.split("=", 1) for a in rest)
os.makedirs(out, exist_ok=True)
im = Image.open(inp).convert("RGB")  # the official pipeline drops alpha the same way
w, h = im.size
a = np.concatenate([np.asarray(im, np.uint8), np.full((h, w, 1), 255, np.uint8)], axis=2)
open(f"{out}/in.rgba", "wb").write(a.tobytes())
job = {"cmd": "generate", "id": "s1", "model": "ksr", "models": {"dit": dit, "vae": vae},
       "image": {"path": f"{out}/in.rgba", "w": w, "h": h}, "scale": int(scale), "output": f"{out}/out.rgba",
       "overlap": float(kv.get("overlap", 0.25)),
       "precision": {"dit": {"w": kv.get("dit_weights", "auto"), "a": kv.get("dit", "auto"), "attn": kv.get("attn", "bf16")}}}
if cr.startswith("t="):
    job["t"] = float(cr[2:])
else:
    job["creativity"] = int(cr)
p = subprocess.run([eng], input=json.dumps(job) + "\n", capture_output=True, text=True)
open(f"{out}/engine.log", "w").write(p.stderr)
res = None
for line in p.stdout.splitlines():
    ev = json.loads(line)
    if ev.get("event") in ("done", "error"):
        res = ev
        print(json.dumps(ev)[:800])
if not res or res.get("event") != "done":
    sys.exit(1)
W, H = res["width"], res["height"]
o = np.frombuffer(open(f"{out}/out.rgba", "rb").read(), np.uint8).reshape(H, W, 4)[..., :3]
Image.fromarray(o).save(f"{out}/out.png")
if ref:
    r = np.asarray(Image.open(ref).convert("RGB"), np.float64)
    if r.shape != o.shape:
        sys.exit(f"reference is {r.shape}, ours {o.shape}")
    mse = ((r - o) ** 2).mean()
    print("PSNR vs reference: %.2f dB, max abs diff %d, mean abs %.3f" % (10 * np.log10(255 ** 2 / mse), np.abs(r - o).max(),
                                                                        np.abs(r - o).mean()))
