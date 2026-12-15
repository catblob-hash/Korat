"""Run one edit job through korat-engine in several DiT precision modes and compare the images.

usage: prec_matrix.py engine job.json outdir [steps]
The job's images / cond are reused; each mode writes outdir/<name>.png. PSNR is measured against the
first mode (bf16 checkpoint, W16A16 bf16, bf16 attention).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

engine, job_path, out = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
base = json.load(open(job_path))
jobdir = job_path.rsplit("/", 1)[0]
for im in base.get("images", []):
    if not im["path"].startswith("/"):
        im["path"] = f"{jobdir}/{im['path'].lstrip('./')}"
CK = os.path.expanduser("~/ComfyUI-Shared/models/diffusion_models/Qwen_Image_2.1_bf16.safetensors")
D = os.path.expanduser("~/Korat-data/models/diffusion_models/")
modes = [
    ("w16a16_bf16", CK, {"dit": "bf16"}),
    ("w16a16_fp16", CK, {"dit": "fp16"}),
    ("w8a16_int8", D + "qwen_image_2.1_int8_convrot.safetensors", {"dit": "bf16"}),
    ("w8a8_int8", D + "qwen_image_2.1_int8_convrot.safetensors", {"dit": "auto"}),
    ("w8a8_int8_attn8", D + "qwen_image_2.1_int8_convrot.safetensors", {"dit": "auto", "attn": "int8"}),
    ("w8a16_fp8", D + "Qwen-Image-2.1-FP8.safetensors", {"dit": "bf16"}),
    ("w8a8_fp8", D + "Qwen-Image-2.1-FP8.safetensors", {"dit": "auto"}),
    ("w4a16", D + "qwen_image_2.1_int4_convrot.safetensors", {"dit": "bf16"}),
    ("w4a8_int8", D + "qwen_image_2.1_int4_convrot.safetensors", {"dit": "int8"}),
    ("w4a4", D + "qwen_image_2.1_int4_convrot.safetensors", {"dit": "auto"}),
    ("w4a4_attn8", D + "qwen_image_2.1_int4_convrot.safetensors", {"dit": "auto", "attn": "int8"}),
]
if len(sys.argv) > 5:
    modes = [m for m in modes if m[0] in sys.argv[5].split(",")]

p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
W, H = base["width"], base["height"]
ref = None
for name, ck, prec in modes:
    job = dict(base)
    job["id"] = name
    job["steps"] = steps
    job["models"] = dict(base["models"], dit=ck)
    job["precision"] = dict(prec, te="w8a16")
    job["output"] = f"{out}/{name}.rgba"
    job.pop("preview_path", None)
    p.stdin.write(json.dumps(job) + "\n")
    p.stdin.flush()
    while True:
        ev = json.loads(p.stdout.readline())
        if ev.get("event") in ("done", "error", "fatal", "cancelled"):
            break
    if ev.get("event") != "done":
        print(name, "FAILED", ev)
        continue
    img = np.fromfile(job["output"], np.uint8).reshape(H, W, 4)[..., :3].astype(np.float64)
    Image.fromarray(img.astype(np.uint8)).save(f"{out}/{name}.png")
    t = ev["timings"]
    psnr = ""
    if ref is None:
        ref = img
    else:
        mse = ((img - ref) ** 2).mean()
        psnr = f"PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-9)):5.1f} dB"
    print(f"{name:18s} sampling {t.get('sampling_ms', 0) / 1000:6.2f}s ({t.get('sampling_ms', 0) / steps:6.0f} ms/step)"
          f" prefix {t.get('prefix_ms', 0):5.0f} ms load {t.get('dit_load_ms', 0):6.0f} ms  {psnr}  [{t.get('dit_mode', '')}]",
          flush=True)
p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
p.stdin.flush()
p.wait(timeout=60)
