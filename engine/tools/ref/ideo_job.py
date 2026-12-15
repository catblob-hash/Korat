"""Build an Ideogram 4.6 engine job (official template, Qwen3-VL tokenizer) and run it.

usage: ideo_job.py <engine> <dit> <te> <vae> "<prompt>" <out_dir> [key=value ...]
keys: width, height, steps, seed, mu, std, alpha, dit (activation), dit_weights, te_w, te_a, lora=path:strength,
      ref=<image file> (repeatable; snapped to the 32-pixel grid with PIL bicubic as the official pipeline), dump=1
IDEO_TOK: folder with the Qwen3-VL tokenizer files (default ~/korat-ref/ideo/tokenizer).
dump=1 sets KORAT_DUMP_DIR=<out_dir> (taps / noise / sigmas / refs for ideo_ref.py e2e; KORAT_DUMP_LAYERS=0).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from transformers import AutoTokenizer

eng, dit, te, vae, prompt, out = sys.argv[1:7]
kv, loras, refs = {}, [], []
for a in sys.argv[7:]:
    k, v = a.split("=", 1)
    if k == "lora":
        p, s = v.rsplit(":", 1)
        loras.append({"path": p, "strength": float(s)})
    elif k == "ref":
        refs.append(v)
    else:
        kv[k] = v
tok = AutoTokenizer.from_pretrained(os.path.expanduser(os.environ.get("IDEO_TOK", "~/korat-ref/ideo/tokenizer")))
text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("" if refs else "<|im_start|>assistant\n")
ids = tok(text, add_special_tokens=False)["input_ids"]
os.makedirs(out, exist_ok=True)
ref_files, grids = [], []
for i, r in enumerate(refs):
    im = Image.open(r).convert("RGB")
    w, h = im.size
    scale = min(1.0, (4096 * 4096 / float(w * h)) ** 0.5)
    tw, th = max(32, int(w * scale) // 32 * 32), max(32, int(h * scale) // 32 * 32)
    if (tw, th) != im.size:
        im = im.resize((tw, th), Image.Resampling.BICUBIC)
    a = np.concatenate([np.asarray(im, np.uint8), np.full((th, tw, 1), 255, np.uint8)], -1)
    p = f"{out}/ref{i}.rgba"
    a.tofile(p)
    ref_files.append({"path": p, "w": tw, "h": th})
    grids.append((th // 32, tw // 32))
if refs and "width" not in kv:
    W, H = ref_files[0]["w"], ref_files[0]["h"]
else:
    W, H = int(kv.get("width", 1024)), int(kv.get("height", 1024))
open(f"{out}/ref_grids.txt", "w").write("".join(f"{a} {b}\n" for a, b in grids))
job = {
    "cmd": "generate", "id": "i1", "model": "ideogram",
    "models": {"dit": dit, "te": te, "vae": vae, "loras": loras},
    "precision": {"dit": {"w": kv.get("dit_weights", "auto"), "a": kv.get("dit", "auto")},
                  "te": {"w": kv.get("te_w", "int8"), "a": kv.get("te_a", "bf16")}},
    "cond": {"tokens": ids}, "refs": ref_files,
    "width": W, "height": H, "steps": int(kv.get("steps", 12)), "seed": int(kv.get("seed", 42)),
    "mu": float(kv.get("mu", 1.25)), "std": float(kv.get("std", 2.25)), "alpha": float(kv.get("alpha", 0.25)),
    "output": f"{out}/out.rgba", "preview_path": f"{out}/preview", "preview_every": 1000,
}
json.dump(job, open(f"{out}/job.json", "w"))
env = dict(os.environ)
if kv.get("dump") == "1":
    env["KORAT_DUMP_DIR"] = out
    env["KORAT_DUMP_LAYERS"] = "0"
p = subprocess.run([eng], input=json.dumps(job) + "\n", capture_output=True, text=True, env=env)
open(f"{out}/engine.log", "w").write(p.stderr)
for line in p.stdout.splitlines():
    ev = json.loads(line)
    if ev.get("event") in ("done", "error"):
        print(json.dumps(ev)[:900])
if os.path.exists(f"{out}/out.rgba"):
    a = np.frombuffer(open(f"{out}/out.rgba", "rb").read(), np.uint8).reshape(H, W, 4)
    Image.fromarray(a[..., :3]).save(f"{out}/out.png")
    print("wrote", f"{out}/out.png")
