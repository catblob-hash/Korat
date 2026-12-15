"""Build a Krea 2 engine job (official template, Qwen3-VL tokenizer) and run it.

usage: krea_job.py <engine> <dit> <te> <vae> "<prompt>" <out_dir> [key=value ...]
keys: negative, width, height, steps, cfg (standard scale; Krea guidance g = cfg - 1), seed, mu, distilled (1 / 0),
      scheduler (krea), sampler, dit (activation), dit_weights, attn, te_w, te_a, lora=path:strength, dump=1
KREA_HF: folder with the Qwen3-VL tokenizer files (default ~/korat-ref/krea2/qwen3vl4b).
dump=1 sets KORAT_DUMP_DIR=<out_dir> (cond / noise / sigmas for krea_ref.py e2e; KORAT_DUMP_LAYERS=0).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from transformers import AutoTokenizer

PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
          "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

eng, dit, te, vae, prompt, out = sys.argv[1:7]
kv, loras = {}, []
for a in sys.argv[7:]:
    k, v = a.split("=", 1)
    if k == "lora":
        p, s = v.rsplit(":", 1)
        loras.append({"path": p, "strength": float(s)})
    else:
        kv[k] = v
tok = AutoTokenizer.from_pretrained(os.path.expanduser(os.environ.get("KREA_HF", "~/korat-ref/krea2/qwen3vl4b")))
enc = lambda s: tok(PREFIX + s, truncation=True, max_length=512 + 34 - 5).input_ids + tok(SUFFIX).input_ids
os.makedirs(out, exist_ok=True)
W, H = int(kv.get("width", 1024)), int(kv.get("height", 1024))
cfg = float(kv.get("cfg", 1))
job = {
    "cmd": "generate", "id": "k1", "model": "krea",
    "models": {"dit": dit, "te": te, "vae": vae, "loras": loras},
    "precision": {"dit": {"w": kv.get("dit_weights", "auto"), "a": kv.get("dit", "auto"), "attn": kv.get("attn", "bf16")},
                  "te": {"w": kv.get("te_w", "int8"), "a": kv.get("te_a", "bf16")}},
    "cond": {"tokens": enc(prompt), "drop": 34},
    "width": W, "height": H, "steps": int(kv.get("steps", 8)), "cfg": cfg, "seed": int(kv.get("seed", 42)),
    "scheduler": kv.get("scheduler", "krea"), "sampler": kv.get("sampler", "euler"),
    "distilled": kv.get("distilled", "1") == "1",
    "output": f"{out}/out.rgba", "preview_path": f"{out}/preview", "preview_every": 1000,
}
if "mu" in kv:
    job["mu"] = float(kv["mu"])
if cfg > 1:
    job["uncond"] = {"tokens": enc(kv.get("negative", "")), "drop": 34}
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
