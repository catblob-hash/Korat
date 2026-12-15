"""Build a MOSS-Image engine job (MOSS chat template, Qwen3.5 tokenizer) and optionally run it.

usage: moss_job.py <tokenizer.json> <out_dir> <dit> <te> <vae> "<prompt>" [key=value ...] [run=<engine>]
keys: negative, width, height, steps, cfg, seed, scheduler, sampler, shift, dit (precision), attn, dit_weights,
      lora=path:strength (repeatable), uncond_skip=22 (comma list, empty = none)
"""
import json
import os
import subprocess
import sys

from tokenizers import Tokenizer

TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
tok_path, out, dit, te, vae, prompt = sys.argv[1:7]
kv = {}
loras = []
for a in sys.argv[7:]:
    k, v = a.split("=", 1)
    if k == "lora":
        p, s = v.rsplit(":", 1)
        loras.append({"path": p, "strength": float(s)})
    else:
        kv[k] = v
tok = Tokenizer.from_file(tok_path)
enc = lambda s: tok.encode(TEMPLATE.format(s.strip()), add_special_tokens=False).ids
os.makedirs(out, exist_ok=True)
job = {
    "cmd": "generate", "id": "t1", "model": "moss",
    "models": {"dit": dit, "te": te, "vae": vae, "loras": loras},
    "precision": {"dit": kv.get("dit", "auto"), "dit_weights": kv.get("dit_weights", "native"), "attn": kv.get("attn", "bf16")},
    "cond": {"tokens": enc(prompt)}, "uncond": {"tokens": enc(kv.get("negative", ""))},
    "width": int(kv.get("width", 1024)), "height": int(kv.get("height", 1024)), "steps": int(kv.get("steps", 50)),
    "cfg": float(kv.get("cfg", 3)), "seed": int(kv.get("seed", 42)), "scheduler": kv.get("scheduler", "moss"),
    "sampler": kv.get("sampler", "euler"), "shift": float(kv.get("shift", 5)),
    "uncond_skip": [int(x) for x in kv.get("uncond_skip", "22").split(",") if x],
    "output": f"{out}/out.rgba", "preview_path": f"{out}/preview", "preview_every": 1000,
}
json.dump(job, open(f"{out}/job.json", "w"))
print("cond tokens", len(job["cond"]["tokens"]))
if "run" in kv:
    p = subprocess.run([kv["run"]], input=json.dumps(job) + "\n", capture_output=True, text=True)
    open(f"{out}/engine.log", "w").write(p.stderr)
    for line in p.stdout.splitlines():
        ev = json.loads(line)
        if ev.get("event") in ("done", "error"):
            print(json.dumps(ev)[:600])
    import numpy as np
    from PIL import Image
    if os.path.exists(f"{out}/out.rgba"):
        a = np.frombuffer(open(f"{out}/out.rgba", "rb").read(), np.uint8).reshape(job["height"], job["width"], 4)
        Image.fromarray(a[..., :3]).save(f"{out}/out.png")
        print("wrote", f"{out}/out.png")
