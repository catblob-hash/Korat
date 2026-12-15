"""Build a MiniMax H3 engine job (raw prompt tokens, Qwen tokenizer, no special tokens) and optionally run it.

usage: h3_job.py <tokenizer.json> <out_dir> <dit> <te> <vae> "<prompt>" [key=value ...] [run=<engine>]
keys: width, height, seed, dit (activation precision), dit_weights, attn, te (w8a16 | w8a8)
"""
import json
import os
import subprocess
import sys

from tokenizers import Tokenizer

tok_path, out, dit, te, vae, prompt = sys.argv[1:7]
kv = dict(a.split("=", 1) for a in sys.argv[7:])
tok = Tokenizer.from_file(tok_path)
ids = tok.encode(prompt, add_special_tokens=False).ids[:4096]
os.makedirs(out, exist_ok=True)
job = {
    "cmd": "generate", "id": "h3", "model": "h3",
    "models": {"dit": dit, "te": te, "vae": vae},
    "precision": {"dit": kv.get("dit", "auto"), "dit_weights": kv.get("dit_weights", "native"), "attn": kv.get("attn", "bf16"),
                  "te": kv.get("te", "w8a16")},
    "cond": {"tokens": ids},
    "width": int(kv.get("width", 1024)), "height": int(kv.get("height", 1024)), "seed": int(kv.get("seed", 42)),
    "output": f"{out}/out.rgba",
}
json.dump(job, open(f"{out}/job.json", "w"))
print("prompt tokens", len(ids))
if "run" in kv:
    env = dict(os.environ)
    p = subprocess.run([kv["run"]], input=json.dumps(job) + "\n", capture_output=True, text=True, env=env)
    open(f"{out}/engine.log", "w").write(p.stderr)
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") in ("done", "error", "step"):
            print(json.dumps(ev)[:600])
    if os.path.exists(f"{out}/out.rgba"):
        import numpy as np
        from PIL import Image
        a = np.frombuffer(open(f"{out}/out.rgba", "rb").read(), np.uint8).reshape(job["height"], job["width"], 4)
        Image.fromarray(a[..., :3]).save(f"{out}/out.png")
        print("wrote", f"{out}/out.png")
