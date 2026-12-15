"""Build an engine job (official Qwen-Image 2.1 templates) for end-to-end tests.

usage: make_job.py <workdir> <image|-> <prompt> <dit> [steps] [seed] [sampler] [scheduler] [cfg] [neg]
Writes <workdir>/job.json and the resized reference image (raw RGBA). Model files are only read.
"""
import json, math, os, sys
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

wd, img, prompt, dit = sys.argv[1:5]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 42
sampler = sys.argv[7] if len(sys.argv) > 7 else "euler"
sched = sys.argv[8] if len(sys.argv) > 8 else "flowmatch"
cfg = float(sys.argv[9]) if len(sys.argv) > 9 else 1.0
neg = sys.argv[10] if len(sys.argv) > 10 else None
M = os.path.expanduser("~/ComfyUI-Shared/models")
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/korat-ref/hf/processor"))
SYS = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
drop = len(tok(SYS)["input_ids"])
PAD = tok.convert_tokens_to_ids("<|image_pad|>")


def dims(area, ratio):
    w = math.sqrt(area * ratio)
    h = w / ratio
    return round(w / 32) * 32, round(h / 32) * 32


images, W, H = [], 1024, 1024
if img != "-":
    im = Image.open(img).convert("RGBA")
    w, h = dims(1024 * 1024, im.size[0] / im.size[1])
    W, H = w, h
    im = im.resize((w, h), Image.LANCZOS)
    p = os.path.join(wd, "ref0.rgba")
    open(p, "wb").write(im.tobytes())
    im.save(os.path.join(wd, "ref0.png"))
    images.append({"path": p, "w": w, "h": h})


def encode(text):
    if not images:
        return tok(SYS + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
    a = tok(SYS + "<|im_start|>user\n<image1><|vision_start|>")["input_ids"]
    b = tok(f"<|vision_end|>{text}<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
    return a + [PAD] * ((images[0]["h"] // 32) * (images[0]["w"] // 32)) + b


job = {
    "cmd": "generate", "id": "t1",
    "models": {"dit": dit, "te": f"{M}/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
               "vae": f"{M}/vae/Qwen_Image_2.1_bf16-vae.safetensors"},
    "cond": {"tokens": encode(prompt), "drop": drop},
    "images": images, "width": W, "height": H, "steps": steps, "seed": seed,
    "sampler": sampler, "scheduler": sched, "cfg": cfg,
    "output": os.path.join(wd, "out.rgba"), "preview_path": os.path.join(wd, "preview"), "preview_every": 4,
}
if neg is not None:
    job["uncond"] = {"tokens": encode(neg), "drop": drop}
json.dump(job, open(os.path.join(wd, "job.json"), "w"))
print(f"{W}x{H} tokens={len(job['cond']['tokens'])} drop={drop}")
