"""Official T5Gemma encoder output (transformers' T5GemmaEncoder.forward, sdpa, as Vidu S3's T5GemmaTextEncoder runs it)
for the engine's T5GemmaEncoder. The 9B encoder does not fit the box's GPU (or its free RAM) whole, so each layer's
weights are put on the GPU by a forward pre-hook and dropped after it: the forward itself is the official one.

  t5_ref.py <t5gemma dir> <out dir> [dtype=bf16|fp32] [text=...] [name=ref_text.f32] [sdpa=math] [device=cpu] [layers=<file>] [jitter=<seed>]
writes ids.i32 (the official tokenizer's ids for the prompt) and <name> [n][hidden] fp32.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoder, T5GemmaRotaryEmbedding

path, out = sys.argv[1], sys.argv[2]
opt = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[opt.get("dtype", "bf16")]
text = opt.get("text", (
    "A young woman with shoulder-length auburn hair sits at a wooden desk by a rain-streaked window, speaking warmly "
    "to the camera while gesturing with her right hand; soft afternoon light, shallow depth of field, gentle handheld "
    "motion. 她微笑着说：今天我们来聊聊如何在家里种植香草。"))
name = opt.get("name", "ref_text.f32" if dtype == torch.bfloat16 else "f32_text.f32")
dev = torch.device(opt.get("device", "cuda"))  # device=cpu: other GEMM kernels (a floor that moves the matmuls too)
os.makedirs(out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(path)
tok.padding_side = "right"
batch = tok([text], truncation=True, max_length=4096, padding=False, return_tensors="pt")
ids = batch["input_ids"]
ids[0].to(torch.int32).numpy().tofile(os.path.join(out, "ids.i32"))
print("tokens", ids.shape[1], ids[0, :8].tolist())

cfg = AutoConfig.from_pretrained(path).encoder
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    enc = T5GemmaEncoder(cfg)
enc.eval().requires_grad_(False)
enc.rotary_emb = T5GemmaRotaryEmbedding(config=cfg).to(dev)

wmap = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
files = {}


def tensor(name):
    f = wmap[name]
    if f not in files:
        files[f] = safe_open(os.path.join(path, f), "pt", device="cpu")
    return files[f].get_tensor(name)


def materialise(module, prefix):
    module.to_empty(device=dev)
    module.to(dtype)
    # (a fresh host copy first: a GPU copy straight from safetensors' mapped tensor kept its pages resident, ~0.4 GB per
    # layer, in bf16 where no conversion copy is made)
    sd = {k: tensor(prefix + k).clone().to(dev, dtype) for k in module.state_dict().keys()}
    module.load_state_dict(sd, strict=True)


materialise(enc.embed_tokens, "model.encoder.embed_tokens.")
if "jitter" in opt:  # jitter=<seed>: every embedding element moved by -1 / 0 / +1 bf16 ulp (how far a 1-ulp change travels)
    g = torch.Generator().manual_seed(int(opt["jitter"]))

    def jitter(m, a, o):
        d = torch.randint(-1, 2, o.shape, generator=g, dtype=torch.int16).to(o.device)
        return (o.view(torch.int16) + d).view(o.dtype) if o.dtype == torch.bfloat16 else o

    enc.embed_tokens.register_forward_hook(jitter)
materialise(enc.norm, "model.encoder.norm.")
def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 >> 20


layer_out = []


def drop(m, i, o):
    """after a layer: its weights off the GPU (returns None: a forward hook's value would replace the output)"""
    m.to("meta")
    if opt.get("layers"):
        layer_out.append((o[0] if isinstance(o, tuple) else o)[0].to(torch.bfloat16).view(torch.int16).cpu().numpy())
    if i % 10 == 0:
        print("layer", i, "rss", rss(), "MiB", flush=True)


print("rss after embeddings", rss(), "MiB", flush=True)
for i, layer in enumerate(enc.layers):
    layer.register_forward_pre_hook(lambda m, a, i=i: materialise(m, f"model.encoder.layers.{i}."))
    layer.register_forward_hook(lambda m, a, o, i=i: drop(m, i, o))

import contextlib
from torch.nn.attention import SDPBackend, sdpa_kernel
# sdpa=math: the reference SDPA kernel instead of the fused one (a second, equally official bf16 run: the noise floor)
ctx = sdpa_kernel(SDPBackend.MATH) if opt.get("sdpa") == "math" else contextlib.nullcontext()
with torch.inference_mode(), ctx:
    h = enc(input_ids=ids.to(dev), attention_mask=batch["attention_mask"].to(dev)).last_hidden_state
h = h[0].float().cpu().numpy()
h.tofile(os.path.join(out, name))
if opt.get("layers"):  # layers=<file>: every layer's output, bf16 [layers][n][hidden]
    np.stack(layer_out).tofile(os.path.join(out, opt["layers"]))
print(name, h.shape, float(np.abs(h).mean()))
