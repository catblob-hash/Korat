"""Reference Qwen3-VL text-encoder pass (official transformers modelling, weights dequantised from the
ComfyUI int8 convrot checkpoint), following QwenImage21Pipeline._get_qwen_prompt_embeds.

usage:
  te_ref.py prep <dir> <image|-> <prompt>          tokenise with the official processor, write ids/img
  te_ref.py run  <dir> <model.safetensors> <hf_dir>  run the reference, compare with <dir>/ours_h.f32
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

SYS = "Comprehend and analyze the provided prompt."
T2I = f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
TI2I = (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>"
        f"{{}}<|im_end|>\n<|im_start|>assistant\n")


def h4(G):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < G:
        h = torch.kron(h, h4)
    return h / G ** 0.5


def dequant(path):
    from safetensors import safe_open
    out = {}
    H = {}
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        for k in keys:
            if k.endswith(".comfy_quant") or k.endswith(".weight_scale"):
                continue
            v = f.get_tensor(k)
            base = k[: -len(".weight")] if k.endswith(".weight") else None
            if base and v.dtype == torch.int8:
                cfg = json.loads(bytes(f.get_tensor(base + ".comfy_quant").tolist()).decode())
                s = f.get_tensor(base + ".weight_scale").float().reshape(-1, 1)
                N, K = v.shape
                w = torch.empty(N, K, dtype=torch.bfloat16)
                G = cfg.get("convrot_groupsize", 256) if cfg.get("convrot") else 0
                if G and G not in H:
                    H[G] = h4(G)
                for r0 in range(0, N, 4096):
                    blk = v[r0:r0 + 4096].float() * s[r0:r0 + 4096]
                    if G:
                        n = blk.shape[0]
                        blk = (blk.reshape(n, K // G, G) @ H[G]).reshape(n, K)
                    w[r0:r0 + 4096] = blk.to(torch.bfloat16)
                v = w
            nk = k
            if nk.startswith("model.") and not nk.startswith("model.visual."):
                nk = "model.language_model." + nk[len("model."):]
            out[nk] = v
    return out


if sys.argv[1] == "prep":
    d, img, prompt = sys.argv[2], sys.argv[3], sys.argv[4]
    from transformers import Qwen3VLProcessor
    proc = Qwen3VLProcessor.from_pretrained(os.path.expanduser("~/korat-ref/hf/processor"))
    if img != "-":
        im = Image.open(img).convert("RGB")
        w, h = im.size
        s = (512 * 384 / (w * h)) ** 0.5
        im = im.resize((round(w * s / 32) * 32, round(h * s / 32) * 32), Image.LANCZOS)
        inputs = proc(text=[TI2I.format(prompt)], images=[im], return_tensors="pt")
        open(f"{d}/img.txt", "w").write(f"{im.size[0]} {im.size[1]}")
        open(f"{d}/img.rgb", "wb").write(im.tobytes())
        im.save(f"{d}/img.png")
    else:
        inputs = proc(text=[T2I.format(prompt)], return_tensors="pt")
    ids = inputs["input_ids"][0].numpy().astype(np.int32)
    ids.tofile(f"{d}/ids.i32")
    torch.save(dict(inputs), f"{d}/inputs.pt")
    print("tokens", len(ids), "image tokens", int((ids == 151655).sum()), {k: tuple(v.shape) for k, v in inputs.items()})
    sys.exit(0)

d, mpath, hf = sys.argv[2], sys.argv[3], sys.argv[4]
FP32 = "fp32" in sys.argv[5:]
DT = torch.float32 if FP32 else torch.bfloat16
from safetensors import safe_open
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
import transformers.models.qwen3_vl.modeling_qwen3_vl as M
cfg = Qwen3VLConfig.from_pretrained(f"{hf}/text_encoder")
with torch.device("meta"):
    model = Qwen3VLForConditionalGeneration(cfg)
f = safe_open(mpath, framework="pt", device="cuda")
keys = set(f.keys())
Hc = {}

def get(k):
    v = f.get_tensor(k)
    base = k[: -len(".weight")] if k.endswith(".weight") else None
    if base and v.dtype == torch.int8:
        qc = json.loads(bytes(f.get_tensor(base + ".comfy_quant").cpu().tolist()).decode())
        w = v.float() * f.get_tensor(base + ".weight_scale").float().reshape(-1, 1)
        if qc.get("convrot"):
            G = qc.get("convrot_groupsize", 256)
            if G not in Hc:
                Hc[G] = h4(G).cuda()
            N, K = w.shape
            w = (w.reshape(N, K // G, G) @ Hc[G]).reshape(N, K)
        v = w
    return v.to(DT) if v.is_floating_point() else v

def ckey(nk):  # HF name -> checkpoint name
    if nk.startswith("model.language_model."):
        return "model." + nk[len("model.language_model."):]
    return nk

base = model.model
static = {}
for nk, _ in base.named_parameters():
    if ".layers." in nk:
        continue
    static[nk] = get(ckey("model." + nk))
missing, unexpected = base.load_state_dict(static, strict=False, assign=True)
print("non-layer missing", [m for m in missing if ".layers." not in m][:5])
lm = base.language_model
lm.rotary_emb = M.Qwen3VLTextRotaryEmbedding(config=cfg.text_config).cuda()
vis = base.visual
vis.rotary_pos_emb = M.Qwen3VLVisionRotaryEmbedding(cfg.vision_config.hidden_size // cfg.vision_config.num_heads // 2).cuda()
base.to(DT)

def pre(mod, args, kwargs):
    i = mod.layer_idx_
    sd = {n: get(ckey(f"model.language_model.layers.{i}.{n}")) for n, _ in mod.named_parameters()}
    mod.load_state_dict(sd, assign=True)
    return None

def post(mod, args, out):
    mod.to_empty(device="meta")
    return None

EMU = "q8" in sys.argv[5:]
if EMU:
    H256 = h4(256).cuda()
    def qhook(mod, args):
        x = args[0]
        sh = x.shape
        xr = (x.float().reshape(-1, sh[-1] // 256, 256) @ H256).reshape(-1, sh[-1])
        sc = (xr.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-30)
        xq = (xr / sc).round().clamp(-128, 127) * sc
        x2 = (xq.reshape(-1, sh[-1] // 256, 256) @ H256).reshape(sh)
        return (x2.to(x.dtype),)
    for layer in lm.layers:
        for n_, m_ in layer.named_modules():
            if isinstance(m_, torch.nn.Linear):
                m_.register_forward_pre_hook(qhook)
for i, layer in enumerate(lm.layers):
    layer.layer_idx_ = i
    layer.register_forward_pre_hook(pre, with_kwargs=True)
    layer.register_forward_hook(post)
inputs = torch.load(f"{d}/inputs.pt")
inputs = {k: v.to("cuda") for k, v in inputs.items()}
if FP32:
    inputs["pixel_values"] = inputs["pixel_values"].float()
vis_out = {}
vis.register_forward_hook(lambda m, a, o: vis_out.update(o=o))
vis.blocks[-1].register_forward_hook(lambda m, a, o: vis_out.update(last=o))
handle = lm.norm.register_forward_hook(lambda module, args, output: args[0])
with torch.no_grad():
    out = base(**inputs, output_hidden_states=True)
handle.remove()
ref = out.hidden_states[-1][0].float().cpu().numpy()
def cmpv(name, r):
    p_ = f"{d}/dump/{name}.f32"
    if not os.path.exists(p_):
        return
    r = r.float().reshape(-1).cpu().numpy()
    o = np.fromfile(p_, np.float32)
    if o.size != r.size:
        print(name, "size", o.size, r.size); return
    print(f"{name}: cos {(o*r).sum()/np.linalg.norm(o)/np.linalg.norm(r):.6f} rel rms {np.sqrt(((o-r)**2).mean())/r.std():.4f}")
hs = out.hidden_states
cmpv("text_in", hs[0][0])
for l in range(len(hs) - 1):
    cmpv(f"text_l{l}", hs[l + 1][0])
def tokcos(name, r):
    p_ = f"{d}/dump/{name}.f32"
    o = np.fromfile(p_, np.float32).reshape(r.shape[-2], -1)
    r = r[0].float().cpu().numpy()
    c = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
    img = np.array(inputs["input_ids"][0].cpu().numpy() == 151655)
    print(f"  {name}: text-token cos min {c[~img].min():.4f} mean {c[~img].mean():.4f} | image-token cos min {c[img].min():.4f} mean {c[img].mean():.4f}")
for l in (3, 8, 16, 24, 28, 29, 30, 31, 32, 33, 34, 35):
    tokcos(f"text_l{l}", hs[l + 1])
    r = hs[l + 1][0].float()
    print(f"     ref absmax {r.abs().max().item():9.1f}  top dims {r.abs().amax(0).topk(4).indices.tolist()}  median|x| {r.abs().median().item():.3f}")
pos_ids, _ = base.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"], None, inputs["attention_mask"])
ours_p3 = np.fromfile(f"{d}/dump/p3.i32", np.int32).reshape(-1, 3).T
print("mrope positions equal:", np.array_equal(ours_p3, pos_ids[:, 0].cpu().numpy()), ours_p3[:, 15:25], pos_ids[:, 0, 15:25].cpu().numpy())
vo = vis_out["o"]
cmpv("vis_last", vis_out["last"])
cmpv("vis_emb", vo.pooler_output[0] if isinstance(vo.pooler_output, (list, tuple)) else vo.pooler_output)
for i, f_ in enumerate(vo.deepstack_features):
    cmpv(f"vis_ds{i}", f_)
np.save(f"{d}/ref_h{'_fp32' if FP32 else ''}.npy", ref)
if FP32 and os.path.exists(f"{d}/ref_h.npy"):
    b16 = np.load(f"{d}/ref_h.npy")
    c = (b16 * ref).sum(-1) / np.linalg.norm(b16, axis=-1) / np.linalg.norm(ref, axis=-1)
    img_ = inputs["input_ids"][0].cpu().numpy() == 151655
    print(f"bf16-ref vs fp32-ref: text cos min {c[~img_].min():.4f} mean {c[~img_].mean():.4f} | image cos min {c[img_].min():.4f} mean {c[img_].mean():.4f}")
ours = np.fromfile(f"{d}/ours_h.f32", np.float32).reshape(ref.shape)
drop = 14
for name, sl in (("all", slice(None)), ("after-system", slice(drop, None))):
    a, b = ours[sl], ref[sl]
    cos_tok = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    if name == "all":
        print("first tokens cos", np.round(cos_tok[:16], 3), "worst idx", np.argsort(cos_tok)[:8])
    print(f"{name}: ref std {b.std():.3f}  token cos mean {cos_tok.mean():.5f} min {cos_tok.min():.5f}  "
          f"rel rms {np.sqrt(((a-b)**2).mean())/b.std():.4f}")
