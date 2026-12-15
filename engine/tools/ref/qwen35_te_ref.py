"""Reference Qwen3.5 text-encoder pass for MOSS-Image (official transformers Qwen3_5Model, layers streamed to the
GPU, weights from a ComfyUI checkpoint: bf16, or int8 convrot dequantised so both sides use the same weights).

usage:
  qwen35_te_ref.py prep <dir> <tokenizer.json> <image|-> <prompt>   MOSS template (ai-toolkit "Picture 1:" layout
                                                                     with an image), writes ids.i32 / img.*
  qwen35_te_ref.py run  <dir> <model.safetensors> <config.json> [fp32]   compare <dir>/ours_h.f32 (TE_FINAL_NORM=1)
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def h4(G):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < G:
        h = torch.kron(h, h4)
    return h / G ** 0.5


if sys.argv[1] == "prep":
    d, tok_path, img, prompt = sys.argv[2:6]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    meta = {}
    if img != "-":
        im = Image.open(img).convert("RGB")
        w, h = im.size
        s = min(1.0, (384 * 384 / (w * h)) ** 0.5)
        W, H = max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)
        im = im.resize((W, H), Image.BICUBIC)
        n = (W // 32) * (H // 32)
        text = TEMPLATE.format("Picture 1: <|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" + prompt.strip())
        open(f"{d}/img.txt", "w").write(f"{W} {H}")
        open(f"{d}/img.rgb", "wb").write(im.tobytes())
        im.save(f"{d}/img.png")
        meta = {"W": W, "H": H}
    else:
        text = TEMPLATE.format(prompt.strip())
        for p in ("img.txt", "img.rgb"):
            if os.path.exists(f"{d}/{p}"):
                os.remove(f"{d}/{p}")
    ids = np.array(tok.encode(text, add_special_tokens=False).ids, np.int32)
    ids.tofile(f"{d}/ids.i32")
    json.dump(meta, open(f"{d}/meta.json", "w"))
    print("tokens", len(ids), "image tokens", int((ids == 248056).sum()))
    sys.exit(0)

d, mpath, cfg_path = sys.argv[2:5]
FP32 = "fp32" in sys.argv[5:]
DT = torch.float32 if FP32 else torch.bfloat16
from safetensors import safe_open
from transformers import AutoConfig, AutoModel

cfg = AutoConfig.from_pretrained(cfg_path if os.path.isdir(cfg_path) else os.path.dirname(cfg_path))
with torch.device("meta"):
    model = AutoModel.from_config(cfg)
f = safe_open(mpath, framework="pt", device="cuda")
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


ck = lambda n: "model." + n  # Qwen3_5Model name -> ComfyUI checkpoint name
static = {}
for n, _ in model.named_parameters():
    if ".layers." in n and n.startswith("language_model."):
        continue
    static[n] = get(ck(n))
missing, unexpected = model.load_state_dict(static, strict=False, assign=True)
print("non-layer missing", [m for m in missing if ".layers." not in m][:8])
# non-persistent buffers (rotary tables) are still on meta: rebuild them on the GPU
import transformers.models.qwen3_5.modeling_qwen3_5 as M
lm, vis = model.language_model, model.visual
lm.rotary_emb = M.Qwen3_5TextRotaryEmbedding(config=cfg.text_config).cuda()
if hasattr(vis, "rotary_pos_emb"):
    vis.rotary_pos_emb = type(vis.rotary_pos_emb)(cfg.vision_config.hidden_size // cfg.vision_config.num_heads // 2).cuda()
model.to(DT)


def pre(mod, args, kwargs):
    i = mod.layer_idx_
    sd = {n: get(ck(f"language_model.layers.{i}.{n}")) for n, _ in mod.named_parameters()}
    mod.load_state_dict(sd, assign=True)
    for n, b in list(mod.named_buffers()):
        if b.device.type == "meta":
            raise RuntimeError(f"meta buffer {n}")
    return None


def post(mod, args, out):
    mod.to_empty(device="meta")
    return None


for i, layer in enumerate(lm.layers):
    layer.layer_idx_ = i
    layer.register_forward_pre_hook(pre, with_kwargs=True)
    layer.register_forward_hook(post)

ids = torch.from_numpy(np.fromfile(f"{d}/ids.i32", np.int32).astype(np.int64))[None].cuda()
kw = {}
if os.path.exists(f"{d}/img.txt"):
    W, H = map(int, open(f"{d}/img.txt").read().split())
    rgb = np.frombuffer(open(f"{d}/img.rgb", "rb").read(), np.uint8).reshape(H, W, 3)
    from transformers import Qwen2VLImageProcessor
    proc = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3,
                                 image_std=[0.5] * 3, min_pixels=32 * 32, max_pixels=4096 * 4096)
    px = proc(images=[Image.fromarray(rgb)], return_tensors="pt")
    assert tuple(px["image_grid_thw"][0].tolist()) == (1, H // 16, W // 16), px["image_grid_thw"]
    kw = {"pixel_values": px["pixel_values"].cuda().to(DT), "image_grid_thw": px["image_grid_thw"].cuda(),
          "mm_token_type_ids": (ids == cfg.image_token_id).int()}
vis_out = {}
model.visual.register_forward_hook(lambda m, a, o: vis_out.update(o=o))
vb_out = {}
for bi, blk in enumerate(model.visual.blocks):
    blk.register_forward_hook(lambda m, a, o, bi=bi: vb_out.update({bi: (o[0] if isinstance(o, tuple) else o).float().cpu().numpy()}))
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False, output_hidden_states=True, **kw)
if kw:
    vo = vis_out["o"]
    emb = vo.pooler_output if hasattr(vo, "pooler_output") and vo.pooler_output is not None else vo[0]
    if isinstance(emb, (list, tuple)):
        emb = emb[0]
    np.save(f"{d}/ref_vis{'_fp32' if FP32 else ''}.npy", emb.float().cpu().numpy())
    if FP32 and os.path.exists(f"{d}/ref_vis.npy"):
        vb, vf = np.load(f"{d}/ref_vis.npy"), emb.float().cpu().numpy()
        cc = (vb * vf).sum(-1) / np.linalg.norm(vb, axis=-1) / np.linalg.norm(vf, axis=-1)
        print(f"vision embeddings bf16-ref vs fp32-ref: cos mean {cc.mean():.5f} min {cc.min():.5f}")
    p_ = f"{d}/dump/vis_emb.f32"
    if os.path.exists(p_):
        o = np.fromfile(p_, np.float32).reshape(emb.shape[0], -1)
        r = emb.float().cpu().numpy()
        cc = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
        print(f"vision embeddings: shape {r.shape} cos mean {cc.mean():.5f} min {cc.min():.5f}")
    np.savez(f"{d}/ref_vb{'_fp32' if FP32 else ''}.npz", **{str(k): v for k, v in vb_out.items()})
    if FP32 and os.path.exists(f"{d}/ref_vb.npz"):
        vbz = np.load(f"{d}/ref_vb.npz")
        for bi in (8, 12, 16, 24, 25, 26):
            r = vb_out[bi].reshape(-1, vb_out[bi].shape[-1]); o = vbz[str(bi)].reshape(r.shape)
            cc = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
            print(f"  bf16-ref vision block {bi}: cos mean {cc.mean():.5f} min {cc.min():.5f}")
    for bi in sorted(vb_out):
        p2 = f"{d}/dump/vis_b{bi}.f32"
        if os.path.exists(p2) and (bi < 4 or bi % 4 == 0 or bi > 23):
            r = vb_out[bi].reshape(-1, vb_out[bi].shape[-1]); o = np.fromfile(p2, np.float32).reshape(r.shape)
            cc = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
            print(f"  vision block {bi}: cos mean {cc.mean():.5f} min {cc.min():.5f}  absmax ref {np.abs(r).max():.1f} ours {np.abs(o).max():.1f}")
    lh = getattr(vo, "last_hidden_state", None)
    if lh is not None and os.path.exists(f"{d}/dump/vis_last.f32"):
        o = np.fromfile(f"{d}/dump/vis_last.f32", np.float32).reshape(lh.shape[0], -1)
        r = lh.float().cpu().numpy()
        print(f"vision last block: cos {(o*r).sum()/np.linalg.norm(o)/np.linalg.norm(r):.5f}")
    try:
        pos, _ = model.get_rope_index(ids, kw["image_grid_thw"], None, attention_mask=torch.ones_like(ids),
                                      mm_token_type_ids=kw["mm_token_type_ids"])
    except TypeError:
        pos, _ = model.get_rope_index(ids, kw["mm_token_type_ids"], kw["image_grid_thw"], None, torch.ones_like(ids))
    ours_p3 = np.fromfile(f"{d}/dump/p3.i32", np.int32).reshape(-1, 3).T
    ref_p3 = pos[:, 0].cpu().numpy()
    print("mrope positions equal:", np.array_equal(ours_p3, ref_p3))
    if not np.array_equal(ours_p3, ref_p3):
        bad = np.where((ours_p3 != ref_p3).any(0))[0]
        print("first differing tokens", bad[:8], "ours", ours_p3[:, bad[:4]].T.tolist(), "ref", ref_p3[:, bad[:4]].T.tolist())
ref = out.last_hidden_state[0].float().cpu().numpy()
np.save(f"{d}/ref_h{'_fp32' if FP32 else ''}.npy", ref)
hs = out.hidden_states


def cmpv(name, r):
    p_ = f"{d}/dump/{name}.f32"
    if not os.path.exists(p_):
        return
    r = r.float().reshape(-1).cpu().numpy()
    o = np.fromfile(p_, np.float32)
    if o.size != r.size:
        print(name, "size", o.size, r.size)
        return
    print(f"{name}: cos {(o*r).sum()/np.linalg.norm(o)/np.linalg.norm(r):.6f} rel rms {np.sqrt(((o-r)**2).mean())/r.std():.4f}")


for l in range(len(hs) - 1):
    cmpv(f"text_l{l}", hs[l + 1][0])
if os.path.exists(f"{d}/ours_h.f32"):
    ours = np.fromfile(f"{d}/ours_h.f32", np.float32).reshape(ref.shape)
    c = (ours * ref).sum(-1) / np.linalg.norm(ours, axis=-1) / np.linalg.norm(ref, axis=-1)
    img = ids[0].cpu().numpy() == cfg.image_token_id
    print("token cos first", np.round(c[:12], 4))
    print(f"all: ref std {ref.std():.3f} token cos mean {c.mean():.5f} min {c.min():.5f} rel rms "
          f"{np.sqrt(((ours-ref)**2).mean())/ref.std():.4f}" +
          (f" | image tokens cos min {c[img].min():.5f} text min {c[~img].min():.5f}" if img.any() else ""))
if FP32 and os.path.exists(f"{d}/ref_h.npy"):
    b16 = np.load(f"{d}/ref_h.npy")
    c = (b16 * ref).sum(-1) / np.linalg.norm(b16, axis=-1) / np.linalg.norm(ref, axis=-1)
    print(f"bf16-ref vs fp32-ref: token cos mean {c.mean():.5f} min {c.min():.5f}")
