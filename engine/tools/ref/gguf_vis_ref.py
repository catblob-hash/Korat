"""Reference for a GGUF mmproj vision tower (llama.cpp "clip", projector qwen3vl_merger): official transformers
Qwen3_5VisionModel with the weights read from the mmproj by gguf-py, fp32 on the CPU. Compares the merged image
embeddings with ours (te_test with KORAT_DUMP_DIR=<dir>/dump: vis_emb.f32, vis_b<N>.f32).

usage: PYTHONPATH=<llama.cpp>/gguf-py gguf_vis_ref.py <mmproj.gguf> <dir with img.rgb / img.txt>
"""
import os
import sys

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from PIL import Image

mm, d = sys.argv[1], sys.argv[2]
r = GGUFReader(mm)


def meta(k):
    f = r.fields[k]
    v = f.parts[f.data[0]]
    return v.tobytes().decode() if f.types[0].name == "STRING" else v.tolist()[0]


def arr(k):
    f = r.fields[k]
    return [f.parts[i].tolist()[0] for i in f.data]


assert meta("clip.projector_type") == "qwen3vl_merger", meta("clip.projector_type")
nblk = meta("clip.vision.block_count")
ds = [i for i, v in enumerate(arr("clip.vision.is_deepstack_layers")) if v] if "clip.vision.is_deepstack_layers" in r.fields else []
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel

cfg = Qwen3_5VisionConfig(depth=nblk, hidden_size=meta("clip.vision.embedding_length"),
                          intermediate_size=meta("clip.vision.feed_forward_length"),
                          num_heads=meta("clip.vision.attention.head_count"), out_hidden_size=meta("clip.vision.projection_dim"),
                          patch_size=meta("clip.vision.patch_size"), spatial_merge_size=meta("clip.vision.spatial_merge_size"),
                          temporal_patch_size=2, hidden_act="gelu_pytorch_tanh", deepstack_visual_indexes=ds)
t = {x.name: x for x in r.tensors}
cfg.num_position_embeddings = int(t["v.position_embd.weight"].shape[1])


def get(n):
    x = t[n]
    v = dequantize(x.data, x.tensor_type).astype(np.float32)
    return torch.from_numpy(v.reshape([int(s) for s in reversed(x.shape)]).copy())


sd = {"patch_embed.proj.weight": torch.stack([get("v.patch_embd.weight"), get("v.patch_embd.weight.1")], 2),
      "patch_embed.proj.bias": get("v.patch_embd.bias"), "pos_embed.weight": get("v.position_embd.weight")}
for i in range(nblk):
    for g, h in (("attn_qkv", "attn.qkv"), ("attn_out", "attn.proj"), ("ffn_up", "mlp.linear_fc1"),
                 ("ffn_down", "mlp.linear_fc2"), ("ln1", "norm1"), ("ln2", "norm2")):
        for s in ("weight", "bias"):
            sd[f"blocks.{i}.{h}.{s}"] = get(f"v.blk.{i}.{g}.{s}")
for g, h in (("v.post_ln", "merger.norm"), ("mm.0", "merger.linear_fc1"), ("mm.2", "merger.linear_fc2")):
    for s in ("weight", "bias"):
        sd[f"{h}.{s}"] = get(f"{g}.{s}")
for k, b in enumerate(ds):
    for g, h in (("norm", "norm"), ("fc1", "linear_fc1"), ("fc2", "linear_fc2")):
        for s in ("weight", "bias"):
            sd[f"deepstack_merger_list.{k}.{h}.{s}"] = get(f"v.deepstack.{b}.{g}.{s}")
model = Qwen3_5VisionModel(cfg).float().eval()
missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing", missing, "unexpected", unexpected)

W, H = map(int, open(f"{d}/img.txt").read().split())
rgb = np.frombuffer(open(f"{d}/img.rgb", "rb").read(), np.uint8).reshape(H, W, 3)
from transformers import Qwen2VLImageProcessor

proc = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
                             min_pixels=32 * 32, max_pixels=4096 * 4096)
px = proc(images=[Image.fromarray(rgb)], return_tensors="pt")
assert tuple(px["image_grid_thw"][0].tolist()) == (1, H // 16, W // 16), px["image_grid_thw"]
vb = {}
for bi, blk in enumerate(model.blocks):
    blk.register_forward_hook(lambda m, a, o, bi=bi: vb.update({bi: (o[0] if isinstance(o, tuple) else o).float().numpy()}))
with torch.no_grad():
    vo = model(px["pixel_values"].float(), grid_thw=px["image_grid_thw"])
emb = vo.pooler_output if getattr(vo, "pooler_output", None) is not None else vo[0]
if isinstance(emb, (list, tuple)):
    emb = emb[0]
emb = emb.float().numpy()


def cos(o, r):
    c = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
    return f"cos mean {c.mean():.6f} min {c.min():.6f}, rel rms {np.sqrt(((o - r) ** 2).mean()) / r.std():.4f}"


for bi in sorted(vb):
    p = f"{d}/dump/vis_b{bi}.f32"
    if os.path.exists(p) and (bi < 2 or bi % 8 == 0 or bi == nblk - 1):
        rr = vb[bi].reshape(-1, vb[bi].shape[-1])
        print(f"block {bi:2d}: {cos(np.fromfile(p, np.float32).reshape(rr.shape), rr)}")
o = np.fromfile(f"{d}/dump/vis_emb.f32", np.float32).reshape(emb.shape)
print(f"merged image embeddings {emb.shape}: {cos(o, emb)}")
