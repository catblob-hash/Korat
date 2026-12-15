"""fp32 reference velocity of the MiniMax-H3-Image DiT (one PDD step), compared with an engine dump.

usage: h3_dit_ref.py <dit.safetensors> <dump_dir> [steps=1] [dump_step=5] [out=ref_v0.f32] [vs=<ref .f32> ...] [qkv=auto|stacked|interleaved] [save_layers=1] [follow=<dir prefix>]
  dump_dir holds job.json (width/height), h3_txt.f32 [L,5120] and h3_noise.f32 [rows,96] from the engine; the
  reference runs from those inputs. The step-0 velocity is written to <dump_dir>/<out> and compared with
  <dump_dir>/h3_v0.f32 (and with every vs= file). steps=6 continues the official 6-step sampler (velocity-form Euler
  on the released sigma grid, all in fp32, each step through its own PDD head), writes <out stem>_x0.f32 and compares
  it with h3_x0.f32. The engine's residual dumps h3_x_l<k>.f32 (rows [text | image], width 5376) are rewritten at
  every step, so after a full run they hold the last step (dump_step=5, compared only with steps=6); a run cancelled
  after step 0 leaves step-0 dumps, whose inputs are exactly the reference's (dump_step=0, steps=1). save_layers=1
  writes the reference residuals of those blocks as ref_x_l<k>.f32.
  follow=<prefix>: teacher-forced check of every step on the ENGINE's own trajectory. <prefix>0 .. <prefix>5 are
    engine runs cancelled after step k (h3_stop_after.py step=k). Step k runs the reference on the engine's x_k and
    compares the residual dumps of <prefix>k; the engine's v_k is h3_v0 for k = 0 and, for k >= 1, the reference
    final norm + head k applied to the engine's last-block residual (the only other step-k output it dumps), which
    gives x_{k+1}. The x_6 rebuilt this way is compared with <dump_dir>/h3_x0.f32 (a full run of the same job), which
    checks the engine's own final norm and heads 1..5 end to end.
  Checkpoint formats:
    ComfyUI pruned (has adaln_t_table): int8 + convrot weights (dequantised with comfy_kitchen's own eager code),
      stacked [q;k;v], AdaLN "curve" (table lerp at t, per-block [96768,k] projection, no SiLU), PDD heads as
      final_layer.video_out [6*96, 5376] = head 0 followed by offsets from head 0.
    MiniMaxAI original bf16 (has pdd_heads.video_out.weight): per-head interleaved qkv, full time_embedder and
      adaln_proj, full PDD heads [6,96,5376].
  Everything else is the official diffusers MiniMaxH3ImageTransformer2DModel math (its block / refiner / rope /
  norm_out classes are instantiated one block at a time, fp32 on the GPU, SDPA math backend), with the layout from
  the official modular pipeline (build_image_packed_sequence, sample_sigmas, t = 1 - sigma).
Run with the korat-ref venv: ~/korat-ref/venv/bin/python -I h3_dit_ref.py ...
"""
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3ImageAdaLayerNormModulation,
    MiniMaxH3ImageAdaLayerNormOut,
    MiniMaxH3ImageRotaryPosEmbed,
    MiniMaxH3ImageTokenRefinerBlock,
    MiniMaxH3ImageTransformerBlock,
)
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")

# official MiniMaxH3ImageTransformer2DModel defaults and MiniMaxH3ImageSetTimestepsStep sample_sigmas
H, HEADS, HD, FFN, NL, NREF = 5376, 56, 128, 14336, 50, 2
PATCH = (1, 2, 2)
SAMPLE_SIGMAS = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]
TEXT_TAG, IMAGE_TAG = 1, 0


def stats(name, a, b):
    """a = engine / candidate, b = reference."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"  {name:34s} cos {cos:.6f}  max|d|/max|ref| {d.max() / (np.abs(b).max() + 1e-30):.3e}  "
          f"mean|d|/mean|ref| {d.mean() / (np.abs(b).mean() + 1e-30):.3e}  ||d||/||ref|| "
          f"{np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30):.3e}", flush=True)
    return cos



class ST:
    """Minimal safetensors reader with explicit file reads. Tensors from safetensors' own (mmap-backed) get_tensor leak
    their host pages when copied to the GPU under this ROCm torch build (~1x the bytes moved), which OOMs a streamed
    20-66 GB checkpoint on a 29 GB machine; plain reads into fresh buffers do not."""
    DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8,
          "I32": torch.int32, "I64": torch.int64}

    def __init__(self, path):
        self.fh = open(path, "rb")
        n = struct.unpack("<Q", self.fh.read(8))[0]
        self.hdr = json.loads(self.fh.read(n))
        self.meta = self.hdr.pop("__metadata__", None)
        self.base = 8 + n

    def keys(self):
        return self.hdr.keys()

    def get_tensor(self, k, rows=None):
        m = self.hdr[k]
        a, b = m["data_offsets"]
        shape = list(m["shape"])
        if rows is not None:  # a contiguous range of leading-axis rows
            rb = (b - a) // shape[0]
            a, b, shape[0] = a + rows[0] * rb, a + rows[1] * rb, rows[1] - rows[0]
        buf = torch.empty(b - a, dtype=torch.uint8)
        self.fh.seek(self.base + a)
        assert self.fh.readinto(memoryview(buf.numpy())) == b - a
        return buf.view(self.DT[m["dtype"]]).reshape(shape)


class CurveAdaLN(MiniMaxH3ImageAdaLayerNormModulation):
    """ComfyUI curve-form AdalnProj(apply_silu=False): the table coordinate feeds the fp32 projection directly."""

    def forward(self, temb):
        temb = self.linear(temb)
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class CurveNormOut(MiniMaxH3ImageAdaLayerNormOut):
    def forward(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(temb).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


def main():
    ckpt, d = sys.argv[1], sys.argv[2]
    kv = {}
    vs = []
    for a in sys.argv[3:]:
        k, v = a.split("=", 1)
        if k == "vs":
            vs.append(v)
        else:
            kv[k] = v
    nsteps = int(kv.get("steps", 1))
    dump_step = int(kv.get("dump_step", 5))
    out_name = kv.get("out", "ref_v0.f32")

    job = json.load(open(f"{d}/job.json"))
    lat_h, lat_w = job["height"] // 16, job["width"] // 16
    txt = torch.from_numpy(np.fromfile(f"{d}/h3_txt.f32", np.float32).reshape(-1, 5120).copy())
    L = txt.shape[0]
    n_img = (lat_h // 2) * (lat_w // 2)
    x = torch.from_numpy(np.fromfile(f"{d}/h3_noise.f32", np.float32).reshape(n_img, 96).copy())
    print(f"L={L} latent {lat_h}x{lat_w} rows {n_img} steps {nsteps}")

    f = ST(ckpt)
    keys = set(f.keys())
    pruned = "adaln_t_table" in keys
    qkv_layout = kv.get("qkv", "auto")
    if qkv_layout == "auto":
        qkv_layout = "stacked" if pruned else "interleaved"
    print(f"format: {'ComfyUI pruned (curve AdaLN)' if pruned else 'original (full AdaLN)'}, qkv {qkv_layout}")

    def g(k):
        return f.get_tensor(k).to(dev)

    def w32(k):
        """Effective fp32 weight of a linear; int8 convrot ones via comfy_kitchen's own dequant + un-rotation."""
        if k + "_scale" in keys:
            qc = f.get_tensor(k.rsplit(".", 1)[0] + ".comfy_quant")
            meta = json.loads(bytes(qc.tolist()).decode())
            assert meta["format"] == "int8_tensorwise", meta
            q, s = g(k), g(k + "_scale").float()
            if meta.get("convrot"):
                return dequantize_int8_convrot_weight(q, s, int(meta.get("convrot_groupsize", 256))).float()
            return q.float() * s
        return g(k).float()

    def attn_ff_sd(p):
        qkv = w32(p + "attn.qkv_proj.weight")
        if qkv_layout == "interleaved":  # official convert_minimax_h3_fused_attention, qkv_layout="interleaved"
            q_, k_, v_ = [t.flatten(0, 1) for t in qkv.unflatten(0, (HEADS, 3, HD)).unbind(dim=1)]
        else:
            q_, k_, v_ = qkv.chunk(3, dim=0)
        gate, value = w32(p + "mlp.fc1.weight").chunk(2, dim=0)  # checkpoint [gate; value], SwiGLU reads [value; gate]
        return {
            "norm1.weight": g(p + "norm1.weight").float(), "norm2.weight": g(p + "norm2.weight").float(),
            "attn.to_q.weight": q_, "attn.to_k.weight": k_, "attn.to_v.weight": v_,
            "attn.norm_q.weight": g(p + "attn.q_norm.weight").float(),
            "attn.norm_k.weight": g(p + "attn.k_norm.weight").float(),
            "attn.to_out.0.weight": w32(p + "attn.out_proj.weight"),
            "ff.net.0.proj.weight": torch.cat([value, gate], dim=0),
            "ff.net.2.weight": w32(p + "mlp.fc2.weight"),
        }

    # ---- layout (official modular pipeline) ----
    pos, tags, img_idx, txt_idx, _ = build_image_packed_sequence(
        torch.full((L,), TEXT_TAG, dtype=torch.long), [], lat_h, lat_w, PATCH, IMAGE_TAG)
    S = pos.shape[0]
    img_idx, txt_idx = img_idx.to(dev), txt_idx.to(dev)
    # MiniMaxH3ImageSetTimestepsStep: t = float32(1 - sigma), sigmas re-derived as 1 - t, terminal 0
    timesteps = torch.tensor([1.0 - s for s in SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
    sigmas = torch.cat([1.0 - timesteps, torch.zeros(1)])
    print(f"seq {S}, timesteps {timesteps.tolist()}")

    rope = MiniMaxH3ImageRotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0).to(dev)
    ck_inv = g("rope.inv_freq").float()
    print(f"rope.inv_freq official vs checkpoint max|d| {(rope.inv_freq - ck_inv).abs().max().item():.3e}")
    rot = rope(pos.to(dev))
    layers = sorted(int(n[len("h3_x_l"):-4]) for n in os.listdir(d) if n.startswith("h3_x_l") and n.endswith(".f32"))

    def temb_for(step):
        t = float(timesteps[step])
        row_t = torch.full((S,), t, dtype=torch.float32)
        uniq_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)
        adaln_idx = (t_idx * MINIMAX_H3_MODALITY_NUM + tags).to(dev)
        t_idx = t_idx.to(dev)
        if pruned:  # ComfyUI MiniMaxH3Model._time_embedding, curve form
            table = g("adaln_t_table").float()
            p = uniq_t.to(dev).clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = p.floor().long().clamp(max=table.shape[0] - 2)
            temb = torch.lerp(table[i0], table[i0 + 1], (p - i0).unsqueeze(1))
        else:  # official: Timesteps(256, flip_sin_to_cos=True, shift 0) + TimestepEmbedding (fp32 module)
            tp = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
            with torch.device("meta"):
                tem = TimestepEmbedding(in_channels=256, time_embed_dim=5376, out_dim=2688)
            tem.load_state_dict({"linear_1.weight": g("time_embedder.proj_in.weight").float(),
                                 "linear_1.bias": g("time_embedder.proj_in.bias").float(),
                                 "linear_2.weight": g("time_embedder.proj_out.weight").float(),
                                 "linear_2.bias": g("time_embedder.proj_out.bias").float()}, strict=True, assign=True)
            temb = tem(tp(uniq_t.to(dev)))
        return t, uniq_t, temb, t_idx, adaln_idx

    def head(h, step, temb, t_idx):
        tdim = temb.shape[1]
        with torch.device("meta"):
            no = (CurveNormOut if pruned else MiniMaxH3ImageAdaLayerNormOut)(H, tdim, 1e-5)
        no.load_state_dict({"norm.weight": g("final_layer.norm.weight").float(),
                            "linear.weight": g("final_layer.adaln_proj.linear.weight").float(),
                            "linear.bias": g("final_layer.adaln_proj.linear.bias").float()}, strict=True, assign=True)
        hn = no(h, temb, t_idx)
        if pruned:  # head 0 full, later row blocks are offsets from it (ComfyUI _pdd_head, one grid interval)
            W = g("final_layer.video_out.weight").float().reshape(-1, 96, H)
            B = g("final_layer.video_out.bias").float().reshape(-1, 96)
            Wh, Bh = (W[0], B[0]) if step == 0 else (W[0] + W[step], B[0] + B[step])
        else:
            Wh = g("pdd_heads.video_out.weight")[step].float()
            Bh = g("pdd_heads.video_out.bias")[step].float()
        return torch.nn.functional.linear(hn, Wh, Bh).index_select(1, img_idx)[0]

    def head_from_dump(path, step):
        t, uniq_t, temb, t_idx, adaln_idx = temb_for(step)
        h = torch.from_numpy(np.fromfile(path, np.float32).reshape(1, S, H)).to(dev)
        return head(h, step, temb, t_idx)

    def forward(x_rows, step, te, cmp_dir=None):
        t, uniq_t, temb, t_idx, adaln_idx = temb_for(step)
        tdim = temb.shape[1]
        img = torch.nn.functional.linear(x_rows, g("video_patch_proj.weight").float(), g("video_patch_proj.bias").float())
        h = torch.zeros(1, S, H, device=dev)
        h[0, txt_idx] = te
        h[0, img_idx] = img
        cmp_layers = cmp_dir is not None and layers
        print(f"step {step}: t = {t:.8f} (sigma {float(sigmas[step]):.8f}), unique t {uniq_t.tolist()}, temb dim {tdim}"
              + (f"  [comparing with the residual dumps in {cmp_dir}]" if cmp_layers else ""), flush=True)

        t0 = time.time()
        for i in range(NL):
            with torch.device("meta"):
                blk = MiniMaxH3ImageTransformerBlock(H, HEADS, HD, FFN, tdim, 1e-5, 1e-5)
                if pruned:
                    blk.adaln_proj = CurveAdaLN(time_embed_dim=tdim, hidden_size=H)
            sd = attn_ff_sd(f"blocks.{i}.")
            sd["adaln_proj.linear.weight"] = g(f"blocks.{i}.adaln_proj.linear.weight").float()
            sd["adaln_proj.linear.bias"] = g(f"blocks.{i}.adaln_proj.linear.bias").float()
            blk.load_state_dict(sd, strict=True, assign=True)
            del sd
            h = blk(h, temb, adaln_idx, rot)
            del blk
            torch.cuda.empty_cache()
            if cmp_layers and i in layers:
                ref = h[0].cpu().numpy()
                eng = np.fromfile(f"{cmp_dir}/h3_x_l{i}.f32", np.float32).reshape(S, H)
                print(f"  block {i:2d} ({time.time() - t0:.0f}s) residual, engine vs reference:")
                stats("text rows", eng[:L], ref[:L])
                stats("image rows", eng[L:], ref[L:])
                if kv.get("save_layers"):
                    ref.astype(np.float32).tofile(f"{cmp_dir}/ref_x_l{i}.f32")

        v = head(h, step, temb, t_idx)
        rss = next(int(l.split()[1]) // 1024 for l in open("/proc/self/status") if l.startswith("RssAnon"))
        print(f"  step {step} done in {time.time() - t0:.0f}s (host anon {rss} MB, peak VRAM "
              f"{torch.cuda.max_memory_allocated() >> 20} MB)", flush=True)
        return v

    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
        te = torch.nn.functional.linear(txt.to(dev), w32("condition_proj.weight"), g("condition_proj.bias").float())
        for i in range(NREF):
            with torch.device("meta"):
                blk = MiniMaxH3ImageTokenRefinerBlock(H, HEADS, HD, FFN, 1e-5, 1e-5)
            blk.load_state_dict(attn_ff_sd(f"token_refiner.blocks.{i}."), strict=True, assign=True)
            te = blk(te[None])[0]
            del blk
        fn = nn.RMSNorm(H, eps=1e-5).to(dev)
        fn.weight.data = g("token_refiner.final_norm.weight").float()
        te = fn(te)

        xs = x.to(dev)
        if "follow" in kv:
            pre = kv["follow"]
            for step in range(len(timesteps)):
                dk = f"{pre}{step}"
                v = forward(xs, step, te, cmp_dir=dk)
                if step == 0:
                    v0 = v.cpu().numpy().astype(np.float32)
                    ve = torch.from_numpy(np.fromfile(f"{dk}/h3_v0.f32", np.float32).reshape(v.shape)).to(dev)
                    what = "engine h3_v0"
                else:
                    ve = head_from_dump(f"{dk}/h3_x_l{NL - 1}.f32", step)
                    what = "ref head on engine residual"
                stats(f"step {step} velocity: {what} vs ref", ve.cpu().numpy(), v.cpu().numpy())
                xs = xs + (sigmas[step] - sigmas[step + 1]).item() * ve
            if os.path.exists(f"{d}/h3_x0.f32"):
                stats("engine h3_x0 vs x6 rebuilt from step dumps", np.fromfile(f"{d}/h3_x0.f32", np.float32),
                      xs.cpu().numpy())
            nsteps = 0
        for step in range(nsteps):
            v = forward(xs, step, te, cmp_dir=d if step == dump_step else None)
            if step == 0:
                v0 = v.cpu().numpy().astype(np.float32)
            # euler_update_form="velocity" (what the PDD heads were distilled with), fp32; data-ward velocity
            xs = xs + (sigmas[step] - sigmas[step + 1]).item() * v

    v0.tofile(f"{d}/{out_name}")
    print(f"wrote {d}/{out_name}  rms {np.sqrt((v0.astype(np.float64) ** 2).mean()):.4f}")
    print("step-0 velocity:")
    if os.path.exists(f"{d}/h3_v0.f32"):
        eng = np.fromfile(f"{d}/h3_v0.f32", np.float32).reshape(v0.shape)
        stats("engine h3_v0 vs reference", eng, v0)
    for p in vs:
        o = np.fromfile(p, np.float32).reshape(v0.shape)
        stats(f"{os.path.basename(p)} vs this ref", o, v0)
    if nsteps == len(timesteps):
        x0 = xs.cpu().numpy().astype(np.float32)
        x0_name = out_name.rsplit(".", 1)[0] + "_x0.f32"
        x0.tofile(f"{d}/{x0_name}")
        print(f"wrote {d}/{x0_name}")
        if os.path.exists(f"{d}/h3_x0.f32"):
            stats("engine h3_x0 vs reference x0", np.fromfile(f"{d}/h3_x0.f32", np.float32).reshape(x0.shape), x0)


if __name__ == "__main__":
    main()
