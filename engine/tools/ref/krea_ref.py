"""Krea 2 references: official mmdit.py modules (github krea-ai/krea-2), HF Qwen3-VL text model, diffusers Qwen-Image VAE.

usage:
  krea_ref.py ids "<prompt>" <dir>
      tokenises the official template (Qwen3-VL tokenizer, KREA_TOK dir) -> <dir>/ids.i32 = [system prefix | prompt |
      assistant suffix] without padding, <dir>/drop.txt (34)
  krea_ref.py taps <qwen3vl_4b.safetensors> <dir>
      official layout (prompt padded to 512 + 29 tokens, suffix after the padding, cumulative positions, attention
      mask) through the HF text model (bf16; REF_FP32=1: fp32 on the CPU) -> <dir>/ref_taps.f32 [n, 12, 2560] for the
      unpadded rows of ids.i32
  krea_ref.py vae <qwen_image_vae.safetensors> <dir> <W> <H>
      decodes <dir>/lat.f32 [(H/8)*(W/8), 16] (normalised) -> <dir>/ref.rgba; encodes <dir>/in.rgba if present ->
      <dir>/ref_lat.f32
  krea_ref.py dit <krea2 bf16.safetensors> <dir> <L> <h> <w> <sigma>
      <dir>/taps.f32 [L, 12, 2560], <dir>/x.f32 [h*w, 64] -> <dir>/ref_v.f32 (fp32, blocks streamed to the GPU one at
      a time) and <dir>/ref_txt.f32 (fused text [L, 6144])
  krea_ref.py e2e <krea2 bf16.safetensors> <vae> <dir> <h> <w> <steps> <mu> [cfg]
      the official Euler loop (sampling.py) in fp32 from the engine's dumps in <dir> (KORAT_DUMP_DIR: krea_cond.f32,
      krea_uncond.f32, krea_noise.f32, krea_sigmas.f32) -> <dir>/ref_final.f32, <dir>/ref_e2e.png
KREA_SRC: official code (default ~/korat-ref/krea2/gh); KREA_HF: folder with the Qwen3-VL-4B config.json and
tokenizer files (default ~/korat-ref/krea2/qwen3vl4b); KREA_VAE_CFG: Qwen-Image VAE config.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

SRC = os.path.expanduser(os.environ.get("KREA_SRC", "~/korat-ref/krea2/gh"))
TOK = os.path.expanduser(os.environ.get("KREA_HF", "~/korat-ref/krea2/qwen3vl4b"))
VAE_CFG = os.path.expanduser(os.environ.get("KREA_VAE_CFG", "~/korat-ref/krea2/qwen_image_vae_config.json"))
PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
          "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
TAPS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
dev = "cuda"
mode = sys.argv[1]


def mmdit():
    # no torch.compile (ROCm), plain SDPA instead of the cuDNN backend
    torch.compile = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    sys.path.insert(0, SRC)
    import mmdit as m

    def attention(q, k, v, mask=None, scale=None, gqa=False):
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa)
        return x.transpose(1, 2).flatten(2)

    m.attention = attention
    return m


CFG = dict(features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4, layers=28, patch=2, channels=16,
           txtheads=20, txtkvheads=20, txtlayers=12)
if os.environ.get("KREA_CFG"):  # e.g. a tiny random model with the same structure
    CFG.update(json.loads(os.environ["KREA_CFG"]))


class Streamed:
    """The official SingleStreamDiT with its 28 blocks loaded to the GPU (fp32) one at a time."""

    def __init__(self, path, dtype=torch.float32):
        self.dt = dtype
        m = self.m = mmdit()
        self.f = safe_open(path, "pt", device="cpu")
        keys = list(self.f.keys())
        self.p = next(p for p in ("model.diffusion_model.", "diffusion_model.", "") if p + "txtfusion.projector.weight" in keys)
        cfg = m.SingleMMDiTConfig(**CFG)
        with torch.device("meta"):
            model = m.SingleStreamDiT(cfg)
        self.blocks = model.blocks
        model.blocks = torch.nn.ModuleList()
        sd = {k[len(self.p):]: self.f.get_tensor(k).to(dtype) for k in keys if not k[len(self.p):].startswith("blocks.")}
        model.load_state_dict(sd, strict=True, assign=True)
        self.model = model.to(dev).eval()
        self.cfg = cfg

    def block(self, i):
        b = self.blocks[i]
        pre = f"{self.p}blocks.{i}."
        # loaded as fp32 copies (bf16 tensors straight from the file stay alive and exhaust the RAM), cast on the GPU
        sd = {k[len(pre):]: self.f.get_tensor(k).float() for k in self.f.keys() if k.startswith(pre)}
        b.load_state_dict(sd, strict=True, assign=True)
        return b.to(dev).to(self.dt)

    def text(self, taps):  # [1, L, 12, 2560] -> [1, L, 6144]
        mdl = self.model
        return mdl.txtmlp(mdl.txtfusion(taps.to(self.dt), mask=None)).float()

    @torch.no_grad()
    def __call__(self, img, ctx, t, h, w):
        """img [1, h*w, 64], ctx [1, L, 6144] (fused text), t [1] -> velocity [1, h*w, 64]"""
        m, mdl = self.m, self.model
        x = mdl.first(img.to(self.dt))
        ctx = ctx.to(self.dt)
        tt = mdl.tmlp(m.temb(t, self.cfg.tdim, device=dev, dtype=self.dt))
        tvec = mdl.tproj(tt)
        L = ctx.shape[1]
        ids = torch.zeros(h, w, 3, device=dev)
        ids[..., 1] = torch.arange(h, device=dev)[:, None]
        ids[..., 2] = torch.arange(w, device=dev)[None, :]
        pos = torch.cat([torch.zeros(1, L, 3, device=dev), ids.reshape(1, h * w, 3)], dim=1)
        freqs = mdl.posemb(pos)
        comb = torch.cat([ctx, x], dim=1)
        for i in range(len(self.blocks)):
            b = self.block(i)
            comb = b(comb, tvec, freqs, None)
            b.to("meta")
        return mdl.last(comb, tt)[:, L:].float()


if mode == "ids":
    from transformers import AutoTokenizer

    prompt, d = sys.argv[2], sys.argv[3]
    os.makedirs(d, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOK)
    pre = tok(PREFIX).input_ids
    ids = tok(PREFIX + prompt, truncation=True, max_length=512 + 34 - 5).input_ids + tok(SUFFIX).input_ids
    assert len(pre) == 34 and ids[:34] == pre, "template prefix is not 34 tokens"
    np.array(ids, np.int32).tofile(f"{d}/ids.i32")
    open(f"{d}/drop.txt", "w").write("34")
    print(len(ids), "tokens")

elif mode == "taps":
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    path, d = sys.argv[2], sys.argv[3]
    ids = np.fromfile(f"{d}/ids.i32", np.int32).tolist()
    tok = AutoTokenizer.from_pretrained(TOK)
    suf = tok(SUFFIX).input_ids
    body = ids[: len(ids) - len(suf)]
    total = 512 + 34 - 5
    pad = tok.pad_token_id if tok.pad_token_id is not None else 151643
    if tok.padding_side == "left":
        full, mask = [pad] * (total - len(body)) + body + suf, [0] * (total - len(body)) + [1] * (len(body) + len(suf))
    else:
        full, mask = body + [pad] * (total - len(body)) + suf, [1] * len(body) + [0] * (total - len(body)) + [1] * len(suf)
    cfg = AutoConfig.from_pretrained(TOK).text_config
    fp32 = os.environ.get("REF_FP32") == "1"
    dt, dv = (torch.float32, "cpu") if fp32 else (torch.bfloat16, dev)
    with torch.device("meta"):
        model = Qwen3VLTextModel(cfg)
    f = safe_open(path, "pt", device="cpu")
    pre = "model.language_model."
    sd = {k[len(pre):]: f.get_tensor(k).to(dt) for k in f.keys() if k.startswith(pre)}
    model.load_state_dict(sd, strict=False, assign=True)
    model.rotary_emb = type(model.rotary_emb)(config=cfg)  # non-persistent inv_freq
    model = model.to(dv).eval()
    ii = torch.tensor([full], device=dv)
    am = torch.tensor([mask], device=dv).bool()
    posi = (am.long().cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        out = model(input_ids=ii, attention_mask=am, position_ids=posi[None].expand(3, -1, -1), output_hidden_states=True)
    hs = torch.stack([out.hidden_states[i] for i in TAPS], dim=2)[0]  # [541 + 5, 12, 2560]
    valid = am[0].nonzero().flatten()
    hs = hs[valid].float().cpu().numpy()
    assert hs.shape[0] == len(ids)
    hs.astype(np.float32).tofile(f"{d}/ref_taps.f32")
    print("ref taps", hs.shape, "padding side", tok.padding_side)

elif mode == "vae":
    from diffusers import AutoencoderKLQwenImage
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from safetensors.torch import load_file

    path, d, W, H = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    cfg = {k: v for k, v in json.load(open(VAE_CFG)).items() if not k.startswith("_")}
    vae = AutoencoderKLQwenImage(**cfg)
    vae.load_state_dict(convert_wan_vae_to_diffusers(load_file(path)), strict=True)
    vae = vae.to(dev, torch.bfloat16).eval()
    mean = torch.tensor(cfg["latents_mean"], device=dev).view(1, 16, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"], device=dev).view(1, 16, 1, 1, 1)
    with torch.no_grad():
        if os.path.exists(f"{d}/in.rgba"):
            a = np.fromfile(f"{d}/in.rgba", np.uint8).reshape(H, W, 4).astype(np.float32) / 255.0
            rgb = a[..., :3] * a[..., 3:] + (1 - a[..., 3:])  # over white
            x = torch.from_numpy(rgb * 2 - 1).permute(2, 0, 1)[None, :, None].to(dev, torch.bfloat16)
            z = vae.encode(x).latent_dist.mode().float()
            ((z - mean) / std)[0, :, 0].permute(1, 2, 0).cpu().numpy().astype(np.float32).tofile(f"{d}/ref_lat.f32")
        lat = torch.from_numpy(np.fromfile(f"{d}/lat.f32", np.float32).reshape(H // 8, W // 8, 16)).to(dev)
        z = lat.permute(2, 0, 1)[None, :, None] * std + mean
        img = vae.decode(z.to(torch.bfloat16)).sample[0, :, 0].float().clamp(-1, 1)
    o = ((img.permute(1, 2, 0).cpu().numpy() + 1) * 0.5 * 255).round().astype(np.uint8)
    np.concatenate([o, np.full((H, W, 1), 255, np.uint8)], 2).tofile(f"{d}/ref.rgba")
    print("ok")

elif mode == "tiny":  # random weights in the official layout: krea_ref.py tiny <out.safetensors> (with KREA_CFG)
    from safetensors.torch import save_file

    m = mmdit()
    torch.manual_seed(0)
    model = m.SingleStreamDiT(m.SingleMMDiTConfig(**CFG))
    sd = {}
    for k, v in model.state_dict().items():
        r = torch.randn(v.shape)
        if k.endswith(".scale"):
            r = r * 0.2  # norm weights (1 + w)
        elif k.endswith("mod.lin") or k.endswith("modulation.lin"):
            r = r * 0.3
        elif k.endswith(".bias"):
            r = r * 0.05
        else:
            r = r / math.sqrt(v.shape[-1])
        sd[k] = r.to(torch.bfloat16 if v.dim() >= 2 or "mod" in k else torch.float32).contiguous()
    save_file(sd, sys.argv[2])
    print("tiny model", sum(v.numel() for v in sd.values()), "params")

elif mode == "tinylora":  # krea_ref.py tinylora <tiny.safetensors> <lora_out> <merged_out> [strength]: random LoRA in
    # diffusers naming over every linear kind, and the tiny model with it merged in fp32 (official names)
    from safetensors.torch import load_file, save_file

    base = load_file(sys.argv[2])
    strength = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    torch.manual_seed(1)
    to_diff = [("first", "img_in"), ("tmlp.0", "time_embed.linear_1"), ("tmlp.2", "time_embed.linear_2"),
               ("tproj.1", "time_mod_proj"), ("txtmlp.1", "txt_in.linear_1"), ("txtmlp.3", "txt_in.linear_2"),
               ("txtfusion.", "text_fusion."), ("blocks.", "transformer_blocks."), ("last.linear", "final_layer.linear")]
    mid = [(".attn.wq", ".attn.to_q"), (".attn.wk", ".attn.to_k"), (".attn.wv", ".attn.to_v"), (".attn.wo", ".attn.to_out.0"),
           (".attn.gate", ".attn.to_gate"), (".mlp.", ".ff.")]
    lora, merged, r, alpha = {}, dict(base), 8, 4.0
    for k, w in base.items():
        if not k.endswith(".weight") or w.dim() != 2:
            continue
        mod = k[: -len(".weight")]
        dn = mod
        for a, b in to_diff:
            if dn.startswith(a):
                dn = b + dn[len(a):]
                break
        for a, b in mid:
            if a in dn:
                dn = dn.replace(a, b)
        A = torch.randn(r, w.shape[1]) / math.sqrt(w.shape[1])
        B = torch.randn(w.shape[0], r) * 0.05
        lora[f"transformer.{dn}.lora_A.weight"] = A
        lora[f"transformer.{dn}.lora_B.weight"] = B
        lora[f"transformer.{dn}.alpha"] = torch.tensor(alpha)
        merged[k] = (w.float() + strength * alpha / r * (B @ A)).to(w.dtype)
    save_file(lora, sys.argv[3])
    save_file(merged, sys.argv[4])
    print(len(lora) // 3, "LoRA modules")

elif mode == "dit":
    path, d, L, h, w, sigma = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    # REF_BF16=1: weights and activations in bf16 like the official pipeline (fp32 is the truth)
    bf = os.environ.get("REF_BF16") == "1"
    net = Streamed(path, torch.bfloat16 if bf else torch.float32)
    taps = torch.from_numpy(np.fromfile(f"{d}/taps.f32", np.float32).reshape(1, L, CFG["txtlayers"], CFG["txtdim"])).to(dev)
    x = torch.from_numpy(np.fromfile(f"{d}/x.f32", np.float32).reshape(1, h * w, 64)).to(dev)
    with torch.no_grad():
        ctx = net.text(taps)
        ctx[0].cpu().numpy().astype(np.float32).tofile(f"{d}/ref_txt{'_bf16' if bf else ''}.f32")
        # the official pipelines feed t in the model dtype (bf16)
        t = torch.tensor([sigma], device=dev).to(torch.bfloat16).float()
        v = net(x, ctx, t, h, w)
    v[0].cpu().numpy().astype(np.float32).tofile(f"{d}/ref_v{'_bf16' if bf else ''}.f32")
    print("ok")

elif mode == "e2e":
    path, vae_path, d, h, w, steps, mu = sys.argv[2:9]
    h, w, steps, mu = int(h), int(w), int(steps), float(mu)
    cfg = float(sys.argv[9]) if len(sys.argv) > 9 else 1.0
    bf = os.environ.get("REF_BF16") == "1"  # the official dtype (bf16) instead of the fp32 truth
    net = Streamed(path, torch.bfloat16 if bf else torch.float32)
    sfx = "_bf16" if bf else ""
    T = h * w
    cond = torch.from_numpy(np.fromfile(f"{d}/krea_cond.f32", np.float32)).to(dev).reshape(1, -1, 12, 2560)
    x = torch.from_numpy(np.fromfile(f"{d}/krea_noise.f32", np.float32).reshape(1, T, 64)).to(dev)
    sig = np.fromfile(f"{d}/krea_sigmas.f32", np.float32).tolist()
    with torch.no_grad():
        cc = net.text(cond)
        uc = net.text(torch.from_numpy(np.fromfile(f"{d}/krea_uncond.f32", np.float32)).to(dev).reshape(1, -1, 12, 2560)) \
            if cfg > 1 else None
        for i, (s0, s1) in enumerate(zip(sig[:-1], sig[1:])):
            t = torch.tensor([s0], device=dev).to(torch.bfloat16).float()
            v = net(x, cc, t, h, w)
            if uc is not None:
                vu = net(x, uc, t, h, w)
                v = vu + cfg * (v - vu)
            x = (x + (s1 - s0) * v).to(torch.bfloat16 if bf else torch.float32).float()
            print("step", i, flush=True)
    xx = x[0].reshape(h, w, 16, 2, 2).permute(0, 3, 1, 4, 2).reshape(2 * h, 2 * w, 16)
    xx.cpu().numpy().astype(np.float32).tofile(f"{d}/ref_final{sfx}.f32")
    del net
    torch.cuda.empty_cache()
    xx.cpu().numpy().astype(np.float32).tofile(f"{d}/lat.f32")
    os.system(f"{sys.executable} {__file__} vae {vae_path} {d} {16 * w} {16 * h}")
    from PIL import Image

    a = np.fromfile(f"{d}/ref.rgba", np.uint8).reshape(16 * h, 16 * w, 4)
    Image.fromarray(a[..., :3]).save(f"{d}/ref_e2e{sfx}.png")
else:
    sys.exit(__doc__)
