"""Compare our VAE encoder dumps against the reference via forward hooks."""
import glob, os, sys, re
import numpy as np
import torch
sys.argv = sys.argv[:1] + sys.argv[1:]
exec(open(os.path.join(os.path.dirname(__file__), "vae_ref.py")).read().split("img = np.fromfile")[0])
dump_dir = os.environ["KORAT_DUMP_DIR"]
inp, W, H = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
saved = {}
def hook(name):
    def f(m, a, o):
        saved[name] = o.detach().float()
    return f
enc = vae.encoder
enc.conv_in.register_forward_hook(hook("enc_conv_in"))
for i, blk in enumerate(enc.down_blocks):
    for j, r in enumerate(blk.resnets):
        r.register_forward_hook(hook(f"enc_l{i}_r{j}"))
    if blk.downsampler is not None:
        blk.downsampler.register_forward_hook(hook(f"enc_l{i}_ds"))
    blk.register_forward_hook(hook(f"enc_l{i}"))
enc.mid_block.resnets[0].register_forward_hook(hook("enc_mid_r0"))
enc.mid_block.attentions[0].register_forward_hook(hook("enc_mid_attn"))
enc.mid_block.resnets[1].register_forward_hook(hook("enc_mid_r1"))
enc.conv_out.register_forward_hook(hook("enc_head"))
vae.quant_conv.register_forward_hook(hook("enc_quant"))
img = np.fromfile(inp, dtype=np.uint8).reshape(H, W, 4)
x = torch.from_numpy(img).float().div(255).mul(2).sub(1).permute(2, 0, 1)[None, :, None].to("cuda", torch.bfloat16)
with torch.no_grad():
    vae.encode(x)
for f in sorted(glob.glob(os.path.join(dump_dir, "enc_*.f32")), key=os.path.getmtime):
    name = re.sub(r"_\d+x\d+x\d+\.f32$", "", os.path.basename(f))
    h, w, c = map(int, re.search(r"_(\d+)x(\d+)x(\d+)\.f32$", f).groups())
    ours = np.fromfile(f, np.float32).reshape(h, w, c)
    if name not in saved:
        print(name, "no ref"); continue
    ref = saved[name][0, :, 0].permute(1, 2, 0).cpu().numpy()
    if ref.shape != ours.shape:
        print(name, "shape", ours.shape, ref.shape); continue
    d = ours - ref
    cos = (ours * ref).sum() / np.linalg.norm(ours) / np.linalg.norm(ref)
    print(f"{name:16s} ref_std {ref.std():8.4f} rms_diff {np.sqrt((d**2).mean()):8.4f} cos {cos:.6f}")
