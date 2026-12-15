# Test inputs for wz: quantise real bf16 weights with the reference quantisers of the formats we have no real file of,
# written in the layout their loaders read (ComfyUI comfy_quant, compressed-tensors, gpt-oss), plus a bf16 blob for
# tools/ggmk.cpp (every ggml type).
#
#   python synth_quant.py SRC.safetensors OUTDIR [--mb 1200] [--skip N]
#
# Needs torch + safetensors; ComfyUI's comfy_kitchen (eager backend) for nvfp4 / mxfp8 if importable, else the same
# algorithms re-implemented below (they are a few lines each). Runs on the CPU.
import json, os, struct, sys
import torch
from safetensors.torch import save_file

F4_MAX, E4M3_MAX, E5M2_MAX = 6.0, 448.0, 57344.0


def args():
    a = sys.argv[1:]
    src, out = a[0], a[1]
    mb = float(a[a.index("--mb") + 1]) if "--mb" in a else 1200
    skip = int(a[a.index("--skip") + 1]) if "--skip" in a else 0
    return src, out, mb, skip


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def load(path, base, info):
    o0, o1 = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + o0)
        b = bytearray(f.read(o1 - o0))
    return torch.frombuffer(b, dtype=torch.bfloat16).reshape(info["shape"]).clone()


def cq(fmt, **kw):
    d = {"format": fmt}
    d.update(kw)
    return torch.frombuffer(bytearray(json.dumps(d).encode()), dtype=torch.uint8).clone()


# --- reference quantisers (comfy_kitchen eager semantics) ---
try:
    from comfy_kitchen.backends.eager.quantization import quantize_nvfp4 as ck_nvfp4, quantize_mxfp8 as ck_mxfp8
    from comfy_kitchen.float_utils import to_blocked
    HAVE_CK = True
except Exception as e:  # noqa: BLE001
    print("comfy_kitchen not importable:", e)
    HAVE_CK = False


def to_blocked_local(m):  # cuBLAS 128x4 swizzle (comfy_kitchen.float_utils.to_blocked)
    rows, cols = m.shape
    nr, nc = (rows + 127) // 128, (cols + 3) // 4
    p = torch.zeros(nr * 128, nc * 4, dtype=m.dtype)
    p[:rows, :cols] = m
    b = p.view(nr, 128, nc, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return b.reshape(nr * 128, nc * 4)


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e2m1_codes(x):  # round to nearest E2M1 (ties to even code), sign bit 3; x already scaled to [-6, 6]
    a = x.abs().clamp(max=F4_MAX)
    mids = (E2M1[1:] + E2M1[:-1]) / 2
    idx = torch.bucketize(a, mids, right=False)
    # ties: bucketize(right=False) sends a == mid to the lower code; ties to even code index
    tie = (a.unsqueeze(-1) == mids).any(-1)
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    return (idx | ((x < 0).to(idx.dtype) << 3)).to(torch.uint8)


def nvfp4(w):
    w = w.float()
    ts = w.abs().amax() / (E4M3_MAX * F4_MAX)
    if HAVE_CK:
        q, s = ck_nvfp4(w, ts)
        return q, s, ts.reshape(())
    blocks = w.reshape(w.shape[0], -1, 16)
    bs = (blocks.abs().amax(-1) / F4_MAX / ts).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    tot = ts * bs.float()
    tot = torch.where(tot == 0, torch.ones_like(tot), tot)
    c = e2m1_codes(blocks / tot.unsqueeze(-1)).reshape(w.shape[0], -1)
    q = (c[:, 0::2] << 4) | c[:, 1::2]
    return q, to_blocked_local(bs), ts.reshape(())


def nvfp4_ct(w):  # compressed-tensors: lo nibble first, per-16 e4m3 scales unswizzled, global scale = 1 / ts
    w = w.float()
    ts = w.abs().amax() / (E4M3_MAX * F4_MAX)
    blocks = w.reshape(w.shape[0], -1, 16)
    bs = (blocks.abs().amax(-1) / F4_MAX / ts).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    tot = ts * bs.float()
    tot = torch.where(tot == 0, torch.ones_like(tot), tot)
    c = e2m1_codes(blocks / tot.unsqueeze(-1)).reshape(w.shape[0], -1)
    return c[:, 0::2] | (c[:, 1::2] << 4), bs, (1.0 / ts).reshape(1)


def mxfp8(w):
    if HAVE_CK:
        q, s = ck_mxfp8(w.float())
        return q, s
    raise RuntimeError("mxfp8 needs comfy_kitchen")


def mxfp4_gptoss(w):  # OCP MX: shared exponent floor(log2 amax) - 2, E2M1 codes lo nibble first, e8m0 scales
    w = w.float()
    blocks = w.reshape(w.shape[0], -1, 32)
    amax = blocks.abs().amax(-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax)) - 2, torch.full_like(amax, -127)).clamp(-127, 127)
    c = e2m1_codes(blocks / torch.exp2(e).unsqueeze(-1))
    q = (c[..., 0::2] | (c[..., 1::2] << 4)).reshape(w.shape[0], -1, 16)
    return q, (e + 127).to(torch.uint8)


def main():
    src, out, mb, skip = args()
    os.makedirs(out, exist_ok=True)
    h, base = read_header(src)
    names = sorted(k for k, v in h.items() if k != "__metadata__" and v["dtype"] == "BF16" and len(v["shape"]) == 2
                   and k.endswith(".weight") and v["shape"][0] % 128 == 0 and v["shape"][1] % 256 == 0
                   and v["shape"][0] * v["shape"][1] >= 1 << 22)
    names = names[skip:]
    pick, tot = [], 0
    for k in names:
        if tot >= mb * 1e6:
            break
        pick.append(k)
        tot += 2 * h[k]["shape"][0] * h[k]["shape"][1]
    print(f"{len(pick)} tensors, {tot / 1e6:.0f} MB bf16 (comfy_kitchen {'yes' if HAVE_CK else 'no'})")
    outs = {f: {} for f in ["nvfp4", "nvfp4_ct", "mxfp8", "fp8_e5m2", "fp8_e4m3", "int8_tw", "mxfp4_gptoss"]}
    blob = open(os.path.join(out, "src_bf16.bin"), "wb")
    idx = []
    for k in pick:
        w = load(src, base, h[k])
        p = k[: -len(".weight")]
        blob_off = blob.tell()
        blob.write(w.view(torch.int16).numpy().tobytes())
        idx.append(f"{k} {w.shape[0]} {w.shape[1]} {blob_off}")
        q, s, s2 = nvfp4(w)
        outs["nvfp4"].update({k: q, p + ".weight_scale": s, p + ".weight_scale_2": s2.float(), p + ".comfy_quant": cq("nvfp4")})
        q, s, g = nvfp4_ct(w)
        outs["nvfp4_ct"].update({p + ".weight_packed": q, p + ".weight_scale": s, p + ".weight_global_scale": g.float()})
        q, s = mxfp8(w)
        outs["mxfp8"].update({k: q, p + ".weight_scale": s, p + ".comfy_quant": cq("mxfp8")})
        sc = (w.float().abs().amax() / E5M2_MAX).reshape(())
        outs["fp8_e5m2"].update({k: (w.float() / sc).clamp(-E5M2_MAX, E5M2_MAX).to(torch.float8_e5m2),
                                 p + ".weight_scale": sc, p + ".comfy_quant": cq("float8_e5m2")})
        sc = (w.float().abs().amax() / E4M3_MAX).reshape(())
        outs["fp8_e4m3"].update({k: (w.float() / sc).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn),
                                 p + ".weight_scale": sc, p + ".comfy_quant": cq("float8_e4m3fn")})
        sc = (w.float().abs().amax() / 127.0).reshape(())
        outs["int8_tw"].update({k: torch.round(w.float() / sc).clamp(-127, 127).to(torch.int8),
                                p + ".weight_scale": sc, p + ".comfy_quant": cq("int8_tensorwise")})
        q, s = mxfp4_gptoss(w)
        outs["mxfp4_gptoss"].update({p + ".weight_blocks": q, p + ".weight_scales": s})
        print(k, tuple(w.shape), flush=True)
    blob.close()
    with open(os.path.join(out, "src_bf16.idx"), "w") as f:
        f.write("\n".join(idx) + "\n")
    for f, d in outs.items():
        d = {k: v.contiguous() for k, v in d.items()}
        try:
            save_file(d, os.path.join(out, f"synth_{f}.safetensors"))
        except Exception as e:  # noqa: BLE001  (older safetensors: no F8_E8M0)
            print("save:", e, "-> e8m0 as U8")
            e8 = getattr(torch, "float8_e8m0fnu", None)
            save_file({k: (v.view(torch.uint8) if v.dtype == e8 else v) for k, v in d.items()},
                      os.path.join(out, f"synth_{f}.safetensors"))
        print("wrote", f, sum(v.numel() * v.element_size() for v in d.values()) / 1e6, "MB")


if __name__ == "__main__":
    main()
