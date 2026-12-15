"""Side-by-side sheet of the first output of every case: sheet.py <e2e out dir> <sheet.jpg> [width]

One row per case: ComfyUI's first output (comfy_out/<case>_00001_.*), Korat's (img/<case>.korat.*). Same prompt and
seed on both sides; the pictures differ only by each implementation's noise and arithmetic, so the sheet shows that
both did the same job, not that they are bit-identical. Videos show their middle frame (needs PyAV)."""
import glob
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def frame(path):
    if not path:
        return None
    if path.endswith(".mp4"):
        try:
            import av
        except ImportError:
            return None
        with av.open(path) as c:
            frames = [f.to_image() for f in c.decode(video=0)]
        return frames[len(frames) // 2] if frames else None
    return Image.open(path).convert("RGB")


def main():
    d, out = sys.argv[1], sys.argv[2]
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 320
    order = []  # cases in run order (e2e.jsonl), each once
    for ln in open(os.path.join(d, "e2e.jsonl")):
        c = json.loads(ln)["id"].replace("/", "_")
        if c not in order:
            order.append(c)
    have = {os.path.basename(p).split(".korat.")[0] for p in glob.glob(os.path.join(d, "img", "*.korat.*"))}
    cases = [c for c in order if c in have]
    rows = []
    for c in cases:
        cf = sorted(glob.glob(os.path.join(d, "comfy_out", c + "_00001_.*")))
        kf = sorted(glob.glob(os.path.join(d, "img", c + ".korat.*")))
        rows.append((c.replace("_", "/", 1), frame(cf[0] if cf else None), frame(kf[0] if kf else None)))
    label_w, pad, head = 190, 8, 28
    th = lambda im: (W, round(W * im.height / im.width)) if im else (W, W)
    heights = [max(th(a)[1], th(b)[1]) for _, a, b in rows]
    sheet = Image.new("RGB", (label_w + 2 * (W + pad) + pad, head + sum(h + pad for h in heights) + pad), "white")
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    dr.text((label_w + pad, 6), "ComfyUI", fill="black", font=font)
    dr.text((label_w + 2 * pad + W, 6), "Korat", fill="black", font=font)
    y = head
    for (name, a, b), h in zip(rows, heights):
        dr.text((pad, y + 4), name, fill="black", font=font)
        for i, im in enumerate((a, b)):
            x = label_w + pad + i * (W + pad)
            if im is None:
                dr.rectangle([x, y, x + W - 1, y + h - 1], outline="#bbb")
                dr.text((x + 8, y + 8), "n/a", fill="#888", font=font)
            else:
                sheet.paste(im.resize(th(im), Image.LANCZOS), (x, y))
        y += h + pad
    sheet.save(out, quality=85)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
