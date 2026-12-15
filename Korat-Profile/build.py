#!/usr/bin/env python3
"""Renders everything that is made from the SVG sources in this folder:

    hicolor/<n>x<n>/apps/korat.png   the 12 freedesktop sizes, the small ones from optical/
    korat-1024.png                   the large picture
    preview/light.png, dark.png      the overview sheets
    ../app/icons/Korat.icns          the macOS app icon (Apple's icon grid: an 824 px body on a 1024 px canvas)
    ../app/icons/korat.ico           the Windows icon (korat.exe, the installer)
    ../app/icons/window.png          the window icon on Linux

Run it after editing a path:   uv run --with pillow --with resvg-py Korat-Profile/build.py
The .icns needs macOS (iconutil); elsewhere that step is skipped.
"""
import io
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import resvg_py
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ICONS = os.path.join(HERE, "..", "app", "icons")
LIGHT, INK = "#E9EDF1", "#343D47"
HICOLOR = (16, 20, 22, 24, 32, 48, 64, 96, 128, 192, 256, 512)


def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()


def inner(svg):
    """what an icon draws, in its 128-unit square"""
    return re.search(r"</title>(.*)</svg>", svg, re.S).group(1)


def source(px):
    """the drawing for a picture `px` pixels wide: the small ones drop or enlarge the eye and simplify the outline"""
    if px < 18:
        return read("optical/korat-16.svg")
    if px < 23:
        return read("optical/korat-20.svg")
    if px < 28:
        return read("optical/korat-24.svg")
    if px < 40:
        return read("optical/korat-32.svg")
    if px < 56:
        return read("optical/korat-48.svg")
    if px < 80:
        return read("optical/korat-64.svg")
    return read("hicolor/scalable/apps/korat.svg")


def dark(svg):
    return svg.replace(LIGHT, "\0").replace(INK, LIGHT).replace("\0", INK)


def raster(svg, w, h=None):
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h or w))
    return Image.open(io.BytesIO(png)).convert("RGBA")


def save(im, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, optimize=True)


def icon(px):
    return raster(source(px), px)


# ---------------------------------------------------------------- previews
def preview(is_dark):
    pick = dark if is_dark else (lambda s: s)
    big = read("marks/korat-dark.svg") if is_dark else read("hicolor/scalable/apps/korat.svg")
    word = read("marks/korat-wordmark-on-dark.svg" if is_dark else "marks/korat-wordmark-on-light.svg")
    parts = ['<rect width="944" height="370" fill="%s"/>' % ("#171C23" if is_dark else "#FFFFFF"),
             '<g transform="translate(44 44) scale(%g)">%s</g>' % (282 / 128, inner(big)),
             # the wordmark: its K starts at x 31, y 24 and is 81 units tall
             '<g transform="translate(%g %g) scale(%g)">%s</g>' % (397 - 31 * 5 / 3, 73 - 24 * 5 / 3, 5 / 3, inner(word))]
    for px, x, y in ((64, 397, 234), (48, 524, 242), (32, 641, 250), (24, 743, 254), (16, 839, 258)):
        parts.append('<g transform="translate(%d %d) scale(%g)">%s</g>' % (x, y, px / 128, inner(pick(source(px)))))
    return raster('<svg xmlns="http://www.w3.org/2000/svg" width="944" height="370" viewBox="0 0 944 370">%s</svg>'
                  % "".join(parts), 944, 370)


# ---------------------------------------------------------------- macOS
def squircle(x, y, s, r):
    """Apple's continuous-corner rounded square (the icon grid's shape), as a path"""
    k = (1.528665, 1.088493, 0.868407, 0.631494, 0.372824, 0.169060, 0.074911)
    a, b, c, d, e, f, g = (v * r for v in k)
    p = lambda px, py: "%.3f %.3f" % (x + px, y + py)
    return ("M%s L%s C%s %s %s C%s %s %s C%s %s %s L%s C%s %s %s C%s %s %s C%s %s %s L%s C%s %s %s C%s %s %s C%s %s %s "
            "L%s C%s %s %s C%s %s %s C%s %s %sZ") % (
        p(a, 0), p(s - a, 0), p(s - b, 0), p(s - c, 0), p(s - d, g), p(s - e, f), p(s - f, e), p(s - g, d),
        p(s, c), p(s, b), p(s, a), p(s, s - a), p(s, s - b), p(s, s - c), p(s - g, s - d), p(s - f, s - e),
        p(s - e, s - f), p(s - d, s - g), p(s - c, s), p(s - b, s), p(s - a, s), p(a, s), p(b, s), p(c, s),
        p(d, s - g), p(e, s - f), p(f, s - e), p(g, s - d), p(0, s - c), p(0, s - b), p(0, s - a), p(0, a),
        p(0, b), p(0, c), p(g, d), p(f, e), p(e, f), p(d, g), p(c, 0), p(b, 0), p(a, 0))


def mac_icon(px):
    """One macOS picture: the body is 824 / 1024 of the canvas (a little more below 128 px), Apple's corner shape, and
    the grid's soft shadow under it."""
    body = {16: 14, 32: 28, 64: 54}.get(px, round(px * 824 / 1024))
    off = (px - body) / 2
    shape = squircle(off, off, body, body * 185.4 / 824)
    drawing = re.sub(r"<rect[^>]*/>", "", inner(source(body)), count=1)      # the K (and eye) without its own tile
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d"><path d="%s" fill="%s"/>'
           '<g transform="translate(%g %g) scale(%g)">%s</g></svg>') % (px, px, px, px, shape, LIGHT, off, off, body / 128, drawing)
    top = raster(svg, px)
    if px < 64:
        return top
    alpha = raster('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d"><path d="%s"/></svg>'
                   % (px, px, px, px, shape), px).getchannel("A")
    k = px / 1024
    sh = Image.new("L", (px, px), 0)
    sh.paste(alpha, (0, round(10 * k)))
    sh = sh.filter(ImageFilter.GaussianBlur(10 * k)).point(lambda v: v * 0.30)
    out = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    out.putalpha(sh)
    out.alpha_composite(top)
    return out


def icns(path):
    if not shutil.which("iconutil"):
        print("no iconutil here: %s not rebuilt" % os.path.relpath(path, HERE))
        return
    with tempfile.TemporaryDirectory() as tmp:
        iconset = os.path.join(tmp, "Korat.iconset")
        os.mkdir(iconset)
        for pt in (16, 32, 128, 256, 512):
            mac_icon(pt).save(os.path.join(iconset, "icon_%dx%d.png" % (pt, pt)))
            mac_icon(pt * 2).save(os.path.join(iconset, "icon_%dx%d@2x.png" % (pt, pt)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(["iconutil", "-c", "icns", "-o", path, iconset], check=True)


# ---------------------------------------------------------------- Windows
def ico(path, sizes=(16, 20, 24, 32, 40, 48, 64, 128, 256)):
    """An .ico with one drawing per size: 32-bit bitmaps, and a PNG for 256 px (what Windows itself writes)."""
    blobs = []
    for px in sizes:
        im = icon(px)
        if px >= 256:
            b = io.BytesIO()
            im.save(b, "PNG", optimize=True)
            blobs.append(b.getvalue())
            continue
        bgra = im.tobytes("raw", "BGRA")
        rows = [bgra[y * px * 4:(y + 1) * px * 4] for y in range(px - 1, -1, -1)]         # bottom-up
        mask_row = (px + 31) // 32 * 4                                                    # the 1-bit AND mask: unused
        header = struct.pack("<IiiHHIIiiII", 40, px, px * 2, 1, 32, 0, px * px * 4 + mask_row * px, 0, 0, 0, 0)
        blobs.append(header + b"".join(rows) + bytes(mask_row * px))
    out = struct.pack("<HHH", 0, 1, len(sizes))
    at = 6 + 16 * len(sizes)
    for px, b in zip(sizes, blobs):
        out += struct.pack("<BBBBHHII", px % 256, px % 256, 0, 0, 1, 32, len(b), at)
        at += len(b)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(out + b"".join(blobs))


def main():
    for px in HICOLOR:
        save(icon(px), os.path.join(HERE, "hicolor", "%dx%d" % (px, px), "apps", "korat.png"))
    save(icon(1024), os.path.join(HERE, "korat-1024.png"))
    save(preview(False), os.path.join(HERE, "preview", "light.png"))
    save(preview(True), os.path.join(HERE, "preview", "dark.png"))
    icns(os.path.join(APP_ICONS, "Korat.icns"))
    ico(os.path.join(APP_ICONS, "korat.ico"))
    save(icon(128), os.path.join(APP_ICONS, "window.png"))
    print("done")


if __name__ == "__main__":
    sys.exit(main())
