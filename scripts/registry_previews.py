"""Pin a README illustration or, when none is usable, a repository owner's avatar."""
import hashlib
import http.client
from html.parser import HTMLParser
import io
import os
from pathlib import Path
import re
import tempfile
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

ORDER = ("github", "gitlab", "codeberg")
MAX_INPUT = 4 << 20
MAX_PREVIEW = 36 << 10
MAX_TEXT = 16 << 10
OUTPUT = Path(os.environ.get("KORAT_CATALOG_DIR", Path(__file__).resolve().parents[1] / "docs/catalog"))


def publish(data, ext):
    digest = hashlib.sha256(data).hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / (digest + ext)
    if not path.exists() or path.is_symlink() or path.read_bytes() != data:
        with tempfile.NamedTemporaryFile(dir=OUTPUT, delete=False) as out:
            out.write(data)
        os.chmod(out.name, 0o644)
        os.replace(out.name, path)
    return digest, len(data)


def vector(data):
    """Rasterize only self-contained geometry. No external resources, fonts, CSS or scripts."""
    if len(data) > 128 << 10 or b"<!" in data:
        return None
    root = ET.fromstring(data.decode("utf-8-sig"))
    shapes = {"svg", "g", "title", "desc", "path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
    attrs = set("viewBox fill fill-rule fill-opacity opacity stroke stroke-width stroke-opacity stroke-linecap "
                "stroke-linejoin transform d x y x1 y1 x2 y2 width height cx cy r rx ry points".split())
    for node in root.iter():
        node.tag = node.tag.removeprefix("{http://www.w3.org/2000/svg}")
        if node.tag not in shapes:
            return None
        node.attrib = {k: v for k, v in node.attrib.items() if k in attrs and "url" not in v.lower()}
    if root.tag != "svg" or "viewBox" not in root.attrib:
        return None
    _, _, w, h = map(float, root.attrib["viewBox"].split())
    if not (0 < w <= 1e6 and 0 < h <= 1e6 and 1.2 <= w / h <= 8):
        return None
    root.attrib.update(xmlns="http://www.w3.org/2000/svg", width="1200", height=str(round(1200*h/w)))
    import resvg_py
    return resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"), skip_system_fonts=True)


def thumbnail(data, avatar=False, svg=False):
    from PIL import Image, ImageOps
    if not data or len(data) > MAX_INPUT:
        return None
    try:
        if svg:
            data = vector(data)
            if not data:
                return None
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP", "GIF"]) as img:
                w, h = img.size
                if max(w, h) > 8192 or w*h > 12_000_000 or getattr(img, "is_animated", False):
                    return None
                if (min(w, h) < 32 if avatar else w < 240 or h < 100):
                    return None
                img = ImageOps.exif_transpose(img).convert("RGBA")
                resize, size = (ImageOps.fit, (128, 128)) if avatar else (ImageOps.pad, (600, 210))
                if svg:
                    # Preserve the padding around vector marks instead of enlarging them edge to edge.
                    art = ImageOps.contain(img, (420, 154), method=Image.Resampling.LANCZOS)
                    img = Image.new("RGBA", size)
                    img.paste(art, ((size[0]-art.width)//2, (size[1]-art.height)//2))
                else:
                    img = resize(img, size, method=Image.Resampling.LANCZOS)
                for q in (85, 74, 58, 39, 24):
                    buf = io.BytesIO()
                    img.save(buf, "WEBP", quality=q)
                    if buf.tell() <= MAX_PREVIEW:
                        return buf.getvalue()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning, ET.ParseError, SyntaxError,
            OSError, ValueError, OverflowError, RecursionError):
        return None


class Readme(HTMLParser):
    """The first usable image in document order, including Markdown links and HTML pictures."""
    def __init__(self):
        super().__init__()
        self.images = []
        self.picture = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "picture":
            self.picture = {}
        elif tag == "source" and self.picture is not None:
            scheme = re.search(r"prefers-color-scheme\s*:\s*(dark|light)", attrs.get("media") or "", re.I)
            src = (attrs.get("srcset") or "").split(",")[0].split()
            if scheme and src:
                self.picture.setdefault(scheme[1].lower(), src[0])
        elif tag == "img" and attrs.get("src"):
            if any((attrs.get(k) or "").isdecimal() and int(attrs[k][:6]) < n for k, n in (("width", 120), ("height", 60))):
                return
            options = self.picture or {}
            self.images.append((options.get("light", attrs["src"]), options.get("dark")))

    def handle_endtag(self, tag):
        if tag == "picture":
            self.picture = None


def path_in(project, src):
    """Turn links to this checkout back into validated default-branch file requests."""
    if not src or len(src) > 1024:
        return None
    url = urllib.parse.urlsplit(src)
    path = urllib.parse.unquote(url.path)
    if url.scheme or url.netloc or path.startswith("/"):
        home = urllib.parse.urlsplit(project.home)
        branch = project.branch
        prefixes = {"github": ("blob/", "raw/"), "gitlab": ("-/blob/", "-/raw/"),
                    "codeberg": ("src/branch/", "raw/branch/")}
        if url.scheme == "https" and project.platform == "github" and url.netloc == "raw.githubusercontent.com":
            roots = [f"/{project.repo}/{branch}/"]
        elif (not url.netloc and not url.scheme) or (url.scheme == "https" and url.netloc == home.netloc):
            roots = [f"/{project.repo}/{part}{branch}/" for part in prefixes[project.platform]]
        else:
            return None
        path = next((path[len(root):] for root in roots if path.startswith(root)), "")
    path = path.removeprefix("./")
    if (len(path) > 320 or not re.search(r"\.(?:png|jpe?g|webp|gif|svg)$", path, re.I)
            or len(path.split("/")) > 8 or any(not re.fullmatch(r"[A-Za-z0-9_+.\-]{1,120}", p) or not p.strip(".") for p in path.split("/"))
            or re.search(r"(?:^|[/_.-])(?:badges?|avatars?|icons?)(?:[/_.-]|$)", path, re.I)):
        return None
    return path


def repository_image(project):
    from markdown_it import MarkdownIt
    page = Readme()
    page.feed(MarkdownIt("commonmark").render(project.readme[:65536]))
    seen = {}
    def image(src):
        try:
            path = path_in(project, src)
            if not path or (path not in seen and len(seen) >= 5):
                return None
            if path not in seen:
                seen[path] = None
                data = project.raw(path, project.branch, MAX_INPUT)
                seen[path] = thumbnail(data, svg=path.lower().endswith(".svg"))
            return seen[path]
        except (OSError, ValueError, http.client.HTTPException):
            return None

    for light, dark in page.images:
        first, second = image(light), image(dark)
        if first or second:
            return first or second, second if first and first != second else None
    return None, None


def owner_image(project):
    # Only the verified owner from the hosting API can supply an avatar, never plugin.json.
    url = project.avatar
    if not isinstance(url, str) or not url:
        return None
    target = urllib.parse.urlsplit(url)
    hosts = {"github": "avatars.githubusercontent.com", "gitlab": "gitlab.com", "codeberg": "codeberg.org"}
    if target.scheme != "https" or target.netloc != hosts[project.platform]:
        return None
    owner = project.identity["owner_id"]
    patterns = {"github": rf"/u/{owner}", "gitlab": rf"/uploads/(?:-/)?system/user/avatar/{owner}/[^/]+",
                "codeberg": r"/(?:avatars|user/avatar)/[\w.\-]+"}
    if not re.fullmatch(patterns[project.platform], target.path):
        return None
    return thumbnail(project.public(url, MAX_INPUT), avatar=True)


def preview(entry, projects):
    if "readme" in entry:
        entry.pop("readme_sha256", None)
        entry.pop("readme_bytes", None)
    text = entry.pop("readme", "").encode("utf-8")[:MAX_TEXT].decode("utf-8", "ignore").strip().encode("utf-8")
    if text:
        entry["readme_sha256"], entry["readme_bytes"] = publish(text, ".txt")
    entry.pop("preview", None)
    entry.pop("preview_unavailable", None)
    versions = [v for v in entry["versions"] if v["channel"] in ("stable", "beta") and v["version"] not in entry.get("blocked", [])]
    eligible = []
    for p in sorted((p for p in projects if p.platform in ORDER), key=lambda item: (ORDER.index(item.platform), item.repo)):
        releases = [v["version"] for v in versions if v["version"] in p.releases
                    and any((s["platform"], s["repo"]) == (p.platform, p.repo) for s in v["sources"])]
        if not releases:
            continue
        version = max(releases, key=lambda number: tuple(map(int, number.split("."))))
        info = dict(platform=p.platform, repo=p.repo, version=version)
        eligible.append((p, info))
        data, dark = repository_image(p)
        if data:
            digest, size = publish(data, ".webp")
            entry["preview"] = dict(info, source="readme", sha256=digest, bytes=size)
            if dark:
                entry["preview"]["dark_sha256"], entry["preview"]["dark_bytes"] = publish(dark, ".webp")
            return

    # Even the last host's README takes precedence over a generated card.
    for p, info in eligible:
        try:
            avatar = owner_image(p)
        except (OSError, ValueError, http.client.HTTPException):
            continue
        if avatar:
            digest, size = publish(avatar, ".webp")
            entry["preview"] = dict(info, source="owner", sha256=digest, bytes=size)
            for key in ("stars", "forks"):
                n = getattr(p, key, None)
                if type(n) is int and 0 <= n < 2**64:
                    entry["preview"][key] = n
            return
    if versions:
        entry["preview_unavailable"] = True
