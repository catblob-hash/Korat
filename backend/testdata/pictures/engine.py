"""Stands in for korat-engine where the test wants to know what the engine is asked (src/pictures_record.rs): every command goes into `log` as it was written, a file it names as its name, the
hash of what it holds then and its length (one that is not there: its name alone). What is asked for is made: pictures, frames and sounds of the size the command or the latent has, bytes that repeat."""
import hashlib, json, os, re, struct, sys, time

root = os.path.dirname(os.path.abspath(sys.argv[0]))
log = open(os.path.join(root, "log"), "a", encoding="utf-8")
sizes = {}  # a value of the engine's -> width, height, frames, frames a second
PATTERN = bytes((i * 37 + 11 + (i >> 4)) & 255 for i in range(997))


def pattern(n):
    return (PATTERN * (n // len(PATTERN) + 1))[:n]


def name_of(path):
    n = os.path.basename(path)
    n = re.sub(r"^.*\.kept\d+\.", "kept.", n)
    return re.sub(r"^.*?-\d+-", "", n) if "/korat-serve" in path or "/tmp/" in path else n


def said(path):
    """How the log has a file: a model's by its place in the folder, a job's by its name and what is in it."""
    if path.startswith(root + "/models/"):
        return path[len(root) + 1:]
    if os.path.isfile(path):
        b = open(path, "rb").read()
        return f"<{name_of(path)}@{hashlib.sha256(b).hexdigest()[:12]}:{len(b)}>"
    return f"<{name_of(path)}>"


def paths(v):
    if isinstance(v, str):
        if v.startswith("/"):
            yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from paths(x)
    elif isinstance(v, list):
        for x in v:
            yield from paths(x)


def frames_of(v, line):
    """A video that comes in parts while the engine reads it (film.rs): read, taken away, and in the log as one."""
    base, h, n, k = v["path"], hashlib.sha256(), 0, 0
    while True:
        p = f"{base}.{k}"
        if os.path.exists(p):
            b = open(p, "rb").read()
            os.remove(p)
            h.update(b)
            n += len(b)
            k += 1
        elif os.path.exists(base + ".end"):
            if not os.path.exists(p):
                break
        else:
            time.sleep(0.002)
    return line.replace(json.dumps(base), json.dumps(f"<{name_of(base)}@{h.hexdigest()[:12]}:{n}>"))


def say(j, event, **more):
    print(json.dumps({"id": j["id"], "event": event, **more}), flush=True)


def made(path, n):
    with open(path, "wb") as f:
        f.write(pattern(n))


HUM = struct.pack("<800f", *(((i * 13) % 200 - 100) / 400 for i in range(800)))


def heard(path, n):
    """n samples of two channels"""
    with open(path, "wb") as f:
        f.write((HUM * (n * 8 // len(HUM) + 1))[:n * 8])


def sampled(j, s):
    w, h = s.get("width", 256), s.get("height", 256)
    n, fps = s.get("frames", 1), s.get("fps", 24)
    if s.get("render"):
        fps *= 2 ** s["render"].get("rounds", 0)
        n = (n - 1) * 2 ** s["render"].get("rounds", 0) + 1
    if "output_value" in s:
        sizes[s["output_value"]] = (w, h, n, fps)
    more = {}
    if s.get("preview_path"):
        p = s["preview_path"] + ".1"
        made(p, 8 * 8 * 3)
        more = {"preview": p, "preview_w": 8, "preview_h": 8}
    say(j, "stage", stage="sample")
    say(j, "step", step=1, total=s.get("steps", 1), ms=1.0, **more)
    return w, h, n, fps


def masks(j):
    """A part of every picture, or frame, for every word or marked object: a box in it, one further to the right for each."""
    runs, out = [], []
    films = "video" in j
    each = [(j["video"]["w"], j["video"]["h"])] if films else [(i["w"], i["h"]) for i in j["images"]]
    objects = max(len(j.get("words") or []), len({m.get("object", 1) for m in j.get("marks") or []}), 1)
    for p, (w, h) in enumerate(each):
        for t in range(j["video"]["frames"] if films else 1):
            for o in range(objects):
                x0, x1 = w * (1 + 2 * o) // (2 * objects + 2), w * (2 + 2 * o) // (2 * objects + 2)
                y0, y1 = h // 4, h * 3 // 4
                at, l = len(runs), [y0 * w + x0]
                for y in range(y0, y1):
                    l += [x1 - x0, w - x1 + x0]
                l[-1] = w * h - sum(l[:-1])
                runs += l
                m = {"at": at, "runs": len(l), "w": w, "h": h, "object": o + 1, "score": 0.9, "word": o, "box": [x0 / w, y0 / h, x1 / w, y1 / h]}
                m["frame" if films else "picture"] = t if films else p
                out.append(m)
    with open(j["output"], "wb") as f:
        f.write(struct.pack(f"<{len(runs)}I", *runs))
    return out, j["video"]["frames"] if films else len(each)


for line in sys.stdin:
    line = line.rstrip("\n")
    j = json.loads(line)
    cmd = j.get("cmd")
    if cmd == "quit":
        break
    if cmd == "free":
        log.write(json.dumps({"free": j["values"]}) + "\n")
        log.flush()
        continue
    if cmd in ("configure", "cancel"):
        if "id" in j:
            say(j, "done")
        continue
    if isinstance(j.get("video"), dict) and "chunk" in j["video"]:
        line = frames_of(j["video"], line)
    for p in sorted(set(paths(j)), key=len, reverse=True):
        line = line.replace(json.dumps(p, ensure_ascii=False), json.dumps(said(p), ensure_ascii=False))
    log.write(line + "\n")
    log.flush()
    more = {"timings": {"total_ms": 1}}
    if cmd == "text":
        if "duration_head" in j:
            more["seconds"] = 3.2
    elif cmd == "vae_encode":
        sizes[j["value"]] = (j["image"]["w"], j["image"]["h"], 1, 24)
    elif cmd == "latent_convert":
        sizes[j["value"]] = sizes.get(j["latent"]["value"], (256, 256, 1, 24))
    elif cmd == "latent_upscale":
        w, h, n, fps = sizes.get(j["latent"].get("value"), (256, 256, 1, 24))
        if "video" in j["latent"]:
            v = j["latent"]["video"]
            w, h, n = v.get("w", w), v.get("h", h), v.get("frames", n)
        k = j.get("scale", 2)
        if j.get("frames"):
            n, fps = n * 2, fps * 2
        sizes[j["value"]] = (w * k, h * k, n, fps)
        more.update(frames=n, fps=fps)
        if j["format"] == "h3":
            more["format"] = "flux2"
    elif cmd == "sample":
        sampled(j, j)
    elif cmd == "samples":
        for s in j["jobs"]:
            sampled(j, s)
    elif cmd == "vae_decode":
        w, h, n, fps = sizes.get(j["latent"]["value"], (256, 256, 1, 24))
        if j["format"] in ("h3av", "ltx"):
            rate = 32000 if j["format"] == "h3av" else 48000
            if "output" in j:
                made(j["output"], w * h * 3 * n)
                more.update(width=w, height=h, frames=n, fps=fps)
            if "output_deep" in j:
                made(j["output_deep"], w * h * 6 * n)
            if "output_audio" in j:
                s = n * rate // fps
                heard(j["output_audio"], s)
                more.update(audio_samples=s, sample_rate=rate)
        else:
            made(j["output"], w * h * 4)
    elif cmd == "vision":
        more["masks"], n = masks(j)
        more["timings"]["frames"] = n
    elif cmd == "generate":
        w, h, n, fps = sampled(j, j)
        if j.get("model") == "ksr":
            w, h = j["image"]["w"] * j["scale"], j["image"]["h"] * j["scale"]
        up = j.get("upscaler")
        if isinstance(up, dict):
            w, h = w * up.get("scale", 2), h * up.get("scale", 2)
        for k, one in (("output", 4), ("output_video", 3 * n)):
            if k in j:
                made(j[k], w * h * one)
        if "output_audio" in j:
            rate = 48000 if j["model"] == "ltx" else 32000
            heard(j["output_audio"], n * rate // fps)
            more.update(audio_samples=n * rate // fps, sample_rate=rate)
        more.update(width=w, height=h, frames=n, fps=fps)
    say(j, "done", **more)
