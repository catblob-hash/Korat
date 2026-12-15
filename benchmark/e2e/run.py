"""Runs one end-to-end case on ComfyUI and / or Korat (korat-serve serve): a fresh server per implementation, the case's
model files dropped from the page cache, then 1 cold + N warm requests (prompt and seed change every request).
cold_s = the first request; start_s = server launch to the first result (server start, model load, first job).
run.py <case id> <out dir> [--impls comfyui,korat] [--runs 3]
Appends one JSON line per implementation to <out dir>/e2e.jsonl."""
import argparse, base64, glob, json, os, signal, subprocess, sys, threading, time, urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_ROOT", "~/bench"))
COMFY = f"{B}/ComfyUI"
COMFY_PY = f"{B}/venv/rocm/bin/python"
KORAT_SERVE = os.environ.get("KORAT_SERVE", f"{B}/korat/korat-serve")  # env/setup_korat.sh: the release package
PORT = {"comfyui": 8391, "korat": 8392}


def card():
    best = None
    for d in glob.glob("/sys/class/drm/card*/device"):
        try:
            tot = int(open(f"{d}/mem_info_vram_total").read())
        except OSError:
            continue
        if best is None or tot > best[0]:
            best = (tot, d)
    return best[1]


CARD = card()


def vram():
    return int(open(f"{CARD}/mem_info_vram_used").read())


def tree_rss(pid):
    todo, rss = [pid], 0
    while todo:
        p = todo.pop()
        try:
            for ln in open(f"/proc/{p}/status"):
                if ln.startswith("VmRSS:"):
                    rss += int(ln.split()[1]) * 1024
            for t in os.listdir(f"/proc/{p}/task"):
                todo += [int(c) for c in open(f"/proc/{p}/task/{t}/children").read().split()]
        except OSError:
            pass
    return rss


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop, self.lock = pid, False, threading.Lock()
        self.vpk = self.rpk = 0
        self.start()

    def run(self):
        n = 0
        while not self.stop:
            v = vram()
            r = tree_rss(self.pid) if n % 8 == 0 else 0
            with self.lock:
                self.vpk, self.rpk = max(self.vpk, v), max(self.rpk, r)
            n += 1
            time.sleep(0.025)

    def take(self):
        with self.lock:
            v, r = self.vpk, self.rpk
            self.vpk = self.rpk = 0
        return v, r


resolve = cases.resolve


def drop_cache(s):
    for name, kind in ((s["dit"], "diffusion_models" if s["family"] != "ksr" else "upscale_models"),
                       (s["te"], "text_encoders"), (s["vae"], "vae"),
                       (cases.H3V_AUDIO_VAE if s["family"] == "h3v" else None, "vae")):
        p = name and resolve(name, kind)
        if p:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def http(url, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(url, proc, limit=300):
    t = time.time()
    while time.time() - t < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return time.time() - t
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise RuntimeError("server not ready")


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def settle(base, limit=60):
    t = time.time()
    while time.time() - t < limit and vram() > base + (256 << 20):
        time.sleep(0.5)


def comfy_error(st):
    for m in st.get("messages", []):
        if m[0] == "execution_error" and isinstance(m[1], dict):
            return "%s: %s: %s" % (m[1].get("node_type"), m[1].get("exception_type"), m[1].get("exception_message"))
    return json.dumps(st.get("messages", []))[-600:]


def comfy_request(s, i, prefix):
    g = cases.comfy_graph(s, cases.PROMPTS[i % len(cases.PROMPTS)] + f" Variation {i}.", 1000 + i, prefix)
    t = time.time()
    pid = http(f"http://127.0.0.1:{PORT['comfyui']}/prompt", {"prompt": g, "client_id": "bench"})["prompt_id"]
    while True:
        h = http(f"http://127.0.0.1:{PORT['comfyui']}/history/{pid}", timeout=60)
        if pid in h and h[pid].get("status", {}).get("completed") is not None:
            st = h[pid]["status"]
            if st.get("status_str") == "success" or st.get("completed"):
                break
            raise RuntimeError(comfy_error(st))
        if pid in h and h[pid].get("status", {}).get("status_str") == "error":
            raise RuntimeError(comfy_error(h[pid]["status"]))
        time.sleep(0.02)
    wall = time.time() - t
    ts = {m[0]: m[1].get("timestamp") for m in h[pid]["status"].get("messages", []) if isinstance(m[1], dict)}
    ex = (ts["execution_success"] - ts["execution_start"]) / 1000 if "execution_success" in ts and "execution_start" in ts else None
    return {"wall_s": round(wall, 3), "exec_s": ex and round(ex, 3)}


def korat_request(s, i, out, image_b64):
    endpoint, body = cases.korat_request(s, cases.PROMPTS[i % len(cases.PROMPTS)] + f" Variation {i}.", 1000 + i, image_b64)
    base = f"http://127.0.0.1:{PORT['korat']}"
    t = time.time()
    if endpoint == "/v1/videos":
        v = http(base + endpoint, body)
        while v.get("status") not in ("completed", "failed"):
            time.sleep(0.05)
            v = http(f"{base}/v1/videos/{v['id']}", timeout=60)
        if v["status"] == "failed":
            raise RuntimeError(json.dumps(v.get("error"))[-600:])
        with urllib.request.urlopen(f"{base}/v1/videos/{v['id']}/content", timeout=600) as r:
            data, ext = r.read(), "mp4"
    else:
        res = http(base + endpoint, body)
        data, ext = base64.b64decode(res["data"][0]["b64_json"]), "png"
    wall = time.time() - t
    if i == 0:
        open(os.path.join(out, "img", s["id"].replace("/", "_") + ".korat." + ext), "wb").write(data)
    return {"wall_s": round(wall, 3), "exec_s": None}


def run_impl(s, impl, runs, out):
    rec = {"id": s["id"], "impl": impl, "runs": []}
    base = vram()
    rec["vram_base_mb"] = base >> 20
    drop_cache(s)
    log = open(os.path.join(out, "logs", s["id"].replace("/", "_") + f".{impl}.log"), "w")
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0")
    if impl == "comfyui":
        cmd = [COMFY_PY, f"{COMFY}/main.py", "--listen", "127.0.0.1", "--port", str(PORT[impl]),
               "--output-directory", os.path.join(out, "comfy_out"), "--disable-auto-launch"]
        ready_url = f"http://127.0.0.1:{PORT[impl]}/system_stats"
        cwd = COMFY
    else:
        cmd = cases.korat_cmd(s, KORAT_SERVE, PORT[impl])
        ready_url = f"http://127.0.0.1:{PORT[impl]}/health"
        cwd = out
    rec["cmd"] = cmd
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    smp = None
    try:
        rec["ready_s"] = round(wait_ready(ready_url, proc), 2)
        smp = Sampler(proc.pid)
        img = None
        if s["family"] == "ksr":  # (the input: Korat's krea/int8 picture, run before)
            src = os.path.join(out, "img", "krea_int8.korat.png")
            img = base64.b64encode(open(src, "rb").read()).decode()
        for i in range(runs + 1):
            smp.take()
            r = comfy_request(s, i, s["id"].replace("/", "_")) if impl == "comfyui" else korat_request(s, i, out, img)
            v, m = smp.take()
            r.update(i=i, vram_peak_mb=v >> 20, rss_peak_mb=m >> 20)
            if i == 0:
                rec["start_s"] = round(time.time() - t0, 3)
            rec["runs"].append(r)
            print(json.dumps({"id": s["id"], "impl": impl, **{k: r[k] for k in ("i", "wall_s", "exec_s", "vram_peak_mb")}}),
                  file=sys.stderr, flush=True)
        rec["ok"] = True
    except Exception as e:  # recorded, not raised: the next implementation / case still runs
        rec["ok"], rec["error"] = False, str(e)[-800:]
    finally:
        if smp:
            smp.stop = True
        stop(proc)
        log.close()
        settle(base)
    w = sorted(r["wall_s"] for r in rec["runs"][1:])
    if rec["runs"]:
        rec["cold_s"] = rec["runs"][0]["wall_s"]
        rec["vram_peak_mb"] = max(r["vram_peak_mb"] for r in rec["runs"])
        rec["rss_peak_mb"] = max(r["rss_peak_mb"] for r in rec["runs"])
    if w:
        rec["warm_s"] = w[len(w) // 2]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("out")
    ap.add_argument("--impls", default="comfyui,korat")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)  # (ComfyUI runs in its own folder)
    s = cases.spec(a.case)
    for d in ("logs", "img", "comfy_out"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    for impl in a.impls.split(","):
        if impl == "comfyui" and s["family"] == "ksr":
            continue
        rec = run_impl(s, impl, a.runs, a.out)
        with open(os.path.join(a.out, "e2e.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
