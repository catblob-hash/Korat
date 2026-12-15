"""Throughput of a korat-serve deployment under a burst of random requests (no extra dependencies).
usage: bench.py <url> <n> <seed> [kind]
  kind: mixed (default: MOSS-Image 512 / 768 / 1024 px, half 8-step DMD LoRA at CFG 1, half 12-step CFG 3; the
        deployment needs LoRAs named dmd and edit) | small (all 512 px) | large (all 1024 px) | qwen (Qwen-Image
        768 / 1024 px, 8 steps, CFG 1, no LoRA)
Prints per-stage time sums (seconds over all requests) and images per minute, latency mean / median / max."""
import json, random, sys, threading, time, urllib.request, statistics
url, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
kind = sys.argv[4] if len(sys.argv) > 4 else "mixed"
rng = random.Random(seed)
prompts = ["a red fox in fresh snow", "a lighthouse on a cliff at night, storm", "a bowl of ramen, top view, studio light",
           "portrait of an old fisherman, rembrandt lighting", "a futuristic city street in the rain, neon", "a cat sleeping on a stack of books",
           "an astronaut riding a horse on mars", "a watercolor painting of a mountain lake", "a vintage car parked by a diner at sunset",
           "macro photo of a dew drop on a leaf", "a medieval castle in fog", "a cyberpunk samurai, dramatic pose"]
def make(i):
    size = {"mixed": rng.choice([512, 768, 1024]), "small": 512, "large": 1024, "qwen": rng.choice([768, 1024])}[kind]
    r = {"inputs": {"prompt": rng.choice(prompts) + f", variation {i}"}, "width": size, "height": size, "seed": rng.randrange(1 << 30)}
    if kind == "qwen":
        r.update(steps=8, cfg=1.0)
    elif rng.random() < 0.5:
        r.update(steps=8, cfg=1.0, loras={"dmd": {"enabled": True, "strength": rng.choice([0.8, 1.0])}, "edit": False})
    else:
        r.update(steps=12, cfg=3.0, loras={"dmd": False, "edit": False}, inputs=dict(r["inputs"], negative_prompt="worst quality"))
    return r
reqs = [make(i) for i in range(n)]
res = [None] * n
def go(i):
    t = time.time()
    req = urllib.request.Request(url + "/v1/generations", data=json.dumps(reqs[i]).encode(), headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=3600))
        res[i] = (time.time() - t, r.get("timings", {}), None)
    except urllib.error.HTTPError as e:
        res[i] = (time.time() - t, {}, e.read().decode()[:200])
t0 = time.time()
th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
for x in th: x.start()
for x in th: x.join()
wall = time.time() - t0
lat = sorted(r[0] for r in res if r[2] is None)
errs = [r[2] for r in res if r[2]]
mp = sum(q["width"] * q["height"] * (q["steps"]) for q in reqs) / 1e6
tk = ["text_encoder_ms", "dit_load_ms", "prefix_ms", "sampling_ms", "batch_wait_ms", "vae_decode_ms", "total_ms"]
agg = {k: round(sum(r[1].get(k, 0) or 0 for r in res if r[2] is None) / 1000, 1) for k in tk}
te_modes = sorted(set(r[1].get("te_mode", "") for r in res if r[2] is None))
print(json.dumps({"sum_s": agg, "te_modes": te_modes}))
print(json.dumps({"kind": kind, "n": n, "ok": len(lat), "errors": errs[:3], "wall_s": round(wall, 1),
                  "img_per_min": round(len(lat) / wall * 60, 2), "Mpx_steps_per_s": round(mp / wall, 2),
                  "lat_mean": round(statistics.mean(lat), 1), "lat_p50": round(lat[len(lat) // 2], 1), "lat_max": round(lat[-1], 1)}))
