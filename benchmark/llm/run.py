"""LLM serving scenarios on one implementation: run.py <impl> <model> <out dir> [--scenarios a,b,...]
impl: korat | vllm | sglang. Starts the server (korat: once per slot / context configuration, since its KV cache is
preallocated per slot; vLLM / SGLang: once, paged KV pool), runs the scenarios, appends to <out dir>/llm.jsonl
(aggregates) and <out dir>/raw/<impl>.<model>.jsonl (per request)."""
import argparse, asyncio, glob, json, math, os, random, re, signal, subprocess, sys, threading, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_ROOT", "~/bench"))
PORT = {"korat": 8402, "vllm": 8400, "sglang": 8401}
# korat: matched W8A8 fp8; korat-w8a16: the engine's default (int8 weights, per-channel scales, bf16 activations)
VARIANT = {"korat": ["--dense", "fp8/fp8", "--head", "bf16"], "korat-w8a16": ["--dense", "i8", "--head", "bf16"]}

MODELS = {
    # W8A8 fp8 everywhere (vLLM / SGLang online fp8: per-tensor weights, dynamic activation scales); lm_head bf16
    "qwen3.5-9b": {"dir": f"{B}/models/qwen3.5-9b",
                   "vllm": ["--quantization", "fp8", "--limit-mm-per-prompt", '{"image": 0, "video": 0}'],
                   "sglang": ["--quantization", "fp8", "--json-model-override-args", '{"language_model_only": true}']},
}
LONG = ("latency", "long1", "long4")
MIN_LEN = 34816  # the latency scenario's longest request, and above any agent session
# Server configurations per implementation and scenario, tried in order until one starts. Prefill chunk 2048 tokens
# everywhere (korat's default). korat (paged KV since 2026-12-09): (sequences in flight, longest sequence) per
# scenario; the K / V pages take the VRAM left after the weights and the recurrent state of that many sequences, and
# its scheduler preempts (recomputes) the newest sequence when the pages run out. vLLM: one paged pool at 0.97 of
# VRAM; long scenarios get the longest context that fits (on a failed start the next length is derived from the KV
# memory vLLM reports), the others MIN_LEN and up to 64 sequences (fewer if the Mamba state blocks run out). SGLang:
# radix cache off where no prefix is shared (it reserves extra recurrent-state slots per request for the cache, which
# caps concurrency on this card).
KORAT = {
    "latency": [(1, 34816)],
    "sweep": [(64, 34816), (48, 34816), (32, 34816)],
    "mixed": [(32, 34816), (16, 34816)],
    "long1": [(1, 131328), (1, 98560), (1, 65792)],
    "long4": [(4, 33792)],
    "agent": [(32, 34816), (16, 34816)],
}


def candidates(impl, scenario):
    if impl.startswith("korat"):
        if os.environ.get("KORAT_CFG"):  # override, e.g. "32:34816,16:34816" (slots:max context)
            return [{"slots": int(a), "ctx": int(b)} for a, b in (c.split(":") for c in os.environ["KORAT_CFG"].split(","))]
        return [{"slots": a, "ctx": b} for a, b in KORAT[scenario]]
    seqs = 4 if scenario in LONG else 64  # few sequences leave more memory for KV (CUDA graphs, activations)
    if impl == "vllm":  # its free-memory estimate varies between starts (lower when it compiles): one plain retry
        # GPU memory utilization unset: vLLM's default with its extensible KV cache (sized from the memory measured
        # after warm-up; its docs: a value below 1.0 only takes memory away from the KV cache)
        c = {"len": 131072 if scenario in LONG else MIN_LEN, "util": None, "seqs": seqs}
        return [c, dict(c)]
    # SGLang sizes its recurrent-state pool from --max-running-requests (about 48 MB per request) and gives the rest
    # to KV: at 64 that leaves 4.7k KV tokens on this card, so sweep / mixed run 32 and agent (radix on) 16
    radix = scenario in LONG + ("agent",)
    seqs = 4 if scenario in LONG else 16 if scenario == "agent" else 32
    return [{"len": n, "mem": m, "radix": radix, "seqs": seqs} for m in (0.90, 0.87) for n in (131072, 65536, 32768)]


SWEEP = [1, 4, 8, 16, 32, 64]
RATES = [0.5, 1.0, 2.0]
SESSIONS = [4, 16, 32]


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


class VramPeak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False
        self.start()

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, vram())
            time.sleep(0.05)

    def take(self):
        p, self.peak = self.peak, 0
        return p >> 20


def server_cmd(impl, m, cfg):
    mc, port = MODELS[m], PORT[impl.split("-")[0]]
    if impl.startswith("korat"):
        # korat-serve serve: the OpenAI server users run; everything after -- goes to korat-llm
        return ([os.environ.get("KORAT_SERVE", f"{B}/korat/korat-serve"), "serve", mc["dir"], "--host", "127.0.0.1",
                 "--port", str(port), "--served-model-name", "m", "--max-model-len", str(cfg["ctx"]),
                 "--max-num-seqs", str(cfg["slots"]), "--", *VARIANT[impl], "--chunk", "2048"], None)
    if impl == "vllm":
        return ([f"{B}/venv/vllm-main/bin/vllm", "serve", mc["dir"], "--served-model-name", "m", "--host", "127.0.0.1",
                 "--port", str(port), "--max-model-len", str(cfg["len"]),
                 *(["--gpu-memory-utilization", str(cfg["util"])] if cfg.get("util") else []),
                 "--max-num-seqs", str(cfg["seqs"]), "--max-num-batched-tokens", "2048", *mc["vllm"]],
                f"{B}/venv/vllm-main/env.sh")
    if impl == "sglang":
        return ([f"{B}/venv/sglang-main/bin/python", "-m", "sglang.launch_server", "--model-path", mc["dir"],
                 "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(port),
                 "--context-length", str(cfg["len"]), "--mem-fraction-static", str(cfg["mem"]),
                 "--attention-backend", "triton", "--max-running-requests", str(cfg["seqs"]), "--chunked-prefill-size", "2048",
                 "--enable-metrics", *([] if cfg["radix"] else ["--disable-radix-cache"]), *mc["sglang"]],
                f"{B}/venv/sglang-main/env.sh")
    raise KeyError(impl)


def vllm_fit(log_path, cfg):
    """the configuration to try after a failed vLLM start, or None: as many sequences as there are Mamba state
    blocks, or the longest context the reported KV memory holds (multiple of 4096, at least MIN_LEN)"""
    txt = open(log_path).read()
    m = re.search(r"max_num_seqs \((\d+)\) exceeds available Mamba cache blocks \((\d+)\)", txt)
    if m:
        return dict(cfg, seqs=int(m.group(2)))
    m = re.search(r"\(([\d.]+) GiB KV cache is needed, which is larger than the available KV cache memory \(([\d.]+) GiB", txt)
    if not m:
        return None
    need, have = float(m.group(1)), float(m.group(2))
    n = int(cfg["len"] * have / need) // 4096 * 4096
    return dict(cfg, len=n) if n >= MIN_LEN else None


def env_from(script):
    if not script:
        return dict(os.environ)
    out = subprocess.run(["bash", "-c", f". {script} && env -0"], capture_output=True, check=True).stdout
    return dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)


class Server:
    def __init__(self, impl, m, cfg, out):
        cmd, envs = server_cmd(impl, m, cfg)
        env = env_from(envs) if envs else dict(os.environ)
        env["HIP_VISIBLE_DEVICES"] = "0"
        self.cfg = cfg
        tag = f"{impl}.{m}." + "_".join(f"{k}{v}" for k, v in cfg.items())
        self.log_path = os.path.join(out, "logs", tag + ".log")
        self.log = open(self.log_path, "w")
        self.url = f"http://127.0.0.1:{PORT[impl.split('-')[0]]}"
        self.t0 = time.time()
        self.p = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  start_new_session=True)
        while True:
            if self.p.poll() is not None:
                self.log.close()
                raise RuntimeError(f"{impl} exited with {self.p.returncode} (see logs/{tag}.log)")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2).read()
                break
            except OSError:
                if time.time() - self.t0 > 1800:
                    self.close()
                    raise RuntimeError("server not ready after 1800 s")
                time.sleep(1)
        self.ready_s = time.time() - self.t0

    def metrics(self):
        try:
            txt = urllib.request.urlopen(self.url + "/metrics", timeout=5).read().decode()
        except OSError:
            return {}
        out = {}
        for ln in txt.splitlines():
            if ln.startswith("#"):
                continue
            if re.search(r"prefix_cache_(hits|queries)|preempt|cache_hit_rate|num_retracted|kv_cache_usage|token_usage", ln):
                k, _, v = ln.rpartition(" ")
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
        return out

    def close(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait()
        self.log.close()


def user(text):
    return [{"role": "user", "content": text}]


def lognorm(rng, med, sigma, lo, hi):
    return int(min(hi, max(lo, rng.lognormvariate(math.log(med), sigma))))


def run_scenario(name, srv, words, emit):
    url = srv.url
    asyncio.run(client.closed_loop(url, [(user(words.text(128, random.Random(i))), 16) for i in range(2)], 2))
    if name == "latency":
        for n in [128, 1024, 4096, 16384, 32768]:
            rng = random.Random(n)
            res, ms = asyncio.run(client.closed_loop(url, [(user(words.text(n, rng)), 256) for _ in range(3)], 1))
            emit({"level": f"in{n}"}, res, ms)
    elif name == "sweep":
        for c in SWEEP:
            rng = random.Random(c)
            res, ms = asyncio.run(client.closed_loop(url, [(user(words.text(1024, rng)), 256)
                                                            for _ in range(max(16, 3 * c))], c))
            emit({"level": f"c{c}", "concurrency": c}, res, ms)
    elif name == "mixed":
        for rate in RATES:
            rng = random.Random(int(rate * 100))
            ps = [(user(words.text(lognorm(rng, 1500, 0.8, 64, 16384), rng)), lognorm(rng, 256, 0.6, 16, 1024))
                  for _ in range(int(rate * 120))]
            res, ms = asyncio.run(client.open_loop(url, ps, rate, seed=1))
            emit({"level": f"r{rate}", "rate": rate}, res, ms)
    elif name == "long1":
        for n in [32768, 65536, 126976]:
            res, ms = asyncio.run(client.closed_loop(url, [(user(words.text(n, random.Random(10**6 + n))), 128)], 1))
            emit({"level": f"in{n}"}, res, ms)
    elif name == "long4":
        rng = random.Random(4)
        res, ms = asyncio.run(client.closed_loop(url, [(user(words.text(32000, rng)), 256) for _ in range(4)], 4))
        emit({"level": "4x32k"}, res, ms)
    elif name == "agent":
        for n in SESSIONS:
            res, ms = asyncio.run(client.agent_sessions(url, words, n, 8, 4000, seed=n))
            emit({"level": f"s{n}", "sessions": n}, res, ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--scenarios", default=None)
    a = ap.parse_args()
    if a.scenarios is None:  # the extra precision variant: where weight format matters most
        a.scenarios = "latency,sweep,mixed" if a.impl == "korat-w8a16" else ",".join(KORAT)
    for d in ("logs", "raw"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    words = client.Words(os.path.join(MODELS[a.model]["dir"], "tokenizer.json"))
    groups = {}
    for s in a.scenarios.split(","):
        groups.setdefault(json.dumps(candidates(a.impl, s)), []).append(s)
    peak = VramPeak()
    for cj, names in groups.items():
        base = vram() >> 20
        cands, srv, errs = json.loads(cj), None, []
        while cands:  # first configuration that starts
            cfg = cands.pop(0)
            try:
                srv = Server(a.impl, a.model, cfg, a.out)
                break
            except Exception as e:
                errs.append(f"{cfg}: {e}"[-300:])
                tag = f"{a.impl}.{a.model}." + "_".join(f"{k}{v}" for k, v in cfg.items())
                nxt = vllm_fit(os.path.join(a.out, "logs", tag + ".log"), cfg) if a.impl == "vllm" else None
                if nxt:
                    cands.insert(0, nxt)
                time.sleep(5)
        if srv is None:
            for s in names:
                with open(os.path.join(a.out, "llm.jsonl"), "a") as f:
                    f.write(json.dumps({"impl": a.impl, "model": a.model, "scenario": s, "ok": False,
                                        "error": " | ".join(errs)}) + "\n")
            continue
        sc = srv.cfg
        peak.take()
        try:
            for s in names:
                m0 = srv.metrics()

                def emit(info, res, ms, s=s):
                    m1 = srv.metrics()
                    agg = client.aggregate(res, ms)
                    rec = {"impl": a.impl, "model": a.model, "scenario": s, **info, "ok": agg["n_ok"] > 0,
                           "server_ready_s": round(srv.ready_s, 1), "vram_base_mb": base, "vram_peak_mb": peak.take(),
                           "server_cfg": sc, "server_cfg_rejected": len(errs), **agg,
                           "server_metrics_delta": {k: v - m0.get(k, 0) for k, v in m1.items()}}
                    if not rec["ok"]:
                        rec["error"] = "; ".join(agg["errors"])
                    if s == "agent":
                        for t in (0, 3, 7):
                            tt = [q["ttft_s"] for q in res if q.get("turn") == t and q.get("ttft_s") is not None]
                            rec[f"ttft_p50_turn{t}"] = client.pct(tt, 50)
                            rec[f"ttft_p99_turn{t}"] = client.pct(tt, 99)
                    with open(os.path.join(a.out, "llm.jsonl"), "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    with open(os.path.join(a.out, "raw", f"{a.impl}.{a.model}.jsonl"), "a") as f:
                        for q in res:
                            f.write(json.dumps({"scenario": s, **info, **{k: v for k, v in q.items() if k != "gaps"},
                                                "gaps_ms": [round(g * 1000, 2) for g in q.get("gaps", [])]}) + "\n")
                    print(json.dumps({k: rec.get(k) for k in ("impl", "scenario", "level", "ok", "out_tok_s",
                                                              "ttft_p50", "ttft_p99", "itl_p99", "errors")}),
                          file=sys.stderr, flush=True)
                try:
                    run_scenario(s, srv, words, emit)
                except Exception as e:
                    with open(os.path.join(a.out, "llm.jsonl"), "a") as f:
                        f.write(json.dumps({"impl": a.impl, "model": a.model, "scenario": s, "ok": False,
                                            "error": f"{type(e).__name__}: {e}"[-500:]}) + "\n")
        finally:
            srv.close()
            time.sleep(5)
    peak.stop = True


if __name__ == "__main__":
    main()
