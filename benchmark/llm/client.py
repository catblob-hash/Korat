"""OpenAI-compatible streaming load generator (/v1/chat/completions) and its metrics. Greedy, ignore_eos, thinking off.
Every request starts with fresh random words (no accidental prefix-cache hits) unless a scenario shares a prefix."""
import asyncio, json, math, random, time

import aiohttp


class Words:
    """Random text of an exact token count: vocabulary entries that are one lowercase word after a space."""

    def __init__(self, tokenizer_json):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_json)
        vocab = self.tok.get_vocab()
        self.words = sorted(w[1:] for w in vocab if w.startswith("Ġ") and w[1:].isascii() and w[1:].isalpha()
                            and w[1:].islower() and 3 <= len(w) <= 11)

    def text(self, n, rng):
        return " ".join(rng.choice(self.words) for _ in range(n))

    def count(self, s):
        return len(self.tok.encode(s, add_special_tokens=False).ids)


async def chat(sess, url, messages, max_tokens, timeout=3600):
    body = {"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = {"t0": time.perf_counter(), "times": [], "text": [], "usage": None, "error": None}
    try:
        async with sess.post(url + "/v1/chat/completions", json=body,
                             timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                r["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                r["t1"], r["text"] = time.perf_counter(), ""
                return r
            buf = b""
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    ev = json.loads(data)
                    if ev.get("object") == "error" or ev.get("error"):  # an error sent inside the stream
                        e = ev.get("error") if isinstance(ev.get("error"), dict) else ev
                        r["error"] = str(e.get("message") or e)[:300]
                        continue
                    if ev.get("usage"):
                        r["usage"] = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        t = (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or "")
                        if t:
                            r["times"].append(time.perf_counter())
                            r["text"].append(t)
    except Exception as e:  # recorded per request
        r["error"] = f"{type(e).__name__}: {e}"[:300]
    r["t1"] = time.perf_counter()
    r["text"] = "".join(r["text"])
    return r


def summarize_req(r):
    u = r.get("usage") or {}
    out = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
           "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
           "error": r["error"], "e2e_s": r["t1"] - r["t0"]}
    if r["times"]:
        out["ttft_s"] = r["times"][0] - r["t0"]
        n = u.get("completion_tokens") or len(r["times"])
        if n > 1:
            out["tpot_s"] = (r["times"][-1] - r["times"][0]) / (n - 1)
        out["gaps"] = [b - a for a, b in zip(r["times"], r["times"][1:])]
    return out


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = math.floor(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


def aggregate(reqs, makespan):
    ok = [q for q in reqs if not q["error"] and q.get("ttft_s") is not None]
    gaps = [g for q in ok for g in q.get("gaps", [])]
    ttft = [q["ttft_s"] for q in ok]
    tpot = [q["tpot_s"] for q in ok if q.get("tpot_s")]
    out_tok = sum(q["completion_tokens"] or 0 for q in ok)
    in_tok = sum(q["prompt_tokens"] or 0 for q in ok)
    cached = [q.get("cached_tokens") for q in ok if q.get("cached_tokens") is not None]
    med = pct(gaps, 50)
    a = {"n": len(reqs), "n_ok": len(ok), "errors": sorted({q["error"] for q in reqs if q["error"]})[:3],
         "makespan_s": makespan, "out_tok_s": out_tok / makespan if makespan else None,
         "in_tok_s": in_tok / makespan if makespan else None, "prompt_tokens_mean": in_tok / len(ok) if ok else None,
         "ttft_p50": pct(ttft, 50), "ttft_p90": pct(ttft, 90), "ttft_p99": pct(ttft, 99), "ttft_max": max(ttft, default=None),
         "tpot_p50": pct(tpot, 50), "tpot_p99": pct(tpot, 99),
         "itl_p50": med, "itl_p99": pct(gaps, 99), "itl_p999": pct(gaps, 99.9), "itl_max": max(gaps, default=None),
         "stall_frac": (sum(g > max(0.2, 5 * med) for g in gaps) / len(gaps)) if gaps else None,
         "cached_frac": (sum(cached) / in_tok) if cached and in_tok else None}
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in a.items()}


async def closed_loop(url, prompts, concurrency):
    """concurrency workers, each sends its next prompt when the previous answer is complete"""
    q = list(prompts)
    res = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        async def worker():
            while q:
                msgs, mt = q.pop(0)
                res.append(summarize_req(await chat(sess, url, msgs, mt)))
        t = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        return res, time.perf_counter() - t


async def open_loop(url, prompts, rate, seed):
    """Poisson arrivals at `rate` requests / s"""
    rng = random.Random(seed)
    res = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        async def one(delay, msgs, mt):
            await asyncio.sleep(delay)
            res.append(summarize_req(await chat(sess, url, msgs, mt)))
        t, at, tasks = time.perf_counter(), 0.0, []
        for msgs, mt in prompts:
            tasks.append(one(at, msgs, mt))
            at += rng.expovariate(rate)
        await asyncio.gather(*tasks)
        return res, time.perf_counter() - t


async def agent_sessions(url, words, n_sessions, turns, prefix_tokens, seed):
    """Multi-turn tool-use sessions: one shared system + tool-schema prefix, a user task, then per turn an answer
    (a tool call) and a tool result appended to the history after a short tool run."""
    rng = random.Random(seed)
    system = "You are an autonomous coding agent. Tools:\n" + words.text(prefix_tokens, random.Random(7))
    per_turn = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        async def session(k):
            r = random.Random(seed * 1000 + k)
            await asyncio.sleep(r.uniform(0, 2))
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": words.text(200, r)}]
            for t in range(turns):
                out = int(min(512, max(64, r.lognormvariate(math.log(200), 0.5))))
                a = await chat(sess, url, msgs, out)
                s = summarize_req(a)
                s["turn"], s["session"] = t, k
                per_turn.append(s)
                if a["error"]:
                    return
                msgs.append({"role": "assistant", "content": a["text"]})
                await asyncio.sleep(r.uniform(0.5, 2.0))
                tool = int(min(4000, max(200, r.lognormvariate(math.log(1000), 0.7))))
                msgs.append({"role": "user", "content": "Tool result:\n" + words.text(tool, r)})
        t = time.perf_counter()
        await asyncio.gather(*(session(k) for k in range(n_sessions)))
        return per_turn, time.perf_counter() - t
