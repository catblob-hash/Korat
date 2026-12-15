#!/usr/bin/env python3
"""Drive `korat-llm ... serve` with concurrent chat requests: llm_serve_test.py <tokenizer.json> <korat-llm args...>"""
import json
import subprocess
import sys
import time

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
p = subprocess.Popen(sys.argv[2:] + ["serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
ready = json.loads(p.stdout.readline())
print("ready:", ready.get("model", "")[:120])
prompts = {
    "a": "Write a short haiku about autumn leaves.",
    "b": "In one sentence, what is a hash table?",
    "c": "List three prime numbers greater than 100.",
}
t0 = time.time()
for rid, q in prompts.items():
    text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    p.stdin.write(json.dumps({"op": "generate", "id": rid, "tokens": tok.encode(text).ids, "max_tokens": 64,
                              "temperature": 0.0, "stop": [248046, 248044]}) + "\n")
p.stdin.flush()
out = {k: [] for k in prompts}
done = {}
while len(done) < len(prompts):
    m = json.loads(p.stdout.readline())
    if "tokens" in m:
        out[m["id"]] += m["tokens"]
    elif "done" in m:
        done[m["id"]] = m
    elif "error" in m:
        print("ERROR", m)
        break
for k in prompts:
    print(f"[{k}] {done.get(k, {}).get('done')} {done.get(k, {}).get('completion_tokens')} tok, "
          f"ttft {done.get(k, {}).get('ttft_ms', 0):.0f} ms, {done.get(k, {}).get('tok_s', 0):.1f} tok/s: "
          + repr(tok.decode(out[k])))
p.stdin.write(json.dumps({"op": "quit"}) + "\n")
p.stdin.flush()
p.wait()
print(f"total {time.time() - t0:.1f} s")
