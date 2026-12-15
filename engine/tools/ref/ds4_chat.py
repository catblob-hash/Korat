"""One chat turn through korat-ds4: official prompt encoding -> engine -> detokenised answer.

  ds4_chat.py "<user message>" [--system TEXT] [--thinking] [--n 512] [--temp 1.0] [--top-p 0.95] [-- engine options]
Engine binary / weights: env DS4_ENGINE (default ~/Korat/engine/build/korat-ds4), DS4_HF, DS4_SHARDS.
"""
import argparse, json, os, subprocess, sys, tempfile
HF = os.environ.get('DS4_HF', os.path.expanduser('~/ds41/hf'))
SH = os.environ.get('DS4_SHARDS', os.path.expanduser('~/llm/dl/ds41'))
ENG = os.environ.get('DS4_ENGINE', os.path.expanduser('~/Korat/engine/build/korat-ds4'))
sys.path.insert(0, os.path.join(HF, 'encoding'))
argv = sys.argv[1:]
extra = []
if '--' in argv:
    i = argv.index('--'); extra = argv[i + 1:]; argv = argv[:i]
ap = argparse.ArgumentParser()
ap.add_argument('user'); ap.add_argument('--system', default=''); ap.add_argument('--thinking', action='store_true')
ap.add_argument('--n', type=int, default=512); ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--top-p', type=float, default=0.95); ap.add_argument('--seed', type=int, default=1234)
a = ap.parse_args(argv)
from encoding import encode_messages
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(HF)
msgs = ([{'role': 'system', 'content': a.system}] if a.system else []) + [{'role': 'user', 'content': a.user}]
prompt = encode_messages(msgs, thinking_mode='thinking' if a.thinking else 'chat')
if isinstance(prompt, tuple): prompt = prompt[0]
ids = tok.encode(prompt, add_special_tokens=False)
with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
    json.dump(ids, f); path = f.name
cmd = [ENG, *extra, '--temp', str(a.temp), '--top-p', str(a.top_p), '--seed', str(a.seed), HF, SH, 'gen', path, str(a.n)]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
out = []
for line in p.stdout:
    out.append(int(line))
    text = tok.decode(out, skip_special_tokens=False)
    sys.stdout.write('\r' + text[-160:].replace('\n', ' '))
    sys.stdout.flush()
p.wait()
print('\n---\n' + tok.decode(out, skip_special_tokens=False))
