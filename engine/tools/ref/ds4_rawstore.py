"""Expert-contiguous raw store for the korat-ds4 data path (uncompressed fallback of the mx4v2 store).

  ds4_rawstore.py <out_dir> <layer> [<layer> ...]

experts_L{l}.raw = 384 experts x 18800640 bytes in the engine slot layout
  [w1 codes | w3 codes] [w2 codes] [w1 scales | w3 scales] [w2 scales]
(18800640 = 4590 x 4096: every expert is one aligned O_DIRECT read).
"""
import json, os, struct, sys
import numpy as np

HF = os.environ.get('DS4_HF', os.path.expanduser('~/ds41/hf'))
SH = os.environ.get('DS4_SHARDS', os.path.expanduser('~/llm/dl/ds41'))
wm = json.load(open(os.path.join(HF, 'model.safetensors.index.json')))['weight_map']
hdrs = {}


def tensor(name):
    fn = os.path.join(SH, wm[name])
    if fn not in hdrs:
        with open(fn, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            hdrs[fn] = (json.loads(f.read(n)), 8 + n, np.memmap(fn, np.uint8, 'r'))
    h, base, mm = hdrs[fn]
    a, b = h[name]['data_offsets']
    return mm[base + a:base + b]


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
order = ['w1.weight', 'w3.weight', 'w2.weight', 'w1.scale', 'w3.scale', 'w2.scale']
sizes = [2304 * 2560, 2304 * 2560, 5120 * 1152, 2304 * 160, 2304 * 160, 5120 * 72]
EB = sum(sizes)
assert EB == 18800640
for l in map(int, sys.argv[2:]):
    p = os.path.join(out, f'experts_L{l}.raw')
    with open(p + '.tmp', 'wb') as f:
        for e in range(384):
            buf = np.empty(EB, np.uint8)
            o = 0
            for part, sz in zip(order, sizes):
                t = tensor(f'layers.{l}.ffn.experts.{e}.{part}')
                assert t.size == sz, (l, e, part, t.size)
                buf[o:o + sz] = t
                o += sz
            f.write(buf.tobytes())
    os.rename(p + '.tmp', p)
    print('wrote', p, os.path.getsize(p))
