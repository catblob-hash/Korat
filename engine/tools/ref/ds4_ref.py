"""DeepSeek-V4.1-Flash torch reference, streamed layer by layer from the raw Hugging Face shards.

Same math as the official inference/model.py + kernel.py (2026-10-16 revision): the tilelang kernels are replaced by
torch code with the same numerics where it matters (power-of-two activation scales, FP8/FP4 fake quantisation, bf16
rounding points, bf16 indexer scores). FP8 / FP4 GEMMs run as exact dequantised operands with fp32 accumulation over
the whole K (the official kernel promotes every 32 K: only the fp32 summation order differs). sparse_attn is the
official kernel's online softmax over 64-slot blocks of the index list (running sum of fp32 P, PV with bf16 P), and the
index list has the official layout: prompt rows as in the prefill call, rows from --split on as decode steps (window =
the ring oldest first, filled slots at the end, compressed from slot 128). DS4_PERTURB=1 changes fp32 summation orders
(GEMM K halves, attention score halves, mHC mixes / pre / post sums, RMSNorm mean square) for a noise-floor run.

Text only (no vision tower), batch 1, one prefill over the whole sequence (decode is the same math).

  ds4_ref.py export-engram <out.json>                 hash tables for the engine (token map, multipliers, primes)
  ds4_ref.py run <ids.json> <out_dir> [--layers N] [--no-engram] [--logits all|last|none] [--dump-layers 0,1,..]
             [--trace]                                 routing trace -> out_dir/route.npy [layers, T, 6] int16
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HF = os.environ.get('DS4_HF', os.path.expanduser('~/ds41/hf'))
SHARDS = os.environ.get('DS4_SHARDS', os.path.expanduser('~/llm/dl/ds41'))
dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

A = json.load(open(os.path.join(HF, 'inference/config.json')))
if os.environ.get('DS4_CAND_BLOCKS'):  # testing: exercise candidate filtering on short contexts
    A['candidate_topk_blocks'] = int(os.environ['DS4_CAND_BLOCKS'])
if os.environ.get('DS4_INDEX_TOPK'):  # testing: with DS4_CAND_BLOCKS * block size >= it (no -inf picks by topk)
    A['index_topk'] = int(os.environ['DS4_INDEX_TOPK'])
PERTURB = os.environ.get('DS4_PERTURB') == '1'
SPLIT = None  # rows >= SPLIT were decode steps (official index layout of a decode call); set by run()
DIM, NL, NH, HD, RD = A['dim'], A['n_layers'], A['n_heads'], A['head_dim'], A['rope_head_dim']
WIN, EPS, HC = A['window_size'], A['norm_eps'], A['hc_mult']
FP4_TAB = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])


# ---------------------------------------------------------------------------------------------- checkpoint access
class Ckpt:
    def __init__(self):
        self.map = json.load(open(os.path.join(HF, 'model.safetensors.index.json')))['weight_map']
        self.files = {}

    def f(self, name):
        fn = self.map[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(SHARDS, fn), framework='pt', device='cpu')
        return self.files[fn]

    def has(self, name):
        return name in self.map

    def get(self, name, device=dev):
        path = os.path.join(SHARDS, self.map[name])
        if os.path.getsize(path) > (40 << 30):  # the ~100 GB engram shards: mapping them whole fails, read the range
            with open(path, 'rb') as fh:
                n = int.from_bytes(fh.read(8), 'little')
                hdr = json.loads(fh.read(n))
            t = hdr[name]
            a, b = t['data_offsets']
            raw = np.memmap(path, dtype=np.uint8, mode='r', offset=8 + n + a, shape=(b - a,))
            dt = {'BF16': torch.bfloat16, 'F32': torch.float32, 'F8_E4M3': torch.float8_e4m3fn,
                  'F8_E8M0': torch.float8_e8m0fnu, 'I8': torch.int8}[t['dtype']]
            return torch.from_numpy(np.array(raw)).view(dt).reshape(t['shape']).to(device)
        return self.f(name).get_tensor(name).to(device)

    def path(self, name):
        return os.path.join(SHARDS, self.map[name])


CK = Ckpt()


def e8m0(s):  # float8_e8m0fnu / uint8 -> fp32 power of two
    return torch.exp2(s.view(torch.uint8).float() - 127.)


def deq_fp8(w, s):  # [N, K] e4m3, scale [ceil(N/32), K/32] e8m0 -> fp32
    N, K = w.shape
    sc = e8m0(s).repeat_interleave(32, 0)[:N].repeat_interleave(32, 1)[:, :K]
    return w.float() * sc


def deq_fp4(w, s):  # [N, K/2] int8 (low nibble = even k), scale [N, K/32] e8m0 -> fp32
    u = w.view(torch.uint8)
    t = FP4_TAB.to(u.device)
    v = torch.stack([t[(u & 15).long()], t[(u >> 4).long()]], -1).flatten(1)
    return v * e8m0(s).repeat_interleave(32, 1)


def load_linear(prefix):
    """-> ('fp8'|'fp4'|'bf16'|'f32', dequantised fp32 weight [N, K] or bf16 weight)"""
    w = CK.get(prefix + '.weight')
    sn = prefix + '.scale'
    if CK.has(sn):
        s = CK.get(sn)
        if w.dtype == torch.int8:
            return ('q', deq_fp4(w, s))
        return ('q', deq_fp8(w, s))
    return ('bf16' if w.dtype == torch.bfloat16 else 'f32', w)


# ---------------------------------------------------------------------------------------------- kernels (torch)
def pow2_ceil_scale(amax_times_inv):
    """kernel.py fast_round_scale: 2^ceil(log2(x)) from the fp32 bits (x > 0, normal)"""
    b = amax_times_inv.float().contiguous().view(torch.int32)
    e = ((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) != 0).int()
    return torch.exp2(e.float())


def act_quant(x, block=32):
    """official act_quant(round_scale, ue8m0): returns (fp8-representable values as fp32, scale fp32 per block)"""
    sh = x.shape
    xf = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = xf.abs().amax(-1).clamp_min(1e-4)
    s = pow2_ceil_scale(amax * (1.0 / 448.0))
    q = (xf / s[..., None]).clamp(-448., 448.).to(torch.float8_e4m3fn).float()
    return q.reshape(sh), s


def act_quant_inplace(x, block=32):  # fused quant + dequant back to x's dtype (bf16)
    q, s = act_quant(x, block)
    sh = x.shape
    return (q.reshape(*sh[:-1], sh[-1] // block, block) * s[..., None]).reshape(sh).to(x.dtype)


def round_e2m1(v):
    """round fp32 (already clamped to [-6, 6]) to the nearest E2M1 value, ties to even mantissa"""
    a = v.abs()
    # grid 0 .5 1 1.5 2 3 4 6 ; midpoints .25 .75 1.25 1.75 2.5 3.5 5 ; ties -> even code (0, 1, 2(=1.0), 4(=2.0), 6(=4.0))
    r = torch.zeros_like(a)
    r = torch.where(a > 0.25, 0.5, r)
    r = torch.where(a >= 0.75, 1.0, r)
    r = torch.where(a > 1.25, 1.5, r)
    r = torch.where(a >= 1.75, 2.0, r)
    r = torch.where(a > 2.5, 3.0, r)
    r = torch.where(a >= 3.5, 4.0, r)
    r = torch.where(a > 5.0, 6.0, r)
    return torch.copysign(r, v)


def fp4_act_quant_inplace(x, block, e4m3_scale=False):
    sh = x.shape
    xf = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = xf.abs().amax(-1)
    if e4m3_scale:
        amax = amax.clamp_min(6 * 2.0 ** -9)
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6 * 2.0 ** -126)
        s = pow2_ceil_scale(amax * (1.0 / 6.0))
    q = round_e2m1((xf / s[..., None]).clamp(-6., 6.))
    return (q * s[..., None]).reshape(sh).to(x.dtype)


def linear(x, W):
    """official linear(): quantised weights take an fp8 act_quant'd activation; output bf16"""
    kind, w = W
    if kind == 'q':
        q, s = act_quant(x)
        xd = (q.reshape(*x.shape[:-1], -1, 32) * s[..., None]).reshape(x.shape)
        if PERTURB:  # another valid fp32 summation order (noise-floor calibration)
            h = xd.shape[-1] // 2
            return (xd[..., :h] @ w[:, :h].t() + xd[..., h:] @ w[:, h:].t()).to(torch.bfloat16)
        return (xd @ w.t()).to(torch.bfloat16)
    if kind == 'bf16':
        return F.linear(x.to(torch.bfloat16), w)
    return F.linear(x.float(), w.float())


def rms(x, w):
    xf = x.float()
    if PERTURB:  # mean square in two halves
        h = xf.shape[-1] // 2
        ms = (xf[..., :h].square().sum(-1, keepdim=True) + xf[..., h:].square().sum(-1, keepdim=True)) / xf.shape[-1]
        return (w.float() * (xf * torch.rsqrt(ms + EPS))).to(x.dtype)
    return (w.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS))).to(x.dtype)


def freqs_cis(seqlen, original_seq_len, base):
    dim = RD
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corr(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr(A['beta_fast'])), 0)
        high = min(math.ceil(corr(A['beta_slow'])), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / A['rope_factor'] * (1 - smooth) + freqs * smooth
    f = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(f), f).to(dev)


def rope(x, fc, inverse=False):
    """rotate the last RD dims of x ([s, d] or [s, h, d]) in place semantics: returns new tensor"""
    y = x.clone()
    t = torch.view_as_complex(x[..., -RD:].float().unflatten(-1, (-1, 2)).contiguous())
    if inverse:
        fc = fc.conj()
    if t.ndim == 3:
        fc = fc[:, None, :]
    y[..., -RD:] = torch.view_as_real(t * fc).flatten(-2).to(x.dtype)
    return y


def sparse_attn(q, kv, sink, idx, scale, chunk=128, blk=64):
    """q [s, h, d] bf16, kv [n, d] bf16, idx [s, k] int (-1 = empty slot) -> [s, h, d] bf16. kernel.py sparse_attn:
    online softmax over blocks of `blk` index slots, running max from -1e30, sum of fp32 P, PV with bf16 P."""
    s = q.shape[0]
    out = torch.empty_like(q)
    for a in range(0, s, chunk):
        b = min(s, a + chunk)
        ii = idx[a:b].long()
        valid = ii >= 0
        g = kv[ii.clamp_min(0)].float()  # [c, k, d]
        qf = q[a:b].float()
        if PERTURB:  # another fp32 summation order of the scores
            hd = qf.shape[-1] // 2
            sc = (torch.einsum('chd,ckd->chk', qf[..., :hd], g[..., :hd]) +
                  torch.einsum('chd,ckd->chk', qf[..., hd:], g[..., hd:])) * scale
        else:
            sc = torch.einsum('chd,ckd->chk', qf, g) * scale
        sc = sc.masked_fill(~valid[:, None, :], float('-inf'))
        m = torch.full(sc.shape[:2], -1e30, device=sc.device)
        l = torch.zeros(sc.shape[:2], device=sc.device)
        o = torch.zeros(qf.shape, device=sc.device)
        for c0 in range(0, sc.shape[-1], blk):
            sb = sc[..., c0:c0 + blk]
            mn = torch.maximum(m, sb.amax(-1))
            p = torch.exp(sb - mn[..., None])
            al = torch.exp(m - mn)
            l = l * al + p.sum(-1)
            o = o * al[..., None] + torch.einsum('chk,ckd->chd', p.to(torch.bfloat16).float(), g[:, c0:c0 + blk])
            m = mn
        l = l + torch.exp(sink[None, :] - m)
        out[a:b] = (o / l[..., None]).to(torch.bfloat16)
    return out


def attn_index_layout(T, widx_cols, comp):
    """official index lists: rows < SPLIT as in the prompt's prefill call (window slots 0..min(SPLIT, WIN)-1, compressed
    after them), rows >= SPLIT as decode steps (WIN window slots, the filled ones last, compressed after them).
    widx_cols: unused (kept for clarity); comp [T, k] compressed indices (-1 = none) or None."""
    sp = T if SPLIT is None else min(SPLIT, T)
    wp = min(sp, WIN)
    kc = 0 if comp is None else comp.shape[1]
    t = torch.arange(T, device=dev)
    idx = torch.full((T, WIN + kc), -1, dtype=torch.int32, device=dev)
    # prefill rows: slot j -> position max(0, t - WIN + 1) + j, empty after t
    pw = (t[:sp, None] - WIN + 1).clamp_min(0) + torch.arange(wp, device=dev)[None, :]
    idx[:sp, :wp] = torch.where(pw > t[:sp, None], -1, pw).int()
    # decode rows: slot j -> position t - WIN + 1 + j, empty before 0
    if sp < T:
        dw = t[sp:, None] - WIN + 1 + torch.arange(WIN, device=dev)[None, :]
        idx[sp:, :WIN] = torch.where(dw < 0, -1, dw).int()
    if kc:
        idx[:sp, wp:wp + kc] = comp[:sp]
        idx[sp:, WIN:WIN + kc] = comp[sp:]
    return idx


def sinkhorn(mixes, scale, base):
    """kernel.py hc_split_sinkhorn: mixes [s, 24] fp32 -> pre [s,4], post [s,4], comb [s,4(j),4(k)]"""
    hc, eps = HC, A['hc_eps']
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(-1, hc, hc)
    c = torch.softmax(c, -1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(A['hc_sinkhorn_iters'] - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c


# ---------------------------------------------------------------------------------------------- engram
def engram_state():
    sys.path.insert(0, os.path.join(HF, 'inference'))
    import types
    sys.modules.setdefault('image_processor', types.ModuleType('image_processor'))
    from engram import EngramLayout, NgramHashState
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF)

    class Args:
        pass
    a = Args()
    for k, v in A.items():
        setattr(a, k, v)
    a.max_batch_size, a.max_seq_len = 1, 1 << 17
    lay = EngramLayout.from_args(a)
    st = NgramHashState(a, lay, tok)
    return lay, st, tok


def export_engram(out):
    lay, st, tok = engram_state()
    d = dict(layer_ids=list(lay.layer_ids), max_ngram=lay.max_ngram_size, n_heads=lay.n_heads, head_dim=lay.head_dim,
             num_embeddings=list(lay.num_embeddings), pad_id=int(st.pad_id), token_map=st.token_map.tolist(),
             multipliers=st.multipliers.tolist(), primes=st.primes.tolist(), offsets=st.offsets.tolist(),
             compressed_vocab=int(A['engram_compressed_vocab_size']), tokenizer_len=len(tok))
    json.dump(d, open(out, 'w'))
    print('engram tables ->', out, 'token_map', len(d['token_map']), 'pad', d['pad_id'])


class EngramTable:
    """rows of the fp8 table + e8m0 scales, read with numpy from the mapped shard"""
    def __init__(self, layer):
        p = f'layers.{layer}.engram.embed'
        fw, fs = CK.path(p + '.weight'), CK.path(p + '.scale')
        self.w = self._mm(fw, p + '.weight')
        self.s = self._mm(fs, p + '.scale')

    @staticmethod
    def _mm(path, name):
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            hdr = json.loads(f.read(n))
        t = hdr[name]
        a, b = t['data_offsets']
        return np.memmap(path, dtype=np.uint8, mode='r', offset=8 + n + a, shape=tuple(t['shape']))

    def rows(self, idx):  # idx [s, 24] int64 -> [s, 24, 256] bf16
        flat = idx.reshape(-1).cpu().numpy()
        order = np.argsort(flat)
        w = np.empty((flat.size, self.w.shape[1]), np.uint8)
        s = np.empty((flat.size, self.s.shape[1]), np.uint8)
        w[order] = self.w[flat[order]]
        s[order] = self.s[flat[order]]
        wt = torch.from_numpy(w).to(dev).view(torch.float8_e4m3fn).float()
        st = e8m0(torch.from_numpy(s).to(dev))
        v = (wt.view(-1, self.s.shape[1], 32) * st[..., None]).view(wt.shape)
        return v.to(torch.bfloat16).view(*idx.shape, -1)


def engram_forward(layer, h, ids_rows):
    """h [s, 4, D] bf16, ids_rows [s, 24] -> h"""
    p = f'layers.{layer}.engram'
    emb = EngramTable(layer).rows(ids_rows).flatten(-2)          # [s, 6144] bf16
    kv = linear(emb, load_linear(p + '.wkv'))                    # [s, 25600] bf16
    key, value = kv.split([HC * DIM, DIM], -1)
    key = key.float().unflatten(-1, (HC, DIM))
    w = CK.get(p + '.q_weight').float() * CK.get(p + '.k_weight').float()
    hf = h.float()
    r = torch.rsqrt(hf.square().mean(-1) + EPS) * torch.rsqrt(key.square().mean(-1) + EPS)
    dot = (hf * w * key).sum(-1) * r * DIM ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (hf + gate[..., None] * value.float()[:, None, :]).to(h.dtype)


# ---------------------------------------------------------------------------------------------- shared attention state
class Shared:
    compress_kv = None
    index_k = None
    topk = None
    candidates = None


def select_candidate_blocks(logits, compress_lens, topk_blocks, bs):
    width = logits.size(-1)
    sc = F.pad(logits, (0, -width % bs), value=float('-inf'))
    sc = sc.unflatten(-1, (-1, bs)).amax(-1)
    nb = sc.size(-1)
    last = (compress_lens - 1) // bs
    sc = sc.masked_fill(torch.arange(nb, device=logits.device) == last, float('inf'))
    top = sc.topk(min(topk_blocks, nb), dim=-1)
    keep = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, top.indices, top.values > float('-inf'))
    return keep.repeat_interleave(bs, -1)[..., :width]


def attention(l, x, fc, S, T, stats):
    """x [T, D] bf16 (attn-normed) -> [T, D] bf16"""
    p = f'layers.{l}.attn'
    ratio = A['compress_ratios'][l]
    qr = rms(linear(x, load_linear(p + '.wq_a')), CK.get(p + '.q_norm.weight'))
    q = linear(qr, load_linear(p + '.wq_b')).unflatten(-1, (NH, HD))
    q = rope(q, fc)
    kv = rms(linear(x, load_linear(p + '.wkv')), CK.get(p + '.kv_norm.weight'))
    kv = act_quant_inplace(rope(kv, fc))
    kvall, idx = kv, attn_index_layout(T, None, None)
    if ratio:
        clen = T // ratio
        latent = None
        if l in A['kv_source_layers']:
            if ratio == 1:
                latent = rms(linear(x, load_linear(p + '.compressor.wkv')), CK.get(p + '.compressor.norm.weight'))
            else:
                xf = x.float()
                wkv = CK.get(p + '.compressor.wkv.weight').float()
                wg = CK.get(p + '.compressor.wgate.weight').float()
                ck, cs = F.linear(xf, wkv), F.linear(xf, wg)
                cut = T - T % ratio
                ck = ck[:cut].unflatten(0, (-1, ratio))
                cs = cs[:cut].unflatten(0, (-1, ratio))
                pooled = (ck * cs.softmax(dim=1)).sum(1)
                latent = rms(pooled.to(torch.bfloat16), CK.get(p + '.compressor.norm.weight'))
        # indexer (before the latent is roped / quantised)
        if l in A['index_source_layers'] and clen > 0:
            ip = p + '.indexer'
            if l in A['kv_source_layers']:
                k = rms(linear(latent, load_linear(ip + '.wk')), CK.get(ip + '.k_norm.weight'))
                k = rope(k, fc[:T - T % ratio:ratio])
                S.index_k = fp4_act_quant_inplace(k, 32)
            iq = linear(qr, load_linear(ip + '.wq_b')).unflatten(-1, (A['index_n_heads'], A['index_head_dim']))
            iq = fp4_act_quant_inplace(rope(iq, fc), 32)
            wts = linear(x, load_linear(ip + '.weights_proj')) * (A['index_head_dim'] ** -0.5 * A['index_n_heads'] ** -0.5)
            ik = S.index_k[:clen]
            clens = (torch.arange(1, T + 1, device=dev) // ratio)[:, None]
            topk = min(A['index_topk'], clen)
            out = torch.empty(T, topk, dtype=torch.int32, device=dev)
            for a in range(0, T, 256):
                b = min(T, a + 256)
                scr = torch.einsum('shd,td->sht', iq[a:b], ik)                       # bf16 (as the reference)
                scr = (scr.relu_() * wts[a:b, :, None]).sum(1)                       # bf16
                scr = scr.masked_fill(torch.arange(clen, device=dev)[None, :] >= clens[a:b], float('-inf'))
                if l == A['candidate_source_layer']:
                    cand = select_candidate_blocks(scr, clens[a:b], A['candidate_topk_blocks'], A['candidate_block_size'])
                    if a == 0:
                        S.candidates = torch.empty(T, clen, dtype=torch.bool, device=dev)
                    S.candidates[a:b] = cand
                elif A['candidate_source_layer'] >= 0 and l > A['candidate_source_layer']:
                    scr = scr.masked_fill(~S.candidates[a:b, :clen], float('-inf'))
                ii = scr.topk(topk, dim=-1, sorted=False).indices.sort(-1).values
                out[a:b] = torch.where(ii < clens[a:b], ii + T, -1).int()
            S.topk = out
        if latent is not None:
            latent = rope(latent, fc[:T - T % ratio:ratio])
            S.compress_kv = fp4_act_quant_inplace(latent, 16, e4m3_scale=True)
        kvall = torch.cat([kv, S.compress_kv[:clen]], 0)
        if clen:
            idx = attn_index_layout(T, None, S.topk)
        stats['topk_rows'] = idx.shape[1]
    sink = CK.get(p + '.attn_sink').float()
    o = sparse_attn(q, kvall, sink, idx, HD ** -0.5)
    o = rope(o, fc, inverse=True)
    o = act_quant_inplace(o.view(T, A['o_groups'], -1))
    woa = load_linear(p + '.wo_a')[1]
    woa = woa.to(torch.bfloat16).view(A['o_groups'], A['o_lora_rank'], -1)
    o = torch.einsum('sgd,grd->sgr', o, woa)
    return linear(o.flatten(1), load_linear(p + '.wo_b'))


def moe(l, x, route_out):
    """x [T, D] bf16 (ffn-normed) -> [T, D] bf16"""
    p = f'layers.{l}.ffn'
    gw = CK.get(p + '.gate.weight').float()
    bias = CK.get(p + '.gate.bias').float()
    sc = F.softplus(F.linear(x.float(), gw)).sqrt()
    idx = (sc + bias).topk(A['n_activated_experts'], -1)[1]
    w = sc.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * A['route_scale']
    if route_out is not None:
        route_out.append((idx.cpu().numpy().astype(np.int16), w.cpu().numpy().astype(np.float32)))
    y = torch.zeros(x.shape, dtype=torch.float32, device=dev)
    lim = A['swiglu_limit']

    def expert(pre, xs, wt):
        g = linear(xs, load_linear(pre + '.w1')).float()
        u = linear(xs, load_linear(pre + '.w3')).float()
        u = u.clamp(-lim, lim)
        g = g.clamp(max=lim)
        h = F.silu(g) * u
        if wt is not None:
            h = wt * h
        return linear(h.to(torch.bfloat16), load_linear(pre + '.w2'))

    for e in torch.unique(idx).tolist():
        rows, k = torch.where(idx == e)
        y[rows] += expert(f'{p}.experts.{e}', x[rows], w[rows, k, None]).float()
    y += expert(p + '.shared_experts', x, None).float()
    return y.to(x.dtype)


def hc_mixes(x, l, which):
    p = f'layers.{l}.hc_{which}'
    xf = x.flatten(1).float()
    r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)
    w = CK.get(p + '_fn').float()
    if PERTURB:  # another valid fp32 summation order of the 24 mixes (and of the mean square)
        h = xf.shape[-1] // 2
        r = torch.rsqrt((xf[:, :h].square().sum(-1, keepdim=True) + xf[:, h:].square().sum(-1, keepdim=True)) / xf.shape[-1] + EPS)
        mixes = (F.linear(xf[:, :h], w[:, :h]) + F.linear(xf[:, h:], w[:, h:])) * r
    else:
        mixes = F.linear(xf, w) * r
    return sinkhorn(mixes, CK.get(p + '_scale').float(), CK.get(p + '_base').float())


def hc_pre(x, pre):
    t = pre[..., None] * x.float()
    if PERTURB:  # the 4 streams summed in reverse order
        return (((t[:, 3] + t[:, 2]) + t[:, 1]) + t[:, 0]).to(x.dtype)
    return t.sum(1).to(x.dtype)


def hc_post(y, res, post, comb):
    t = comb[..., None] * res.float()[:, :, None, :]
    s = (((t[:, 3] + t[:, 2]) + t[:, 1]) + t[:, 0]) if PERTURB else t.sum(1)
    return (post[..., None] * y.float()[:, None, :] + s).to(y.dtype)


SUB = []


def block(l, h, pre_mix, fc, S, T, route_out, stats):
    res = h
    apre, apost, acomb = hc_mixes(h, l, 'attn')
    x = rms(hc_pre(h, pre_mix), CK.get(f'layers.{l}.attn_norm.weight'))
    SUB.append(('ain', l, x))
    x = attention(l, x, fc, S, T, stats)
    SUB.append(('aout', l, x))
    h = hc_post(x, res, apost, acomb)
    res = h
    fpre, fpost, fcomb = hc_mixes(h, l, 'ffn')
    x = rms(hc_pre(h, apre), CK.get(f'layers.{l}.ffn_norm.weight'))
    SUB.append(('fin', l, x))
    x = moe(l, x, route_out)
    SUB.append(('fout', l, x))
    h = hc_post(x, res, fpost, fcomb)
    return h, fpre


def run(args):
    global SPLIT
    SPLIT = args.split or None
    ids = json.load(open(args.ids))
    if isinstance(ids, dict):
        ids = ids['ids']
    T = len(ids)
    os.makedirs(args.out, exist_ok=True)
    f0 = args.first_layer
    nl = args.layers or (NL - f0)
    tok = torch.tensor(ids, device=dev)
    hashes = None
    if not args.no_engram:
        lay, st, _ = engram_state()
        st = st.to(dev)
        hashes = st(tok[None], 0)[0]  # [T, n_engram_layers, 24]
        np.save(os.path.join(args.out, 'engram_hash.npy'), hashes.cpu().numpy())
    emb = CK.get('embed.weight', 'cpu')
    h = emb[tok.cpu()].to(dev)[:, None, :].repeat(1, HC, 1)
    del emb
    pre_mix = torch.zeros(T, HC, device=dev)
    pre_mix[:, 0] = 1
    S = Shared()
    fcs = {}
    route = []
    dump = set(int(v) for v in args.dump_layers.split(',')) if args.dump_layers else set()
    t0 = time.time()
    if f0:
        h = torch.from_numpy(np.fromfile(args.input + '.h.f32', np.float32).reshape(T, HC, DIM)).to(dev).to(torch.bfloat16)
        pre_mix = torch.from_numpy(np.fromfile(args.input + '.pre.f32', np.float32).reshape(T, HC)).to(dev)
    for l in range(f0, f0 + nl):
        ratio = A['compress_ratios'][l]
        key = (ratio > 0)
        if key not in fcs:
            fcs[key] = freqs_cis(max(T, 1), A['original_seq_len'] if ratio else 0,
                                 A['compress_rope_theta'] if ratio else A['rope_theta'])
        if l in A['engram_layer_ids'] and hashes is not None:
            h = engram_forward(l, h, hashes[:, A['engram_layer_ids'].index(l)])
        stats = {}
        h, pre_mix = block(l, h, pre_mix, fcs[key], S, T, route if args.trace or dump else None, stats)
        if l in dump:
            np.save(os.path.join(args.out, f'h{l}.npy'), h.float().cpu().numpy())
            for nm, ll, v in SUB:
                np.save(os.path.join(args.out, f'{nm}{ll}.npy'), v.float().cpu().numpy())
            np.save(os.path.join(args.out, f'pre{l}.npy'), pre_mix.float().cpu().numpy())
        SUB.clear()
        # drop this layer's shard handles: safetensors 0.8 keeps ~2.8 GB of anonymous memory per open 7.4 GB layer
        # shard, which OOM-killed the full 40-layer run at layer 8 (29 GB box)
        CK.files.clear()
        print(f'layer {l} done {time.time() - t0:.1f}s  |h| {h.float().abs().mean().item():.4f} {stats}', flush=True)
        torch.cuda.empty_cache()
    if route:
        np.save(os.path.join(args.out, 'route.npy'), np.stack([r[0] for r in route]))
        np.save(os.path.join(args.out, 'route_w.npy'), np.stack([r[1] for r in route]))
    if nl == NL and args.logits != 'none':
        x = hc_pre(h, pre_mix)
        x = rms(x, CK.get('norm.weight'))
        if args.logits == 'last':
            x = x[-1:]
        head = CK.get('head.weight').float()
        logits = torch.cat([F.linear(x[a:a + 64].float(), head) for a in range(0, x.shape[0], 64)])
        np.save(os.path.join(args.out, 'logits.npy'), logits.cpu().numpy())
        top = logits.argmax(-1).tolist()
        print('argmax next tokens:', top[-8:])
    print('done', time.time() - t0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd')
    e = sp.add_parser('export-engram'); e.add_argument('out')
    r = sp.add_parser('run'); r.add_argument('ids'); r.add_argument('out')
    r.add_argument('--layers', type=int, default=0); r.add_argument('--no-engram', action='store_true')
    r.add_argument('--logits', default='all'); r.add_argument('--dump-layers', default='')
    r.add_argument('--trace', action='store_true')
    r.add_argument('--first-layer', type=int, default=0); r.add_argument('--input', default='')
    r.add_argument('--split', type=int, default=0)  # rows from here on use the decode-step attention layout
    a = ap.parse_args()
    with torch.inference_mode():
        if a.cmd == 'export-engram':
            export_engram(a.out)
        else:
            run(a)
