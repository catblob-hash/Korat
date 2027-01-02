#include "models/h3_vae.h"
#include "core/parallel.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <nlohmann/json.hpp>

namespace korat {

const float kH3LatMean[24] = {0.858090341091156f,   -0.9606591463088989f,  1.0661640167236328f,  -0.5090325474739075f,
                              -0.2727581858634949f, -1.3675414323806763f,  -0.2553254961967468f, -0.26907554268836975f,
                              -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
                              -0.5460608005523682f, -0.4035342037677765f,  -0.23683024942874908f, 0.25928452610969543f,
                              -0.30133944749832153f, 0.211341992020607f,   -1.1206848621368408f, 0.3581933379173279f,
                              -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f};
const float kH3LatStd[24] = {1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f,  1.7549455165863037f,
                             1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f,  1.0569885969161987f,
                             0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f,  0.946841835975647f,
                             0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
                             2.961095094680786f,  2.7694199085235596f, 3.0496184825897217f,  2.1088054180145264f,
                             3.276226282119751f,  3.1627357006073f,    2.2816812992095947f,  2.6127843856811523f};

namespace {
constexpr float EPS = 1e-5f;
constexpr int HDIM = 64;
constexpr int NSUF = 5;  // 4 register tokens + 1 zero token

// new head dim n holds old dim perm(n): pairs (d, d + A) of the official split-half RoPE -> (d, d + 32)
int vperm(int n, int A) {
  if (n < A) return n;
  if (n < 32) return 2 * A + (n - A);
  if (n < 32 + A) return A + (n - 32);
  return n;
}
}  // namespace

// diffusers' names (MiniMaxAI's folders `vae`, ostris' decoder for MiniMax-H3-Image): q, k and v on their own, the FFN's pair [value; gate]
void h3_vae_names(SafeTensors& st) {
  const std::string p = "decoder.transformer_blocks.";
  for (int i = 0; st.has(p + strf("%d.ff.net.0.proj.weight", i)); i++) {
    const std::string f = p + strf("%d.ff.net.0.proj", i);
    const int64_t F = st.info(f + ".weight").shape[0] / 2;
    st.split_rows(f + "@gate", f, F, F);
    st.split_rows(f + "@value", f, 0, F);
  }
  if (H3VideoVAE::is_x2(st))  // its rows lie [12: colour, then place in the 2 x 2][4 frames][16][16] (ComfyUI's unpatchify, then torch's pixel_shuffle)
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < 3; c++) st.split_rows(strf("decoder.proj_out@%d%d", q, c), "decoder.proj_out", (int64_t)(4 * c + q) * 1024, 1024);
}
bool H3VideoVAE::is_x2(const SafeTensors& st) { return st.has("decoder.proj_out.weight") && st.info("decoder.proj_out.weight").shape[0] == 4 * 3072; }

// ---------------- ViT decoder ----------------
void H3VitDecoder::load(std::shared_ptr<const SafeTensors> stp, const std::string& p, int axes, const StagePrec& prec,
                        size_t reserve) {
  unload();
  const SafeTensors& st = *stp;
  axes_ = axes;
  prec_ = prec;
  const int A = 8 * axes;
  const WConv f16 = prec.conv(WT::BF16);
  const bool hf = st.has(p + "proj_in.weight");
  const std::string emb = p + (hf ? "proj_in" : "x_embedder");
  emb_w = st.upload_f32(emb + ".weight");
  emb_b = st.upload_f32(emb + ".bias");
  const TInfo& ew = st.info(emb + ".weight");
  dim_ = (int)ew.shape[0];
  in_ = (int)ew.shape[1];
  heads_ = dim_ / HDIM;
  reg_ = st.upload_f32(p + "register_tokens");
  nw_ = load_vec_f32(st, p + "norm_out.weight");
  nb_ = load_vec_f32(st, p + "norm_out.bias");
  proj_.clear();
  if (st.has(p + "proj_out@00.weight"))
    for (int q = 0; q < 4; q++) proj_.push_back(load_linear_placed(st, {p + strf("proj_out@%d0", q), p + strf("proj_out@%d1", q), p + strf("proj_out@%d2", q)}, f16, true, RowPlace()));
  else proj_.push_back(load_linear(st, p + "proj_out", f16));
  ones_ = upload(std::vector<float>(HDIM, 1.f), false);
  std::vector<int> idx(3 * dim_);
  for (int r = 0; r < 3 * dim_; r++) {
    const int part = r / dim_, h = (r % dim_) / HDIM, d = r % HDIM;
    idx[r] = (hf ? part * dim_ + h * HDIM : h * 3 * HDIM + part * HDIM) + (part < 2 ? vperm(d, A) : d);
  }
  // rows of 2048 / 8192 16-bit weights are multiples of 4 KiB: padded (RowPlace::pad)
  RowPlace qkv_place = place_gather(idx), keep;
  qkv_place.pad = keep.pad = true;
  qkv_place.use = sched::WeightUse::DitQkv;
  RowPlace glu = keep;
  glu.kind = RowPlace::Swiglu;
  clip_ = !st.has(p + "transformer_blocks.0.norm1.weight") && st.has(p + "blocks.0.norm1.weight");
  const std::string stack = p + (clip_ ? "blocks." : "transformer_blocks.");
  auto name = [&](int i) { return stack + strf("%d.", i); };
  int L = 0;
  while (st.has(name(L) + "norm1.weight")) L++;
  if (L == 0) FAIL("%s: no ViT decoder blocks under %s", st.path().c_str(), p.c_str());
  blocks_.resize(L);
  {
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L; i++) {
      const std::string b = name(i);
      if (hf)
        specs.push_back({{{b + "attn.to_q", b + "attn.to_k", b + "attn.to_v"}, true, qkv_place}, {{b + "attn.to_out.0"}, true, keep}, {{b + "ff.net.0.proj@gate", b + "ff.net.0.proj@value"}, true, glu}, {{b + "ff.net.2"}, true, keep}});
      else
        specs.push_back({{{b + "attn.to_qkv"}, true, qkv_place}, {{b + "attn.to_out"}, true, keep}, {{b + "ff.w1"}, true, glu}, {{b + "ff.w2"}, true, keep}});
      lins.push_back({&blocks_[i].qkv, &blocks_[i].out, &blocks_[i].w1, &blocks_[i].w2});
    }
    sync();
    device_trim();
    datapath::UnitStack::Fit fit;
    fit.free = device_free_mem();
    fit.reserve = reserve;
    fit.what = "H3 VAE";
    const std::vector<int> streamed = datapath::UnitStack::plan(block_bytes(st, stack, L, f16), fit);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, f16, std::move(specs), std::move(lins)), streamed, true);
  }
  UploadBatch batch;  // all blocks' reads queued at once
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L; i++) {
      const std::string b = name(i);
      Block& B = blocks_[i];
      stack_.load(i);
      if (!B.qkv.bias) FAIL("%s: attn.to_qkv without bias", b.c_str());
      B.n1 = load_vec_f32(st, b + "norm1.weight");
      B.n2 = load_vec_f32(st, b + "norm2.weight");
      B.s1 = load_vec_f32(st, b + "scale1");
      B.s2 = load_vec_f32(st, b + "scale2");
    }
  }
  batch.wait();
  stack_.finish();
  ffn_ = blocks_[0].w1.N / 2;
  bytes_ = emb_w.size() + stack_.slot_bytes();
  for (const Linear& l : proj_) bytes_ += l.bytes();
  for (auto& B : blocks_) bytes_ += B.qkv.bytes() + B.out.bytes() + B.w1.bytes() + B.w2.bytes();
}

void H3VitDecoder::unload() {
  stack_.clear();
  blocks_.clear();
  emb_w.reset(); emb_b.reset(); reg_.reset(); nw_.reset(); nb_.reset(); ones_.reset();
  proj_.clear();
  bytes_ = 0;
}

H3VitDecoder::Layout H3VitDecoder::layout(int B, int N, const std::vector<float>& pos, int G) const {
  const int S = N + NSUF, A = 8 * axes_;
  Layout l;
  l.N = N;
  l.S = S;
  l.B = B;
  l.G = G;
  const int M = l.rows(B);
  // RoPE table [M][32] (cos, sin), per-query key ranges (attention within the tile)
  float inv[8];
  for (int i = 0; i < 8; i++) inv[i] = 1.f / std::pow(100.f, (float)i / 8.f);
  const float tp = 6.2831855f;
  std::vector<float> cs((size_t)M * 32 * 2);
  std::vector<int> lo(M), hi(M);
  for (int n = 0; n < S; n++)
    for (int pr = 0; pr < 32; pr++) {
      float c = 1.f, s = 0.f;
      if (pr < A && n < N) {
        const float a = (tp * pos[(size_t)n * axes_ + pr / 8]) * inv[pr % 8];
        c = std::cos(a);
        s = std::sin(a);
      }
      cs[((size_t)n * 32 + pr) * 2] = c;
      cs[((size_t)n * 32 + pr) * 2 + 1] = s;
    }
  for (int b = 0; b < B; b++) {
    const int r0 = l.row(b), r1 = b + 1 < B ? l.row(b + 1) : M;  // (rows between tiles go with the one before)
    if (b) std::copy(cs.begin(), cs.begin() + (size_t)S * 64, cs.begin() + (size_t)r0 * 64);
    // (theirs is one key: what the ring's rounding goes by is whether all 16 queries of a block see all of 32 keys, and the rows past a
    // run's end see none)
    for (int r = r0; r < r1; r++) { lo[r] = r < r0 + S ? r0 : r0 + S - 1; hi[r] = r0 + S; }
  }
  l.cs = upload(cs);
  l.lo = upload(lo);
  l.hi = upload(hi);
  return l;
}

void H3VitDecoder::run(const Layout& lay, const float* z, const int* idx, int B, float* out, int64_t step) {
  if (B > lay.B) FAIL("H3 VAE: %d tiles in a layout for %d", B, lay.B);
  const int N = lay.N, M = lay.rows(B), Dm = dim_;
  // strides of the 2048-wide rows: 4 KiB multiples collide in the caches / memory channels (RowPlace::pad)
  const int64_t old = act_ld(blocks_[0].out, WT::BF16), gld = act_ld(blocks_[0].w2, WT::BF16), qld = Dm + (device::nvidia() ? 0 : 64), xld = Dm + 32;
  // ---- token rows: [N image | 4 registers | 1 zero] per tile ----
  DBuf xin((size_t)M * in_ * 4), x((size_t)M * xld * 4);
  kern::gather_rows(z, xin.get(), idx, M, (int64_t)in_ * 4, st_main());  // (the suffix rows are overwritten below)
  kern::gemm_f32(xin.as<float>(), in_, emb_w.as<float>(), in_, emb_b.as<float>(), x.as<float>(), xld, M, Dm, in_, false,
                 st_main());
  for (int b = 0; b < B; b++) {
    float* t = x.as<float>() + ((size_t)lay.row(b) + N) * xld;
    HIP_CHECK(hipMemcpy2DAsync(t, (size_t)xld * 4, reg_.get(), (size_t)Dm * 4, (size_t)Dm * 4, 4, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemsetAsync(t + 4 * xld, 0, (size_t)Dm * 4, st_main()));
  }
  // ---- blocks ----
  QAct qa;
  const int mpad = (M + 63) / 64 * 64;  // V^T row stride (the attention reads whole 64-key tiles)
  // fp16 (the default): the GLU writes what the next GEMM reads, in fragments where both GEMMs take them
  const bool g16 = act_for(blocks_[0].w2.wt, prec_.act(blocks_[0].w2.wt)) == WT::F16;
  DBuf q((size_t)M * qld * 2), k((size_t)M * qld * 2), vt((size_t)Dm * mpad * 2), o(std::max((size_t)M * old * 2, act_in_bytes(M, Dm))),
      g(std::max((size_t)M * gld * 2, (size_t)kern::lay_bytes(kern::Layout::Frag, M, (int64_t)ffn_ * 2)));
  vt.zero();
  kern::GemmOut go;
  static const bool want_fuse = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !e || atoi(e) != 0; }();
  for (int bi = 0; bi < (int)blocks_.size(); bi++) {
    stack_.acquire(bi);
    const Block& Bk = blocks_[bi];
    quant_act(qa, x.get(), xld, M, Dm, kern::Pro::RMSNormW, Bk.n1.as<float>(), EPS, Bk.qkv, prec_.act(Bk.qkv.wt));
    const int64_t vhs = (int64_t)HDIM * mpad;
    if (want_fuse && heads_ % 4 == 0 && qkv_gemm_fuses(Bk.qkv, qa, M, {})) {
      kern::QKVEpi qe;
      qe.hd = HDIM; qe.H = heads_; qe.qw = ones_.as<float>(); qe.kw = ones_.as<float>(); qe.eps = EPS; qe.cs = lay.cs.as<float>();
      qe.q = q.as<bf16_t>(); qe.ldq = qld; qe.k = k.as<bf16_t>(); qe.ldk = qld;
      qe.vt = vt.as<bf16_t>(); qe.vt_hs = vhs; qe.vt_ds = mpad;
      linear_qkv(Bk.qkv, qa, qe);
    } else {
      DBuf qkv((size_t)M * 3 * Dm * 2), v((size_t)M * Dm * 2);
      go = kern::GemmOut();
      go.out = qkv.get(); go.ldo = 3 * Dm; go.mode = kern::OutMode::StoreBF16;
      linear(Bk.qkv, qa, go);
      kern::QKVArgs qk;
      qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * Dm; qk.M = M; qk.Hq = heads_; qk.Hk = heads_; qk.D = HDIM;
      qk.qw = ones_.as<float>(); qk.kw = ones_.as<float>(); qk.eps = EPS; qk.cs = lay.cs.as<float>(); qk.rope_half = 1;
      qk.q = q.as<bf16_t>(); qk.ldq = qld; qk.k = k.as<bf16_t>(); qk.ldk = qld; qk.v = v.as<bf16_t>(); qk.ldv = Dm;
      kern::qkv_norm_rope(qk, st_main());
      kern::transpose_bf16(v.as<bf16_t>(), M, Dm, Dm, vt.as<bf16_t>(), mpad, st_main());
    }
    kern::AttnArgs at{};
    at.q = q.as<bf16_t>(); at.q_ts = qld; at.q_hs = HDIM;
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = qld; at.a_hs = HDIM; at.lenA = M;
    at.kb = at.ka; at.vb = at.va; at.b_ts = qld; at.b_hs = HDIM; at.lenB = 0;
    at.v_trans = true; at.a_vhs = at.b_vhs = vhs; at.a_vds = at.b_vds = mpad;
    at.Mq = M; at.heads = heads_; at.heads_per_kv = 1; at.kv_heads = heads_; at.d = HDIM; at.scale = 1.f / sqrtf((float)HDIM);
    at.kv_lo = lay.lo.as<int>(); at.kv_hi = lay.hi.as<int>();
    // the output as the next GEMM reads it: the attention's own kernel writes fp16 too
    const bool a16 = act_for(Bk.out.wt, prec_.act(Bk.out.wt)) == WT::F16 && sched::dit_attn_ring(at, sched::dit_attn_cfg(at)) >= 0;
    const kern::Layout al = act_in_layout(Bk.out, prec_.act(Bk.out.wt), a16 ? WT::F16 : WT::BF16, false, nullptr, M);
    const int64_t als = al == kern::Layout::Rows ? old : Dm;
    attn_out(at, o, als, HDIM, 0, al);
    at.o_f16 = a16;
    rt::attention(at, st_main());
    quant_act(qa, o.get(), als, M, Dm, a16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, Bk.out, prec_.act(Bk.out.wt), false, al);
    go = kern::GemmOut();
    go.out = x.get(); go.ldo = xld; go.mode = kern::OutMode::ResidGateF32; go.gate = Bk.s1.as<float>();
    linear(Bk.out, qa, go);
    quant_act(qa, x.get(), xld, M, Dm, kern::Pro::RMSNormW, Bk.n2.as<float>(), EPS, Bk.w1, prec_.act(Bk.w1.wt));
    const kern::Layout gl = act_in_layout(Bk.w2, prec_.act(Bk.w2.wt), g16 ? WT::F16 : WT::BF16, false, &Bk.w1);
    const int64_t gls = gl == kern::Layout::Rows ? gld : ffn_;
    linear_glu(Bk.w1, qa, g.get(), gls, g16, kern::Glu::Silu, {}, gl);
    quant_act(qa, g.get(), gls, M, ffn_, g16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, Bk.w2, prec_.act(Bk.w2.wt), false, gl);
    go = kern::GemmOut();
    go.out = x.get(); go.ldo = xld; go.mode = kern::OutMode::ResidGateF32; go.gate = Bk.s2.as<float>();
    linear(Bk.w2, qa, go);
    stack_.release(bi);
  }
  // ---- LayerNorm + proj_out ----
  kern::layernorm(x.get(), false, xld, M, Dm, nw_.as<float>(), nb_.as<float>(), EPS, o.as<bf16_t>(), old, st_main());
  quant_act(qa, o.get(), old, M, Dm, kern::Pro::BF16, nullptr, 0.f, proj_[0], prec_.act(proj_[0].wt));
  for (size_t q = 0; q < proj_.size(); q++) {
    go = kern::GemmOut();
    go.out = out + q * step; go.ldo = proj_[q].N; go.mode = kern::OutMode::StoreF32;
    linear(proj_[q], qa, go);
  }
}

// ---------------- tiling ----------------
H3Tiles h3_split_tiles(int L, int T, int ov, int r) {
  H3Tiles t;
  if (T >= L) {
    t.start = {0};
    t.len = {L};
    return t;
  }
  int n = (L + T - 1) / T;
  while (T * n - ov * (n - 1) - L < 0) n++;
  t.ov.assign(n - 1, ov);
  int sum = 0;
  for (int o : t.ov) sum += o;
  const int rem = T * n - sum - L;
  for (int i = 0; i < rem / r; i++) t.ov[i % (n - 1)] += r;
  t.start.assign(n, 0);
  t.len.assign(n, T);
  for (int i = 0; i + 1 < n; i++) t.start[i + 1] = t.start[i] + T - t.ov[i];
  return t;
}

namespace {
// All tiles of a (ny x nx) plan through the decoder, `batch` at a time, every finished tile row handed to the stitch
// (kern::h3_frames). A tile row needs its own raw tiles and the row above: the raw outputs live in a ring of tile slots.
struct TileRun {
  const H3Tiles &ty, &tx;
  int ct, pt;  // latent frames per tile, frames per latent frame
  int G;       // H3VitDecoder::Layout
  int batch = 1, runs = 1;  // tiles a run, runs whose raw tiles are kept
  H3VitDecoder::Layout lay;
  int64_t step = 0;  // from a phase's raw tiles to the next one's
  DBuf raw, idx;

  // h, w, latent size: tile t's token n reads latent row idx[t * S + n] of z (latent frame 0 = the window's first)
  TileRun(H3VitDecoder& dec, const H3Tiles& ty_, const H3Tiles& tx_, int ct_, int pt_, int h, int w, const std::vector<float>& pos,
          int G_, int batch_)
      : ty(ty_), tx(tx_), ct(ct_), pt(pt_), G(G_), h_(h), w_(w) {
    const int N = ct * (ty.len[0] / 16) * (tx.len[0] / 16);
    fit(dec, N, pos, std::min(batch_, (int)(ty.start.size() * tx.start.size())));
  }
  // the next smaller batch: a group of G less (the same bits), then half
  int less(int b) const { return b > G ? (b - 1) / G * G : std::max(1, b / 2); }
  // a batch of b; smaller while the tables and the raw tiles do not fit
  void fit(H3VitDecoder& dec, int N, const std::vector<float>& pos, int b) {
    for (;; b = less(b)) try {
        set_batch(dec, N, pos, b);
        return;
      } catch (std::exception& e) {
        if (!is_oom(e) || b == 1) throw;
      }
  }
  void set_batch(H3VitDecoder& dec, int N, const std::vector<float>& pos, int b) {
    const int nx = (int)tx.start.size(), nt = (int)ty.start.size() * nx, th = ty.len[0] / 16, tw = tx.len[0] / 16;
    batch = b;
    runs = std::min((nt + b - 1) / b, (2 * nx + b - 1 + b - 1) / b);
    raw.reset();
    lay = dec.layout(b, N, pos, G);
    step = (int64_t)runs * lay.rows(b) * dec.out_dim();
    raw = DBuf((size_t)dec.phases() * step * 4);
    // run r's table at r * rows(b)
    std::vector<int> ix((size_t)((nt + b - 1) / b) * lay.rows(b), 0);
    for (int i = 0; i < nt; i++)
      for (int n = 0; n < N; n++)
        ix[(size_t)(i / b) * lay.rows(b) + lay.row(i % b) + n] =
            ((n / (th * tw)) * h_ + ty.start[i / nx] / 16 + (n / tw) % th) * w_ + tx.start[i % nx] / 16 + n % tw;
    idx = upload(ix);
  }
  // z: the window's latent rows; f: the frames' destination (frame ranges, H, W, prev / next, rgb)
  void run(H3VitDecoder& dec, const float* z, kern::H3Frames f) {
    const int ny = (int)ty.start.size(), nx = (int)tx.start.size(), nt = ny * nx, TH = ty.len[0], TW = tx.len[0];
    auto slot = [&](int t) { return raw.as<float>() + ((size_t)(t / batch % runs) * lay.rows(batch) + lay.row(t % batch)) * dec.out_dim(); };
    f.ct = ct; f.pt = pt; f.th = TH / 16; f.tw = TW / 16;
    int i = 0;  // next tile row to stitch
    for (int t0 = 0; t0 < nt; t0 += batch) {
      const int nb = std::min(batch, nt - t0);
      dec.run(lay, z, idx.as<int>() + (size_t)(t0 / batch) * lay.rows(batch), nb, slot(t0), step);
      for (; i < ny && (i + 1) * nx <= t0 + nb; i++)
        for (int j = 0; j < nx; j++)
          for (int q = 0; q < dec.phases(); q++) {  // (each phase a video of its own: pictures and what is kept for the next window one behind the other)
            kern::H3Frames g = f;
            const size_t px = (size_t)f.H * f.W * 3;
            g.own = slot(i * nx + j) + q * step;
            g.ey = i > 0 ? std::min(ty.ov[i - 1], TH) : 0;
            g.up = i > 0 ? slot((i - 1) * nx + j) + q * step : nullptr;
            g.ex = j > 0 ? std::min(tx.ov[j - 1], TW) : 0;
            g.left = j > 0 ? slot(i * nx + j - 1) + q * step : nullptr;
            g.y0 = ty.start[i]; g.ny = i + 1 < ny ? TH - ty.ov[i] : TH;
            g.x0 = tx.start[j]; g.nx = j + 1 < nx ? TW - tx.ov[j] : TW;
            g.rgb += q * f.nf * px;
            if (g.prev) g.prev += q * f.nov * px;
            if (g.next) g.next += q * f.nov * px;
            kern::h3_frames(g, st_main());
          }
    }
  }
  // run(), with smaller batches when the GPU has no room for this one, then with blocks moved to RAM (a window writes the
  // same frames again)
  void run_fit(H3VitDecoder& dec, const std::vector<float>& pos, const float* z, const kern::H3Frames& f) {
    for (;;) try {
        run(dec, z, f);
        return;
      } catch (std::exception& e) {
        if (!is_oom(e)) throw;
        const int was = batch;
        sync();
        if (batch == 1) {
          if (dec.weights().demote(512ull << 20) == 0) throw;
          device_trim();
        } else {
          fit(dec, lay.N, pos, less(batch));
        }
        LOGW("H3 VAE: %s; %d tiles at a time instead of %d", e.what(), batch, was);
      }
  }

 private:
  int h_, w_;
};

// de-normalise + post_quant_conv (fp32), channel-last rows: z[(t * h + y) * w + x][24]; frames past T repeat the last
std::vector<float> latent_rows(const std::vector<float>& zn, int T, int Tp, int h, int w, const float* mean, const float* std_,
                               const std::vector<float>& pw, const std::vector<float>& pb) {
  std::vector<float> z((size_t)Tp * h * w * 24);
  for (int t = 0; t < Tp; t++) {
    const int ts = std::min(t, T - 1);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float in[24];
        for (int c = 0; c < 24; c++) in[c] = zn[(((size_t)c * T + ts) * h + y) * w + x] * std_[c] + mean[c];
        float* o = z.data() + (((size_t)t * h + y) * w + x) * 24;
        for (int oc = 0; oc < 24; oc++) {
          float s = pb[oc];
          for (int c = 0; c < 24; c++) s += pw[oc * 24 + c] * in[c];
          o[oc] = s;
        }
      }
  }
  return z;
}
}  // namespace

// ---------------- MiniMax-H3-Image VAE ----------------
void H3ImageVAE::load(const std::string& path, const StagePrec& prec, size_t reserve) {
  if (loaded() && path == path_ && prec.conv() == dec_.prec().conv()) {  // same weights: only the activations change
    dec_.set_prec(prec);
    return;
  }
  unload();
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  h3_vae_names(*stp);
  const SafeTensors& st = *stp;
  if (!(st.has("decoder.x_embedder.weight") || st.has("decoder.proj_in.weight")) || !st.has("post_quant_conv.weight")) FAIL("%s is not a MiniMax-H3-Image VAE", path.c_str());
  dec_.load(stp, "decoder.", 2, prec, reserve);
  if (dec_.out_dim() != 768 || dec_.in_dim() != 24) FAIL("%s: not the 2D (image) H3 VAE decoder", path.c_str());
  pq_w_ = st.to_f32("post_quant_conv.weight");  // [24, 24, 1, 1]
  pq_b_ = st.to_f32("post_quant_conv.bias");
  Uploader::get().flush();
  sync();
  path_ = path;
  LOGI("H3 image VAE loaded from %s (%s, %.2f GiB) in %.0f ms", path.c_str(), mode_desc().c_str(), bytes() / 1073741824.0, t.ms());
}

void H3ImageVAE::unload() {
  dec_.unload();
  pq_w_.clear();
  pq_b_.clear();
  path_.clear();
}

std::vector<uint8_t> H3ImageVAE::decode(const std::vector<float>& zn, int h, int w) {
  if (!loaded()) FAIL("H3 image VAE not loaded");
  Timer tm;
  const int H = 16 * h, W = 16 * w;
  const H3Tiles ty = h3_split_tiles(H), tx = h3_split_tiles(W);
  const int th = ty.len[0] / 16, tw = tx.len[0] / 16, N = th * tw;
  const int ny = (int)ty.start.size(), nx = (int)tx.start.size(), nt = ny * nx;
  DBuf z = upload(latent_rows(zn, 1, 1, h, w, kH3LatMean, kH3LatStd, pq_w_, pq_b_));
  std::vector<float> pos((size_t)N * 2);
  for (int y = 0; y < th; y++)
    for (int x = 0; x < tw; x++) {
      pos[((size_t)y * tw + x) * 2] = 2.f * (((float)y + 0.5f) / th) - 1.f;
      pos[((size_t)y * tw + x) * 2 + 1] = 2.f * (((float)x + 0.5f) / tw) - 1.f;
    }
  const int G = std::max(1, 16384 / (N + NSUF));
  TileRun tiles(dec_, ty, tx, 1, 1, h, w, pos, G, G);  // <= ~16k tokens per batch
  DBuf d((size_t)H * W * 3);
  kern::H3Frames f;
  f.H = H; f.W = W;
  f.trunc = true;  // as the released pipeline
  f.rgb = d.as<uint8_t>();
  tiles.run_fit(dec_, pos, z.as<float>(), f);
  std::vector<uint8_t> rgb = download<uint8_t>(d.get(), d.size());
  LOGI("H3 image VAE: %dx%d decoded in %d tiles of %dx%d latents, %.0f ms", W, H, nt, th, tw, tm.ms());
  return rgb;
}

// ---------------- H3 video VAE ----------------
void H3VideoVAE::load(const std::string& path, const StagePrec& prec, size_t reserve) {
  if (loaded() && path == path_ && prec.conv() == dec_.prec().conv()) {
    dec_.set_prec(prec);
    return;
  }
  unload();
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  h3_vae_names(*stp);
  const SafeTensors& st = *stp;
  if (!(st.has("decoder.x_embedder.weight") || st.has("decoder.proj_in.weight")) || !st.has("post_quant_conv.weight")) FAIL("%s is not a MiniMax H3 VAE", path.c_str());
  dec_.load(stp, "decoder.", 3, prec, reserve);
  if (dec_.out_dim() != 3072 || dec_.in_dim() != 24) FAIL("%s: not the H3 video VAE decoder (proj_out %d)", path.c_str(), dec_.out_dim());
  if (dec_.phases() != 1 && dec_.whole_clip()) FAIL("%s: a decoder of whole clips at twice the size", path.c_str());
  pq_w_ = st.to_f32("post_quant_conv.weight");  // [24, 24, 1, 1, 1]
  pq_b_ = st.to_f32("post_quant_conv.bias");
  mean_.clear(); std_.clear();
  const auto& md = st.metadata();
  if (md.count("minimax_h3_video_vae")) {  // fp32 statistics (the tensors are fp16-rounded)
    try {
      auto j = nlohmann::json::parse(md.at("minimax_h3_video_vae"));
      mean_ = j.at("latents_mean").get<std::vector<float>>();
      std_ = j.at("latents_std").get<std::vector<float>>();
    } catch (...) {}
  }
  if (mean_.size() != 24 || std_.size() != 24) {
    if (st.has("latents_mean")) mean_ = st.to_f32("latents_mean"), std_ = st.to_f32("latents_std");
    else mean_.assign(kH3LatMean, kH3LatMean + 24), std_.assign(kH3LatStd, kH3LatStd + 24);  // (diffusers': in its config.json, these)
  }
  Uploader::get().flush();
  sync();
  path_ = path;
  LOGI("H3 video VAE loaded from %s (%s, %.2f GiB) in %.0f ms", path.c_str(), mode_desc().c_str(), bytes() / 1073741824.0, t.ms());
}

void H3VideoVAE::unload() {
  dec_.unload();
  pq_w_.clear(); pq_b_.clear(); mean_.clear(); std_.clear();
  path_.clear();
}

int H3VideoVAE::frames_for(int T) {
  int f = 0;
  for (int k = 0; k < T; k++) f += k % 5 == 0 ? 1 : 4;
  return f;
}

// four tiles a run: the raw ones that are kept, the pictures and what windows share, four times
size_t H3VideoVAE::x2_bytes(int h, int w) {
  const int nx = (int)h3_split_tiles(16 * w).start.size(), nt = (int)h3_split_tiles(16 * h).start.size() * nx;
  return 4 * ((size_t)std::min((nt + 3) / 4, (2 * nx + 6) / 4) * 4 * 1824 * 3072 * 4 + (size_t)256 * h * w * 3 * (17 + 2 * 5 * 4));
}

// four pictures n apart -> the one twice as high and wide
static void shuffled(const uint8_t* p, size_t n, int H, int W, uint8_t* o) {
  parallel_for(2 * H, 0, [&](int64_t y) {
    const uint8_t *a = p + (y & 1) * 2 * n + (y >> 1) * W * 3, *b = a + n;
    uint8_t* d = o + y * 2 * W * 3;
    for (int x = 0; x < W; x++, a += 3, b += 3, d += 6) d[0] = a[0], d[1] = a[1], d[2] = a[2], d[3] = b[0], d[4] = b[1], d[5] = b[2];
  });
}

int H3VideoVAE::decode(const std::vector<float>& zn, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame) {
  if (!loaded()) FAIL("H3 video VAE not loaded");
  Timer tm;
  const int H = 16 * h, W = 16 * w;
  if (dec_.whole_clip()) {
    const DBuf z = upload(latent_rows(zn, T, T, h, w, mean_.data(), std_.data(), pq_w_, pq_b_));
    const int n = dec_.clip(z.as<float>(), T, h, w, on_frame);
    LOGI("H3 video VAE: %d frames %dx%d from %d latents at once, %.0f ms", n, W, H, T, tm.ms());
    return n;
  }
  // ---- temporal plan (official _decode: clip 17, ratio 4 -> 7-latent windows every 5 latents) ----
  const int ntok = T + 3, pad = (5 - ntok % 5) % 5, nchunks = (ntok + pad) / 5 - 1;
  if (nchunks < 1) FAIL("H3 video VAE needs at least 7 latent frames (got %d)", T);
  const int total = frames_for(T);
  DBuf z = upload(latent_rows(zn, T, T + pad, h, w, mean_.data(), std_.data(), pq_w_, pq_b_));
  const H3Tiles ty = h3_split_tiles(H), tx = h3_split_tiles(W);
  const int th = ty.len[0] / 16, tw = tx.len[0] / 16, ntile = (int)(ty.start.size() * tx.start.size());
  const int CT = 7, N = CT * th * tw;  // 28 frames per window: 3 dropped, 17 shown, 3 dropped, 5 for the cross-fade
  std::vector<float> pos((size_t)N * 3);
  for (int t = 0; t < CT; t++)
    for (int y = 0; y < th; y++)
      for (int x = 0; x < tw; x++) {
        float* p = pos.data() + (((size_t)t * th + y) * tw + x) * 3;
        p[0] = 2.f * ((float)t + 0.5f) / CT - 1.f;
        p[1] = 2.f * ((float)y + 0.5f) / th - 1.f;
        p[2] = 2.f * ((float)x + 0.5f) / tw - 1.f;
      }
  constexpr int NF = 17, NOV = 5;
  const int ph = dec_.phases();
  const size_t fsz = (size_t)H * W * 3, wsz = NF * fsz * ph;
  std::vector<uint8_t> large(ph > 1 ? ph * fsz : 0);
  // 12 of the usual tiles a run, 1.4% faster than 4 (fewer launches, less waste at their ends, the weights read for more rows) for 0.7 GB
  const int G = std::max(1, 8192 / (N + NSUF));
  TileRun tiles(dec_, ty, tx, CT, 4, h, w, pos, G, dec_.phases() == 1 ? 3 * G : G);  // (X2: four times as much a tile)
  DBuf rgb(wsz), ovl[2];
  for (auto& o : ovl) o = DBuf((size_t)ph * NOV * fsz * 4);
  kern::H3Frames f;
  f.H = H; f.W = W;
  f.f0 = 3; f.nf = NF; f.f1 = 23; f.nov = NOV;
  f.rgb = rgb.as<uint8_t>();
  // a window's frames are copied out behind its kernels and handed on while the GPU works on the next window
  int emitted = 0;
  PinnedStage::Use host(stage_, 2 * wsz, st_main());
  struct Ev {
    hipEvent_t e = nullptr;
    Ev() { HIP_CHECK(hipEventCreate(&e)); }
    ~Ev() { if (e) (void)hipEventDestroy(e); }
  } ready[2];
  auto queue_copy = [&](int c, int n) {
    for (int q = 0; q < ph; q++) HIP_CHECK(hipMemcpyAsync(host.get() + c * wsz + q * NF * fsz, rgb.as<uint8_t>() + q * NF * fsz, n * fsz, hipMemcpyDeviceToHost, st_main()));
    HIP_CHECK(hipEventRecord(ready[c].e, st_main()));
  };
  auto emit = [&](int c, int n) {
    HIP_CHECK(hipEventSynchronize(ready[c].e));
    for (int k = 0; k < n && emitted < total; k++, emitted++) {
      const uint8_t* p = host.get() + c * wsz + k * fsz;
      if (ph > 1) shuffled(p, NF * fsz, H, W, large.data());
      on_frame(ph > 1 ? large.data() : p);
    }
  };
  for (int ci = 0; ci < nchunks; ci++) {
    f.prev = ci ? ovl[ci & 1].as<float>() : nullptr;
    f.next = ovl[(ci + 1) & 1].as<float>();
    tiles.run_fit(dec_, pos, z.as<float>() + (size_t)5 * ci * h * w * 24, f);
    queue_copy(ci & 1, NF);
    if (ci) emit((ci - 1) & 1, NF);
  }
  // the last window's overlap frames, unblended
  for (int q = 0; q < ph; q++) kern::h3_frames_u8(ovl[nchunks & 1].as<float>() + (size_t)q * NOV * fsz, NOV, H, W, rgb.as<uint8_t>() + q * NF * fsz, st_main());
  queue_copy(nchunks & 1, NOV);
  emit((nchunks - 1) & 1, NF);
  emit(nchunks & 1, NOV);
  LOGI("H3 video VAE: %d frames %dx%d from %d latents (%d windows x %d tiles), %.0f ms", emitted, up() * W, up() * H, T, nchunks, ntile, tm.ms());
  return emitted;
}

}  // namespace korat
