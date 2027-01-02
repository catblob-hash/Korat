
// NonCausalViT3DDecoder): no tiles that overlap and no window of frames twice, which with the fewer layers is some four times faster.
//
// Rows: the clip's tokens (t, y, x), then 5 global ones (4 registers and a zero) for every block of 5 latent frames. Attention is local: windows of 16 x 16 tokens and 5 frames, in every other
// layer shifted by (8, 8) and 2 frames; a window's keys are its own tokens and the global rows of the blocks it touches. A block's global rows see all of that block. A layer goes window by
// window: their rows are gathered from the clip's, the global ones behind each window's tokens, so the attention is that of the tiles of the other decoder (a contiguous range of keys a query);
// the keys and values of a block are kept until its global rows have been through. Positions are those in the window, from -1 to 1; the global rows have none.
#include <algorithm>
#include <cmath>
#include "models/h3_vae.h"
#include "runtime/ops.h"

namespace korat {

namespace {
constexpr float EPS = 1e-5f;
constexpr int HDIM = 64, S = 5, WIN = 16, TB = 5, CAP = 16384, FFN = 8192;  // CAP: rows of windows at a time

struct Span { int a, b; };
// The windows along a side of n: `size` long, but the first ends `early` sooner and the last where the side does
std::vector<Span> windows(int n, int size, int early) {
  std::vector<Span> v;
  int a = 0;
  for (int b = size - early; b < n; a = b, b += size) v.push_back({a, b});
  v.push_back({a, n});
  return v;
}

// how one kind of layer (shifted or not) goes over the clip
struct Way {
  struct Run { int at, M, span, off; };     // rows [at, at + M) of the tables; its keys and values lie at `off` of its span's
  std::vector<Run> runs;
  std::vector<int> ends;                    // block b's global rows can go once span ends[b] has been through
  int cap = 0;                              // rows of the largest span
  DBuf idx, put, cs, lo, hi;                // the clip's row a row reads, the one it writes (or a row nobody reads), RoPE, its keys within the run
  std::vector<DBuf> keys;                   // a block: where its tokens' keys and its global rows' lie among those of two spans
  std::vector<std::vector<int>> first;      // ... the global rows' own places (for their queries), in the same count
};
}  // namespace

size_t H3VitDecoder::clip_bytes(int T, int h, int w) {
  const size_t D = 2048, HW = (size_t)h * w, block = TB * HW * 21 / 20 + 64;  // (windows start on multiples of 32 rows)
  return (T * HW + T + 8) * (D + 32) * 4 + 4 * block * (D + 64) * 2 + 3 * block * D * 2 + (size_t)CAP * (3 * D + 2 * 8192 + 4 * 3072) * 2 + (size_t)17 * HW * 768 + (256ull << 20);
}

int H3VitDecoder::clip(const float* z, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame) {
  const int HW = h * w, nb = (T + TB - 1) / TB, tok = T * HW, all = tok + nb * S, trash = all, Dm = dim_, A = 24;
  const int64_t old = act_ld(blocks_[0].out, WT::BF16), gld = act_ld(blocks_[0].w2, WT::BF16), qld = Dm + (device::nvidia() ? 0 : 64), xld = Dm + 32;
  // ---- the two ways over the clip ----
  float inv[8];
  for (int i = 0; i < 8; i++) inv[i] = 1.f / std::pow(100.f, (float)i / 8.f);
  Way way[2];
  for (int k = 0; k < 2; k++) {
    Way& W = way[k];
    const int s = k ? WIN / 2 : 0, st = k ? 2 : 0;  // (every other layer's windows lie half a window, two frames, further on)
    const std::vector<Span> ts = windows(T, TB, st), ys = windows(h, WIN, s), xs = windows(w, WIN, s);
    std::vector<int> idx, put, lo, hi;
    std::vector<float> cs;
    std::vector<std::vector<int>> key(nb, std::vector<int>()), own(nb);
    std::vector<std::vector<int>> place(nb);  // token (t - 5 b) HW + y w + x -> (span parity) * cap + row; cap known behind this
    for (int b = 0; b < nb; b++) place[b].assign((size_t)std::min(TB, T - b * TB) * HW, -1);
    W.ends.assign(nb, 0);
    struct At { int span, row; };
    std::vector<std::vector<At>> at(nb);
    for (int b = 0; b < nb; b++) at[b].resize(place[b].size());
    std::vector<std::vector<At>> glob(nb);
    float ct[TB][8][2], cy[WIN][8][2], cx[WIN][8][2];
    auto axis = [&](float (*o)[8][2], int n) {
      for (int p = 0; p < n; p++)
        for (int i = 0; i < 8; i++) {
          const float a = (6.2831855f * (((float)p + 0.5f) / n * 2.f - 1.f)) * inv[i];
          o[p][i][0] = std::cos(a), o[p][i][1] = std::sin(a);
        }
    };
    axis(ct, TB), axis(cy, WIN), axis(cx, WIN);
    for (int q = 0; q < (int)ts.size(); q++) {
      const int b0 = ts[q].a / TB, b1 = (ts[q].b - 1) / TB;
      for (int b = b0; b <= b1; b++) W.ends[b] = q;
      int off = 0;
      Way::Run run{(int)idx.size(), 0, q, 0};
      auto close = [&] {
        if (!run.M) return;
        W.runs.push_back(run);
        off += run.M;
        run = {(int)idx.size(), 0, q, off};
      };
      for (const Span& y : ys)
        for (const Span& x : xs) {
          const int n = (ts[q].b - ts[q].a) * (y.b - y.a) * (x.b - x.a), have = n + (b1 - b0 + 1) * S, rows = (have + 31) / 32 * 32;
          if (run.M + rows > CAP) close();
          const int r0 = run.M;
          auto row = [&](int from, int to, const float (*pt)[2], const float (*py)[2], const float (*px)[2]) {
            idx.push_back(from), put.push_back(to);
            const size_t c = cs.size();
            cs.resize(c + 64);
            for (int p = 0; p < 32; p++) {
              const float* v = p >= A || !pt ? nullptr : p < 8 ? pt[p] : p < 16 ? py[p - 8] : px[p - 16];
              cs[c + 2 * p] = v ? v[0] : 1.f, cs[c + 2 * p + 1] = v ? v[1] : 0.f;
            }
            lo.push_back(r0), hi.push_back(r0 + have);
          };
          int r = run.off + r0;
          for (int t = ts[q].a; t < ts[q].b; t++)
            for (int yy = y.a; yy < y.b; yy++)
              for (int xx = x.a; xx < x.b; xx++, r++) {
                const int c = (t * h + yy) * w + xx, b = t / TB;
                row(c, c, ct[(t + st) % TB], cy[(yy + s) % WIN], cx[(xx + s) % WIN]);
                at[b][(size_t)c - (size_t)b * TB * HW] = {q, r};
              }
          for (int b = b0; b <= b1; b++)
            for (int j = 0; j < S; j++, r++) {
              row(tok + b * S + j, trash, nullptr, nullptr, nullptr);
              if ((int)glob[b].size() < S) glob[b].push_back({q, r});
            }
          for (int j = have; j < rows; j++) {
            row(tok, trash, nullptr, nullptr, nullptr);
            lo.back() = r0 + have - 1;  // (as between the tiles: one key)
          }
          run.M += rows;
        }
      close();
      W.cap = std::max(W.cap, off);
    }
    for (int b = 0; b < nb; b++) {
      std::vector<int> v;
      for (const At& a : at[b]) v.push_back(a.span % 2 * W.cap + a.row);
      std::vector<int> g;
      for (const At& a : glob[b]) g.push_back(a.span % 2 * W.cap + a.row);
      v.insert(v.end(), g.begin(), g.end());
      W.keys.push_back(upload(v));
      W.first.push_back(g);
    }
    W.idx = upload(idx), W.put = upload(put), W.cs = upload(cs), W.lo = upload(lo), W.hi = upload(hi);
  }
  const int cap = std::max(way[0].cap, way[1].cap), kb = std::min(T, TB) * HW + S, kpad = (kb + 63) / 64 * 64;
  // ---- the clip's rows ----
  DBuf x((size_t)(all + 1) * xld * 4);
  for (int r = 0; r < tok; r += FFN * 4)
    kern::gemm_f32(z + (size_t)r * in_, in_, emb_w.as<float>(), in_, emb_b.as<float>(), x.as<float>() + (size_t)r * xld, xld, std::min(FFN * 4, tok - r), Dm, in_, false, st_main());
  for (int b = 0; b < nb; b++) {
    float* g = x.as<float>() + (size_t)(tok + b * S) * xld;
    HIP_CHECK(hipMemcpy2DAsync(g, (size_t)xld * 4, reg_.get(), (size_t)Dm * 4, (size_t)Dm * 4, 4, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemsetAsync(g + 4 * xld, 0, (size_t)Dm * 4, st_main()));
  }
  // ---- blocks ----
  const bool g16 = blocks_[0].w1.wt != WT::GG && act_for(blocks_[0].w2.wt, prec_.act(blocks_[0].w2.wt)) == WT::F16;
  const int rows = std::max(CAP, 0);
  DBuf xw((size_t)rows * xld * 4), q((size_t)2 * cap * qld * 2), k((size_t)2 * cap * qld * 2), v((size_t)2 * cap * Dm * 2), vt((size_t)Dm * rows * 2),
      o(std::max((size_t)rows * old * 2, act_in_bytes(rows, Dm))), g(std::max((size_t)FFN * gld * 2, (size_t)kern::lay_bytes(kern::Layout::Frag, FFN, (int64_t)ffn_ * 2)));
  DBuf gq((size_t)16 * qld * 2), gk((size_t)kb * qld * 2), gv((size_t)kb * Dm * 2), gvt((size_t)Dm * kpad * 2), go((size_t)(nb * S + 16) * old * 2);
  vt.zero(), gvt.zero(), gq.zero();
  auto attend = [&](kern::AttnArgs& at, const bf16_t* qp, const bf16_t* kp, const bf16_t* vp, int64_t vds, int Mq, int len) {
    at.q = qp; at.q_ts = qld; at.q_hs = HDIM;
    at.ka = kp; at.va = vp; at.a_ts = qld; at.a_hs = HDIM; at.lenA = len;
    at.kb = kp; at.vb = vp; at.b_ts = qld; at.b_hs = HDIM; at.lenB = 0;
    at.v_trans = true; at.a_vhs = at.b_vhs = (int64_t)HDIM * vds; at.a_vds = at.b_vds = vds;
    at.Mq = Mq; at.heads = heads_; at.heads_per_kv = 1; at.kv_heads = heads_; at.d = HDIM; at.scale = 1.f / sqrtf((float)HDIM);
  };
  QAct qa;
  kern::GemmOut out;
  for (int bi = 0; bi < (int)blocks_.size(); bi++) {
    stack_.acquire(bi);
    const Block& B = blocks_[bi];
    const Way& W = way[bi % 2];
    int done = 0;  // blocks whose global rows have been through
    auto globals = [&](int span) {
      for (; done < nb && W.ends[done] <= span; done++) {
        const int n = std::min(TB, T - done * TB) * HW + S, pad = (n + 63) / 64 * 64;
        kern::gather_rows(k.get(), gk.get(), W.keys[done].as<int>(), n, qld * 2, st_main());
        kern::gather_rows(v.get(), gv.get(), W.keys[done].as<int>(), n, (int64_t)Dm * 2, st_main());
        kern::transpose_bf16(gv.as<bf16_t>(), n, Dm, Dm, gvt.as<bf16_t>(), pad, st_main());
        for (int j = 0; j < S; j++) HIP_CHECK(hipMemcpyAsync(gq.as<bf16_t>() + j * qld, q.as<bf16_t>() + (size_t)W.first[done][j] * qld, qld * 2, hipMemcpyDeviceToDevice, st_main()));
        kern::AttnArgs at{};
        attend(at, gq.as<bf16_t>(), gk.as<bf16_t>(), gvt.as<bf16_t>(), pad, S, n);
        attn_out(at, go, old, HDIM, done * S, kern::Layout::Rows);
        rt::attention(at, st_main());
      }
    };
    int span = 0;
    for (const Way::Run& R : W.runs) {
      if (R.span != span) globals(span), span = R.span;
      const int M = R.M, mpad = (M + 63) / 64 * 64;
      const size_t at0 = (size_t)(R.span % 2) * W.cap + R.off;
      kern::gather_rows(x.get(), xw.get(), W.idx.as<int>() + R.at, M, xld * 4, st_main());
      quant_act(qa, xw.get(), xld, M, Dm, kern::Pro::RMSNormW, B.n1.as<float>(), EPS, B.qkv, prec_.act(B.qkv.wt));
      bf16_t *qp = q.as<bf16_t>() + at0 * qld, *kp = k.as<bf16_t>() + at0 * qld, *vp = v.as<bf16_t>() + at0 * Dm;
      const float* cs = W.cs.as<float>() + (size_t)R.at * 64;
      if (heads_ % 4 == 0 && qkv_gemm_fuses(B.qkv, qa, M, {})) {
        kern::QKVEpi qe;
        qe.hd = HDIM; qe.H = heads_; qe.qw = ones_.as<float>(); qe.kw = ones_.as<float>(); qe.eps = EPS; qe.cs = cs;
        qe.q = qp; qe.ldq = qld; qe.k = kp; qe.ldk = qld;
        qe.vt = vt.as<bf16_t>(); qe.vt_hs = (int64_t)HDIM * mpad; qe.vt_ds = mpad;
        linear_qkv(B.qkv, qa, qe);
        kern::transpose_bf16(vt.as<bf16_t>(), Dm, M, mpad, vp, Dm, st_main());
      } else {
        DBuf qkv((size_t)M * 3 * Dm * 2);
        out = kern::GemmOut();
        out.out = qkv.get(); out.ldo = 3 * Dm; out.mode = kern::OutMode::StoreBF16;
        linear(B.qkv, qa, out);
        kern::QKVArgs a;
        a.qkv = qkv.as<bf16_t>(); a.ld = 3 * Dm; a.M = M; a.Hq = heads_; a.Hk = heads_; a.D = HDIM;
        a.qw = ones_.as<float>(); a.kw = ones_.as<float>(); a.eps = EPS; a.cs = cs; a.rope_half = 1;
        a.q = qp; a.ldq = qld; a.k = kp; a.ldk = qld; a.v = vp; a.ldv = Dm;
        kern::qkv_norm_rope(a, st_main());
        kern::transpose_bf16(vp, M, Dm, Dm, vt.as<bf16_t>(), mpad, st_main());
      }
      kern::AttnArgs at{};
      attend(at, qp, kp, vt.as<bf16_t>(), mpad, M, M);
      at.kv_lo = W.lo.as<int>() + R.at; at.kv_hi = W.hi.as<int>() + R.at;
      const bool a16 = act_for(B.out.wt, prec_.act(B.out.wt)) == WT::F16 && sched::dit_attn_ring(at, sched::dit_attn_cfg(at)) >= 0;
      const kern::Layout al = act_in_layout(B.out, prec_.act(B.out.wt), a16 ? WT::F16 : WT::BF16, false, nullptr, M);
      const int64_t als = al == kern::Layout::Rows ? old : Dm;
      attn_out(at, o, als, HDIM, 0, al);
      at.o_f16 = a16;
      rt::attention(at, st_main());
      quant_act(qa, o.get(), als, M, Dm, a16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.out, prec_.act(B.out.wt), false, al);
      out = kern::GemmOut();
      out.out = xw.get(); out.ldo = xld; out.mode = kern::OutMode::ResidGateF32; out.gate = B.s1.as<float>();
      linear(B.out, qa, out);
      kern::scatter_rows(xw.as<float>(), xld, W.put.as<int>() + R.at, M, x.as<float>(), xld, Dm, st_main());
    }
    globals(span);
    quant_act(qa, go.get(), old, nb * S, Dm, kern::Pro::BF16, nullptr, 0.f, B.out, prec_.act(B.out.wt));
    out = kern::GemmOut();
    out.out = x.as<float>() + (size_t)tok * xld; out.ldo = xld; out.mode = kern::OutMode::ResidGateF32; out.gate = B.s1.as<float>();
    linear(B.out, qa, out);
    const kern::Layout gl = act_in_layout(B.w2, prec_.act(B.w2.wt), g16 ? WT::F16 : WT::BF16, false, &B.w1);
    const int64_t gls = gl == kern::Layout::Rows ? gld : ffn_;
    for (int r = 0; r < all; r += FFN) {
      const int M = std::min(FFN, all - r);
      float* xr = x.as<float>() + (size_t)r * xld;
      quant_act(qa, xr, xld, M, Dm, kern::Pro::RMSNormW, B.n2.as<float>(), EPS, B.w1, prec_.act(B.w1.wt));
      linear_glu(B.w1, qa, g.get(), gls, g16, kern::Glu::Silu, {}, gl);
      quant_act(qa, g.get(), gls, M, ffn_, g16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.w2, prec_.act(B.w2.wt), false, gl);
      out = kern::GemmOut();
      out.out = xr; out.ldo = xld; out.mode = kern::OutMode::ResidGateF32; out.gate = B.s2.as<float>();
      linear(B.w2, qa, out);
    }
    stack_.release(bi);
  }
  // ---- pixels: a block's 17 frames (the first latent frame keeps the last of its four), a band of the picture at a time ----
  for (DBuf* d : {&q, &k, &v, &vt, &gk, &gv, &gvt, &g}) d->reset();
  const int H = 16 * h, Wd = 16 * w;
  const size_t fsz = (size_t)H * Wd * 3;
  std::vector<uint8_t> host;
  int shown = 0;
  DBuf rgb(17 * fsz);
  for (int b = 0; b < nb; b++) {
    const int ct = std::min(TB, T - b * TB), nf = 4 * ct - 3, by = std::max(1, std::min(h, CAP / (ct * w)));
    for (int y0 = 0; y0 < h; y0 += by) {
      const int th = std::min(by, h - y0), M = ct * th * w;
      std::vector<int> ix;
      for (int t = 0; t < ct; t++)
        for (int y = 0; y < th; y++)
          for (int c = 0; c < w; c++) ix.push_back(((b * TB + t) * h + y0 + y) * w + c);
      const DBuf di = upload(ix);
      kern::gather_rows(x.get(), xw.get(), di.as<int>(), M, xld * 4, st_main());
      kern::layernorm(xw.get(), false, xld, M, Dm, nw_.as<float>(), nb_.as<float>(), EPS, o.as<bf16_t>(), old, st_main());
      quant_act(qa, o.get(), old, M, Dm, kern::Pro::BF16, nullptr, 0.f, proj_[0], prec_.act(proj_[0].wt));
      DBuf raw((size_t)M * proj_[0].N * 4);
      out = kern::GemmOut();
      out.out = raw.get(); out.ldo = proj_[0].N; out.mode = kern::OutMode::StoreF32;
      linear(proj_[0], qa, out);
      kern::H3Frames f;
      f.own = raw.as<float>();
      f.ct = ct; f.th = th; f.tw = w; f.pt = 4;
      f.y0 = 16 * y0; f.ny = 16 * th; f.nx = Wd; f.H = H; f.W = Wd;
      f.f0 = 3; f.nf = nf; f.f1 = 4 * ct;
      f.rgb = rgb.as<uint8_t>();
      kern::h3_frames(f, st_main());
      sync();  // (raw goes back)
    }
    host = download<uint8_t>(rgb.get(), nf * fsz);
    for (int i = 0; i < nf; i++, shown++) on_frame(host.data() + i * fsz);
  }
  return shown;
}

}  // namespace korat
