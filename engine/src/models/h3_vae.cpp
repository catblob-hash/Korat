#include "models/h3_vae.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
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

// ---------------- ViT decoder ----------------
void H3VitDecoder::load(const SafeTensors& st, const std::string& p, int axes, const StagePrec& prec) {
  unload();
  axes_ = axes;
  prec_ = prec;
  const int A = 8 * axes;
  const WConv f16 = prec.conv(WT::BF16);
  emb_w = st.upload_f32(p + "x_embedder.weight");
  emb_b = st.upload_f32(p + "x_embedder.bias");
  const TInfo& ew = st.info(p + "x_embedder.weight");
  dim_ = (int)ew.shape[0];
  in_ = (int)ew.shape[1];
  heads_ = dim_ / HDIM;
  reg_ = st.upload_f32(p + "register_tokens");
  nw_ = load_vec_f32(st, p + "norm_out.weight");
  nb_ = load_vec_f32(st, p + "norm_out.bias");
  proj_ = load_linear(st, p + "proj_out", f16);
  ones_ = upload(std::vector<float>(HDIM, 1.f), false);
  std::vector<int> idx(3 * dim_);
  for (int r = 0; r < 3 * dim_; r++) {
    const int part = r / dim_, h = (r % dim_) / HDIM, d = r % HDIM;
    idx[r] = h * 3 * HDIM + part * HDIM + (part < 2 ? vperm(d, A) : d);
  }
  const RowPlace qkv_place = place_gather(idx);
  UploadBatch batch;  // all blocks' reads queued at once
  UploadBatch::Use use(batch);
  for (int i = 0; st.has(p + strf("transformer_blocks.%d.norm1.weight", i)); i++) {
    const std::string b = p + strf("transformer_blocks.%d.", i);
    Block B;
    B.qkv = load_linear_placed(st, {b + "attn.to_qkv"}, f16, true, qkv_place);
    if (!B.qkv.bias) FAIL("%s: attn.to_qkv without bias", b.c_str());
    B.out = load_linear(st, b + "attn.to_out", f16);
    B.w1 = load_linear(st, b + "ff.w1", f16);
    B.w2 = load_linear(st, b + "ff.w2", f16);
    B.n1 = load_vec_f32(st, b + "norm1.weight");
    B.n2 = load_vec_f32(st, b + "norm2.weight");
    B.s1 = load_vec_f32(st, b + "scale1");
    B.s2 = load_vec_f32(st, b + "scale2");
    blocks_.push_back(std::move(B));
  }
  if (blocks_.empty()) FAIL("%s: no ViT decoder blocks under %s", st.path().c_str(), p.c_str());
  batch.wait();
  ffn_ = blocks_[0].w1.N / 2;
  bytes_ = proj_.bytes() + emb_w.size();
  for (auto& B : blocks_) bytes_ += B.qkv.bytes() + B.out.bytes() + B.w1.bytes() + B.w2.bytes();
}

void H3VitDecoder::unload() {
  blocks_.clear();
  emb_w.reset(); emb_b.reset(); reg_.reset(); nw_.reset(); nb_.reset(); ones_.reset();
  proj_ = Linear();
  bytes_ = 0;
}

void H3VitDecoder::run(const float* lat, int B, int N, const std::vector<float>& pos, float* out) {
  const int S = N + NSUF, M = B * S, Dm = dim_, A = 8 * axes_;
  // ---- token rows: [N image | 4 registers | 1 zero] per tile ----
  DBuf xin((size_t)M * in_ * 4), x((size_t)M * Dm * 4);
  xin.zero();
  HIP_CHECK(hipMemcpy2DAsync(xin.get(), (size_t)S * in_ * 4, lat, (size_t)N * in_ * 4, (size_t)N * in_ * 4, B,
                             hipMemcpyDeviceToDevice, st_main()));
  kern::gemm_f32(xin.as<float>(), in_, emb_w.as<float>(), in_, emb_b.as<float>(), x.as<float>(), Dm, M, Dm, in_, false,
                 st_main());
  for (int b = 0; b < B; b++) {
    float* t = x.as<float>() + ((size_t)b * S + N) * Dm;
    HIP_CHECK(hipMemcpyAsync(t, reg_.get(), (size_t)4 * Dm * 4, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemsetAsync(t + 4 * Dm, 0, (size_t)Dm * 4, st_main()));
  }
  // ---- RoPE table [M][32] (cos, sin), per-query key ranges (attention within the tile) ----
  std::vector<float> cs((size_t)M * 32 * 2);
  {
    float inv[8];
    for (int i = 0; i < 8; i++) inv[i] = 1.f / std::pow(100.f, (float)i / 8.f);
    const float tp = 6.2831855f;
    std::vector<float> one((size_t)S * 64);
    for (int n = 0; n < S; n++)
      for (int pr = 0; pr < 32; pr++) {
        float c = 1.f, s = 0.f;
        if (pr < A && n < N) {
          const float a = (tp * pos[(size_t)n * axes_ + pr / 8]) * inv[pr % 8];
          c = std::cos(a);
          s = std::sin(a);
        }
        one[((size_t)n * 32 + pr) * 2] = c;
        one[((size_t)n * 32 + pr) * 2 + 1] = s;
      }
    for (int b = 0; b < B; b++) std::copy(one.begin(), one.end(), cs.begin() + (size_t)b * S * 64);
  }
  DBuf dcs = upload(cs);
  std::vector<int> lo(M), hi(M);
  for (int r = 0; r < M; r++) { lo[r] = r / S * S; hi[r] = lo[r] + S; }
  DBuf dlo = upload(lo), dhi = upload(hi);
  // ---- blocks ----
  QAct qa;
  DBuf qkv((size_t)M * 3 * Dm * 2), q((size_t)M * Dm * 2), k((size_t)M * Dm * 2), v((size_t)M * Dm * 2),
      o((size_t)M * Dm * 2), u((size_t)M * 2 * ffn_ * 2), g((size_t)M * ffn_ * 2);
  kern::GemmOut go;
  for (auto& Bk : blocks_) {
    quant_act(qa, x.get(), Dm, M, Dm, kern::Pro::RMSNormW, Bk.n1.as<float>(), EPS, Bk.qkv, prec_.act(Bk.qkv.wt));
    go = kern::GemmOut();
    go.out = qkv.get(); go.ldo = 3 * Dm; go.mode = kern::OutMode::StoreBF16;
    linear(Bk.qkv, qa, go);
    kern::QKVArgs qk;
    qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * Dm; qk.M = M; qk.Hq = heads_; qk.Hk = heads_; qk.D = HDIM;
    qk.qw = ones_.as<float>(); qk.kw = ones_.as<float>(); qk.eps = EPS; qk.cs = dcs.as<float>(); qk.rope_half = 1;
    qk.q = q.as<bf16_t>(); qk.ldq = Dm; qk.k = k.as<bf16_t>(); qk.ldk = Dm; qk.v = v.as<bf16_t>(); qk.ldv = Dm;
    kern::qkv_norm_rope(qk, st_main());
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = Dm; at.q_hs = HDIM;
    at.ka = k.as<bf16_t>(); at.va = v.as<bf16_t>(); at.a_ts = Dm; at.a_hs = HDIM; at.lenA = M;
    at.kb = at.ka; at.vb = at.va; at.b_ts = Dm; at.b_hs = HDIM; at.lenB = 0;
    at.o = o.as<bf16_t>(); at.o_ts = Dm; at.o_hs = HDIM;
    at.Mq = M; at.heads = heads_; at.heads_per_kv = 1; at.d = HDIM; at.scale = 1.f / sqrtf((float)HDIM);
    at.kv_lo = dlo.as<int>(); at.kv_hi = dhi.as<int>();
    rt::attention(at, st_main());
    quant_act(qa, o.get(), Dm, M, Dm, kern::Pro::BF16, nullptr, 0.f, Bk.out, prec_.act(Bk.out.wt));
    go = kern::GemmOut();
    go.out = x.get(); go.ldo = Dm; go.mode = kern::OutMode::ResidGateF32; go.gate = Bk.s1.as<float>();
    linear(Bk.out, qa, go);
    quant_act(qa, x.get(), Dm, M, Dm, kern::Pro::RMSNormW, Bk.n2.as<float>(), EPS, Bk.w1, prec_.act(Bk.w1.wt));
    go = kern::GemmOut();
    go.out = u.get(); go.ldo = 2 * ffn_; go.mode = kern::OutMode::StoreBF16;
    linear(Bk.w1, qa, go);
    kern::glu_split(u.as<bf16_t>() + ffn_, 2 * ffn_, u.as<bf16_t>(), 2 * ffn_, g.as<bf16_t>(), ffn_, M, ffn_, kern::Glu::Silu,
                    st_main());
    quant_act(qa, g.get(), ffn_, M, ffn_, kern::Pro::BF16, nullptr, 0.f, Bk.w2, prec_.act(Bk.w2.wt));
    go = kern::GemmOut();
    go.out = x.get(); go.ldo = Dm; go.mode = kern::OutMode::ResidGateF32; go.gate = Bk.s2.as<float>();
    linear(Bk.w2, qa, go);
  }
  // ---- LayerNorm + proj_out, image tokens only ----
  kern::layernorm(x.get(), false, Dm, M, Dm, nw_.as<float>(), nb_.as<float>(), EPS, o.as<bf16_t>(), Dm, st_main());
  const int P = proj_.N;
  DBuf y((size_t)M * P * 4);
  quant_act(qa, o.get(), Dm, M, Dm, kern::Pro::BF16, nullptr, 0.f, proj_, prec_.act(proj_.wt));
  go = kern::GemmOut();
  go.out = y.get(); go.ldo = P; go.mode = kern::OutMode::StoreF32;
  linear(proj_, qa, go);
  HIP_CHECK(hipMemcpy2DAsync(out, (size_t)N * P * 4, y.get(), (size_t)S * P * 4, (size_t)N * P * 4, B, hipMemcpyDeviceToDevice,
                             st_main()));
  sync();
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

// Stitch raw tile outputs [tile][planes][TH][TW] (tile = i * nx + j) into [planes][H][W]: each tile is blended with its
// RAW upper neighbour (vertical first), then its RAW left neighbour, over the overlaps; own bottom / right overlaps
// are cropped (official _stitch_tiles / _blend).
static std::vector<float> stitch_tiles(const std::vector<float>& tiles, int planes, int TH, int TW, const H3Tiles& ty,
                                       const H3Tiles& tx, int H, int W) {
  const int ny = (int)ty.start.size(), nx = (int)tx.start.size();
  std::vector<float> img((size_t)planes * H * W);
  auto at = [&](int i, int j, int c, int y, int x) { return tiles[(((size_t)(i * nx + j) * planes + c) * TH + y) * TW + x]; };
  for (int i = 0; i < ny; i++)
    for (int j = 0; j < nx; j++) {
      const int Ey = i > 0 ? std::min(ty.ov[i - 1], TH) : 0, Ex = j > 0 ? std::min(tx.ov[j - 1], TW) : 0;
      const int y1 = i + 1 < ny ? TH - ty.ov[i] : TH, x1 = j + 1 < nx ? TW - tx.ov[j] : TW;
      for (int c = 0; c < planes; c++)
        for (int y = 0; y < y1; y++) {
          const float wy = Ey ? (float)y / Ey : 1.f;
          for (int x = 0; x < x1; x++) {
            float v = at(i, j, c, y, x);
            if (y < Ey) v = at(i - 1, j, c, TH - Ey + y, x) * (1.f - wy) + v * wy;
            if (x < Ex) {
              const float wx = (float)x / Ex;
              v = at(i, j - 1, c, y, TW - Ex + x) * (1.f - wx) + v * wx;
            }
            img[((size_t)c * H + ty.start[i] + y) * W + tx.start[j] + x] = v;
          }
        }
    }
  return img;
}

// ---------------- MiniMax-H3-Image VAE ----------------
void H3ImageVAE::load(const std::string& path, const StagePrec& prec) {
  if (loaded() && path == path_ && prec.conv() == dec_.prec().conv()) {  // same weights: only the activations change
    dec_.set_prec(prec);
    return;
  }
  unload();
  Timer t;
  SafeTensors st(path);
  if (!st.has("decoder.x_embedder.weight") || !st.has("post_quant_conv.weight")) FAIL("%s is not a MiniMax-H3-Image VAE", path.c_str());
  dec_.load(st, "decoder.", 2, prec);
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
  // de-normalise + post_quant_conv per latent pixel (fp32)
  std::vector<float> z((size_t)h * w * 24);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float in[24];
      for (int c = 0; c < 24; c++) in[c] = zn[((size_t)c * h + y) * w + x] * kH3LatStd[c] + kH3LatMean[c];
      for (int o = 0; o < 24; o++) {
        float s = pq_b_[o];
        for (int c = 0; c < 24; c++) s += pq_w_[o * 24 + c] * in[c];
        z[((size_t)y * w + x) * 24 + o] = s;
      }
    }
  std::vector<float> pos((size_t)N * 2);
  for (int y = 0; y < th; y++)
    for (int x = 0; x < tw; x++) {
      pos[((size_t)y * tw + x) * 2] = 2.f * (((float)y + 0.5f) / th) - 1.f;
      pos[((size_t)y * tw + x) * 2 + 1] = 2.f * (((float)x + 0.5f) / tw) - 1.f;
    }
  // decode tiles in batches (<= ~16k tokens), raw tile pixels kept for the blend: [tile][3][16th][16tw]
  const int TH = 16 * th, TW = 16 * tw;
  std::vector<float> tiles((size_t)nt * 3 * TH * TW);
  const int bmax = std::max(1, 16384 / (N + 5));
  for (int t0 = 0; t0 < nt; t0 += bmax) {
    const int nb = std::min(bmax, nt - t0);
    std::vector<float> lat((size_t)nb * N * 24);
    for (int b = 0; b < nb; b++) {
      const int i = (t0 + b) / nx, j = (t0 + b) % nx;
      const int y0 = ty.start[i] / 16, x0 = tx.start[j] / 16;
      for (int y = 0; y < th; y++)
        std::copy(z.begin() + (((size_t)(y0 + y) * w + x0) * 24), z.begin() + (((size_t)(y0 + y) * w + x0 + tw) * 24),
                  lat.begin() + ((size_t)b * N + (size_t)y * tw) * 24);
    }
    DBuf dl = upload(lat), dout((size_t)nb * N * 768 * 4);
    dec_.run(dl.as<float>(), nb, N, pos, dout.as<float>());
    auto o = download<float>(dout.get(), (size_t)nb * N * 768);
    for (int b = 0; b < nb; b++) {
      float* T = tiles.data() + (size_t)(t0 + b) * 3 * TH * TW;
      for (int n = 0; n < N; n++) {
        const int yy = n / tw, xx = n % tw;
        const float* r = o.data() + ((size_t)b * N + n) * 768;
        for (int c = 0; c < 3; c++)
          for (int py = 0; py < 16; py++)
            for (int px = 0; px < 16; px++)
              T[((size_t)c * TH + yy * 16 + py) * TW + xx * 16 + px] = r[c * 256 + py * 16 + px];
      }
    }
  }
  const std::vector<float> img = stitch_tiles(tiles, 3, TH, TW, ty, tx, H, W);
  static const float pm[3] = {0.485f, 0.456f, 0.406f}, ps[3] = {0.229f, 0.224f, 0.225f};
  std::vector<uint8_t> rgb((size_t)H * W * 3);
  for (int c = 0; c < 3; c++)
    for (size_t p = 0; p < (size_t)H * W; p++) {
      float v = std::min(1.f, std::max(0.f, img[(size_t)c * H * W + p] * ps[c] + pm[c])) * 255.f;
      rgb[p * 3 + c] = (uint8_t)std::min(255.f, std::max(0.f, v));  // truncation, as the released pipeline
    }
  LOGI("H3 image VAE: %dx%d decoded in %d tiles of %dx%d latents, %.0f ms", W, H, nt, th, tw, tm.ms());
  return rgb;
}

// ---------------- H3 video VAE ----------------
void H3VideoVAE::load(const std::string& path, const StagePrec& prec) {
  if (loaded() && path == path_ && prec.conv() == dec_.prec().conv()) {
    dec_.set_prec(prec);
    return;
  }
  unload();
  Timer t;
  SafeTensors st(path);
  if (!st.has("decoder.x_embedder.weight") || !st.has("post_quant_conv.weight")) FAIL("%s is not a MiniMax H3 VAE", path.c_str());
  dec_.load(st, "decoder.", 3, prec);
  if (dec_.out_dim() != 3072 || dec_.in_dim() != 24) FAIL("%s: not the H3 video VAE decoder (proj_out %d)", path.c_str(), dec_.out_dim());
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
    if (!st.has("latents_mean")) FAIL("%s: no latent statistics", path.c_str());
    mean_ = st.to_f32("latents_mean");
    std_ = st.to_f32("latents_std");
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

int H3VideoVAE::decode(const std::vector<float>& zn, int T, int h, int w, const std::function<void(const uint8_t*)>& on_frame) {
  if (!loaded()) FAIL("H3 video VAE not loaded");
  Timer tm;
  const int H = 16 * h, W = 16 * w;
  // ---- temporal plan (official _decode: clip 17, ratio 4 -> 7-latent windows every 5 latents) ----
  const int ntok = T + 3, pad = (5 - ntok % 5) % 5, nchunks = (ntok + pad) / 5 - 1;
  if (nchunks < 1) FAIL("H3 video VAE needs at least 7 latent frames (got %d)", T);
  const int total = frames_for(T);
  // de-normalise + post_quant_conv, channel-last per latent pixel: zc[(t*h + y)*w + x][24]; padded frames repeat T-1
  const int Tp = T + pad;
  std::vector<float> zc((size_t)Tp * h * w * 24);
  for (int t = 0; t < Tp; t++) {
    const int ts = std::min(t, T - 1);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float in[24];
        for (int c = 0; c < 24; c++) in[c] = zn[(((size_t)c * T + ts) * h + y) * w + x] * std_[c] + mean_[c];
        float* o = zc.data() + (((size_t)t * h + y) * w + x) * 24;
        for (int oc = 0; oc < 24; oc++) {
          float s = pq_b_[oc];
          for (int c = 0; c < 24; c++) s += pq_w_[oc * 24 + c] * in[c];
          o[oc] = s;
        }
      }
  }
  const H3Tiles ty = h3_split_tiles(H), tx = h3_split_tiles(W);
  const int th = ty.len[0] / 16, tw = tx.len[0] / 16, TH = 16 * th, TW = 16 * tw;
  const int ny = (int)ty.start.size(), nx = (int)tx.start.size(), ntile = ny * nx;
  const int CT = 7, N = CT * th * tw, FR = 4 * CT, PL = 3 * FR;  // 28 frames per window
  std::vector<float> pos((size_t)N * 3);
  for (int t = 0; t < CT; t++)
    for (int y = 0; y < th; y++)
      for (int x = 0; x < tw; x++) {
        float* p = pos.data() + (((size_t)t * th + y) * tw + x) * 3;
        p[0] = 2.f * ((float)t + 0.5f) / CT - 1.f;
        p[1] = 2.f * ((float)y + 0.5f) / th - 1.f;
        p[2] = 2.f * ((float)x + 0.5f) / tw - 1.f;
      }
  static const float pm[3] = {0.485f, 0.456f, 0.406f}, ps[3] = {0.229f, 0.224f, 0.225f};
  std::vector<uint8_t> rgb((size_t)H * W * 3);
  int emitted = 0;
  const size_t fsz = (size_t)H * W;
  auto emit = [&](const float* canvas, int fr) {  // canvas [3][FR][H][W] (ImageNet space)
    if (emitted >= total) return;
    for (int c = 0; c < 3; c++)
      for (size_t p = 0; p < fsz; p++) {
        const float v = std::min(1.f, std::max(0.f, canvas[((size_t)c * FR + fr) * fsz + p] * ps[c] + pm[c]));
        rgb[p * 3 + c] = (uint8_t)std::lrint(v * 255.f);
      }
    on_frame(rgb.data());
    emitted++;
  };
  const int bmax = std::max(1, 8192 / (N + 5));
  std::vector<float> tiles((size_t)ntile * PL * TH * TW), ovl;
  for (int ci = 0; ci < nchunks; ci++) {
    for (int t0 = 0; t0 < ntile; t0 += bmax) {
      const int nb = std::min(bmax, ntile - t0);
      std::vector<float> lat((size_t)nb * N * 24);
      for (int b = 0; b < nb; b++) {
        const int i = (t0 + b) / nx, j = (t0 + b) % nx, y0 = ty.start[i] / 16, x0 = tx.start[j] / 16;
        for (int t = 0; t < CT; t++)
          for (int y = 0; y < th; y++) {
            const float* src = zc.data() + (((size_t)(5 * ci + t) * h + y0 + y) * w + x0) * 24;
            std::copy(src, src + (size_t)tw * 24, lat.begin() + ((size_t)b * N + ((size_t)t * th + y) * tw) * 24);
          }
      }
      DBuf dl = upload(lat), dout((size_t)nb * N * 3072 * 4);
      dec_.run(dl.as<float>(), nb, N, pos, dout.as<float>());
      auto o = download<float>(dout.get(), (size_t)nb * N * 3072);
      for (int b = 0; b < nb; b++) {
        float* R = tiles.data() + (size_t)(t0 + b) * PL * TH * TW;
        for (int n = 0; n < N; n++) {
          const int t = n / (th * tw), yy = (n / tw) % th, xx = n % tw;
          const float* r = o.data() + ((size_t)b * N + n) * 3072;
          for (int c = 0; c < 3; c++)
            for (int pt = 0; pt < 4; pt++)
              for (int py = 0; py < 16; py++)
                for (int px = 0; px < 16; px++)
                  R[(((size_t)c * FR + 4 * t + pt) * TH + yy * 16 + py) * TW + xx * 16 + px] = r[c * 1024 + pt * 256 + py * 16 + px];
        }
      }
    }
    std::vector<float> cv = stitch_tiles(tiles, PL, TH, TW, ty, tx, H, W);  // [3][28][H][W]
    for (int f = 3; f < 20; f++) {  // 17 main frames, the first 5 cross-faded with the previous window's overlap
      const int p = f - 3;
      if (!ovl.empty() && p < 5)
        for (int c = 0; c < 3; c++) {
          float* m = cv.data() + ((size_t)c * FR + f) * fsz;
          const float* q = ovl.data() + ((size_t)c * 5 + p) * fsz;
          const float wm = (float)p / 5.f;
          for (size_t k = 0; k < fsz; k++) m[k] = q[k] * (1.f - wm) + m[k] * wm;
        }
      emit(cv.data(), f);
    }
    ovl.assign((size_t)3 * 5 * fsz, 0.f);
    for (int c = 0; c < 3; c++)
      std::copy(cv.begin() + ((size_t)c * FR + 23) * fsz, cv.begin() + ((size_t)c * FR + 28) * fsz, ovl.begin() + (size_t)c * 5 * fsz);
  }
  {  // the last window's overlap frames, unblended
    std::vector<float> cv((size_t)3 * FR * fsz);
    for (int c = 0; c < 3; c++)
      std::copy(ovl.begin() + (size_t)c * 5 * fsz, ovl.begin() + (size_t)(c + 1) * 5 * fsz, cv.begin() + (size_t)c * FR * fsz);
    for (int f = 0; f < 5; f++) emit(cv.data(), f);
  }
  LOGI("H3 video VAE: %d frames %dx%d from %d latents (%d windows x %d tiles), %.0f ms", emitted, W, H, T, nchunks, ntile, tm.ms());
  return emitted;
}

}  // namespace korat
