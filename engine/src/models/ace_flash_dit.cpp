#include "models/ace_flash_dit.h"
#include <cmath>
#include <cstring>
#include "arch/llm_dims.h"
#include "core/parallel.h"
#include "llm/rows.h"
#include "runtime/ops.h"

namespace korat {

namespace {
constexpr int D = 2048, Z = kFlashLatent;

// the DiT's part of ComfyUI's file has other names for two tensors and lies elsewhere
std::string dit_front(const SafeTensors& st) {
  for (const char* p : {"model.", "model.diffusion_model."})
    if (st.has(std::string(p) + "flow_head.weight") && st.has(std::string(p) + "vocal_ref_encoder.null_token")) return p;
  return "";
}
// y = a b: [N][K] [K][M], sums in fp64
std::vector<float> product(const std::vector<float>& a, const std::vector<float>& b, int N, int K, int M) {
  std::vector<float> y((size_t)N * M);
  parallel_ranges(N, 16, [&](int64_t from, int64_t to) {
    std::vector<double> s(M);
    for (int64_t n = from; n < to; n++) {
      std::fill(s.begin(), s.end(), 0.0);
      for (int k = 0; k < K; k++) {
        const double f = a[(size_t)n * K + k];
        const float* r = &b[(size_t)k * M];
        for (int m = 0; m < M; m++) s[m] += f * r[m];
      }
      for (int m = 0; m < M; m++) y[(size_t)n * M + m] = (float)s[m];
    }
  });
  return y;
}
std::vector<float> plus(std::vector<float> a, const std::vector<float>& b) {
  for (size_t i = 0; i < a.size(); i++) a[i] += b.at(i);
  return a;
}
std::vector<float> columns(const std::vector<float>& w, int N, int K, int from, int n) {
  std::vector<float> o((size_t)N * n);
  for (int r = 0; r < N; r++) std::copy_n(&w[(size_t)r * K + from], n, &o[(size_t)r * n]);
  return o;
}
// 256 features of t: cosines, then sines, of t 10000^(-i / 128), t in 0 .. 1 as it is
std::vector<float> time_features(float t) {
  std::vector<float> e(256);
  const float l = (float)-std::log(10000.0);
  for (int i = 0; i < 128; i++) {  // (functions in fp64, rounded once: a C library's fp32 ones round as they like)
    const float a = t * (float)std::exp((double)(l * (float)i / 128.f));
    e[i] = (float)std::cos((double)a);
    e[128 + i] = (float)std::sin((double)a);
  }
  return e;
}
}  // namespace

bool AceFlashDit::is(const SafeTensors& st) { return !dit_front(st).empty(); }

void AceFlashDit::load(const std::string& path, const WConv& conv, size_t reserve, int rows) {
  if (loaded() && path == path_ && conv == conv_) return;
  unload();
  Timer t;
  st_ = std::make_shared<SafeTensors>(path);
  const SafeTensors& st = *st_;
  P_ = dit_front(st);
  if (P_.empty()) FAIL("%s does not look like the DiT of ACE-Music V1 Flash", path.c_str());
  comfy_ = P_ != "model.";
  auto host = [&](const std::string& n, size_t want) {
    std::vector<float> v = st.to_f32(P_ + n);
    if (v.size() != want) FAIL("%s%s: %zu values, not %zu", P_.c_str(), n.c_str(), v.size(), want);
    return v;
  };
  const size_t DD = (size_t)D * D;
  const bool hot = st.meta("general.architecture") == "ace-music-flash-dit";  // (HOT-Step's file: core/gguf.cpp)
  std::vector<float> pi;
  if (hot) {  // (proj_in in two: what reads x_t, and the rest)
    const std::vector<float> a = host("proj_in.target", DD), b = host("proj_in.static", 3 * DD);
    pi.reserve(4 * DD);
    for (int r = 0; r < D; r++) pi.insert(pi.end(), &a[(size_t)r * D], &a[(size_t)r * D] + D), pi.insert(pi.end(), &b[(size_t)r * 3 * D], &b[(size_t)r * 3 * D] + 3 * D);
  } else {
    pi = host("proj_in.weight", 4 * DD);
  }
  const std::vector<float> pb = host("proj_in.bias", D), tw = host("target_proj.weight", (size_t)D * Z), tb = host("target_proj.bias", D),
                           sw = host("src_proj.weight", (size_t)D * Z), sb = host("src_proj.bias", D);
  const std::vector<float> w0 = columns(pi, D, 4 * D, 0, D), w1 = columns(pi, D, 4 * D, D, D);
  in_ = upload(product(w0, tw, D, D, Z), false);
  in_b_ = upload(plus(product(w0, tb, D, D, 1), pb), false);
  src_ = upload(product(w1, sw, D, D, Z), false);
  src_b_ = upload(product(w1, sb, D, D, 1), false);
  wide_ = upload(columns(pi, D, 4 * D, 2 * D, 2 * D), false);
  marks_ = host("embeddings.mask_embed.weight", 2 * D);
  {
    const std::vector<float> e = st.to_f32(P_ + "embeddings.time_embed.weight");
    marks_.insert(marks_.end(), e.begin(), e.end());
  }
  const std::string te = comfy_ ? "embeddings.hk_music_token_embed.weight" : "embeddings.ace_music_token_embed.weight", tp = comfy_ ? "embeddings.hk_music_token_pair_proj.weight" : "embeddings.ace_music_token_proj.weight";
  tokens_ = (int)st.info(P_ + te).shape.at(0);
  tok_ = upload(host(te, (size_t)tokens_ * 512), false);
  tok_w_ = upload(host(tp, (size_t)D * 512), false);
  prompt_w_ = host("prompt_proj.weight", (size_t)D * 1024); prompt_b_ = host("prompt_proj.bias", D);
  lyric_w_ = host("lyric_proj.weight", (size_t)D * 1024); lyric_b_ = host("lyric_proj.bias", D);
  voice_ = host("vocal_ref_encoder.null_token", D);
  silence_ = st.to_f32(comfy_ ? P_ + "silence_latents" : "silence_latents");
  if (silence_.empty() || silence_.size() % Z) FAIL("%s: silence_latents of %zu values", path.c_str(), silence_.size());
  const WConv keep{WT::BF16};
  t1_ = load_linear(st, P_ + "t_embed.mlp.0", keep);
  t2_ = load_linear(st, P_ + "t_embed.mlp.2", keep);
  {  // the last norm; proj_out (the makers': a transposed convolution of one tap, its inputs first), then flow_head
    std::vector<float> n = host("final_norm.weight", D), po = host("proj_out.weight", DD), pob = host("proj_out.bias", D), f = host("flow_head.weight", (size_t)Z * D), fb = host("flow_head.bias", Z);
    if (!hot) for (float& v : n) v += 1.f;
    norm_ = upload(n, false);
    if (!comfy_) for (int i = 0; i < D; i++) for (int k = i + 1; k < D; k++) std::swap(po[(size_t)i * D + k], po[(size_t)k * D + i]);
    out_ = upload(product(f, po, Z, D, D), false);
    out_b_ = upload(plus(product(f, pob, Z, D, 1), fb), false);
  }
  sync();
  small_ = in_.size() + src_.size() + wide_.size() + tok_.size() + tok_w_.size() + out_.size() + t1_.bytes() + t2_.bytes();
  dit_.load(st_, P_ + (comfy_ ? "" : "transformer."), true, conv, reserve, true, rows);
  if (dit_.width() != D) FAIL("%s: a tower of %d layers of %d", path.c_str(), dit_.layers(), dit_.width());
  path_ = path;
  conv_ = conv;
  LOGI("ACE-Music V1 Flash DiT loaded from %s: %s, %d layers, %.2f GiB on GPU, %.0f ms", path.c_str(), dit_.mode_desc().c_str(), dit_.layers(), bytes() / 1073741824.0, t.ms());
}

void AceFlashDit::unload() {
  dit_.unload();
  for (DBuf* b : {&in_, &in_b_, &src_, &src_b_, &wide_, &tok_, &tok_w_, &norm_, &out_, &out_b_, &base_, &base1_}) *b = DBuf();
  t1_ = Linear();
  t2_ = Linear();
  times_.clear();
  st_.reset();
  path_.clear();
  base_n_ = 0;
  small_ = 0;
}

void AceFlashDit::load_text(const std::string& path, const WConv& conv, size_t reserve) {
  if (text_loaded() && tst_ && tst_->path() == path && conv == tconv_) return;
  unload_text();
  Timer t;
  tst_ = std::make_shared<SafeTensors>(path);
  const bool one = tst_->has("text_encoders.prompt_encoder.norm.weight");
  for (auto [x, n] : {std::pair{&prompt_, std::string("prompt_encoder.")}, std::pair{&lyrics_, std::string("lyrics_encoder.")}}) {
    const std::string p = one ? "text_encoders." + n : n;
    x->tower.load(tst_, one ? p : p + "transformer.", false, conv, reserve, false, 0);
    x->table.open(*tst_, p + "embed_tokens.weight");
    std::vector<float> w = tst_->to_f32(p + "norm.weight");
    if (tst_->meta("general.architecture") != "ace-music-flash-dit") for (float& v : w) v += 1.f;
    x->norm = upload(w, false);
    if (x->tower.width() != 1024 || x->table.cols != 1024 || w.size() != 1024) FAIL("%s: a text encoder of %d", path.c_str(), x->tower.width());
  }
  sync();
  tconv_ = conv;
  LOGI("ACE-Music V1 Flash text encoders loaded: %s, %.2f GiB on GPU, %.0f ms", prompt_.tower.mode_desc().c_str(), text_bytes() / 1073741824.0, t.ms());
}

void AceFlashDit::unload_text() {
  for (Text* x : {&prompt_, &lyrics_}) {
    x->tower.unload();
    x->norm = DBuf();
  }
  tst_.reset();
}

// the encoder's last states behind its norm, [ids][1024]
std::vector<float> AceFlashDit::encode(Text& t, const std::vector<int>& ids) {
  const int M = (int)ids.size(), K = t.tower.width();
  if (!M) FAIL("an empty text");
  std::vector<float> rows((size_t)M * K);
  for (int m = 0; m < M; m++) {
    if (ids[m] < 0 || ids[m] >= t.table.rows) FAIL("token %d of a vocabulary of %lld", ids[m], (long long)t.table.rows);
    t.table.row(ids[m], &rows[(size_t)m * K]);
  }
  DBuf x = upload(rows);
  t.tower.run(x, M);
  DBuf y((size_t)M * K * 2), z((size_t)M * K * 4);
  kern::QuantArgs q;
  q.x = x.as<float>(); q.ldx = K; q.M = M; q.K = K; q.pro = kern::Pro::RMSNormW; q.vec = t.norm.as<float>(); q.eps = 1e-6f; q.group = 0; q.xo = y.as<bf16_t>(); q.ldxo = K;
  kern::quant_rows(q, st_main());
  kern::bf16_to_f32(y.as<bf16_t>(), z.as<float>(), (int64_t)M * K, st_main());
  return download<float>(z.get(), (size_t)M * K);
}

std::vector<float> AceFlashDit::condition(const std::vector<int>& prompt, const std::vector<int>& lyrics) {
  if (!text_loaded() || prompt_w_.empty()) FAIL("Flash: the text encoders and the DiT are needed");
  std::vector<float> out;
  for (auto [x, ids, w, b] : {std::tuple{&prompt_, &prompt, &prompt_w_, &prompt_b_}, std::tuple{&lyrics_, &lyrics, &lyric_w_, &lyric_b_}}) {
    const std::vector<float> h = encode(*x, *ids);
    const int M = (int)ids->size();
    const DBuf dh = upload(h), dw = upload(*w), db = upload(*b);
    DBuf o((size_t)M * D * 4);
    kern::gemm_f32(dh.as<float>(), 1024, dw.as<float>(), 1024, db.as<float>(), o.as<float>(), D, M, D, 1024, false, st_main());
    const std::vector<float> r = download<float>(o.get(), (size_t)M * D);
    out.insert(out.end(), r.begin(), r.end());
  }
  out.insert(out.end(), voice_.begin(), voice_.end());
  return out;
}

const DBuf& AceFlashDit::time_row(float t) {
  auto it = times_.find(t);
  if (it != times_.end()) return it->second;
  if (times_.size() > 256) times_.clear();
  std::vector<float> h = linear_vec(t1_, time_features(t), false);
  for (float& v : h) v = v / (1.f + (float)std::exp((double)-v));
  return times_[t] = upload(linear_vec(t2_, h, false), false);
}

// silence, the marks of every fifth frame and the mask's row 1, for `rows` frames from the start of a window on
void AceFlashDit::frames_base(int rows) {
  if (base_n_ >= rows) return;
  hipStream_t st = st_main();
  const int n = std::max(rows, 768), marks = (int)(marks_.size() / D) - 2;
  std::vector<float> s((size_t)n * Z);
  for (int i = 0; i < n; i++) std::copy_n(silence(i), Z, &s[(size_t)i * Z]);
  // [mask row | mark row]: every row there is of them once, row 0 mark 0 and the mask's row 0, row 1 + j mark j and the mask's row 1
  const int J = std::min(marks, (n + 4) / 5 + 1);
  std::vector<float> e((size_t)(J + 1) * 2 * D);
  for (int j = 0; j <= J; j++) {
    std::copy_n(&marks_[j ? D : 0], D, &e[(size_t)j * 2 * D]);
    std::copy_n(&marks_[(size_t)(2 + std::max(0, j - 1)) * D], D, &e[((size_t)j * 2 + 1) * D]);
  }
  std::vector<int> at(n);
  for (int i = 0; i < n; i++) at[i] = 1 + (i % 5 == 0 ? std::min(i / 5 + 1, marks - 1) : 0);
  const DBuf ds = upload(s), de = upload(e), da = upload(at);
  DBuf m((size_t)(J + 1) * D * 4), g((size_t)n * D * 4);
  kern::gemm_f32(de.as<float>(), 2 * D, wide_.as<float>(), 2 * D, nullptr, m.as<float>(), D, J + 1, D, 2 * D, false, st);
  kern::gather_rows_d(m.get(), g.get(), da.as<int>(), n, (int64_t)D * 4, st);
  kern::gemm_f32(ds.as<float>(), Z, src_.as<float>(), Z, src_b_.as<float>(), g.as<float>(), D, n, D, Z, true, st);
  // (the mask's other row: what a frame that is not made has instead)
  const std::vector<float> r = download<float>(m.get(), (size_t)2 * D);
  std::vector<float> d(D);
  for (int i = 0; i < D; i++) d[i] = r[i] - r[D + i];
  base1_ = upload(d, false);
  base_ = std::move(g);
  base_n_ = n;
  sync();
}

AceFlashDit::Window AceFlashDit::window(const std::vector<float>& cond, const int* codes, int n, int rows) {
  if (!loaded()) FAIL("Flash: DiT not loaded");
  if (n < 1 || rows < n || cond.empty() || cond.size() % D) FAIL("Flash: a window of %d frames of %d", n, rows);
  hipStream_t st = st_main();
  frames_base(rows);
  Window w;
  w.text = (int)(cond.size() / D);
  w.rows = rows;
  w.front = upload(cond);
  std::vector<int> ids(rows);
  for (int i = 0; i < rows; i++) {
    ids[i] = codes[std::min(i, n - 1)];
    if (ids[i] < 0 || ids[i] >= tokens_) FAIL("Flash: music token %d of %d", ids[i], tokens_);
  }
  const DBuf d = upload(ids);
  DBuf e((size_t)rows * 512 * 4);
  w.frames = DBuf((size_t)rows * D * 4);
  HIP_CHECK(hipMemcpyAsync(w.frames.get(), base_.get(), w.frames.size(), hipMemcpyDeviceToDevice, st));
  kern::gather_rows_d(tok_.get(), e.get(), d.as<int>(), rows, 512 * 4, st);
  kern::gemm_f32(e.as<float>(), 512, tok_w_.as<float>(), 512, nullptr, w.frames.as<float>(), D, rows, D, 512, true, st);
  if (rows > n) {
    std::vector<float> r = download<float>(w.frames.as<float>() + (size_t)n * D, (size_t)(rows - n) * D);
    const std::vector<float> o = download<float>(base1_.get(), D);
    for (size_t i = 0; i < r.size(); i++) r[i] += o[i % D];
    const DBuf u = upload(r);
    HIP_CHECK(hipMemcpyAsync(w.frames.as<float>() + (size_t)n * D, u.get(), r.size() * 4, hipMemcpyDeviceToDevice, st));
    sync();
  }
  return w;
}

void AceFlashDit::forward(const Window& w, const float* x, float t, float* v) {
  hipStream_t st = st_main();
  const int M = w.text + 1 + w.rows, at = w.text + 1;
  DBuf r((size_t)M * D * 4);
  float* const p = r.as<float>();
  const DBuf dx = upload(std::vector<float>(x, x + (size_t)w.rows * Z));
  const DBuf& tr = time_row(t);
  HIP_CHECK(hipMemcpyAsync(p, w.front.get(), (size_t)w.text * D * 4, hipMemcpyDeviceToDevice, st));
  HIP_CHECK(hipMemcpyAsync(p + (size_t)w.text * D, tr.get(), (size_t)D * 4, hipMemcpyDeviceToDevice, st));
  HIP_CHECK(hipMemcpyAsync(p + (size_t)at * D, w.frames.get(), (size_t)w.rows * D * 4, hipMemcpyDeviceToDevice, st));
  kern::gemm_f32(dx.as<float>(), Z, in_.as<float>(), Z, in_b_.as<float>(), p + (size_t)at * D, D, w.rows, D, Z, true, st);
  dit_.run(r, M, at);
  DBuf y((size_t)w.rows * D * 2), f((size_t)w.rows * D * 4), o((size_t)w.rows * Z * 4);
  kern::QuantArgs q;
  q.x = r.as<float>() + (size_t)at * D; q.ldx = D; q.M = w.rows; q.K = D; q.pro = kern::Pro::RMSNormW; q.vec = norm_.as<float>(); q.eps = 1e-6f; q.group = 0; q.xo = y.as<bf16_t>(); q.ldxo = D;
  kern::quant_rows(q, st);
  kern::bf16_to_f32(y.as<bf16_t>(), f.as<float>(), (int64_t)w.rows * D, st);
  kern::gemm_f32(f.as<float>(), D, out_.as<float>(), D, out_b_.as<float>(), o.as<float>(), Z, w.rows, Z, D, false, st);
  HIP_CHECK(hipMemcpyAsync(v, o.get(), (size_t)w.rows * Z * 4, hipMemcpyDeviceToHost, st));
  sync();
}

}  // namespace korat
