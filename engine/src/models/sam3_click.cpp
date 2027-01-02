#include "models/sam3_click.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "runtime/ops.h"

namespace korat::sam3 {

// a tracker tensor of the original layout (without `tracker.`) by transformers' name, after its convert script; empty: not one of these.
// SAM 3.1 has two heads: the interactive one gets the names of SAM 3's only one, the one for many objects at once `many_decoder.`; the rest of its tracker
// keeps its names behind `many.`
std::string tracker_name(std::string n, bool multiplex) {
  auto starts = [&](const char* p) { return n.rfind(p, 0) == 0; };
  auto swap = [&](const std::string& a, const std::string& b) { if (const size_t i = n.find(a); i != std::string::npos) n.replace(i, a.size(), b); };
  if (n == "no_mem_embed" || n == "interactivity_no_mem_embed") return "no_memory_embedding";
  if (starts("interactive_sam_")) n = n.substr(12);
  else if (multiplex && starts("sam_mask_decoder.")) n = "many_decoder." + n.substr(17);
  if (!multiplex) {  // the video tracker's own parts
    static const std::pair<const char*, const char*> whole[] = {{"maskmem_tpos_enc", "memory_temporal_positional_encoding"}, {"no_mem_pos_enc", "no_memory_positional_encoding"},
                                                                {"no_obj_ptr", "no_object_pointer"}, {"no_obj_embed_spatial", "occlusion_spatial_embedding_parameter"}};
    for (auto& [a, b] : whole) if (n == a) return b;
    if (starts("mask_downsample.")) return n;
    if (starts("obj_ptr_tpos_proj.")) return "temporal_positional_encoding_projection_layer." + n.substr(18);
    if (starts("obj_ptr_proj.layers.")) return std::string("object_pointer_proj.") + (n[20] == '0' ? "proj_in" : n[20] == '1' ? "layers.0" : "proj_out") + n.substr(21);
    if (starts("transformer.encoder.")) {
      n = "memory_attention." + n.substr(20);
      for (const char* k : {".norm1.", ".norm2.", ".norm3.", ".norm."}) swap(k, ".layer_" + std::string(k + 1));
      swap(".out_proj.", ".o_proj.");
      return n;
    }
  }
  if (starts("maskmem_backbone.")) {
    n = "memory_encoder." + n.substr(17);
    const std::string e = "mask_downsampler.encoder.";
    if (const size_t i = n.find(e); i != std::string::npos) {
      const int k = atoi(n.c_str() + i + e.size());  // convolution, norm, GELU; the last a 1x1
      n = n.substr(0, i) + "mask_downsampler." + (k == 12 ? "final_conv" : "layers." + std::to_string(k / 3) + (k % 3 ? ".layer_norm" : ".conv")) + n.substr(n.find('.', i + e.size()));
    }
    for (auto& [a, b] : std::vector<std::pair<std::string, std::string>>{{".fuser.", ".memory_fuser."}, {".dwconv.", ".depthwise_conv."}, {".pwconv", ".pointwise_conv"}, {".norm.", ".layer_norm."},
                                                                        {".pix_feat_proj.", ".feature_projection."}, {".out_proj.", ".projection."}}) swap(a, b);
    if (n.size() > 6 && n.substr(n.size() - 6) == ".gamma") n = n.substr(0, n.size() - 5) + "scale";
    return n;
  }
  if (!starts("sam_prompt_encoder.") && !starts("sam_mask_decoder.") && !starts("many_decoder.")) return multiplex ? "many." + n : "";
  swap("sam_prompt_encoder.", "prompt_encoder.");
  swap("sam_mask_decoder.", "mask_decoder.");
  swap("mask_downscaling.0", "mask_embed.conv1"); swap("mask_downscaling.1", "mask_embed.layer_norm1"); swap("mask_downscaling.3", "mask_embed.conv2");
  swap("mask_downscaling.4", "mask_embed.layer_norm2"); swap("mask_downscaling.6", "mask_embed.conv3");
  swap("pe_layer.positional_encoding_gaussian_matrix", "shared_embedding.positional_embedding");
  swap("output_upscaling.0", "upscale_conv1"); swap("output_upscaling.1", "upscale_layer_norm"); swap("output_upscaling.3", "upscale_conv2");
  swap(".norm_final_attn", ".layer_norm_final_attn"); swap("out_proj", "o_proj");
  for (int i = 1; i <= 4; i++) swap(".norm" + std::to_string(i) + ".", ".layer_norm" + std::to_string(i) + ".");
  swap(".mlp.layers.0.", ".mlp.proj_in."); swap(".mlp.layers.1.", ".mlp.proj_out.");
  swap(".mlp.lin1.", ".mlp.proj_in."); swap(".mlp.lin2.", ".mlp.proj_out.");  // (as the published files have them)
  for (const char* h : {"iou_prediction_head", "pred_obj_score_head", "output_hypernetworks_mlps"})
    if (const size_t i = n.find(h); i != std::string::npos) {
      const size_t j = n.find(".layers.", i);
      if (j != std::string::npos) n.replace(j, 10, n[j + 8] == '0' ? ".proj_in." : n[j + 8] == '1' ? ".layers.0." : ".proj_out.");
      break;
    }
  return n;
}

// ---------------- shared by the clicks' head and the one for many objects ----------------
void TwoWay::load(const SafeTensors& st, const std::string& T) {
  for (int i = 0; i < 2; i++) {
    Layer& l = l_[i];
    const std::string p = T + "layers." + std::to_string(i) + ".", s = p + "self_attn.", a = p + "cross_attn_token_to_image.", b = p + "cross_attn_image_to_token.";
    l.n1.load(st, p + "layer_norm1"); l.n2.load(st, p + "layer_norm2"); l.n3.load(st, p + "layer_norm3"); l.n4.load(st, p + "layer_norm4");
    l.qkv = stack(st, {s + "q_proj", s + "k_proj", s + "v_proj"}); l.o1 = stack(st, {s + "o_proj"});
    l.q = stack(st, {a + "q_proj"}); l.kq = stack(st, {a + "k_proj", b + "q_proj"}); l.v = stack(st, {a + "v_proj"}); l.o2 = stack(st, {a + "o_proj"});
    l.kv_k = stack(st, {b + "k_proj"}); l.kv_v = stack(st, {b + "v_proj"}); l.o3 = stack(st, {b + "o_proj"});
    l.up = stack(st, {p + "mlp.proj_in"}); l.down = stack(st, {p + "mlp.proj_out"});
  }
  const std::string F = T + "final_attn_token_to_image.";
  fq_ = stack(st, {F + "q_proj"}); fk_ = stack(st, {F + "k_proj"}); fv_ = stack(st, {F + "v_proj"}); fo_ = stack(st, {F + "o_proj"});
  fn_.load(st, T + "layer_norm_final_attn");
}
size_t TwoWay::bytes() const {
  size_t n = fq_.bytes() + fk_.bytes() + fv_.bytes() + fo_.bytes();
  for (auto& l : l_)
    for (const Linear* a : {&l.qkv, &l.o1, &l.q, &l.kq, &l.v, &l.o2, &l.up, &l.down, &l.kv_k, &l.kv_v, &l.o3}) n += a->bytes();
  return n;
}
void TwoWay::run(const DBuf& keys, int M, const DBuf& tok, int T, const DBuf& places, DBuf& q, DBuf& ky) const {
  float* kp = keys.as<float>();
  q = DBuf((size_t)T * D * 4);
  ky = DBuf((size_t)M * D * 2);
  DBuf y((size_t)T * D * 2), yp((size_t)T * D * 2), kq((size_t)M * D * 2);
  float* x = q.as<float>();
  const float *tp = tok.as<float>(), *pos = places.as<float>();
  HIP_CHECK(hipMemcpyDtoDAsync(x, (void*)tp, q.size(), st_main()));
  rows_bf16(x, T, D, y.as<bf16_t>(), nullptr, yp.as<bf16_t>(), tp);
  rows_bf16(kp, M, D, ky.as<bf16_t>(), nullptr, kq.as<bf16_t>(), pos);
  constexpr int H = D / 2;
  for (int i = 0; i < 2; i++) {
    const Layer& l = l_[i];
    if (i == 0) {  // (the first layer adds neither the places nor its input)
      const DBuf s = heads(l.qkv, y.as<bf16_t>(), D, T);
      attend({s, 3 * D}, T, {s, 3 * D, D}, {s, 3 * D, 2 * D}, T, D, kHeads, l.o1, x, {}, kern::OutMode::StoreF32);
    } else {
      const DBuf s = heads(l.qkv, yp.as<bf16_t>(), D, T), v = heads(l.qkv, y.as<bf16_t>(), D, T);
      attend({s, 3 * D}, T, {s, 3 * D, D}, {v, 3 * D, 2 * D}, T, D, kHeads, l.o1, x);
    }
    l.n1.run(x, T, D, true, nullptr, nullptr, yp.as<bf16_t>(), tp);
    const DBuf both = heads(l.kq, kq.as<bf16_t>(), D, M);  // the picture's keys for the tokens, and its queries to them
    {
      const DBuf a = heads(l.q, yp.as<bf16_t>(), D, T), v = heads(l.v, ky.as<bf16_t>(), D, M);
      attend({a, H}, T, {both, 2 * H}, {v, H}, M, H, kHeads, l.o2, x);
    }
    l.n2.run(x, T, D, true, y.as<bf16_t>());
    {
      const DBuf h = gemm(l.up, y.as<bf16_t>(), D, T, kern::Act::Relu);
      gemm(l.down, h.as<bf16_t>(), l.up.N, T, x, D, kern::OutMode::AddF32);
    }
    l.n3.run(x, T, D, true, y.as<bf16_t>(), nullptr, yp.as<bf16_t>(), tp);
    {
      const DBuf k = heads(l.kv_k, yp.as<bf16_t>(), D, T), v = heads(l.kv_v, y.as<bf16_t>(), D, T);
      attend({both, 2 * H, H}, M, {k, H}, {v, H}, T, H, kHeads, l.o3, kp);
    }
    l.n4.run(kp, M, D, true, ky.as<bf16_t>(), nullptr, kq.as<bf16_t>(), pos);
  }
  {
    const DBuf a = heads(fq_, yp.as<bf16_t>(), D, T), k = heads(fk_, kq.as<bf16_t>(), D, M), v = heads(fv_, ky.as<bf16_t>(), D, M);
    attend({a, H}, T, {k, H}, {v, H}, M, H, kHeads, fo_, x);
  }
  fn_.run(x, T, D, true);
}

void MaskPixels::load(const SafeTensors& st, const std::string& M) {
  un.load(st, M + "upscale_layer_norm", 1e-6f);
  up1 = stack(st, {M + "upscale_conv1"}, true); up2 = stack(st, {M + "upscale_conv2"}, true);
  s0 = stack(st, {M + "conv_s0"}); s1 = stack(st, {M + "conv_s1"});
}
Map MaskPixels::fine(int level, const Map& f) const { return pixel_map(level ? s1 : s0, f, level ? 64 : 32); }
Map MaskPixels::run(const DBuf& ky, int grid, const Map& f0, const Map& f1) const {
  Map u = enlarge(up1, ky.as<bf16_t>(), grid, grid);
  {
    DBuf g((size_t)u.H * u.W * u.Cp() * 2);
    kern::NormRowsArgs a;
    a.x16 = u.x.as<bf16_t>(); a.ldx = a.ldy = a.D = u.Cp(); a.M = u.H * u.W; a.w = un.w.as<float>(); a.b = un.b.as<float>(); a.eps = un.eps; a.gelu = true;
    a.add = f1.x.as<bf16_t>(); a.lda = f1.Cp(); a.y = g.as<bf16_t>();
    kern::norm_rows(a, st_main());
    u = enlarge(up2, g.as<bf16_t>(), u.H, u.W);
  }
  const int C = u.Cp(), px = u.H * u.W;
  {
    kern::NormRowsArgs a;
    a.x16 = a.y = u.x.as<bf16_t>(); a.ldx = a.ldy = a.D = C; a.M = px; a.gelu = true; a.add = f0.x.as<bf16_t>(); a.lda = f0.Cp();
    kern::norm_rows(a, st_main());
  }
  return u;
}
DBuf MaskPixels::maps(const Map& u, const std::vector<std::vector<float>>& all, int ld) const {
  const int C = u.Cp(), px = u.H * u.W;
  // the masks' weights, as the GEMM reads them: the asm one 128 bytes of a row at least
  const kern::Layout wl = sched::weight_layout(sched::WeightUse::Encoder, kern::DT::BF16, std::max(C, 64) * 2, kern::DT::BF16);
  const int K = wl == kern::Layout::Frag ? std::max(C, 64) : C;
  std::vector<uint16_t> e((size_t)kern::lay_bytes(wl, ld, K * 2) / 2, 0);
  for (size_t i = 0; i < all.size(); i++)
    for (size_t k = 0; k < all[i].size(); k++) e[(size_t)(kern::lay_row(wl, i, K * 2) + kern::lay_col(wl, k / 8)) / 2 + k % 8] = f2bf(all[i][k]);
  const DBuf w = upload(e);
  DBuf m((size_t)px * ld * 4);
  kern::GemmOut g;
  g.out = m.get(); g.ldo = ld; g.mode = kern::OutMode::StoreF32;
  const sched::AsmGemmScope asm_(wl == kern::Layout::Frag);
  rt::gemm_bf16(u.x.as<bf16_t>(), C, w.as<bf16_t>(), K, px, ld, K, g, st_main(), wl);
  return m;
}
void place_sines(const std::vector<float>& gauss, float x, float y, float* o) {
  constexpr int n = 128;
  const float a = 2 * x - 1, b = 2 * y - 1;
  for (int i = 0; i < n; i++) {
    const float p = 6.283185307179586f * (a * gauss[i] + b * gauss[n + i]);
    o[i] = std::sin(p);
    o[n + i] = std::cos(p);
  }
}
DBuf place_grid(const std::vector<float>& gauss, int grid) {
  constexpr int D = 256;
  std::vector<float> g((size_t)grid * grid * D);
  for (int y = 0; y < grid; y++)
    for (int x = 0; x < grid; x++) place_sines(gauss, (x + 0.5f) / grid, (y + 0.5f) / grid, &g[((size_t)y * grid + x) * D]);
  return upload(g, false);
}

void ClickHead::load(const SafeTensors& st, const std::string& P, const std::string& M, int grid, int size, bool sigmoid) {
  grid_ = grid; size_ = size; sigmoid_ = sigmoid;
  gauss_ = st.to_f32(P + "shared_embedding.positional_embedding");
  if (st.has(P + "point_embed.weight")) {
    label_ = st.to_f32(P + "point_embed.weight");
  } else {  // (the original keeps each in a tensor of its own)
    label_.clear();
    for (int i = 0; i < 4; i++) {
      const auto v = st.to_f32(P + "point_embeddings." + std::to_string(i) + ".weight");
      label_.insert(label_.end(), v.begin(), v.end());
    }
  }
  none_ = st.to_f32(P + "not_a_point_embed.weight");
  no_mask_ = st.to_f32(P + "no_mask_embed.weight");
  if (gauss_.size() != (size_t)D || label_.size() != (size_t)4 * D) FAIL("%s: unexpected prompt encoder", st.path().c_str());
  no_mask_dev_ = upload(no_mask_, false);
  m1_.load(st, P + "mask_embed.conv1");
  m2_.load(st, P + "mask_embed.conv2");  // (weights in the order channel, y, x)
  for (int i = 0; i < 2; i++) {
    mn_[2 * i] = st.to_f32(P + "mask_embed.layer_norm" + std::to_string(i + 1) + ".weight");
    mn_[2 * i + 1] = st.to_f32(P + "mask_embed.layer_norm" + std::to_string(i + 1) + ".bias");
  }
  m3_ = stack(st, {P + "mask_embed.conv3"}, false, 64);  // (16 inputs: 128 bytes a row, what the asm GEMM takes)
  tok_.clear();
  for (const char* t : {"obj_score_token", "iou_token", "mask_tokens"}) {
    const auto v = st.to_f32(M + t + ".weight");
    tok_.insert(tok_.end(), v.begin(), v.end());
  }
  if (tok_.size() != (size_t)(2 + kMasks) * D) FAIL("%s: unexpected mask tokens", st.path().c_str());
  two_.load(st, M + "transformer.");
  px_.load(st, M);
  auto mlp = [&](HostMlp& m, const std::string& n) { m.load(st, {n + ".proj_in", n + ".layers.0", n + ".proj_out"}); };
  for (int i = 0; i < kMasks; i++) mlp(hyper_[i], M + "output_hypernetworks_mlps." + std::to_string(i));
  mlp(iou_, M + "iou_prediction_head");
  mlp(object_, M + "pred_obj_score_head");
  pos_ = place_grid(gauss_, grid);
}

size_t ClickHead::bytes() const { return pos_.size() + m3_.bytes() + two_.bytes() + px_.bytes(); }

ClickHead::Out ClickHead::run(const bf16_t* f, const float* plus, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const {
  const int M = grid_ * grid_;
  DBuf keys((size_t)M * D * 4), b;
  kern::NormRowsArgs a;
  a.x16 = f; a.ldx = a.ldz = D; a.M = M; a.D = D; a.z = keys.as<float>();
  if (plus) { b = upload(std::vector<float>(plus, plus + D)); a.b = b.as<float>(); }
  kern::norm_rows(a, st_main());
  return decode(std::move(keys), s0, s1, points, mask);
}
ClickHead::Out ClickHead::run(const float* f, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const {
  DBuf keys((size_t)grid_ * grid_ * D * 4);
  HIP_CHECK(hipMemcpyDtoDAsync(keys.get(), (void*)f, keys.size(), st_main()));
  return decode(std::move(keys), s0, s1, points, mask);
}

// keys: the picture's rows, fp32, written over
ClickHead::Out ClickHead::decode(DBuf keys, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const {
  const int M = grid_ * grid_, T = 2 + kMasks + (int)points.size() + 1;
  float* kp = keys.as<float>();
  // ---- the prompt ----
  std::vector<float> t = tok_;
  t.resize((size_t)T * D);
  for (size_t i = 0; i < points.size(); i++) {
    const Point& p = points[i];
    float* o = &t[(2 + kMasks + i) * D];
    if (p.label < -1 || p.label > 3) FAIL("SAM 3: a point with label %d", p.label);
    if (p.label < 0) { std::copy(none_.begin(), none_.end(), o); continue; }
    place_sines(gauss_, (p.x + 0.5f) / size_, (p.y + 0.5f) / size_, o);
    for (int d = 0; d < D; d++) o[d] += label_[(size_t)p.label * D + d];
  }
  std::copy(none_.begin(), none_.end(), &t[(size_t)(T - 1) * D]);  // (a point that is none closes the list)
  const DBuf tok = upload(t);
  if (mask) {
    const int S = 4 * grid_;
    auto down = [&](const HostLinear& c, const std::vector<float>& ln, const std::vector<float>& lb, const float* x, int s, int C) {  // 2x2 of stride 2, LayerNorm, GELU
      const int h = s / 2, N = c.N;
      std::vector<float> o((size_t)h * h * N);
      for (int y = 0; y < h; y++)
        for (int q = 0; q < h; q++) {
          float in[64], *r = &o[((size_t)y * h + q) * N];
          for (int k = 0; k < C; k++)
            for (int e = 0; e < 4; e++) in[k * 4 + e] = x[((size_t)(2 * y + e / 2) * s + 2 * q + e % 2) * C + k];
          c.add(in, r);
          float m = 0.f, v = 0.f;
          for (int n = 0; n < N; n++) m += r[n];
          m /= N;
          for (int n = 0; n < N; n++) v += (r[n] - m) * (r[n] - m);
          v = 1.f / std::sqrt(v / N + 1e-6f);
          for (int n = 0; n < N; n++) {
            const float g = (r[n] - m) * v * ln[n] + lb[n];
            r[n] = 0.5f * g * (1.f + std::erf(g * 0.70710678f));
          }
        }
      return o;
    };
    const std::vector<float> a = down(m1_, mn_[0], mn_[1], mask, S, 1), b = down(m2_, mn_[2], mn_[3], a.data(), S / 2, m1_.N);
    std::vector<uint16_t> r((size_t)M * m3_.K);
    for (int m = 0; m < M; m++)
      for (int k = 0; k < m2_.N; k++) r[(size_t)m * m3_.K + k] = f2bf(b[(size_t)m * m2_.N + k]);
    const DBuf x = upload(r);
    gemm(m3_, x.as<bf16_t>(), m3_.K, M, kp, D, kern::OutMode::AddF32);
  } else {
    kern::NormRowsArgs a;
    a.x = a.z = kp; a.ldx = a.ldz = D; a.M = M; a.D = D; a.b = no_mask_dev_.as<float>();
    kern::norm_rows(a, st_main());
  }
  DBuf q, ky;
  two_.run(keys, M, tok, T, pos_, q, ky);
  const Map u = px_.run(ky, grid_, s0, s1);
  // ---- scores and masks ----
  const std::vector<float> r = download<float>(q.get(), (size_t)(2 + kMasks) * D);
  Out o;
  auto row = [&](int i) { return std::vector<float>(r.begin() + (size_t)i * D, r.begin() + (size_t)(i + 1) * D); };
  o.object = object_.run(row(0))[0];
  const std::vector<float> s = iou_.run(row(1));
  o.ld = 32;
  std::vector<std::vector<float>> w;
  for (int i = 0; i < kMasks; i++) {
    o.iou[i] = sigmoid_ ? 1.f / (1.f + std::exp(-s[i])) : s[i];
    o.token[i] = row(2 + i);
    w.push_back(hyper_[i].run(o.token[i]));
  }
  o.masks = px_.maps(u, w, o.ld);
  return o;
}

std::vector<float> ClickHead::logits(const Out& o, int c, int n) const {
  const int S = 4 * grid_;
  DBuf m((size_t)n * S * S * 4);
  kern::MaskArgs a;
  a.x = o.masks.as<float>(); a.ldx = o.ld; a.H = a.W = a.Ho = a.Wo = S; a.c = c; a.n = n; a.yf = m.as<float>();
  kern::mask_resize(a, st_main());
  return download<float>(m.get(), (size_t)n * S * S);
}

int ClickHead::single(const Out& o) const {
  int in = 0, all = 0;
  for (float v : logits(o, 0)) { in += v > 0.05f; all += v > -0.05f; }
  if (all == 0 || (float)in / all >= 0.98f) return 0;
  int b = 1;
  for (int i = 2; i < kMasks; i++) if (o.iou[i] > o.iou[b]) b = i;
  return b;
}

void small_regions(float* m, int H, int W, bool front, int most, float to) {
  struct Run { int y, a, b, up, n; };        // columns a .. b - 1 of row y; the run it hangs on; the pixels of all that hang on it
  static thread_local std::vector<Run> r;
  r.clear();
  auto root = [&](int i) { while (r[i].up != i) i = r[i].up = r[r[i].up].up; return i; };
  int before = 0;                            // the row above begins there
  for (int y = 0; y < H; y++) {
    const float* p = m + (size_t)y * W;
    const int at = (int)r.size();
    int k = before;
    for (int x = 0; x < W;) {
      if ((p[x] > 0.f) != front) { x++; continue; }
      const int a = x, i = (int)r.size();
      while (x < W && (p[x] > 0.f) == front) x++;
      r.push_back({y, a, x, i, x - a});
      while (k < at && r[k].b < a) k++;
      for (int j = k; j < at && r[j].a <= x; j++) {
        const int u = root(i), v = root(j);
        if (u == v) continue;
        r[std::max(u, v)].up = std::min(u, v);
        r[std::min(u, v)].n += r[std::max(u, v)].n;
      }
    }
    before = at;
  }
  for (int i = 0; i < (int)r.size(); i++)
    if (r[root(i)].n <= most) std::fill(m + (size_t)r[i].y * W + r[i].a, m + (size_t)r[i].y * W + r[i].b, to);
}

}  // namespace korat::sam3
