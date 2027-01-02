#include "models/sam3.h"
#include "models/host_rows.h"
#include <emmintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "arch/llm_dims.h"
#include "arch/vision.h"
#include "models/sam3_many.h"
#include "runtime/ops.h"

namespace korat {

using namespace sam3;

// ---------------- load ----------------
bool Sam3::is_sam3(const std::string& path) {
  SafeTensors st(path);
  return format_of(st).kind != Format::None;
}

Sam3::Options Sam3::options_for(const std::string& path) {
  namespace fs = std::filesystem;
  Options o;
  std::error_code ec;
  const fs::path p = fs::u8path(path), dir = fs::is_directory(p, ec) ? p : p.parent_path();
  std::ifstream f(dir / "config.json");
  if (!f) return o;
  nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
  for (const char* k : {"detector_config", "vision_config", "backbone_config"})
    if (j.is_object() && j.contains(k) && j[k].is_object()) j = nlohmann::json(j[k]);
  if (!j.is_object() || !j.contains("global_attn_indexes")) return o;
  if (j["global_attn_indexes"].is_array()) o.global = j["global_attn_indexes"].get<std::vector<int>>();
  o.window = j.value("window_size", o.window);
  if (j.contains("image_size") && j["image_size"].is_number_integer()) o.size = j["image_size"].get<int>();
  return o;
}

static std::vector<std::string> numbered(const std::string& a, int n, const std::string& b, const std::vector<std::string>& what) {
  std::vector<std::string> r;
  for (int i = 0; i < n; i++)
    for (auto& w : what) r.push_back(a + std::to_string(i) + b + w);
  return r;
}
static int count(const SafeTensors& st, const std::string& a, const std::string& b) {
  int n = 0;
  while (st.has(a + std::to_string(n) + b)) n++;
  return n;
}

void Sam3::load(const std::string& path, const StagePrec& prec, size_t reserve, const Options& opt, const Parts& parts) {
  unload();
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  f_ = format_of(*stp);
  const SafeTensors& st = *stp;
  if (f_.kind == Format::None) FAIL("%s does not look like SAM 3", path.c_str());
  opt_ = opt;
  st_ = stp;
  const bool orig = f_.kind == Format::Original;
  // ---- the picture encoder ----
  const std::string pe = f_.trunk + (orig ? "patch_embed.proj" : "embeddings.patch_embeddings.projection");
  const TInfo& ti = st.info(pe + ".weight");
  const int V = (int)ti.shape[0];
  patch_ = (int)ti.shape[2];
  gh_ = gw_ = opt.size / patch_;
  const int S = opt.window;
  if (opt.size % patch_ || gh_ % S || V % 64) FAIL("SAM 3: pictures of %d in patches of %d and windows of %d, width %d", opt.size, patch_, S, V);
  {
    const std::vector<float> s = st.to_f32(pe + ".weight");  // [V][3][p][p] -> rows of (y, x, channel)
    std::vector<float> d(s.size());
    const int n = patch_ * patch_;
    for (int o = 0; o < V; o++)
      for (int c = 0; c < 3; c++)
        for (int q = 0; q < n; q++) d[((size_t)o * n + q) * 3 + c] = s[((size_t)o * 3 + c) * n + q];
    patch_w_ = upload(d, false);
  }
  VitShape sh;
  sh.heads = V / 64;
  sh.eps = 1e-5f;  // (the original code's; transformers' configuration says 1e-6)
  pre_.load(st, f_.trunk + (orig ? "ln_pre" : "layer_norm"), 1e-5f);
  vit_->load(stp, f_.vision, sh, prec, reserve, "SAM 3");
  const int L = vit_->layers(), M = gh_ * gw_;
  if (opt_.global.empty())
    for (int i = 7; i < L; i += 8) opt_.global.push_back(i);
  for (int wy = 0; wy < gh_; wy += S)
    for (int wx = 0; wx < gw_; wx += S)
      for (int y = 0; y < S; y++)
        for (int x = 0; x < S; x++) order_.push_back((wy + y) * gw_ + wx + x);
  std::vector<int> back(M), lo(M), hi(M);
  std::vector<float> rw((size_t)M * 128), rg((size_t)M * 128);
  for (int m = 0; m < M; m++) {
    back[order_[m]] = m;
    lo[m] = m / (S * S) * S * S;
    hi[m] = lo[m] + S * S;
    const int y = order_[m] / gw_, x = order_[m] % gw_;
    const float s = (float)S / gw_;
    auto turn = [&](std::vector<float>& t, float px, float py) {  // 16 pairs for the column, 16 for the row
      for (int i = 0; i < 32; i++) {
        const float a = (i < 16 ? px : py) / std::pow(10000.f, (i % 16) / 16.f);
        for (int k = 0; k < 2; k++) {
          t[((size_t)m * 64 + 2 * i + k) * 2] = std::cos(a);
          t[((size_t)m * 64 + 2 * i + k) * 2 + 1] = std::sin(a);
        }
      }
    };
    turn(rw, (float)(x % S), (float)(y % S));
    turn(rg, x * s, y * s);
  }
  back_ = upload(back, false);
  windows_ = vit_->seq(M, rw, lo, hi);
  whole_ = vit_->seq(M, rg);
  {
    const std::vector<float> g = st.to_f32(f_.trunk + (orig ? "pos_embed" : "embeddings.position_embeddings"));  // (the original has a class row in front)
    const size_t N = g.size() / V, n = (size_t)std::sqrt((double)N);
    if (n * n != N && (n * n + 1 != N || g.size() != N * V)) FAIL("%s: %zu positions are no square grid", path.c_str(), N);
    const float* s = g.data() + (N - n * n) * V;
    std::vector<float> r((size_t)M * V);
    for (int m = 0; m < M; m++) memcpy(&r[(size_t)m * V], s + (order_[m] / gw_ % n * n + order_[m] % gw_ % n) * V, (size_t)V * 4);  // (tiled, not resized)
    start_ = upload(r, false);
  }
  pos_ = upload(sine_grid(gh_, gw_), false);
  has_words_ = parts.words;
  has_clicks_ = parts.clicks && f_.has_tracker;
  if (has_words_) load_words(st, stp, prec, reserve);
  if (has_clicks_) {
    nc_.load(st, f_.necks[1], orig);
    click_.load(st, f_.trk + "prompt_encoder.", f_.trk + "mask_decoder.", gh_, opt.size, !f_.multiplex);
    no_memory_ = st.to_f32(f_.trk + "no_memory_embedding");
  }
  LOGI("SAM 3%s loaded from %s: width %d, %d blocks, %d layers of fusion, %d of the decoder, %.2f GiB on GPU, %.0f ms", f_.multiplex ? ".1" : "", path.c_str(), V, L, (int)enc_.size(),
       (int)dec_.size(), bytes() / 1073741824.0, t.ms());
}

void Sam3::load_words(const SafeTensors& st, const std::shared_ptr<SafeTensors>& stp, const StagePrec& prec, size_t reserve) {
  const std::string& P = f_.det;
  nw_.load(st, f_.necks[0], f_.kind == Format::Original);
  // ---- text ----
  VitShape sh;
  const std::string T = P + "text_encoder.text_model.";
  const TInfo& tk = st.info(T + "embeddings.token_embedding.weight");
  sh.heads = (int)tk.shape[1] / 64;
  sh.eps = 1e-5f;
  clip_->load(stp, f_.text, sh, prec, reserve, "SAM 3 text");
  tpos_ = st.to_f32(T + "embeddings.position_embedding.weight");
  tnorm_.load(st, T + "final_layer_norm");
  tproj_ = stack(st, {P + "text_projection"});
  // ---- boxes and points ----
  const std::string G = P + "geometry_encoder.";
  box_xywh_.load(st, G + "boxes_direct_project");
  box_sine_.load(st, G + "boxes_pos_enc_project");
  box_pool_ = stack(st, {G + "boxes_pool_project"});
  has_points_ = st.has(G + "points_direct_project.weight");  // (transformers' files leave them out)
  if (has_points_) {
    pt_xy_.load(st, G + "points_direct_project");
    pt_sine_.load(st, G + "points_pos_enc_project");
    pt_pool_ = stack(st, {G + "points_pool_project"});
  }
  label_ = st.to_f32(G + "label_embed.weight");
  cls_ = st.to_f32(G + "cls_embed.weight");
  gpre_.load(st, G + "vision_layer_norm");
  gnorm_.load(st, G + "prompt_layer_norm");
  gout_.load(st, G + "output_layer_norm");
  gfinal_ = stack(st, {G + "final_proj"});
  const std::vector<std::string> kv = {"k_proj", "v_proj"};
  geo_.resize(count(st, G + "layers.", ".layer_norm1.weight"));
  gk_ = stack(st, numbered(G + "layers.", (int)geo_.size(), ".cross_attn.", {"k_proj"}));
  gv_ = stack(st, numbered(G + "layers.", (int)geo_.size(), ".cross_attn.", {"v_proj"}));
  for (size_t i = 0; i < geo_.size(); i++) {
    GeoLayer& l = geo_[i];
    const std::string p = G + "layers." + std::to_string(i) + ".";
    l.n1.load(st, p + "layer_norm1"); l.n2.load(st, p + "layer_norm2"); l.n3.load(st, p + "layer_norm3");
    l.qkv = stack(st, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"});
    l.o1 = stack(st, {p + "self_attn.o_proj"});
    l.q = stack(st, {p + "cross_attn.q_proj"}); l.o2 = stack(st, {p + "cross_attn.o_proj"});
    l.up = stack(st, {p + "mlp.fc1"}); l.down = stack(st, {p + "mlp.fc2"});
  }
  // ---- fusion ----
  const std::string E = P + "detr_encoder.layers.", C = P + "detr_decoder.", B = C + "layers.";
  enc_.resize(count(st, E, ".layer_norm1.weight"));
  enc_pkv_ = stack(st, numbered(E, (int)enc_.size(), ".cross_attn.", kv));
  for (size_t i = 0; i < enc_.size(); i++) {
    EncLayer& l = enc_[i];
    const std::string p = E + std::to_string(i) + ".";
    l.n1.load(st, p + "layer_norm1"); l.n2.load(st, p + "layer_norm2"); l.n3.load(st, p + "layer_norm3");
    l.qk = stack(st, {p + "self_attn.q_proj", p + "self_attn.k_proj"}); l.v = stack(st, {p + "self_attn.v_proj"}); l.o1 = stack(st, {p + "self_attn.o_proj"});
    l.q = stack(st, {p + "cross_attn.q_proj"}); l.o2 = stack(st, {p + "cross_attn.o_proj"});
    l.up = stack(st, {p + "mlp.fc1"}); l.down = stack(st, {p + "mlp.fc2"});
  }
  // ---- decoder ----
  dec_.resize(count(st, B, ".mlp_layer_norm.weight"));
  dec_tkv_ = stack(st, numbered(B, (int)dec_.size(), ".text_cross_attn.", kv));
  dec_mk_ = stack(st, numbered(B, (int)dec_.size(), ".vision_cross_attn.", {"k_proj"}));
  dec_mv_ = stack(st, numbered(B, (int)dec_.size(), ".vision_cross_attn.", {"v_proj"}));
  for (size_t i = 0; i < dec_.size(); i++) {
    DecLayer& l = dec_[i];
    const std::string p = B + std::to_string(i) + ".";
    l.self.load(st, p + "self_attn_layer_norm"); l.text.load(st, p + "text_cross_attn_layer_norm");
    l.vision.load(st, p + "vision_cross_attn_layer_norm"); l.mlp.load(st, p + "mlp_layer_norm");
    l.qk = stack(st, {p + "self_attn.q_proj", p + "self_attn.k_proj"}); l.v = stack(st, {p + "self_attn.v_proj"}); l.o1 = stack(st, {p + "self_attn.o_proj"});
    l.tq = stack(st, {p + "text_cross_attn.q_proj"}); l.to = stack(st, {p + "text_cross_attn.o_proj"});
    l.mq = stack(st, {p + "vision_cross_attn.q_proj"}); l.mo = stack(st, {p + "vision_cross_attn.o_proj"});
    l.w1 = st.upload_f32(p + "mlp.fc1.weight"); l.b1 = st.upload_f32(p + "mlp.fc1.bias");  // (the original code runs this one feed-forward in fp32)
    l.w2 = st.upload_f32(p + "mlp.fc2.weight"); l.b2 = st.upload_f32(p + "mlp.fc2.bias");
  }
  {
    std::vector<float> q = st.to_f32(C + "presence_token.weight"), e = st.to_f32(C + "query_embed.weight"), r = st.to_f32(C + "reference_points.weight");
    Q_ = (int)(e.size() / D);
    if (q.size() != (size_t)D || r.size() != (size_t)Q_ * 4) FAIL("%s: unexpected queries", st.path().c_str());
    q.insert(q.end(), e.begin(), e.end());
    queries_ = upload(q, false);
    for (float& v : r) v = 1.f / (1.f + std::exp(-v));
    ref_ = upload(r, false);
  }
  dnorm_.load(st, C + "output_layer_norm");
  auto layers = [](const std::string& n, int k) {
    std::vector<std::string> r;
    for (int i = 1; i <= k; i++) r.push_back(n + ".layer" + std::to_string(i));
    return r;
  };
  box_head_.load(st, layers(C + "box_head", 3));
  ref_head_.load(st, layers(C + "ref_point_head", 2));
  bias_x_.load(st, layers(C + "box_rpb_embed_x", 2), kSide);
  bias_y_.load(st, layers(C + "box_rpb_embed_y", 2), kSide);
  pres_w_ = st.to_f32(C + "presence_layer_norm.weight"); pres_b_ = st.to_f32(C + "presence_layer_norm.bias");
  presence_.load(st, layers(C + "presence_head", 3));
  // ---- scores ----
  const std::string S = P + "dot_product_scoring.";
  text_mlp_.load(st, layers(S + "text_mlp", 2));
  tmlp_norm_.load(st, S + "text_mlp_out_norm");
  text_proj_.load(st, S + "text_proj");
  query_proj_ = stack(st, {S + "query_proj"});
  // ---- masks ----
  const std::string K = P + "mask_decoder.";
  mask_embed_.load(st, {K + "mask_embedder.layers.0", K + "mask_embedder.layers.1", K + "mask_embedder.layers.2"});
  mnorm_.load(st, K + "prompt_cross_attn_norm");
  mq_ = stack(st, {K + "prompt_cross_attn.q_proj"}); mkv_ = stack(st, {K + "prompt_cross_attn.k_proj", K + "prompt_cross_attn.v_proj"});
  mo_ = stack(st, {K + "prompt_cross_attn.o_proj"});
  inst_ = stack(st, {K + "instance_projection"});
  for (int i = 0; i < 2; i++) {  // (the files have a third stage, for a pyramid of one level more)
    mconv_[i] = load_conv(st, K + "pixel_decoder.conv_layers." + std::to_string(i));
    gnw_[i] = load_vec_f32(st, K + "pixel_decoder.norms." + std::to_string(i) + ".weight");
    gnb_[i] = load_vec_f32(st, K + "pixel_decoder.norms." + std::to_string(i) + ".bias");
  }
  if (tproj_.N != D || enc_.empty() || dec_.empty() || box_xywh_.N != D) FAIL("%s: a detector of another width", st.path().c_str());
}

void Sam3::unload() {
  vit_->unload();
  clip_->unload();
  Dump d = std::move(dump);
  *this = Sam3();
  dump = std::move(d);
}

size_t Sam3::bytes() const {
  size_t n = vit_->bytes() + clip_->bytes() + patch_w_.size() + start_.size() + pos_.size() + nw_.bytes() + nc_.bytes() + click_.bytes();
  for (const Linear* l : {&tproj_, &box_pool_, &pt_pool_, &gfinal_, &gk_, &gv_, &enc_pkv_, &dec_tkv_, &dec_mk_, &dec_mv_, &query_proj_, &mq_, &mkv_, &mo_, &inst_}) n += l->bytes();
  for (const Mlp* m : {&box_head_, &ref_head_, &bias_x_, &bias_y_, &text_mlp_, &mask_embed_}) n += m->bytes();
  for (auto& l : geo_) n += l.qkv.bytes() + l.o1.bytes() + l.q.bytes() + l.o2.bytes() + l.up.bytes() + l.down.bytes();
  for (auto& l : enc_) n += l.qk.bytes() + l.v.bytes() + l.o1.bytes() + l.q.bytes() + l.o2.bytes() + l.up.bytes() + l.down.bytes();
  for (auto& l : dec_) n += l.qk.bytes() + l.v.bytes() + l.o1.bytes() + l.tq.bytes() + l.to.bytes() + l.mq.bytes() + l.mo.bytes() + l.w1.size() + l.w2.size();
  for (auto& c : mconv_) n += conv_bytes(c);
  if (many_) n += many_->bytes();
  return n;
}

// ---------------- a picture ----------------
std::vector<float> Sam3::preprocess(const uint8_t* rgb, int W, int H) const {
  const std::vector<uint8_t> s = resize_antialias(rgb, W, H, opt_.size, opt_.size);
  std::vector<float> o(s.size());
  for (size_t i = 0; i < o.size(); i++) o[i] = (s[i] / 255.f - 0.5f) / 0.5f;
  return o;
}

Sam3::Picture Sam3::look(const uint8_t* rgb, int W, int H, bool words, bool clicks) {
  Picture p = look(preprocess(rgb, W, H).data(), words, clicks);
  p.W = W; p.H = H;
  return p;
}

Sam3::Picture Sam3::look(const float* px, bool words, bool clicks, bool follow) {
  if (!loaded()) FAIL("SAM 3 not loaded");
  if (follow && !f_.multiplex) { clicks = true; follow = false; }
  if ((words && !has_words_) || (clicks && !has_clicks_)) FAIL("SAM 3: loaded without %s", words && !has_words_ ? "the detector" : "the interactive head");
  const int M = gh_ * gw_, V = vit_->dim(), k = patch_ * patch_ * 3, S = opt_.size;
  const int64_t ld = vit_->ldx();
  Picture p;
  p.W = p.H = S;
  Map map = new_map(gh_, gw_, V);
  {
    DBuf x((size_t)M * ld * 4);
    {
      // the patches' values, as GemmF32::tiles has them: gathered in page-locked memory while the parts before are on their way
      const size_t part = (size_t)16 * k * 4, all = part * ((M + 15) / 16);
      if (!stage_) stage_ = std::make_unique<Stage>();
      if (stage_->sent) HIP_CHECK(hipEventSynchronize(stage_->sent)); else HIP_CHECK(hipEventCreateWithFlags(&stage_->sent, hipEventDisableTiming));
      const DBuf in(all);
      {
        const PinnedStage::Use s(stage_->mem, all, st_main());
        std::vector<float> rows((size_t)16 * k);
        size_t gone = 0;
        for (int m = 0; m < M; m += 16) {      // 16 rows in this thread's cache, then written once, whole lines past it
          float* o = (float*)(s.get() + (size_t)(m / 16) * part);
          for (int r = 0; r < std::min(16, M - m); r++) {
            const float* f = px + ((size_t)(order_[m + r] / gw_) * S + order_[m + r] % gw_) * patch_ * 3;
            for (int i = 0; i < patch_; i++) memcpy(&rows[(size_t)r * k + i * patch_ * 3], f + (size_t)i * S * 3, (size_t)patch_ * 12);
          }
          for (int j = 0; j < k; j += 4)
            for (int r = 0; r < 16; r++) _mm_stream_ps(o + j * 16 + r * 4, _mm_loadu_ps(&rows[(size_t)r * k + j]));
          const size_t end = (size_t)(m / 16 + 1) * part;
          if (end == all || end - gone >= size_t(3) << 20) {
            _mm_sfence();
            HIP_CHECK(hipMemcpyHtoDAsync((uint8_t*)in.get() + gone, s.get() + gone, end - gone, st_main()));
            gone = end;
          }
        }
        HIP_CHECK(hipEventRecord(stage_->sent, st_main()));
      }
      DBuf e((size_t)M * V * 4);
      kern::gemm_f32_ex({in.as<float>(), k, patch_w_.as<float>(), k, nullptr, e.as<float>(), V, M, V, k, start_.as<float>(), false, true}, st_main());
      kern::NormRowsArgs a;
      a.x = e.as<float>(); a.ldx = V; a.M = M; a.D = V; a.w = pre_.w.as<float>(); a.b = pre_.b.as<float>(); a.eps = pre_.eps;
      a.z = x.as<float>(); a.ldz = ld;
      kern::norm_rows(a, st_main());
    }
    show("embed", x, M, V, ld, false);
    Vit::Work w;
    const int L = vit_->layers();
    for (int i = 0; i < L;) {
      const bool g = std::find(opt_.global.begin(), opt_.global.end(), i) != opt_.global.end();
      int j = i + 1;
      while (!dump && j < L && (std::find(opt_.global.begin(), opt_.global.end(), j) != opt_.global.end()) == g) j++;
      vit_->run(x.as<float>(), g ? whole_ : windows_, i, j, w);
      if (dump) show(strf("block%d", i), x, M, V, ld, false);
      i = j;
    }
    kern::NormRowsArgs a;  // to the picture's order, bf16
    a.x = x.as<float>(); a.ldx = ld; a.M = M; a.D = V; a.idx = back_.as<int>(); a.y = map.x.as<bf16_t>(); a.ldy = V;
    kern::norm_rows(a, st_main());
  }
  for (int i = 0; i < 3; i++) {
    if (words) { p.words[i] = nw_.level(i, map); show(strf("fpn%d", i), p.words[i]); }
    if (follow) { p.follow[i] = many().level(i, map); show(strf("tfpn%d", i), p.follow[i]); }
    if (clicks) clicks_level(p, i, map);
  }
  if (follow) p.map = std::move(map);
  return p;
}
void Sam3::clicks_level(Picture& p, int i, const Map& map) const {
  p.clicks[i] = nc_.level(i, map);
  if (i < 2) p.clicks[i] = click_.fine(i, p.clicks[i]);
  show(strf("cfpn%d", i), p.clicks[i]);
}
void Sam3::add_clicks(Picture& p) const {
  if (p.clicks[2].x) return;
  if (!p.map.x) FAIL("SAM 3: a picture without the clicks' pyramid");
  for (int i = 0; i < 3; i++) clicks_level(p, i, p.map);
}
const sam3::ManyNet& Sam3::many() {
  if (!many_) {
    if (!has_clicks_ || !f_.multiplex) FAIL("SAM 3.1: loaded without its video tracker");
    many_ = std::make_shared<sam3::ManyNet>();
    many_->load(*st_, f_, gh_, opt_.size);
  }
  return *many_;
}

// ---------------- prompts ----------------
std::vector<int> Sam3::tokens_of(const std::vector<int>& plain) {
  std::vector<int> t = {kStart};
  t.insert(t.end(), plain.begin(), plain.begin() + std::min<size_t>(plain.size(), kContext - 2));
  t.push_back(kEnd);
  return t;
}

// the words' rows [n][256]. A row reads the ones before it only, so the padding behind them is left out
void Sam3::text(const std::vector<int>& tokens, bf16_t* out) {
  const int n = (int)tokens.size(), W = clip_->dim();
  const int64_t ld = clip_->ldx();
  if (n && tokens == said_) {
    HIP_CHECK(hipMemcpyDtoDAsync(out, said_rows_.get(), said_rows_.size(), st_main()));
    return;
  }
  if (n < 1 || (size_t)n * W > tpos_.size()) FAIL("SAM 3: %d tokens of text", n);
  // (a table of any type the file has it in: a row at a time)
  HostTable table;
  table.open(*st_, f_.det + "text_encoder.text_model.embeddings.token_embedding.weight");
  if (table.cols != W) FAIL("SAM 3: words of %d for a width of %d", table.cols, W);
  std::vector<float> r((size_t)n * ld, 0.f);
  for (int i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= table.rows) FAIL("SAM 3: token %d of %lld", tokens[i], (long long)table.rows);
    table.row(tokens[i], &r[(size_t)i * ld]);
    for (int k = 0; k < W; k++) r[(size_t)i * ld + k] += tpos_[(size_t)i * W + k];
  }
  DBuf x = upload(r);
  std::vector<int> lo(n, 0), hi(n);
  for (int i = 0; i < n; i++) hi[i] = i + 1;
  const VitSeq seq = clip_->seq(n, {}, lo, hi);
  Vit::Work w;
  clip_->run(x.as<float>(), seq, 0, clip_->layers(), w);
  DBuf y((size_t)n * W * 2);
  kern::NormRowsArgs a;
  a.x = x.as<float>(); a.ldx = ld; a.M = n; a.D = W; a.w = tnorm_.w.as<float>(); a.b = tnorm_.b.as<float>(); a.eps = tnorm_.eps; a.y = y.as<bf16_t>(); a.ldy = W;
  kern::norm_rows(a, st_main());
  gemm(tproj_, y.as<bf16_t>(), W, n, out, D);
  said_ = tokens;
  said_rows_ = DBuf((size_t)n * D * 2);
  HIP_CHECK(hipMemcpyDtoDAsync(said_rows_.get(), out, said_rows_.size(), st_main()));
}

// the examples' rows, points, boxes, then the class token (there also without any)
void Sam3::geometry(const Picture& p, const Prompt& q, bf16_t* out) {
  const int np = (int)q.points.size(), nb = (int)q.boxes.size(), n = np + nb + 1, M = gh_ * gw_;
  const Map& f = p.words[2];
  if (np && !has_points_) FAIL("SAM 3: this file's detector takes no points (transformers leaves them out); give a box");
  std::vector<float> r((size_t)n * D, 0.f);
  constexpr float k2pi = 6.283185307179586f;
  std::vector<float> places, corners;
  for (int i = 0; i < np; i++) {
    const Point& a = q.points[i];
    float* o = &r[(size_t)i * D];
    const float xy[2] = {a.x, a.y};
    pt_xy_.add(xy, o);
    std::vector<float> s(D);
    sine128(a.x * k2pi, &s[0]);
    sine128(a.y * k2pi, &s[128]);
    pt_sine_.add(s.data(), o);
    for (int k = 0; k < D; k++) o[k] += label_[(size_t)a.positive * D + k];
    places.insert(places.end(), {2 * a.x - 1, 2 * a.y - 1});
  }
  for (int i = 0; i < nb; i++) {
    const Box& a = q.boxes[i];
    float* o = &r[(size_t)(np + i) * D];
    const float v[4] = {a.cx, a.cy, a.w, a.h};
    box_xywh_.add(v, o);
    std::vector<float> s(D + 2);
    sine128(a.cy * k2pi, &s[0]);
    sine128(a.cx * k2pi, &s[128]);
    s[D] = a.h; s[D + 1] = a.w;
    box_sine_.add(s.data(), o);
    for (int k = 0; k < D; k++) o[k] += label_[(size_t)a.positive * D + k];
    corners.insert(corners.end(), {(a.cx - a.w / 2) * gw_, (a.cy - a.h / 2) * gh_, (a.cx + a.w / 2) * gw_, (a.cy + a.h / 2) * gh_});
  }
  std::copy(cls_.begin(), cls_.end(), &r[(size_t)(n - 1) * D]);
  DBuf x = upload(r), y((size_t)n * D * 2);
  if (np + nb) {
    DBuf m((size_t)M * D * 2);
    kern::layernorm(f.x.get(), true, D, M, D, gpre_.w.as<float>(), gpre_.b.as<float>(), gpre_.eps, m.as<bf16_t>(), D, st_main());
    if (np) {
      const DBuf g = upload(places);
      DBuf s((size_t)np * D * 2);
      kern::SampleArgs a;
      a.x = m.as<bf16_t>(); a.H = gh_; a.W = gw_; a.C = a.Cp = D; a.grid = g.as<float>(); a.N = np; a.norm = true; a.y = s.as<bf16_t>();
      kern::sample(a, st_main());
      gemm(pt_pool_, s.as<bf16_t>(), D, np, x.get(), D, kern::OutMode::AddF32);
    }
    if (nb) {
      const DBuf g = upload(corners);
      const int K = box_pool_.K;
      DBuf s((size_t)nb * K * 2);
      kern::RoiArgs a;
      a.x = m.as<bf16_t>(); a.H = gh_; a.W = gw_; a.C = a.Cp = D; a.boxes = g.as<float>(); a.R = nb; a.oh = a.ow = (int)std::lround(std::sqrt((double)K / D)); a.y = s.as<bf16_t>();
      kern::roi_align(a, st_main());
      gemm(box_pool_, s.as<bf16_t>(), K, nb, x.as<float>() + (size_t)np * D, D, kern::OutMode::AddF32);
    }
  }
  rows_bf16(x.as<float>(), n, D, y.as<bf16_t>());
  gemm(gfinal_, y.as<bf16_t>(), D, n, x.get(), D, kern::OutMode::StoreF32);
  gnorm_.run(x.as<float>(), n, D, true);
  // ---- three layers: the prompt to itself, to the picture, feed-forward ----
  DBuf fk((size_t)M * D * 2);
  kern::add_bf16(f.x.as<bf16_t>(), pos_.as<bf16_t>(), fk.as<bf16_t>(), (int64_t)M * D, st_main());
  const DBuf k = heads(gk_, fk.as<bf16_t>(), D, M), v = heads(gv_, f.x.as<bf16_t>(), D, M);
  for (size_t i = 0; i < geo_.size(); i++) {
    const GeoLayer& l = geo_[i];
    l.n1.run(x.as<float>(), n, D, false, y.as<bf16_t>());
    const DBuf s = heads(l.qkv, y.as<bf16_t>(), D, n);
    attend({s, 3 * D}, n, {s, 3 * D, D}, {s, 3 * D, 2 * D}, n, D, kHeads, l.o1, x.as<float>());
    l.n2.run(x.as<float>(), n, D, false, y.as<bf16_t>());
    const DBuf c = heads(l.q, y.as<bf16_t>(), D, n);
    attend({c, D}, n, {k, gk_.N, (int)i * D}, {v, gv_.N, (int)i * D}, M, D, kHeads, l.o2, x.as<float>());
    l.n3.run(x.as<float>(), n, D, false, y.as<bf16_t>());
    const DBuf h = gemm(l.up, y.as<bf16_t>(), D, n, kern::Act::Relu);
    gemm(l.down, h.as<bf16_t>(), l.up.N, n, x.get(), D, kern::OutMode::AddF32);
  }
  gout_.run(x.as<float>(), n, D, false, out);
}

// ---------------- the detector ----------------
// the picture's rows [M][256] fp32 behind the fusion layers
DBuf Sam3::fuse(const Picture& p, const DBuf& prompt, int P) {
  const int M = gh_ * gw_;
  DBuf x((size_t)M * D * 4), y((size_t)M * D * 2), yp((size_t)M * D * 2);
  kern::bf16_to_f32(p.words[2].x.as<bf16_t>(), x.as<float>(), (int64_t)M * D, st_main());
  const DBuf kv = heads(enc_pkv_, prompt.as<bf16_t>(), D, P);
  for (size_t i = 0; i < enc_.size(); i++) {
    const EncLayer& l = enc_[i];
    l.n1.run(x.as<float>(), M, D, false, y.as<bf16_t>(), pos_.as<bf16_t>(), yp.as<bf16_t>());
    {
      const DBuf qk = heads(l.qk, yp.as<bf16_t>(), D, M), v = heads(l.v, y.as<bf16_t>(), D, M);
      attend({qk, 2 * D}, M, {qk, 2 * D, D}, {v, D}, M, D, kHeads, l.o1, x.as<float>());
    }
    l.n2.run(x.as<float>(), M, D, false, y.as<bf16_t>());
    {
      const DBuf q = heads(l.q, y.as<bf16_t>(), D, M);
      const int c = (int)i * 2 * D;
      attend({q, D}, M, {kv, enc_pkv_.N, c}, {kv, enc_pkv_.N, c + D}, P, D, kHeads, l.o2, x.as<float>());
    }
    l.n3.run(x.as<float>(), M, D, false, y.as<bf16_t>());
    const DBuf h = gemm(l.up, y.as<bf16_t>(), D, M, kern::Act::Relu);
    gemm(l.down, h.as<bf16_t>(), l.up.N, M, x.get(), D, kern::OutMode::AddF32);
    if (dump) show(strf("enc%d", (int)i), x, M, D, D, false);
  }
  return x;
}

// x [1 + Q][256] fp32: the presence token's row and the queries' behind the last layer; hs: the queries' normed, bf16; box [Q][4]: the refined boxes
void Sam3::decode(const DBuf& mem, const DBuf& prompt, int P, DBuf& x, DBuf& hs, DBuf& box) {
  const int M = gh_ * gw_, N = 1 + Q_, side = kSide, F = (int)(dec_[0].b1.size() / 4);
  x = DBuf((size_t)N * D * 4);
  hs = DBuf((size_t)Q_ * D * 2);
  box = DBuf((size_t)Q_ * 16);
  HIP_CHECK(hipMemcpyDtoDAsync(x.get(), queries_.get(), x.size(), st_main()));
  HIP_CHECK(hipMemcpyDtoDAsync(box.get(), ref_.get(), box.size(), st_main()));
  DBuf mk, mv;
  {
    DBuf y((size_t)M * D * 2), yp((size_t)M * D * 2);
    rows_bf16(mem.as<float>(), M, D, y.as<bf16_t>(), pos_.as<bf16_t>(), yp.as<bf16_t>());
    mk = heads(dec_mk_, yp.as<bf16_t>(), D, M);
    mv = heads(dec_mv_, y.as<bf16_t>(), D, M);
  }
  const DBuf tkv = heads(dec_tkv_, prompt.as<bf16_t>(), D, P);
  DBuf y((size_t)N * D * 2), yp((size_t)N * D * 2), qp((size_t)N * D * 2), h((size_t)N * F * 4);
  DBuf sine((size_t)Q_ * 512 * 2), dy((size_t)Q_ * gh_ * side * 2), dx((size_t)Q_ * gw_ * side * 2);
  qp.zero();  // (the presence token has no place)
  kern::BoxStepArgs bs;
  bs.box = box.as<float>(); bs.Q = Q_; bs.sine = sine.as<bf16_t>(); bs.lds = 512; bs.dy = dy.as<bf16_t>(); bs.dx = dx.as<bf16_t>(); bs.kh = gh_; bs.kw = gw_; bs.ldd = side;
  kern::box_step(bs, st_main());
  const bf16_t* pos = qp.as<bf16_t>();
  float* xp = x.as<float>();
  for (size_t i = 0; i < dec_.size(); i++) {
    const DecLayer& l = dec_[i];
    ref_head_.run(sine.as<bf16_t>(), 512, Q_, qp.as<bf16_t>() + D, D);
    const DBuf by = bias_y_.run(dy.as<bf16_t>(), side, Q_ * gh_), bx = bias_x_.run(dx.as<bf16_t>(), side, Q_ * gw_);
    if (dump) {
      show(strf("qpos%d", (int)i), qp, N, D, D, true);
      show(strf("biasy%d", (int)i), by, Q_ * gh_, kHeads, bias_y_.N(), true);
      show(strf("biasx%d", (int)i), bx, Q_ * gw_, kHeads, bias_x_.N(), true);
    }
    rows_bf16(xp, N, D, y.as<bf16_t>(), pos, yp.as<bf16_t>());
    {
      const DBuf qk = heads(l.qk, yp.as<bf16_t>(), D, N), v = heads(l.v, y.as<bf16_t>(), D, N);
      attend({qk, 2 * D}, N, {qk, 2 * D, D}, {v, D}, N, D, kHeads, l.o1, xp);
    }
    l.self.run(xp, N, D, true, nullptr, pos, yp.as<bf16_t>());
    {
      const DBuf q = heads(l.tq, yp.as<bf16_t>(), D, N);
      const int c = (int)i * 2 * D;
      attend({q, D}, N, {tkv, dec_tkv_.N, c}, {tkv, dec_tkv_.N, c + D}, P, D, kHeads, l.to, xp);
    }
    l.text.run(xp, N, D, true, nullptr, pos, yp.as<bf16_t>());
    {
      const DBuf q = heads(l.mq, yp.as<bf16_t>(), D, N);
      const Bias b{by.as<bf16_t>(), bx.as<bf16_t>(), gh_, gw_, 1, bias_y_.N()};
      attend({q, D}, N, {mk, dec_mk_.N, (int)i * D}, {mv, dec_mv_.N, (int)i * D}, M, D, kHeads, l.mo, xp, b);
    }
    l.vision.run(xp, N, D, true);
    kern::gemm_f32_ex({xp, D, l.w1.as<float>(), D, l.b1.as<float>(), h.as<float>(), F, N, F, D, nullptr, true}, st_main());
    kern::gemm_f32(h.as<float>(), F, l.w2.as<float>(), F, l.b2.as<float>(), xp, D, N, D, F, true, st_main());
    l.mlp.run(xp, N, D, true);
    if (dump) show(strf("dec%d", (int)i), x, N, D, D, false);
    // ---- the boxes a step nearer ----
    dnorm_.run(xp + D, Q_, D, false, hs.as<bf16_t>());
    const DBuf d = box_head_.run(hs.as<bf16_t>(), D, Q_);
    bs.d = d.as<bf16_t>(); bs.ld = box_head_.N();
    if (i + 1 == dec_.size()) bs.sine = nullptr;
    kern::box_step(bs, st_main());
    if (dump) show(strf("box%d", (int)i), box, Q_, 4, 4, false);
  }
}

// the mask head's map from the fused rows (mem is written) and the pyramid's two finer levels
Map Sam3::mask_map(const Picture& p, DBuf& mem, const DBuf& prompt, int P) {
  const int M = gh_ * gw_;
  {
    DBuf y((size_t)M * D * 2);
    mnorm_.run(mem.as<float>(), M, D, false, y.as<bf16_t>());
    const DBuf q = heads(mq_, y.as<bf16_t>(), D, M), kv = heads(mkv_, prompt.as<bf16_t>(), D, P);
    attend({q, D}, M, {kv, 2 * D}, {kv, 2 * D, D}, P, D, kHeads, mo_, mem.as<float>());
  }
  Map a = new_map(2 * gh_, 2 * gw_, D), c;
  DBuf stats;
  kern::PyramidArgs s;
  s.x = mem.get(); s.x32 = true; s.ldx = s.C = D; s.H = gh_; s.W = gw_; s.u = 2; s.add = p.words[1].x.as<bf16_t>(); s.y = a.x.as<bf16_t>();
  kern::pyramid_step(s, st_main());
  for (int i = 0; i < 2; i++) {
    c = conv_map(mconv_[i], a);
    const int64_t px = (int64_t)c.H * c.W;
    const size_t n = kern::group_norm_scratch(px, D) / 4;  // (the last 2 D: scales and shifts)
    stats = DBuf(n * 4);
    kern::group_norm_stats(c.x.as<bf16_t>(), px, D, D, 8, gnw_[i].as<float>(), gnb_[i].as<float>(), 1e-5f, stats.as<float>(), st_main());
    s.x = c.x.get(); s.x32 = false; s.H = c.H; s.W = c.W; s.u = i ? 1 : 2; s.sc = stats.as<float>() + n - 2 * D; s.sh = s.sc + D;
    s.add = i ? nullptr : p.words[0].x.as<bf16_t>();
    a = new_map(c.H * s.u, c.W * s.u, D);
    s.y = a.x.as<bf16_t>();
    kern::pyramid_step(s, st_main());
  }
  show("pixels", a);
  return pixel_map(inst_, a, D);
}

static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float Sam3::Found::score(int q) const { return sigmoid(logit[q]) * sigmoid(presence); }

Sam3::Found Sam3::detect(const Picture& p, const Prompt& q) {
  if (!has_words_ || !p.words[2].x) FAIL("SAM 3: no detector features of this picture");
  const int T = (int)q.tokens.size(), G = (int)(q.points.size() + q.boxes.size()) + 1, P = T + G;
  DBuf prompt((size_t)P * D * 2);
  text(q.tokens, prompt.as<bf16_t>());
  geometry(p, q, prompt.as<bf16_t>() + (size_t)T * D);
  show("prompt", prompt, P, D, D, true);
  DBuf mem = fuse(p, prompt, P), x, box;
  Found f;
  f.Q = Q_;
  decode(mem, prompt, P, x, f.hs, box);
  show("hs", f.hs, Q_, D, D, true);
  // ---- scores: the queries against the mean of the prompt's rows ----
  DBuf t((size_t)P * D * 4), qs((size_t)Q_ * D * 4);
  kern::bf16_to_f32(prompt.as<bf16_t>(), t.as<float>(), (int64_t)P * D, st_main());
  text_mlp_.run(prompt.as<bf16_t>(), D, P, t.get(), D, kern::OutMode::AddF32);
  tmlp_norm_.run(t.as<float>(), P, D, true);
  gemm(query_proj_, f.hs.as<bf16_t>(), D, Q_, qs.get(), D, kern::OutMode::StoreF32);
  f.pixels = mask_map(p, mem, prompt, P);  // (runs while the host waits for the scores)
  const std::vector<float> tr = download<float>(t.get(), (size_t)P * D), qr = download<float>(qs.get(), (size_t)Q_ * D);
  std::vector<float> row = download<float>(x.get(), (size_t)D), mean(D, 0.f);
  f.box = download<float>(box.get(), (size_t)Q_ * 4);
  for (int i = 0; i < P; i++)
    for (int d = 0; d < D; d++) mean[d] += tr[(size_t)i * D + d];
  for (float& v : mean) v /= P;
  const std::vector<float> w = text_proj_.run(mean);
  f.logit.resize(Q_);
  for (int i = 0; i < Q_; i++) {
    float s = 0.f;
    for (int d = 0; d < D; d++) s += w[d] * qr[(size_t)i * D + d];
    f.logit[i] = std::clamp(s / std::sqrt((float)D), -12.f, 12.f);
  }
  {  // the presence token's row: LayerNorm, three linears
    double m = 0, v = 0;
    for (float a : row) m += a;
    m /= D;
    for (float a : row) v += (a - m) * (a - m);
    const double r = 1.0 / std::sqrt(v / D + 1e-5);
    for (int d = 0; d < D; d++) row[d] = (float)((row[d] - m) * r) * pres_w_[d] + pres_b_[d];
    f.presence = presence_.run(row)[0];
  }
  return f;
}

DBuf Sam3::mask_logits(const Found& f, const std::vector<int>& ids, int& stride) const {
  const int n = (int)ids.size(), N = pad32(n);
  stride = N;
  // (the queries are the weights of the last product here: written as such)
  const kern::Layout wl = sched::weight_layout(sched::WeightUse::Encoder, kern::DT::BF16, D * 2, kern::DT::BF16);
  DBuf pick((size_t)n * D * 2), e((size_t)kern::lay_bytes(wl, N, D * 2)), y((size_t)f.pixels.H * f.pixels.W * N * 4);
  const DBuf idx = upload(ids);
  kern::gather_rows_d(f.hs.get(), pick.get(), idx.as<int>(), n, D * 2, st_main());
  if (N != n) e.zero();
  mask_embed_.run(pick.as<bf16_t>(), D, n, e.get(), D, kern::OutMode::StoreBF16, wl);
  kern::GemmOut o;
  o.out = y.get(); o.ldo = N; o.mode = kern::OutMode::StoreF32;
  const sched::AsmGemmScope asm_(wl == kern::Layout::Frag);
  rt::gemm_bf16(f.pixels.x.as<bf16_t>(), D, e.as<bf16_t>(), D, f.pixels.H * f.pixels.W, N, D, o, st_main(), wl);
  return y;
}

std::vector<uint8_t> Sam3::mask_of(const DBuf& logits, int stride, int c, int gh, int gw, int H, int W) { return std::move(masks_of(logits, stride, c, 1, gh, gw, H, W)[0]); }
std::vector<std::vector<uint8_t>> Sam3::masks_of(const DBuf& logits, int stride, int c, int n, int gh, int gw, int H, int W) {
  const size_t mb = (size_t)kern::mask_bytes(H, W);
  std::vector<std::vector<uint8_t>> r;
  constexpr int kAt = 16;                    // at once
  DBuf m(mb * std::min(n, kAt));
  for (int i = 0; i < n; i += kAt) {
    kern::MaskArgs a;
    a.x = logits.as<float>(); a.ldx = stride; a.H = gh; a.W = gw; a.c = c + i; a.n = std::min(n - i, kAt); a.Ho = H; a.Wo = W; a.y = m.as<uint8_t>();
    kern::mask_resize(a, st_main());
    for (int j = 0; j < a.n; j++) r.push_back(download<uint8_t>(m.as<uint8_t>() + j * mb, (size_t)H * W));
  }
  return r;
}

// ---------------- clicks ----------------
ClickHead::Out Sam3::click_raw(const Picture& p, const Clicks& c) const {
  if (!has_clicks_ || !p.clicks[2].x) FAIL("SAM 3: no features for clicks of this picture");
  if (!c.mask.empty() && c.mask.size() != (size_t)16 * gh_ * gw_) FAIL("SAM 3: an earlier mask of %zu values", c.mask.size());
  std::vector<ClickHead::Point> q;
  const float s = (float)opt_.size;
  if (c.has_box) q = {{c.box[0] * s, c.box[1] * s, 2}, {c.box[2] * s, c.box[3] * s, 3}};
  for (auto& a : c.points) q.push_back({a.x * s, a.y * s, a.positive ? 1 : 0});
  return click_.run(p.clicks[2].x.as<bf16_t>(), no_memory_.data(), p.clicks[0], p.clicks[1], q, c.mask.empty() ? nullptr : c.mask.data());
}

std::vector<Sam3::Answer> Sam3::click(const Picture& p, const Clicks& c, bool several, float* object) const {
  const ClickHead::Out o = click_raw(p, c);
  if (object) *object = o.object;
  const int first = several ? 1 : click_.single(o), n = several ? 3 : 1, stride = n > 1 ? 4 : 1;
  std::vector<Answer> r(n);
  const int S = 4 * gh_;
  const size_t px = (size_t)S * S;
  const std::vector<float> maps = click_.logits(o, first, n);
  std::vector<float> filled(px * stride, 0.f);  // side by side
  for (int i = 0; i < n; i++) {
    std::vector<float>& l = r[i].logits;
    l.assign(maps.begin() + i * px, maps.begin() + (i + 1) * px);
    small_regions(l.data(), S, S, false, 256, 10.f);  // (holes: the official predictor's step before it resizes)
    for (size_t k = 0; k < px; k++) filled[k * stride + i] = l[k];
    for (size_t k = 0; k < px; k++) l[k] = std::clamp(maps[i * px + k], -32.f, 32.f);
    r[i].score = o.iou[first + i];
  }
  std::vector<std::vector<uint8_t>> m = masks_of(upload(filled), stride, 0, n, S, S, p.H, p.W);
  for (int i = 0; i < n; i++) r[i].mask = std::move(m[i]);
  return r;
}

std::vector<Sam3::Object> Sam3::find(const Picture& p, const Prompt& q, float threshold) {
  const Found f = detect(p, q);
  std::vector<int> ids;
  for (int i = 0; i < f.Q; i++)
    if (f.score(i) > threshold) ids.push_back(i);
  std::vector<Object> r(ids.size());
  if (ids.empty()) return r;
  int stride;
  const DBuf m = mask_logits(f, ids, stride);
  std::vector<std::vector<uint8_t>> all = masks_of(m, stride, 0, (int)ids.size(), f.pixels.H, f.pixels.W, p.H, p.W);
  for (size_t i = 0; i < ids.size(); i++) {
    const float* b = &f.box[(size_t)ids[i] * 4];
    r[i].score = f.score(ids[i]);
    r[i].box[0] = (b[0] - b[2] / 2) * p.W; r[i].box[1] = (b[1] - b[3] / 2) * p.H;
    r[i].box[2] = (b[0] + b[2] / 2) * p.W; r[i].box[3] = (b[1] + b[3] / 2) * p.H;
    r[i].mask = std::move(all[i]);
  }
  return r;
}

}  // namespace korat
