// Vision encoders that are a plain transformer over patches with one of the usual mergers behind it: a family is its options (TowerMore) and the names in its file.
//   Pixtral            Mistral's: RMSNorm + SwiGLU without biases, RoPE by rows and columns, 2 x 2 patches through a convolution and two linears
//   Muse ViT           Muse Glimmer: windows of 32 x 32 patches in most blocks, learned positions stretched and RoPE, two frames a patch; three linears. 1.5 (`use_ij_pos_encoding`): positions upright; a
//                      video's patches 2 x 2 averaged behind the last norm (`video_compression_ratio` 4: llama.cpp tools/mtmd/models/muse-glimmer.cpp, vLLM models/muse_glimmer _pool_video_features;
//                      transformers 5.26 has neither). Its folders' other formats: models/stored_forms.h
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <tuple>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/parallel.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "llm/tower.h"
#include "models/layers.h"
#include "runtime/ops.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {
template <class T>
T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  return it == j.end() || it->is_null() ? def : it->get<T>();
}

// The names of a family's tensors: behind the tower's root, behind the merger's
struct Names {
  const char* family;
  const char *patch, *pre, *pos;                     // ("": none)
  VitNames block;
  const char *key, *norm, *conv, *a, *b;             // the merger: a tensor by which its root is found; its norm, its convolution, its linears
};
VitNames block(const char* at, const char* n1, const char* n2, std::vector<std::string> qkv, const char* out, std::vector<std::string> up, const char* down, const char* s1 = "", const char* s2 = "") {
  VitNames n;
  n.block = at; n.norm1 = n1; n.norm2 = n2; n.qkv = std::move(qkv); n.out = out; n.up = std::move(up); n.down = down; n.scale1 = s1; n.scale2 = s2;
  return n;
}
const std::vector<Names>& families() {
  static const std::vector<Names> f = {
      {"Pixtral", "patch_conv", "ln_pre", "",
       block("transformer.layers.", "attention_norm", "ffn_norm", {"attention.q_proj", "attention.k_proj", "attention.v_proj"}, "attention.o_proj", {"feed_forward.gate_proj", "feed_forward.up_proj"}, "feed_forward.down_proj"),
       "patch_merger.merging_layer.weight", "norm", "patch_merger.merging_layer", "linear_1", "linear_2"},
      {"Pixtral (Mistral)", "patch_conv", "ln_pre", "",  // (NemoChonk: Mistral's own names)
       block("transformer.layers.", "attention_norm", "ffn_norm", {"attention.wq", "attention.wk", "attention.wv"}, "attention.wo", {"feed_forward.w1", "feed_forward.w3"}, "feed_forward.w2"),
       "patch_merger.merging_layer.weight", "pre_mm_projector_norm", "patch_merger.merging_layer", "vision_language_adapter.w_in", "vision_language_adapter.w_out"},
      {"Muse ViT", "patch_embedder.patch_embedding", "ln_pre", "patch_embedder.position_embedding_table",
       block("layers.", "norm1", "norm2", {"attn.q_proj", "attn.k_proj", "attn.v_proj"}, "attn.proj", {"mlp.fc1"}, "mlp.fc2"),
       "vision_projection.weight", "vision_tower.ln_post", "vision_adapter.fc1", "vision_adapter.fc2", "vision_projection"},
  };
  return f;
}
const Names& names_of(const std::string& family) {
  for (const Names& n : families())
    if (family == n.family) return n;
  FAIL("internal: no vision encoder %s", family.c_str());
}
}  // namespace

void mistral_config(json* j) {
  if (!j->is_object() || !j->contains("vision_encoder") || !(*j)["vision_encoder"].is_object() || j->contains("vision_config") || !j->contains("dim")) return;
  json v = (*j)["vision_encoder"], c = json::object();
  v["model_type"] = "mistral_pixtral";
  c["model_type"] = "nemochonk";
  c["hidden_size"] = (*j)["dim"];
  for (const char* k : {"image_token_id", "image_break_token_id", "image_end_token_id"}) c[k] = v.at(k);
  c["vision_config"] = v;
  *j = c;
}
std::string config_beside(const std::string& dir) {
  std::error_code ec;
  const std::string a = dir + "/config.json", b = dir + "/params.json";
  return !std::filesystem::exists(a, ec) && std::filesystem::exists(b, ec) ? b : a;
}

std::string mmproj_beside(const std::string& model, json* j) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(model);
  std::string main;
  if (p.extension() == ".gguf") main = model;
  else if (fs::is_directory(p, ec) && !fs::exists(config_beside(model), ec))
    for (auto& e : fs::directory_iterator(p, ec)) {
      const fs::path q = pak::model_name(e.path().string());
      const std::string n = q.filename().string();
      if (q.extension() == ".gguf" && n.rfind("mmproj", 0) && n.rfind("mtp-", 0)) main = q.string();
    }
  if (main.empty() || !pak::there(main) || SafeTensors(main).meta("general.architecture") != "nemochonk") return "";
  std::vector<std::pair<int, std::string>> v;  // (16 bits before what was made of them)
  const fs::path at = fs::path(main).parent_path().empty() ? fs::path(".") : fs::path(main).parent_path();
  for (const fs::path& d : {at, at / ".."})  // (a file in parts lies in a folder below the others)
    if (v.empty())
      for (auto& e : fs::directory_iterator(d, ec)) {
        const fs::path q = pak::model_name(e.path().string());
        const std::string n = q.filename().string();
        if (n.find("mmproj") != std::string::npos && q.extension() == ".gguf") v.push_back({n.find("BF16") != std::string::npos ? 0 : n.find("16") != std::string::npos ? 1 : 2, q.string()});
      }
  std::sort(v.begin(), v.end());
  for (auto& [_, f] : v) {
    const SafeTensors st(f);
    if (st.meta("general.architecture") != "clip" || st.meta("clip.projector_type") != "pixtral") continue;
    auto num = [&](const char* k) { return std::stoi(st.meta(std::string("clip.vision.") + k, "0")); };
    *j = {{"dim", num("projection_dim")},
          {"vision_encoder", {{"image_token_id", 10}, {"image_break_token_id", 12}, {"image_end_token_id", 13}, {"hidden_size", num("embedding_length")}, {"intermediate_size", num("feed_forward_length")},
                              {"num_hidden_layers", num("block_count")}, {"num_attention_heads", num("attention.head_count")}, {"patch_size", num("patch_size")}, {"max_image_size", num("preproc_image_size")},
                              {"image_size", num("image_size")}, {"spatial_merge_size", num("spatial_merge_size")}, {"rope_theta", std::stod(st.meta("clip.rope.freq_base", "10000"))}, {"mm_projector_id", "patch_merge"},
                              {"add_pre_mm_projector_layer_norm", true}, {"adapter_bias", false}, {"projector_gelu_tanh_approximate", true}}}};
    mistral_config(j);
    return f;
  }
  return "";
}

bool load_tower_more(const json& top, const json& v, const json& t, TowerConfig* c) {
  const std::string mt = get<std::string>(v, "model_type", ""), all = get<std::string>(top, "model_type", "");
  TowerMore m;
  auto bad = [&](const char* what) { FAIL("%s: a vision encoder of a form this engine does not have (%s)", all.c_str(), what); };
  c->merge = get<int>(v, "spatial_merge_size", get<int>(top, "spatial_merge_size", 2));
  if (mt == "pixtral") {
    m.family = "Pixtral"; m.rms = m.swiglu = true; m.turn = TowerMore::Even; m.merge = TowerMore::Conv;
    m.merge_eps = (float)get<double>(t, "rms_norm_eps", 1e-6);
    if (get<std::string>(v, "hidden_act", "silu") != "silu") bad("activation");
  } else if (mt == "mistral_pixtral") {
    m.family = "Pixtral (Mistral)"; m.rms = m.swiglu = true; m.turn = TowerMore::Even; m.pairs = true; m.merge = TowerMore::Conv; m.merge_eps = 1e-5f;
    m.merge_tanh = get<bool>(v, "projector_gelu_tanh_approximate", false);
    if (get<std::string>(v, "mm_projector_id", "") != "patch_merge" || !get<bool>(v, "add_pre_mm_projector_layer_norm", false) || get<bool>(v, "adapter_bias", true) || get<int>(v, "num_channels", 3) != 3) bad("projector");
  } else if (mt == "muse_glimmer_vision") {
    m.family = "Muse ViT"; m.turn = TowerMore::Wh; m.from = 1; m.merge = TowerMore::Adapter;
    m.pos = get<bool>(v, "use_ij_pos_encoding", false) ? TowerMore::Upright : TowerMore::Turned;
    m.merge_eps = (float)get<double>(t, "rms_norm_eps", 1e-5);  // (of the norm behind the adapter; the blocks' and ln_post's is layer_norm_eps)
    m.eps = (float)get<double>(v, "layer_norm_eps", 1e-5);
    m.window = c->side = get<int>(v, "pos_emb_height", 32);
    m.pairs = get<bool>(v, "rope_pairs", false);  // (a GGUF file's rows of q and k: mmproj.cpp)
    const int ratio = get<int>(v, "video_compression_ratio", 1);
    while (m.pool * m.pool < ratio) m.pool++;
    c->merge = get<int>(v, "merge_size", 2);
    c->steps = get<int>(v, "patch_temporal", 2);
    const int L = get<int>(v, "num_hidden_layers", 50);
    if (v.contains("layer_types") && v["layer_types"].is_array())
      for (const json& k : v["layer_types"]) m.whole.push_back(k == "full_attention");
    else
      for (int i = 0; i < L; i++) m.whole.push_back(i % 4 == 3 || i == L - 1);
    if (get<std::string>(v, "hidden_act", "gelu") != "gelu" || get<std::string>(top, "projector_hidden_act", "gelu") != "gelu") bad("activation");
    if ((int)m.whole.size() != L || get<int>(v, "pos_emb_width", 32) != m.window || m.pool * m.pool != ratio || c->merge < 1 || m.window % (c->merge * m.pool) || c->steps != 2) bad("blocks, positions, video_compression_ratio");
  } else {
    return false;
  }
  c->kind = TowerConfig::More;
  auto num = [&](std::initializer_list<const char*> ks, int def) {
    for (const char* k : ks)
      if (v.contains(k) && v[k].is_number_integer()) return v[k].get<int>();
    return def;
  };
  c->dim = num({"embed_dim", "width", "hidden_size"}, 0);
  c->heads = num({"num_attention_heads", "heads", "num_heads"}, 0);
  c->layers = num({"num_hidden_layers", "layers", "depth"}, 0);
  c->ffn = num({"intermediate_size"}, 0);
  c->patch = num({"patch_size"}, 14);
  c->out = t.at("hidden_size");
  c->theta = get<double>(v, "rope_theta", 10000.0);
  if (v.contains("rope_parameters") && v["rope_parameters"].is_object()) c->theta = get<double>(v["rope_parameters"], "rope_theta", c->theta);
  if (c->dim < 1 || c->heads < 1 || c->dim % c->heads || ((c->dim / c->heads) % 16 && c->dim / c->heads != 72) || c->patch * c->patch * 3 % 4) bad("sizes");
  c->more = m;
  return true;
}

bool tower_more_names(const SafeTensors& st, TowerMore* m) {
  const Names& n = names_of(m->family);
  auto root = [&](const std::string& tail) -> std::string {
    for (auto& [name, info] : st.all())
      if (name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0) return name.substr(0, name.size() - tail.size());
    return "?";
  };
  m->root = root(std::string(n.patch) + ".weight");
  if (m->root == "?") m->root = root(std::string(n.patch) + ".weight.t0");  // (llama.cpp's mmproj: a patch's two frames apart)
  m->merger = root(n.key);
  return m->root != "?" && m->merger != "?";
}

// rows x [M][D] behind a LayerNorm, or an RMSNorm where the file has no bias
static void norm_run(const VitNorm& n, const float* x, int64_t ldx, int M, int D, bf16_t* y, int64_t ldy) {
  if (n.b) return n.run(x, ldx, M, D, y, ldy);
  kern::QuantArgs q;
  q.x = x; q.ldx = ldx; q.M = M; q.K = D; q.pro = kern::Pro::RMSNormW; q.vec = n.w.as<float>(); q.eps = n.eps; q.group = 0;
  q.xr = y; q.ldxr = ldy;
  kern::quant_rows(q, st_main());
}

void Tower::norm_rows(const VitNorm& n, float* x, int M) const {
  const int64_t ld = vit_.ldx();
  DBuf y((size_t)M * ld * 2);
  y.zero();
  norm_run(n, x, ld, M, c_.dim, y.as<bf16_t>(), ld);
  kern::bf16_to_f32(y.as<bf16_t>(), x, (int64_t)M * ld, st_main());
}

void Tower::load_more(std::shared_ptr<SafeTensors> st, size_t keep) {
  const TowerConfig& c = c_;
  const TowerMore& m = c.more;
  const Names& n = names_of(m.family);
  const WConv conv = prec_.conv();
  const std::string r = m.root, q = m.merger;
  const int D = c.dim, P = c.patch;
  auto norm = [&](VitNorm* v, const std::string& name, float eps) {
    if (st->has(name + ".bias")) return v->load(*st, name, eps);
    v->w = load_vec_f32(*st, name + ".weight");
    v->eps = eps;
  };
  {  // a patch's weights in the order of its pixels: frame, row, column, channel
    const std::string name = r + n.patch;
    const bool halves = !st->has(name + ".weight") && st->has(name + ".weight.t0");  // (llama.cpp's mmproj has the two frames apart)
    std::vector<float> w = st->to_f32(name + (halves ? ".weight.t0" : ".weight"));
    if (halves) {  // [D][3][P][P] twice -> a frame's channels
      const std::vector<float> a = std::move(w), b = st->to_f32(name + ".weight.t1");
      const size_t one = (size_t)3 * P * P;
      if (a.size() != D * one || b.size() != a.size()) FAIL("%s has another shape than its config says", name.c_str());
      for (int o = 0; o < D; o++) w.insert(w.end(), &a[o * one], &a[o * one] + one), w.insert(w.end(), &b[o * one], &b[o * one] + one);
    }
    const TInfo& i0 = st->info(name + (halves ? ".weight.t0" : ".weight"));
    const int F = (int)(w.size() / ((size_t)D * 3 * P * P));
    const bool deep3 = i0.shape.size() == 5;  // a 3-D convolution: a channel's frames, else a frame's channels
    if (w.size() != (size_t)D * F * 3 * P * P || i0.shape[0] != D || (F != 1 && F != c.steps && c.steps != 1)) FAIL("%s has another shape than its config says", name.c_str());
    const size_t A = (size_t)P * P, K = 3 * A;
    std::vector<float> all(w.size()), one((size_t)D * K, 0.f);  // `one`: the frames' sum (a still picture stands for all of them)
    for (int o = 0; o < D; o++)
      for (int f = 0; f < F; f++)
        for (int k = 0; k < 3; k++)
          for (size_t i = 0; i < A; i++) {
            const float x = w[(size_t)o * F * K + (deep3 ? k * F + f : f * 3 + k) * A + i];
            all[((size_t)o * F + f) * K + i * 3 + k] = x;
            one[(size_t)o * K + i * 3 + k] += x;
          }
    if (c.steps > 1) patch_w_ = upload(all, false), patch_w1_ = upload(one, false);
    else patch_w_ = upload(one, false);
    if (st->has(name + ".bias")) patch_b_ = upload(st->to_f32(name + ".bias"), false);
    if (m.pos != TowerMore::NoPos) {
      pos_ = st->to_f32(r + n.pos + ".weight");
      if (pos_.size() != (size_t)c.side * c.side * D) FAIL("%s%s: %zu values for %d x %d patches", r.c_str(), n.pos, pos_.size(), c.side, c.side);
    }
  }
  if (*n.pre) norm(&pre_, r + n.pre, m.eps);
  VitNames nm = n.block;
  nm.block = r + nm.block;
  VitShape sh;
  sh.heads = c.heads;
  sh.enc_ring = D / c.heads == 128;
  sh.rms = m.rms; sh.swiglu = m.swiglu; sh.eps = m.eps;
  // the merger
  if (m.merge != TowerMore::Each) {  // a convolution over 2 x 2 patches (an adapter's first linear) as a linear over their rows side by side: the file's columns are channels, then patches
    const std::string k = q + n.conv + ".weight";  // (with its adapters' changes: weight_rows32)
    const int u = c.merge * c.merge;
    const std::vector<int64_t> s = st->info(k).shape;
    if (s.size() != 2 || s[1] != (int64_t)u * D) FAIL("%s: shape", k.c_str());
    const std::vector<float> w = weight_rows32(*st, q + n.conv);
    Conv v;
    v.cin = v.cin_p = u * D; v.cout = (int)s[0]; v.cout_p = pad32((int)s[0]); v.k = 1;
    conv_weights(v, true, [&](int o, uint16_t* d) {
      for (int i = 0; i < u; i++)
        for (int j = 0; j < D; j++) d[(size_t)i * D + j] = f2bf(w[((size_t)o * D + j) * u + i]);
    });
    if (v.cout_p != s[0]) FAIL("%s: %d channels", k.c_str(), (int)s[0]);
    down_ = conv_linear(std::move(v));
  }
  if (m.merge == TowerMore::Adapter) ones_ = upload(std::vector<float>(c.out, 1.f), false);
  if (*n.norm) norm(&last_.norm, q + n.norm, m.merge == TowerMore::Adapter ? m.eps : m.merge_eps);
  if (*n.a) last_.a = load_linear(*st, q + n.a, conv);
  last_.b = load_linear(*st, q + n.b, conv);
  vit_.load(st, nm, sh, prec_, keep, "vision encoder");
  if (vit_.dim() != D || vit_.layers() != c.layers || last_.b.N != c.out) FAIL("the vision encoder is not its config's (%d blocks of %d, rows of %d)", vit_.layers(), vit_.dim(), last_.b.N);
}

// What a picture's size decides: its learned positions, its angles. o: the patch of each row
void Tower::grid_more(Grid& g, const std::vector<int>& o, int h, int w) const {
  const TowerMore& m = c_.more;
  const int D = c_.dim, S = c_.side, n = h * w;
  if (m.pos != TowerMore::NoPos) {  // F.grid_sample(align_corners=False, padding_mode="zeros")
    const int gw = m.pos == TowerMore::Turned ? h : w, gh = m.pos == TowerMore::Turned ? w : h;  // (Turned: the n-th patch of the picture has the n-th place of a picture of w rows of h)
    auto tap = [&](int i, int size, int at[2], float c[2]) {
      const float s = ((float)i + 0.5f) * (float)S / (float)size - 0.5f, f = std::floor(s);
      for (int k = 0; k < 2; k++) {
        at[k] = (int)f + k;
        c[k] = at[k] < 0 || at[k] >= S ? 0.f : std::max(0.f, 1.f - std::fabs(s - f - (float)k));
      }
    };
    parallel_for((n + 255) / 256, 8, [&](int b) {
      for (int r = b * 256; r < std::min(n, b * 256 + 256); r++) {
        int ay[2], ax[2];
        float cy[2], cx[2], *p = &g.pos[(size_t)r * D];
        tap(o[r] / gw, gh, ay, cy);
        tap(o[r] % gw, gw, ax, cx);
        for (int i = 0; i < 2; i++)
          for (int j = 0; j < 2; j++) {
            const float k = cy[i] * cx[j];
            if (k == 0.f) continue;
            const float* s = &pos_[((size_t)ay[i] * S + ax[j]) * D];
            for (int d = 0; d < D; d++) p[d] += k * s[d];
          }
      }
    });
  }
  if (m.turn == TowerMore::None) return;
  const int half = D / c_.heads / 2, q = half / 2;
  std::vector<float> inv(half);
  std::vector<int> axis(half);  // of each pair: 0 its row, 1 its column
  auto freq = [&](int i, int of) { return 1.f / std::pow((float)c_.theta, (float)i / (float)of); };
  for (int i = 0; i < half; i++) {
    axis[i] = m.turn == TowerMore::Wh ? 1 - i / q : i / q;
    inv[i] = m.turn == TowerMore::Wh ? freq(i % q, q) : freq(2 * (i % q) + i / q, half);
  }
  g.turn.resize((size_t)n * half * 2);
  for (int r = 0; r < n; r++)
    for (int i = 0; i < half; i++) {
      const float t = (float)(m.from + (axis[i] ? o[r] % w : o[r] / w)) * inv[i];
      g.turn[((size_t)r * half + i) * 2] = (float)std::cos((double)t);
      g.turn[((size_t)r * half + i) * 2 + 1] = (float)std::sin((double)t);
    }
}

void Tower::merge_more(float* x, const std::vector<Part>& parts, int deep, const std::vector<Picture>& v, std::vector<Rows>& out) {
  const TowerMore& m = c_.more;
  const int D = c_.dim, O = c_.out, u = c_.merge * c_.merge;
  const int64_t ld = vit_.ldx();
  const Merger& g = deep < 0 ? last_ : deep_[deep];
  const int pool = this->pool(v[parts[0].pic].frames), pp = pool * pool;
  int n = 0;
  for (const Part& p : parts) n += p.n / (u * pp);
  auto each = [&](auto&& f) {
    int at = 0;
    for (const Part& p : parts) f(x + (size_t)p.r0 * ld, p, at), at += p.n / (u * pp);
  };
  DBuf k((size_t)n * u * D * 2);
  if (pp > 1) {  // the mean of normed patches that lie side by side (`order`); its kernel takes up to 1280 columns, and columns know nothing of each other
    norm_rows(g.norm, x, parts.back().r0 + parts.back().n);
    each([&](const float* r, const Part& p, int at) {
      for (int c0 = 0, w = D > 1280 ? D / 2 : D; c0 < D; c0 += w) {
        kern::PoolRows a;
        a.x = r + c0; a.ldx = ld; a.M = p.n / pp; a.n = pp; a.C = w;
        a.y = k.as<bf16_t>() + (size_t)at * u * D + c0; a.ldy = D;
        kern::pool_rows(a, st_main());
      }
    });
  } else {
    each([&](const float* r, const Part& p, int at) { norm_run(g.norm, r, ld, p.n, D, k.as<bf16_t>() + (size_t)at * u * D, D); });
  }
  const bf16_t* in = k.as<bf16_t>();
  int64_t il = (int64_t)u * D;
  const bool adapter = m.merge == TowerMore::Adapter;
  DBuf j;
  if (m.merge != TowerMore::Each) {
    j = DBuf((size_t)n * down_.N * 2);
    kern::GemmOut o;
    o.out = j.get(); o.ldo = down_.N;
    if (adapter) o.act = kern::Act::GeluErf;
    linear_any(down_, in, il, n, o);
    in = j.as<bf16_t>();
    il = down_.N;
  }
  DBuf y((size_t)n * g.a.N * 2), z((size_t)n * O * 2);
  {
    kern::GemmOut o;
    o.out = y.get(); o.ldo = g.a.N; o.act = m.merge_tanh ? kern::Act::GeluTanh : kern::Act::GeluErf;
    linear_any(g.a, in, il, n, o, prec_.act(g.a.wt));
  }
  {
    kern::GemmOut o;
    DBuf t;
    if (adapter) t = DBuf((size_t)n * O * 4), o.mode = kern::OutMode::StoreF32;
    o.out = t ? t.get() : z.get(); o.ldo = O;
    linear_any(g.b, y.as<bf16_t>(), g.a.N, n, o, prec_.act(g.b.wt));
    if (t) {  // an RMSNorm without weights
      kern::QuantArgs q;
      q.x = t.get(); q.ldx = O; q.M = n; q.K = O; q.pro = kern::Pro::RMSNormW; q.vec = ones_.as<float>(); q.eps = m.merge_eps; q.group = 0; q.xr = z.as<bf16_t>(); q.ldxr = O;
      kern::quant_rows(q, st_main());
    }
  }
  const std::vector<uint16_t> all = download<uint16_t>(z.get(), (size_t)n * O);
  int at = 0;
  for (const Part& p : parts) {
    Rows& r = out[p.pic];
    const Picture& a = v[p.pic];
    std::tie(r.gh, r.gw) = shape(a.h, a.w, a.frames);
    const int rows = p.n / (u * pp);
    r.rows.assign(all.begin() + (size_t)at * O, all.begin() + (size_t)(at + rows) * O);
    if (m.window && a.w > m.window) {  // the windows' rows -> the picture's (one window's width: they are in order)
      const std::vector<int> o = order(a.h, a.w, a.frames);
      const int e = unit(a.frames);
      for (int i = 0; i < rows; i++) {
        const int first = o[(size_t)i * e * e];
        std::copy_n(all.begin() + (size_t)(at + i) * O, O, r.rows.begin() + ((size_t)(first / a.w / e) * r.gw + first % a.w / e) * O);
      }
    }
    at += rows;
  }
}

}  // namespace korat::llm
