#include "llm/tower.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "models/stored_forms.h"
#include "runtime/ops.h"

namespace korat::llm {

using json = nlohmann::json;

// ---------------- configuration ----------------
template <class T>
static T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  return it == j.end() || it->is_null() ? def : it->get<T>();
}

bool load_tower_config(const std::string& path, TowerConfig* c) {
  json top;  // (path: a file, or its text)
  if (!path.empty() && path[0] == '{') {
    top = json::parse(path, nullptr, false);
  } else {
    std::ifstream f(path);
    if (!f) return false;
    top = json::parse(f, nullptr, false);
  }
  mistral_config(&top);
  return load_tower_config(top, path, c);
}

bool load_tower_config(const json& top, const std::string& path, TowerConfig* c) {
  if (top.is_discarded() || !top.contains("vision_config") || !top["vision_config"].is_object()) return false;
  const json &v = top["vision_config"], &t = top.contains("text_config") && top["text_config"].is_object() ? top["text_config"] : top;
  const std::string mt = get<std::string>(v, "model_type", get<std::string>(top, "model_type", ""));
  auto is = [&](const char* p) { return mt.rfind(p, 0) == 0; };
  *c = TowerConfig();
  if (load_tower_more(top, v, t, c)) return true;
  auto bad = [&](const char* what) { FAIL("%s: a vision encoder of a form this engine does not have (%s)", path.c_str(), what); };
  if (is("qwen3_vl") || is("qwen3_5") || is("qwen4")) {  // (Qwen4's class is Qwen3.5's, line for line)
    c->kind = TowerConfig::Qwen;
    c->steps = get<int>(v, "temporal_patch_size", 2);
    c->merge = get<int>(v, "spatial_merge_size", 2);
    c->side = (int)lrint(std::sqrt((double)get<int>(v, "num_position_embeddings", 2304)));
    c->deep = get<std::vector<int>>(v, "deepstack_visual_indexes", is("qwen3_vl") ? std::vector<int>{8, 16, 24} : std::vector<int>());
    if (get<std::string>(v, "hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh") bad("activation");
  } else {
    return false;
  }
  c->dim = v.at("hidden_size");
  c->heads = v.contains("num_heads") ? v["num_heads"].get<int>() : v.at("num_attention_heads").get<int>();
  c->layers = v.contains("depth") ? v["depth"].get<int>() : v.at("num_hidden_layers").get<int>();
  c->ffn = v.at("intermediate_size");
  c->patch = get<int>(v, "patch_size", c->patch);
  c->out = t.at("hidden_size");
  if (v.contains("rope_parameters") && v["rope_parameters"].is_object()) c->theta = get<double>(v["rope_parameters"], "rope_theta", c->theta);
  const int hd = c->dim / c->heads;
  if (c->dim % c->heads || (hd != 64 && hd != 72) || c->merge != 2 || c->patch * c->patch * 3 % 4) bad("sizes");
  return true;
}

// ---------------- weights ----------------
namespace {
// The encoder's own linears as in the image engine: weights in fragments, the assembly GEMM (korat-llm turns that off for its matrices)
struct EncAsm {
  const bool was = sched::enc_asm();
  EncAsm() { sched::set_enc_asm(true); }
  ~EncAsm() { sched::set_enc_asm(was); }
};

// f(0 .. n - 1), up to T threads
template <class F>
void parallel_for(int n, int T, F&& f) {
  std::atomic<int> next{0};
  auto run = [&] { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
  std::vector<std::thread> th;
  for (int t = 1; t < std::min(T, n); t++) th.emplace_back(run);
  run();
  for (std::thread& t : th) t.join();
}

int up32(int n) { return (n + 31) / 32 * 32; }
constexpr int kPassRows = 8192;  // patches of several pictures that go through together
}  // namespace

size_t Tower::work(int patches) const {
  // (the rows between a block's linears in 16 bits, twice, and the sums, the residual, a norm's rows: 1024 / 4096 / 5476 / 16384 patches of Muse Glimmer's 72 / 288 / 417 / 890 MB, here 77 / 308 / 412 / 1233)
  const size_t block = (size_t)(4 * (double)c_.dim * c_.dim + (c_.more.swiglu ? 3.0 : 2.0) * c_.dim * c_.ffn) * 2;
  return (size_t)patches * (6 * c_.ffn + 14 * c_.dim) + 2 * block;
}

std::unique_ptr<Tower> Tower::open(const std::string& model, const std::string& config, const StagePrec& prec, size_t keep, bool later, const std::function<void(SafeTensors&)>& opened) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(model);
  const std::string cfg = !config.empty() ? config : config_beside((fs::is_directory(p, ec) ? p : p.parent_path()).string());
  TowerConfig c;
  json own;
  const std::string file = config.empty() ? mmproj_beside(model, &own) : "";
  if (file.empty() ? (cfg[0] != '{' && !fs::exists(cfg, ec)) || !load_tower_config(cfg, &c) : !load_tower_config(own, file, &c)) return nullptr;
  return open(file.empty() ? model : file, c, prec, keep, later, opened);
}

std::unique_ptr<Tower> Tower::open(const std::string& model, const TowerConfig& of, const StagePrec& prec, size_t keep, bool later, const std::function<void(SafeTensors&)>& opened) {
  auto T = std::make_unique<Tower>();
  TowerConfig& c = T->c_ = of;
  auto st = std::make_shared<SafeTensors>(model);
  auto pre = [&](const char* name) -> std::string {  // (published files; a single part saved on its own)
    for (const char* q : {"model.", ""})
      if (st->has(std::string(q) + name)) return q;
    return "?";
  };
  if (c.kind == TowerConfig::More) {
    if (!tower_more_names(*st, &c.more)) {
      LOGI("%s: the file has no vision encoder", model.c_str());
      return nullptr;
    }
    stored_forms(*st, true);  // (a matrix has its name and shape then, whatever it is stored in)
    if (opened) opened(*st);
    if (later) {
      T->there_ = false;
      return T;
    }
    Timer t;
    const EncAsm enc;
    T->prec_ = prec;
    T->load_more(st, keep);
    sync();
    LOGI("vision encoder: %s, loaded in %.0f ms", T->desc().c_str(), t.ms());
    return T;
  }
  stored_forms(*st);
  if (opened) opened(*st);
  const char* first = "visual.patch_embed.proj.weight";
  const bool halves = st->is_gguf();  // (llama.cpp's mmproj has the patches' two frames apart)
  const std::string m = pre(halves ? "visual.patch_embed.proj.weight.t0" : first);
  if (m == "?") {
    LOGI("%s: the file has no vision encoder", model.c_str());
    return nullptr;
  }
  if (later) {
    T->there_ = false;
    return T;
  }
  Timer t;
  const EncAsm enc;
  T->prec_ = prec;
  const WConv conv = prec.conv();
  const std::string v = m + "visual.";
  auto shape = [&](const std::string& n, std::vector<int64_t> s) {
    if (st->info(n).shape != s) FAIL("%s: %s has another shape than its config says", model.c_str(), n.c_str());
    return st->to_f32(n);
  };
  const int D = c.dim, P = c.patch;
  {  // a patch's weights in the order of its pixels: frame, row, column, channel
    std::vector<float> w;
    if (halves) {
      const std::vector<float> a = shape(m + first + ".t0", {D, 3, P, P}), b = shape(m + first + ".t1", {D, 3, P, P});
      for (size_t i = 0; i < a.size(); i += (size_t)P * P) w.insert(w.end(), &a[i], &a[i] + P * P), w.insert(w.end(), &b[i], &b[i] + P * P);
    } else {
      w = shape(m + first, {D, 3, c.steps, P, P});
    }
    const int n = c.steps * P * P, one = P * P * 3;
    std::vector<float> d(w.size());
    for (int o = 0; o < D; o++)
      for (int k = 0; k < 3; k++)
        for (int q = 0; q < n; q++) d[((size_t)o * n + q) * 3 + k] = w[((size_t)o * 3 + k) * n + q];
    w = std::move(d);
    T->patch_b_ = load_vec_f32(*st, m + std::string(first).substr(0, strlen(first) - 7) + ".bias");
    if (c.steps > 1) {
      std::vector<float> s((size_t)D * one, 0.f);
      for (int o = 0; o < D; o++)
        for (int q = 0; q < n * 3; q++) s[(size_t)o * one + q % one] += w[(size_t)o * n * 3 + q];
      T->patch_w1_ = upload(s, false);
    }
    T->patch_w_ = upload(w, false);
  }
  VitNames nm;
  VitShape sh;
  sh.heads = c.heads;
  T->pos_ = shape(v + "pos_embed.weight", {(int64_t)c.side * c.side, D});
  nm.block = v + "blocks.";
  nm.norm1 = "norm1"; nm.norm2 = "norm2"; nm.qkv = {"attn.qkv"}; nm.out = "attn.proj"; nm.up = {"mlp.linear_fc1"}; nm.down = "mlp.linear_fc2";
  sh.tanh = true;
  auto merger = [&](const std::string& q) {
    Merger g;
    g.norm.load(*st, q + "norm", 1e-6f);
    g.a = load_linear(*st, q + "linear_fc1", conv); g.b = load_linear(*st, q + "linear_fc2", conv);
    return g;
  };
  T->last_ = merger(v + "merger.");
  for (size_t i = 0; i < c.deep.size(); i++) T->deep_.push_back(merger(v + strf("deepstack_merger_list.%zu.", i)));
  T->vit_.load(st, nm, sh, prec, keep, "vision encoder");
  if (T->vit_.dim() != D || T->vit_.hidden() != c.ffn || T->vit_.layers() != c.layers || T->last_.b.N != c.out) FAIL("%s: the vision encoder is not its config's", model.c_str());
  sync();
  LOGI("vision encoder: %s, loaded in %.0f ms", T->desc().c_str(), t.ms());
  return T;
}

size_t Tower::bytes() const {
  size_t n = vit_.bytes() + patch_w_.size() + patch_w1_.size();
  for (const Linear* l : {&last_.a, &last_.b, &down_}) n += l->bytes();
  for (const Merger& g : deep_) n += g.a.bytes() + g.b.bytes();
  return n;
}
std::string Tower::desc() const {
  return strf("%s, %d blocks of %d, %s, %.2f GB", c_.kind == TowerConfig::More ? c_.more.family.c_str() : "Qwen3-VL", c_.layers, c_.dim, vit_.mode_desc().c_str(), bytes() / 1e9);
}

// ---------------- what a picture's size decides ----------------
// The rows go window by window, in each block by block, so that what becomes one row lies side by side: unit x unit patches, those of one mean (pool) together
std::vector<int> Tower::order(int h, int w, int frames) const {
  const int u = unit(frames), p = pool(frames), S = c_.more.window ? c_.more.window : std::max(h, w);
  if (h < u || w < u || h % u || w % u) FAIL("a picture of %d x %d patches: not whole blocks of %d", w, h, u);
  std::vector<int> o;
  o.reserve((size_t)h * w);
  for (int wy = 0; wy < h; wy += S)
    for (int wx = 0; wx < w; wx += S)
      for (int by = wy; by < std::min(h, wy + S); by += u)
        for (int bx = wx; bx < std::min(w, wx + S); bx += u)
          for (int py = by; py < by + u; py += p)
            for (int px = bx; px < bx + u; px += p)
              for (int k = 0; k < p * p; k++) o.push_back((py + k / p) * w + px + k % p);
  return o;
}

std::shared_ptr<const Tower::Grid> Tower::grid(int h, int w, int frames) {
  if (grids_.size() > 16) grids_.clear();
  std::shared_ptr<const Grid>& kept = grids_[{h, w, pool(frames)}];
  if (kept) return kept;
  auto made = std::make_shared<Grid>();
  Grid& g = *made;
  const int D = c_.dim, n = h * w, S = c_.side;
  const std::vector<int> o = order(h, w, frames);
  if (!pos_.empty()) g.pos.assign((size_t)n * D, 0.f);
  if (c_.kind == TowerConfig::More) {
    grid_more(g, o, h, w);
    return kept = made;
  }
  auto rows = [&](auto&& f) { parallel_for((n + 255) / 256, 8, [&](int b) { for (int r = b * 256; r < std::min(n, b * 256 + 256); r++) f(o[r] / w, o[r] % w, &g.pos[(size_t)r * D]); }); };
  {  // bilinear, the corners on the corners (transformers' _interpolation_axis_taps_weights, in fp32)
    auto tap = [&](int i, int size, int at[2], float c[2]) {
      const float s = (float)i * (float)(S - 1) / (float)std::max(size - 1, 1), f = std::floor(s);
      for (int k = 0; k < 2; k++) at[k] = std::clamp((int)f + k, 0, S - 1), c[k] = std::max(0.f, 1.f - std::fabs(s - f - (float)k));
    };
    rows([&](int y, int x, float* p) {
      int ay[2], ax[2];
      float cy[2], cx[2];
      tap(y, h, ay, cy);
      tap(x, w, ax, cx);
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
          const float c = cy[i] * cx[j], *s = &pos_[((size_t)ay[i] * S + ax[j]) * D];
          for (int k = 0; k < D; k++) p[k] += c * s[k];
        }
    });
  }
  {  // a quarter of a head's pairs an axis: y then x
    const int q = D / c_.heads / 4;
    std::vector<float> inv(q);
    for (int i = 0; i < q; i++) inv[i] = 1.f / std::pow((float)c_.theta, (float)(2 * i) / (float)(2 * q));
    g.turn.resize((size_t)n * 4 * q);
    for (int r = 0; r < n; r++)
      for (int a = 0; a < 2; a++) {
        const float at = (float)(a ? o[r] % w : o[r] / w);
        for (int i = 0; i < q; i++) {
          const float t = at * inv[i];
          float* p = &g.turn[((size_t)r * 2 * q + a * q + i) * 2];
          p[0] = (float)std::cos((double)t);
          p[1] = (float)std::sin((double)t);
        }
      }
  }
  return kept = made;
}

VitSeq Tower::seq(const std::vector<Part>& parts, int M, const std::vector<float>& turn, const Vit& vit) const {
  std::vector<int> lo, hi;
  if (parts.size() > 1) {  // (rows between two pictures see nothing)
    lo.assign(M, 0);
    hi.assign(M, 0);
    for (const Part& p : parts)
      for (int r = p.r0; r < p.r0 + p.n; r++) lo[r] = p.r0, hi[r] = p.r0 + p.n;
  }
  return vit.seq(M, c_.more.pairs ? Turn::Pairs : Turn::Halves, turn, lo, hi);
}

VitSeq Tower::windows(const std::vector<Part>& parts, int M, const std::vector<float>& turn, const std::vector<Picture>& v) const {
  const int S = c_.more.window;
  std::vector<int> lo(M, 0), hi(M, 0);
  for (const Part& p : parts) {
    int r = p.r0;
    for (int wy = 0; wy < v[p.pic].h; wy += S)
      for (int wx = 0; wx < v[p.pic].w; wx += S) {
        const int n = std::min(S, v[p.pic].h - wy) * std::min(S, v[p.pic].w - wx);
        std::fill_n(lo.begin() + r, n, r);
        std::fill_n(hi.begin() + r, n, r + n);
        r += n;
      }
  }
  return vit_.seq(M, c_.more.pairs ? Turn::Pairs : Turn::Halves, turn, lo, hi);
}

void Tower::see(const std::string& name, const float* x, const std::vector<Part>& parts) {
  if (!tap) return;
  const int D = c_.dim;
  const int64_t ld = vit_.ldx();
  for (const Part& p : parts) {
    const std::vector<float> a = download<float>(x + (size_t)p.r0 * ld, (size_t)p.n * ld);
    std::vector<float> r((size_t)p.n * D);
    for (int m = 0; m < p.n; m++) std::copy_n(&a[(size_t)m * ld], D, &r[(size_t)m * D]);
    tap(name, p.pic, p.n, D, r);
  }
}

// ---------------- a pass ----------------
void Tower::merge(float* x, const std::vector<Part>& parts, int deep, const std::vector<Picture>& v, std::vector<Rows>& out) {
  if (c_.kind == TowerConfig::More) return merge_more(x, parts, deep, v, out);
  const int D = c_.dim, O = c_.out, u = 4;
  const int64_t ld = vit_.ldx();
  int m = 0;
  for (const Part& p : parts) m += p.n / u;
  DBuf y;  // what the last linear reads
  int64_t yl = 0;
  const Merger& g = deep < 0 ? last_ : deep_[deep];
  auto each = [&](auto&& f) {
    int at = 0;
    for (const Part& p : parts) f(x + (size_t)p.r0 * ld, p.n, at), at += p.n / u;
  };
  auto two = [&](DBuf& n) {  // ... behind the first of two, with a GELU
    y = DBuf((size_t)m * g.a.N * 2);
    kern::GemmOut o;
    o.out = y.get(); o.ldo = yl = g.a.N; o.act = kern::Act::GeluErf;
    linear_any(g.a, n.as<bf16_t>(), 4 * D, m, o, prec_.act(g.a.wt));
  };
  DBuf n((size_t)m * 4 * D * 2);
  if (deep >= 0) {  // the norm over the four rows side by side, which lie apart where the blocks' rows are padded
    const float* r = x;
    DBuf tight;
    if (ld != D) {
      const int M = parts.back().r0 + parts.back().n;
      tight = DBuf((size_t)M * D * 4);
      HIP_CHECK(hipMemcpy2DAsync(tight.get(), (size_t)D * 4, x, (size_t)ld * 4, (size_t)D * 4, M, hipMemcpyDeviceToDevice, st_main()));
      r = tight.as<float>();
    }
    int at = 0;
    for (const Part& p : parts) g.norm.run(r + (size_t)p.r0 * D, 4 * D, p.n / 4, 4 * D, n.as<bf16_t>() + (size_t)at * 4 * D, 4 * D), at += p.n / 4;
  } else {
    each([&](const float* r, int k, int at) { g.norm.run(r, ld, k, D, n.as<bf16_t>() + (size_t)at * 4 * D, D); });
  }
  two(n);
  DBuf z((size_t)m * O * 2);
  kern::GemmOut o;
  o.out = z.get(); o.ldo = O;
  linear_any(g.b, y.as<bf16_t>(), yl, m, o, prec_.act(g.b.wt));
  const std::vector<uint16_t> all = download<uint16_t>(z.get(), (size_t)m * O);
  int at = 0;
  for (const Part& p : parts) {
    Rows& r = out[p.pic];
    const auto b = all.begin() + (size_t)at * O, e = b + (size_t)(p.n / u) * O;
    if (deep < 0) r.rows.assign(b, e), std::tie(r.gh, r.gw) = shape(v[p.pic].h, v[p.pic].w);
    else r.deep.emplace_back(b, e);
    at += p.n / u;
  }
}

void Tower::pass(const std::vector<Picture>& v, size_t from, size_t to, std::vector<Rows>& out) {
  const int D = c_.dim, P = c_.patch, F = v[from].frames, K = F * P * P * 3;
  const int64_t ld = vit_.ldx();
  std::vector<Part> parts;
  int M = 0;
  for (size_t i = from; i < to; i++) {
    const int n = v[i].h * v[i].w;
    parts.push_back({up32(M), n, (int)i});
    M = parts.back().r0 + n;
  }
  DBuf x((size_t)M * ld * 4);
  std::vector<float> turn;
  {
    // the patches in tiles of 16 rows (kern::GemmF32::tiles), their positions; rows of no picture are zeros. (The threads that fill the memory are the first to touch it: a tenth of a pass
    // went into clearing it)
    const int T16 = (M + 15) / 16;
    const std::unique_ptr<float[]> px(new float[(size_t)T16 * 16 * K]), pos(pos_.empty() ? nullptr : new float[(size_t)M * ld]);
    const int q = D / c_.heads;
    if (c_.kind != TowerConfig::More || c_.more.turn != TowerMore::None) turn.assign((size_t)M * q, 0.f);
    std::vector<std::shared_ptr<const Grid>> grids;
    std::vector<std::vector<int>> orders;
    std::vector<int> of((size_t)T16 * 16, -1);  // a row's picture
    for (const Part& p : parts) {
      const Picture& a = v[p.pic];
      std::fill_n(of.begin() + p.r0, p.n, (int)grids.size());
      grids.push_back(grid(a.h, a.w, a.frames));
      orders.push_back(order(a.h, a.w, a.frames));
      const std::vector<float>& t = grids.back()->turn;
      if (!t.empty()) std::copy(t.begin(), t.end(), turn.begin() + (size_t)p.r0 * q);
    }
    parallel_for(((int)of.size() + 63) / 64, 8, [&](int b) {
      std::vector<float> t(K);
      for (int m = b * 64; m < std::min((int)of.size(), b * 64 + 64); m++) {
        const int k = of[m], r = k < 0 ? 0 : m - parts[k].r0;
        if (pos && m < M) {
          float* const d = &pos[(size_t)m * ld];
          const int64_t n = k < 0 ? 0 : D;
          if (n) memcpy(d, &grids[k]->pos[(size_t)r * D], (size_t)D * 4);
          std::fill(d + n, d + ld, 0.f);
        }
        if (k < 0) {
          std::fill(t.begin(), t.end(), 0.f);
        } else {
          const Picture& a = v[parts[k].pic];
          const int at = orders[k][r];
          const size_t row = (size_t)a.w * P * 3, frame = row * a.h * P;
          float* f = t.data();
          for (int s = 0; s < F; s++)
            for (int y = 0; y < P; y++, f += P * 3) memcpy(f, a.px + s * frame + ((size_t)(at / a.w) * P + y) * row + (size_t)(at % a.w) * P * 3, (size_t)P * 12);
        }
        float* d = &px[(size_t)(m / 16) * 16 * K + (m % 16) * 4];
        for (int k4 = 0; k4 < K; k4 += 4) memcpy(d + (size_t)k4 * 16, &t[k4], 16);
      }
    });
    if (tap)
      for (const Part& p : parts) {  // (as the encoder reads them: a patch a row, its frames, rows, columns, channels)
        std::vector<float> r((size_t)p.n * K);
        for (int m = 0; m < p.n; m++)
          for (int k = 0; k < K; k++) r[(size_t)m * K + k] = px[(size_t)((p.r0 + m) / 16) * 16 * K + (size_t)(k / 4) * 64 + ((p.r0 + m) % 16) * 4 + k % 4];
        tap("pixels", p.pic, p.n, K, r);
      }
    DBuf in((size_t)T16 * 16 * K * 4);
    h2d(in.get(), px.get(), in.size());
    if (pos) h2d(x.get(), pos.get(), (size_t)M * ld * 4);
    kern::GemmF32 a;
    a.x = in.as<float>(); a.ldx = K; a.w = (F < c_.steps ? patch_w1_ : patch_w_).as<float>(); a.ldw = K; a.bias = patch_b_.as<float>();
    a.out = x.as<float>(); a.ldo = ld; a.M = M; a.N = D; a.K = K; a.add = pos ? x.as<float>() : nullptr; a.tiles = true;
    kern::gemm_f32_ex(a, st_main());
  }
  if (pre_.w) norm_rows(pre_, x.as<float>(), M);
  see("embed", x.as<float>(), parts);
  // (a picture of one window: every block sees all of it)
  const bool wins = c_.more.window && std::any_of(parts.begin(), parts.end(), [&](const Part& p) { return v[p.pic].h > c_.more.window || v[p.pic].w > c_.more.window; });
  const VitSeq s = seq(parts, M, turn, vit_), sw = wins ? windows(parts, M, turn, v) : VitSeq();
  const int L = vit_.layers();
  for (int i = 0; i < L;) {
    int e = tap ? i + 1 : L;                                      // up to the next block whose rows somebody takes
    for (int d : c_.deep)
      if (i <= d) e = std::min(e, d + 1);
    if (wins)
      for (int k = i + 1; k < e; k++)
        if (c_.more.whole[k] != c_.more.whole[i]) e = k;
    vit_.run(x.as<float>(), wins && !c_.more.whole[i] ? sw : s, i, e, w_);
    see(strf("block%d", e - 1), x.as<float>(), parts);
    for (size_t d = 0; d < c_.deep.size(); d++)
      if (c_.deep[d] == e - 1) merge(x.as<float>(), parts, (int)d, v, out);
    i = e;
  }
  merge(x.as<float>(), parts, -1, v, out);
}

std::vector<Tower::Rows> Tower::encode(const std::vector<Picture>& v) {
  const EncAsm enc;
  std::vector<Rows> out(v.size());
  for (size_t i = 0; i < v.size();) {
    size_t e = i;
    int M = 0;
    if (v[i].frames != 1 && v[i].frames != c_.steps) FAIL("a picture of %d frames", v[i].frames);
    do M = up32(M) + v[e].h * v[e].w, e++;
    while (e < v.size() && v[e].frames == v[i].frames && up32(M) + v[e].h * v[e].w <= kPassRows);
    pass(v, i, e, out);
    i = e;
  }
  w_ = Vit::Work();  // (the language model's passes want the room)
  return out;
}

}  // namespace korat::llm
