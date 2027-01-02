#include "core/parallel.h"
#include "arch/regions.h"
#include "models/moss_dit.h"
#include "models/stored_forms.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <nlohmann/json.hpp>

namespace korat {

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", ""})
    if (st.has(std::string(p) + "shared_block_modulation.weight") || st.has(std::string(p) + "shared_block_modulation._weight_qdata"))
      return p;
  FAIL("%s does not look like a MOSS-Image transformer", st.path().c_str());
}

static bool has_linear(const SafeTensors& st, const std::string& p) {
  return st.has(p + ".weight") || st.has(p + "._weight_qdata");
}

std::vector<float> moss_rope_table(const std::vector<float>& pos4) {
  const size_t n = pos4.size() / 4;
  std::vector<float> cs(n * 64 * 2);
  float band[16];
  for (int b = 0; b < 16; b++) band[b] = (float)(1.0 / pow(10000.0, (double)(float)(b / 16.f)));  // fp32 like the official buffer
  for (size_t t = 0; t < n; t++)
    for (int i = 0; i < 64; i++) {
      const double a = (double)pos4[t * 4 + i / 16] * band[i % 16];
      cs[(t * 64 + i) * 2] = (float)cos(a);
      cs[(t * 64 + i) * 2 + 1] = (float)sin(a);
    }
  return cs;
}

std::vector<float> moss_sigmas(int steps, float shift) {
  steps = std::max(1, steps);
  const int T = 1000;
  // torch.linspace(1, lower, n) in fp32 (its two-sided algorithm), then shift * v / (1 + (shift - 1) v) in fp32
  auto grid = [&](int n, double sd) {
    const float s = (float)sd;
    const float lower = (float)(sd / (T + sd - 1));
    std::vector<float> v(n);
    const float step = n > 1 ? (lower - 1.f) / (float)(n - 1) : 0.f;
    for (int i = 0; i < n; i++) {
      volatile float lin = i < n / 2 ? 1.f + step * (float)i : lower - step * (float)(n - i - 1);
      if (n == 1) lin = 1.f;
      const float num = s * lin, den = 1.f + (s - 1.f) * lin;
      v[i] = num / den;
    }
    return v;
  };
  std::vector<float> sig = grid(steps, shift), train = grid(T, 1.0);
  std::reverse(train.begin(), train.end());  // ascending
  std::vector<float> out;
  for (float s : sig) {
    int up = (int)(std::lower_bound(train.begin(), train.end(), s) - train.begin());
    up = std::min(up, T - 1);
    const int lo = std::max(up - 1, 0);
    const int idx = fabsf(s - train[lo]) <= fabsf(train[up] - s) ? lo : up;
    if (out.empty() || out.back() != train[idx]) out.push_back(train[idx]);
  }
  return out;
}

// ---------------- load ----------------
namespace { const LoraNames& lora_names(); }
void MossDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  lora_.load(st, lora_names());
  nf4_forms(st);
  const WConv keep{WT::BF16};
  video_in = load_linear(st, P + "video_embedder", keep);
  t1 = load_linear(st, P + "time_embedding.0", keep);
  t2 = load_linear(st, P + "time_embedding.2", keep);
  mod_lin = load_linear(st, P + "shared_block_modulation", keep);
  head_lin = load_linear(st, P + "video_head_modulation", keep);
  final_lin = load_linear(st, P + "final_linear_video", keep, false);
  final_norm = load_vec_f32(st, P + "final_norm_video.weight");
  fwh_ = st.to_f32(P + "final_norm_video.weight");
  n1h_.clear();
  n2h_.clear();
  txt_proj = load_linear(st, P + "text_embedder.proj", keep);
  if (video_in.N != D || mod_lin.N != 6 * D || txt_proj.K != TXT) FAIL("%s: unexpected MOSS-Image dimensions", path.c_str());
  tblocks.clear();
  for (int i = 0; has_linear(st, P + strf("text_embedder.blocks.%d.qkv", i)); i++) {
    const std::string b = P + strf("text_embedder.blocks.%d.", i);
    TBlock B;
    B.qkv = load_linear(st, b + "qkv", keep);
    B.proj = load_linear(st, b + "proj", keep);
    B.gate = load_linear(st, b + "ffn_gate", keep);
    B.up = load_linear(st, b + "ffn_up", keep);
    B.down = load_linear(st, b + "ffn_down", keep);
    B.n1 = load_vec_f32(st, b + "norm1.weight");
    B.n2 = load_vec_f32(st, b + "norm2.weight");
    B.qn = load_vec_f32(st, b + "q_norm.weight");
    B.kn = load_vec_f32(st, b + "k_norm.weight");
    tblocks.push_back(std::move(B));
  }
  L_ = 0;
  while (st.has(P + strf("layers.%d.norm1.weight", L_))) L_++;
  if (L_ == 0) FAIL("%s: no MOSS-Image blocks", path.c_str());

  RowPlace qkv, glu, pad;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::SwigluUpFirst;  // [hidden; gate] -> [16 gate | 16 hidden]
  pad.pad = true;                      // ffn_down K = 8192: power-of-two rows
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("layers.%d.", i);
    const bool fused = has_linear(st, b + "proj.qkv");
    return {{fused ? std::vector<std::string>{b + "proj.qkv"} : std::vector<std::string>{b + "proj.q", b + "proj.k", b + "proj.v"},
             !fused, qkv},
            {{b + "proj.o"}, false, {}},
            {{b + "proj.ffn_up_gate"}, false, glu},
            {{b + "proj.ffn_down"}, false, pad}};
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::vector<size_t> per = block_bytes(st, P + "layers.", L_, conv);  // device bytes of each block
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = "MOSS DiT";
  blocks.resize(L_);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      lins.push_back({&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down});
    }
    const WConv laid = settled(st, specs[0][2].names[0], conv);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  // Every block's reads are queued at once (they don't depend on each other) and land in their final layout:
  // resident blocks in VRAM, streamed ones in their pinned host images (allocated on a background thread).
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("layers.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      B.n1 = load_vec_f32(st, b + "norm1.weight");
      B.n2 = load_vec_f32(st, b + "norm2.weight");
      B.qn = load_vec_f32(st, b + "q_norm.weight");
      B.kn = load_vec_f32(st, b + "k_norm.weight");
      {
        auto a = st.to_f32(b + "norm1.weight"), c = st.to_f32(b + "norm2.weight");
        n1h_.insert(n1h_.end(), a.begin(), a.end());
        n2h_.insert(n2h_.end(), c.begin(), c.end());
      }
      if (i == 0) F_ = B.gate_up.N / 2;
    }
  }
  batch.wait();
  sync();
  // this model's GGUF throughput-path threshold, timed on its first resident block (not the situ GLU, which takes the
  // dense path at any threshold)
  for (int i = 0; i < L_; i++)
    if (!stack_.streamed(i)) {
      stack_.here(i);
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&video_in, &t1, &t2, &mod_lin, &head_lin, &final_lin, &txt_proj}) bytes_ += l->bytes();
  for (auto& B : tblocks) bytes_ += B.qkv.bytes() + B.proj.bytes() + B.gate.bytes() + B.up.bytes() + B.down.bytes();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  const Linear& g = blocks[0].gate_up;
  LOGI("MOSS DiT loaded from %s: %d blocks %s%s, %d text blocks, %.2f GiB on GPU, %d/%d blocks streamed, %.0f ms",
       path.c_str(), L_, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", (int)tblocks.size(),
       bytes_ / 1073741824.0, stack_.n_streamed(), L_, t.ms());
}

std::string MossDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", weight_name(g).c_str(), g.group ? strf("+rot%d", g.group).c_str() : "",
              act_.ran(g.wt).c_str(), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}



void MossDiT::acquire(int l) { stack_.acquire(l); }

void MossDiT::release(int l) { stack_.release(l); }

void MossDiT::unload() {
  stack_.clear();
  blocks.clear();
  tblocks.clear();
  video_in = Linear(); video_in_orig = Linear(); t1 = Linear(); t2 = Linear(); mod_lin = Linear();
  head_lin = Linear(); final_lin = Linear(); txt_proj = Linear();
  final_norm.reset();
  n1h_.clear(); n2h_.clear(); fwh_.clear();
  mods_.clear();
  lora_.unload();
  lites_.drop();
  embedder_slot_ = -1;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {
std::string moss_module(std::string k) {
  static const std::pair<std::regex, const char*> rx[] = {
      {std::regex(R"(^layers_(\d+)_proj_)"), "layers.$1.proj."},  // kohya: lora_unet_layers_3_proj_q
      {std::regex(R"(^text_embedder_blocks_(\d+)_)"), "text_embedder.blocks.$1."},
      {std::regex(R"(^text_embedder_proj$)"), "text_embedder.proj"},
      {std::regex(R"(^time_embedding_(\d+)$)"), "time_embedding.$1"},
      {std::regex(R"(^layers\.(\d+)\.(q|k|v|o|ffn_up_gate|ffn_down)$)"), "layers.$1.proj.$2"}};  // SnapRef's
  for (auto& [re, to] : rx) k = std::regex_replace(k, re, to);
  return k;
}
const LoraNames& lora_names() {
  static const LoraNames n{
    [](const SafeTensors&) { return moss_module; },
    [](const SafeTensors& ckpt, const std::string& module) -> std::vector<LoraRows> {
      const std::string P = find_prefix(ckpt);
      auto has = [&](const std::string& m) { return has_linear(ckpt, P + m); };
      if (has(module)) return {{P + module}};
      const size_t at = module.rfind('.');
      const std::string b = module.substr(0, at + 1), w = module.substr(at + 1);
      constexpr int D = MossDiT::D;
      if ((w == "q" || w == "k" || w == "v") && has(b + "qkv")) return {{P + b + "qkv", (w == "q" ? 0 : w == "k" ? 1 : 2) * D, D, 0}};
      if (w == "qkv" && has(b + "q")) return {{P + b + "q", 0, D, 0}, {P + b + "k", 0, D, D}, {P + b + "v", 0, D, 2 * D}};
      return {};
    },
    // (colour / depth control adapters ship a whole video_embedder with a wider input: set_loras)
    [](const std::string& key) { return key.find("video_embedder.weight") != std::string::npos || key.find("video_embedder.bias") != std::string::npos; }};
  return n;
}
}  // namespace

bool MossDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, lora_names(), loras, dynamic); }

void MossDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic, bool keep) {
  if (!loaded_) FAIL("DiT not loaded");
  // dynamic: every LoRA keeps its slot (index) whatever its default strength
  if (lora_.is(loras, dynamic, keep)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("MOSS DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r);
  }
  const std::map<std::string, Linear*> smalls = {{"video_embedder", &video_in}, {"time_embedding.0", &t1}, {"time_embedding.2", &t2},
                                                 {"shared_block_modulation", &mod_lin}, {"video_head_modulation", &head_lin},
                                                 {"final_linear_video", &final_lin}, {"text_embedder.proj", &txt_proj}};
  for (auto& B : blocks) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (auto& B : tblocks) { B.qkv.loras.clear(); B.proj.loras.clear(); B.gate.loras.clear(); B.up.loras.clear(); B.down.loras.clear(); }
  for (auto& [n, l] : smalls) l->loras.clear();
  if (video_in_orig.w) {  // a control adapter's embedder was active: back to the checkpoint's
    video_in = std::move(video_in_orig);
    video_in_orig = Linear();
  }
  embedder_slot_ = -1;
  mods_.clear();
  lites_.drop();
  Timer tm;
  for (size_t si = 0; si < loras.size(); si++) {
    if (!dynamic && loras[si].strength == 0.f) continue;
    const SafeTensors st(loras[si].path);
    // colour / depth control adapters ship a full replacement video_embedder (wider input)
    for (const char* pre : {"", "diffusion_model.", "transformer.", "model.diffusion_model."}) {
      const std::string kw = std::string(pre) + "video_embedder.weight";
      if (!st.has(kw)) continue;
      Linear L = load_linear(st, std::string(pre) + "video_embedder", WConv{WT::BF16});
      if (L.N != D) FAIL("lora %s: video_embedder has %d outputs", loras[si].path.c_str(), L.N);
      if (!L.bias && video_in.bias) {  // keep the checkpoint bias
        L.bias = DBuf(video_in.bias.size(), false);
        HIP_CHECK(hipMemcpy(L.bias.get(), video_in.bias.get(), video_in.bias.size(), hipMemcpyDeviceToDevice));
      }
      if (!video_in_orig.w) video_in_orig = std::move(video_in);
      video_in = std::move(L);
      if (dynamic) embedder_slot_ = (int)si;
      LOGI("LoRA %s: video_embedder replaced (%d input channels)", loras[si].path.c_str(), video_in.K);
      break;
    }
  }
  LoraHooks on;
  on.keep = keep;
  on.place = [&](const std::string& mod, LoraPlace& t) {
    static const std::regex re(R"(^layers\.(\d+)\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)$)");
    static const std::regex rt(R"(^text_embedder\.blocks\.(\d+)\.(qkv|proj|ffn_gate|ffn_up|ffn_down)$)");
    if (auto it = smalls.find(mod); it != smalls.end()) {
      t.lin = it->second;
      return true;
    }
    std::smatch m;
    if (std::regex_match(mod, m, re)) {
      const int b = std::stoi(m[1]);
      if (b >= L_) return false;
      const std::string w = m[2];
      Block& B = blocks[b];
      t.stack = &stack_, t.unit = b;
      if (w == "o") t.lin = &B.out, t.part = 1;
      else if (w == "ffn_up_gate") t.lin = &B.gate_up, t.part = 2, t.glu = t.up_first = true;  // the checkpoint's [hidden F; gate F]
      else if (w == "ffn_down") t.lin = &B.down, t.part = 3;
      else {
        t.lin = &B.qkv, t.part = 0;
        if (w != "qkv") t.row0 = w == "q" ? 0 : w == "k" ? D : 2 * D, t.rows = D;
      }
      return true;
    }
    if (std::regex_match(mod, m, rt)) {
      const int b = std::stoi(m[1]);
      if (b >= (int)tblocks.size()) return false;
      const std::string w = m[2];
      TBlock& B = tblocks[b];
      t.lin = w == "qkv" ? &B.qkv : w == "proj" ? &B.proj : w == "ffn_gate" ? &B.gate : w == "ffn_up" ? &B.up : &B.down;
      return true;
    }
    return false;
  };
  const LoraDone done = lora_.apply(path_, lora_names(), loras, dynamic, on);
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
}

const Linear& MossDiT::embedder_for(const std::vector<float>& st) const {
  if (!video_in_orig.w || !lora_.dynamic()) return video_in;  // no adapter, or the fixed LoRA set includes it
  return (embedder_slot_ >= 0 && embedder_slot_ < (int)st.size() && st[embedder_slot_] != 0.f) ? video_in : video_in_orig;
}

int MossDiT::in_channels_for(const std::vector<float>* s) const { return embedder_for(strengths_of(s)).K; }

// a LoraRun giving `rows` rows the strengths `st` (null when the LoRAs are fixed)
static std::unique_ptr<LoraRun> uniform_run(const std::vector<float>& st, int rows) {
  if (st.empty() || rows <= 0) return nullptr;
  auto r = std::make_unique<LoraRun>();
  r->add(0, rows, st);
  r->upload_all();
  return r;
}

void MossDiT::set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<float> st = strengths_of(strengths);
  std::string key;
  for (float s : st) key += strf("%g,", s);
  if (lites_.is(paths, key)) return;
  const auto run = uniform_run(st, 256);
  LoraRun::Use use(run.get());
  lites_.set(paths, key, D, lora_.one_slot(), [&](const Lllite::Module& m, int) -> LitePlace {
    if (m.block >= L_) return {};
    const int part = m.target == "q" ? 0 : m.target == "k" ? 1 : m.target == "v" ? 2 : -1;
    return part < 0 ? LitePlace{} : LitePlace{&blocks[m.block].qkv, m.block, part * D, D};
  }, [&](int b, bool on) { on ? acquire(b) : release(b); });
}

// ---------------- small layers (bf16 activations, LoRA branch included) ----------------
static void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  QAct qa;
  const bool lo = lin.lora_active();
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lo);
  linear_tail(lin, qa, M, o);
}

// ---------------- modulation ----------------
const MossDiT::Mod& MossDiT::mod_for(float sigma, const std::vector<float>& st) {
  std::string key = strf("%a", sigma);
  for (float v : st) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  Mod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  modulation(sigma, m, st);
  return mods_[key] = std::move(m);
}

void MossDiT::modulation(float sigma, Mod& m, const std::vector<float>& st, const std::vector<float>* role) {
  auto run = uniform_run(st, 1);
  LoraRun::Use use(run.get());
  // timestep = sigma * 1000 (fp32), float64 sinusoid cos | sin, frequencies 10000^(-i/128)
  const double tt = (double)(float)(sigma * 1000.f);
  std::vector<uint16_t> emb(256);
  for (int i = 0; i < 128; i++) {
    const double fr = pow(10000.0, -(double)i / 128.0);
    emb[i] = f2bf((float)cos(tt * fr));
    emb[128 + i] = f2bf((float)sin(tt * fr));
  }
  DBuf e = upload(emb);
  DBuf h1f(D * 4), tm(D * 4);
  kern::GemmOut o;
  o.out = h1f.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(t1, e.as<bf16_t>(), 256, 1, o);  // SiLU after any LoRA delta
  {
    auto hv = download<float>(h1f.get(), D);
    std::vector<uint16_t> hb(D);
    for (int i = 0; i < D; i++) hb[i] = f2bf(hv[i] / (1.f + expf(-hv[i])));
    h2d(h1f.get(), hb.data(), hb.size() * 2);
  }
  o.out = tm.get();
  small_fwd(t2, h1f.as<bf16_t>(), D, 1, o);
  // time.float() -> bf16 -> modulation linears
  auto th = download<float>(tm.get(), D);
  std::vector<uint16_t> tb(D);
  for (int i = 0; i < D; i++) tb[i] = role ? f2bf(bf2f(f2bf(th[i])) + bf2f(f2bf((*role)[i]))) : f2bf(th[i]);
  DBuf dt = upload(tb);
  DBuf mod(6 * D * 4), head(2 * D * 4);
  kern::GemmOut oo;
  oo.mode = kern::OutMode::StoreF32;
  oo.out = mod.get(); oo.ldo = 6 * D;
  small_fwd(mod_lin, dt.as<bf16_t>(), D, 1, oo);
  oo.out = head.get(); oo.ldo = 2 * D;
  small_fwd(head_lin, dt.as<bf16_t>(), D, 1, oo);
  auto hm = download<float>(mod.get(), 6 * D);
  auto hh = download<float>(head.get(), 2 * D);
  // per block: a = norm weight * (1 + scale), b = shift; gates as they are
  std::vector<float> a1((size_t)L_ * D), a2((size_t)L_ * D);
  for (int l = 0; l < L_; l++)
    for (int k = 0; k < D; k++) {
      a1[(size_t)l * D + k] = n1h_[(size_t)l * D + k] * (1.f + hm[D + k]);
      a2[(size_t)l * D + k] = n2h_[(size_t)l * D + k] * (1.f + hm[4 * D + k]);
    }
  m.a1 = upload(a1, false);
  m.a2 = upload(a2, false);
  m.b1 = upload(std::vector<float>(hm.begin(), hm.begin() + D), false);
  m.g1 = upload(std::vector<float>(hm.begin() + 2 * D, hm.begin() + 3 * D), false);
  m.b2 = upload(std::vector<float>(hm.begin() + 3 * D, hm.begin() + 4 * D), false);
  m.g2 = upload(std::vector<float>(hm.begin() + 5 * D, hm.begin() + 6 * D), false);
  std::vector<float> af(D);
  for (int k = 0; k < D; k++) af[k] = fwh_[k] * (1.f + hh[D + k]);
  m.af = upload(af, false);
  m.bf = upload(std::vector<float>(hh.begin(), hh.begin() + D), false);
}

// ---------------- profiling (KORAT_PROFILE=1) ----------------
namespace {
struct Prof {
  bool on = getenv("KORAT_PROFILE") != nullptr;
  std::map<std::string, double> ms;
  hipEvent_t a = nullptr, b = nullptr;
  std::string cur;
  void begin(const char* name) {
    if (!on) return;
    if (!a) { (void)hipEventCreate(&a); (void)hipEventCreate(&b); }
    (void)hipEventRecord(a, st_main());
    cur = name;
  }
  void end() {
    if (!on) return;
    (void)hipEventRecord(b, st_main());
    (void)hipEventSynchronize(b);
    float t = 0;
    (void)hipEventElapsedTime(&t, a, b);
    ms[cur] += t;
  }
  void report(const char* what) {
    if (!on) return;
    double tot = 0;
    for (auto& kv : ms) tot += kv.second;
    std::string s;
    for (auto& kv : ms) s += strf(" %s=%.1f", kv.first.c_str(), kv.second);
    LOGI("profile %s: total %.1f ms:%s", what, tot, s.c_str());
    ms.clear();
  }
};
Prof g_prof;
}  // namespace

// ---------------- embedding of latent rows ----------------
void MossDiT::embed(const float* lat, const float* ctrl, int n, float* out, const Linear& emb,
                    const std::vector<float>& st) {
  auto run = uniform_run(st, n);
  LoraRun::Use use(run.get());
  const int K = emb.K;
  DBuf lb((size_t)n * K * 2);
  if (K == CIN) {
    kern::f32_to_bf16(lat, lb.as<bf16_t>(), (int64_t)n * CIN, st_main());
  } else {
    lb.zero();
    DBuf t((size_t)n * std::max(CIN, K - CIN) * 2);
    kern::f32_to_bf16(lat, t.as<bf16_t>(), (int64_t)n * CIN, st_main());
    HIP_CHECK(hipMemcpy2DAsync(lb.get(), (size_t)K * 2, t.get(), CIN * 2, CIN * 2, n, hipMemcpyDeviceToDevice, st_main()));
    if (ctrl) {
      kern::f32_to_bf16(ctrl, t.as<bf16_t>(), (int64_t)n * (K - CIN), st_main());
      HIP_CHECK(hipMemcpy2DAsync(lb.as<bf16_t>() + CIN, (size_t)K * 2, t.get(), (size_t)(K - CIN) * 2, (size_t)(K - CIN) * 2, n,
                                 hipMemcpyDeviceToDevice, st_main()));
    }
  }
  kern::GemmOut o;
  o.out = out; o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(emb, lb.as<bf16_t>(), K, n, o);
}

// ---------------- text refiner ----------------
void MossDiT::text_refine(DBuf& t, int L, const float* cs, const float* kbias) {
  QAct qa;
  const int Ft = tblocks.empty() ? 0 : tblocks[0].gate.N;
  const int lpad = (L + 63) / 64 * 64;
  DBuf qkv((size_t)L * 3 * D * 2), q((size_t)L * D * 2), k((size_t)L * D * 2), vr((size_t)L * D * 2),
      vt((size_t)D * lpad * 2), o((size_t)L * D * 2), g((size_t)L * Ft * 2), u((size_t)L * Ft * 2), hh((size_t)L * Ft * 2);
  vt.zero();
  for (auto& B : tblocks) {
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n1.as<float>(), 1e-6f, B.qkv, WT::BF16, B.qkv.has_lora());
    kern::GemmOut go;
    go.out = qkv.get(); go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
    linear_tail(B.qkv, qa, L, go);
    kern::QKVArgs qk;
    qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * D; qk.M = L; qk.Hq = H; qk.Hk = H; qk.D = HD;
    qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-6f; qk.cs = cs; qk.rope_half = 1;
    qk.q = q.as<bf16_t>(); qk.ldq = D; qk.k = k.as<bf16_t>(); qk.ldk = D; qk.v = vr.as<bf16_t>(); qk.ldv = D;
    kern::qkv_norm_rope(qk, st_main());
    kern::transpose_bf16(vr.as<bf16_t>(), L, D, D, vt.as<bf16_t>(), lpad, st_main());
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = D; at.q_hs = HD;
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = D; at.a_hs = HD; at.lenA = L;
    at.a_vhs = (int64_t)HD * lpad; at.a_vds = lpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    at.v_trans = true;
    at.o = o.as<bf16_t>(); at.o_ts = D; at.o_hs = HD;
    at.Mq = L; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    at.kbias = kbias;
    rt::attention(at, st_main());
    quant_act(qa, o.get(), D, L, D, kern::Pro::BF16, nullptr, 0.f, B.proj, WT::BF16, B.proj.has_lora());
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear_tail(B.proj, qa, L, go);
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-6f, B.gate, WT::BF16,
              B.gate.has_lora() || B.up.has_lora());
    go.out = g.get(); go.ldo = Ft; go.mode = kern::OutMode::StoreBF16;
    linear_tail(B.gate, qa, L, go);
    if (B.up.group != B.gate.group || act_for(B.up.wt, WT::BF16) != act_for(B.gate.wt, WT::BF16))
      quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-6f, B.up, WT::BF16, B.up.has_lora());
    go.out = u.get();
    linear_tail(B.up, qa, L, go);
    kern::glu_split(u.as<bf16_t>(), Ft, g.as<bf16_t>(), Ft, hh.as<bf16_t>(), Ft, L, Ft, kern::Glu::Situ, st_main());
    quant_act(qa, hh.get(), Ft, L, Ft, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16, B.down.has_lora());
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear_tail(B.down, qa, L, go);
  }
}

static void ref_positions(std::vector<float>& pos, const std::vector<MossRef>& refs, int place = 0, float f = 0.f) {
  for (size_t i = 0; i < refs.size(); i++)
    for (int y = 0; y < refs[i].h; y++)
      for (int x = 0; x < refs[i].w; x++)
        pos.insert(pos.end(), {(float)(i + 1 + place), f, (float)(y - (refs[i].h - 1) / 2.0), (float)(x - (refs[i].w - 1) / 2.0)});
}

void MossDiT::prepare_cond(const float* txt, int L, int h, int w, RefMode mode, const std::vector<MossRef>& refs,
                           const std::vector<float>& text_bias, MossCond& out, const std::vector<float>* strengths, const std::vector<float>& weights) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  auto run = uniform_run(strengths_of(strengths), L);
  LoraRun::Use use(run.get());
  out.L = L;
  out.T = h * w;
  out.R = 0;
  if (mode == RefMode::InSequence)
    for (auto& r : refs) out.R += r.h * r.w;
  // ---- positions: [image ; text ; in-sequence refs] ----
  // Isolated and in-sequence references stand at frame 0 with the picture, the text before them at -L .. -1 (else: text from 0, picture at L). Rotary embeddings turn by differences of
  // places alone, so picture and text see each other as ever, and keys and values of references worked out once, at frame 0, fit a text of any length.
  const bool shift = mode == RefMode::Isolated || mode == RefMode::InSequence;
  const float f_img = shift ? 0.f : (float)L, f_txt = shift ? (float)-L : 0.f;
  std::vector<float> pos;
  pos.reserve((size_t)(out.T + L + out.R) * 4);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) pos.insert(pos.end(), {0.f, f_img, (float)(y - (h - 1) / 2.0), (float)(x - (w - 1) / 2.0)});
  for (int i = 0; i < L; i++) pos.insert(pos.end(), {0.f, f_txt + i, 0.f, 0.f});
  if (mode == RefMode::InSequence) ref_positions(pos, refs);
  auto cs = moss_rope_table(pos);
  out.cs = upload(cs, false);
  // ---- key bias over [image ; text ; refs (in sequence or isolated)] ----
  out.kbias.reset();
  bool any = false;
  for (float b : text_bias) any |= b != 0.f;
  if (any) {
    int Rall = 0;
    for (auto& r : refs) Rall += r.h * r.w;
    std::vector<float> kb((size_t)out.T + L + Rall, 0.f);
    for (int i = 0; i < L && i < (int)text_bias.size(); i++) kb[out.T + i] = text_bias[i];
    out.kbias = upload(kb, false);
  }
  // ---- the words' weights, for the picture's rows ----
  out.pic_bias.reset(), out.flips.reset(), out.minus.clear();
  if (!weights.empty()) {
    if ((int)weights.size() != L) FAIL("%zu weights for a prompt of %d tokens", weights.size(), L);
    std::vector<double> b(L);
    double mean = 0;
    bool same = true;
    for (int i = 0; i < L; i++) {
      if (!std::isfinite(weights[i])) FAIL("a word's weight is no number");
      b[i] = std::log(std::max((double)std::fabs(weights[i]), 1e-4));
      mean += std::exp(b[i]) / L;
      same &= b[i] == b[0];
      if (weights[i] < 0.f) out.minus.push_back(out.T + i);
    }
    if (!same) {
      std::vector<float> kb((size_t)out.T + L, 0.f);
      for (auto& r : refs) kb.resize(kb.size() + (size_t)r.h * r.w, 0.f);
      for (int i = 0; i < L; i++) kb[out.T + i] = (float)(b[i] - std::log(mean)) + (any && i < (int)text_bias.size() ? text_bias[i] : 0.f);
      out.pic_bias = upload(kb, false);
    }
    if (!out.minus.empty()) {
      std::vector<uint16_t> f(kern::ring_signs_len(out.T + L + out.R, true), 0);  // (tiles of 64 keys: enough for those of 32)
      for (int k : out.minus) f[k] = 0x8000;
      out.flips = upload(f, false);
    }
  }
  // ---- text refiner ----
  DBuf tb((size_t)L * TXT * 2);
  kern::f32_to_bf16(txt, tb.as<bf16_t>(), (int64_t)L * TXT, st_main());
  out.txt = DBuf((size_t)L * D * 4, false);
  kern::GemmOut o;
  o.out = out.txt.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(txt_proj, tb.as<bf16_t>(), TXT, L, o);
  text_refine(out.txt, L, out.cs.as<float>() + (size_t)out.T * 128, any ? out.kbias.as<float>() + out.T : nullptr);
  sync();
}

// ---------------- transformer blocks ----------------
// Each part is a chunk of a stacked pass laid out alone: its `segs` cover its M rows (each with its modulation and
// the evaluation it belongs to); its `items` are the evaluations: rows [r0, r0 + nq) query the item's own n key rows
// (+ its isolated reference K/V). Rows of an item that skips a block keep their residual for that block. Every block
// runs on all parts before the next (its weights acquired once).
void MossDiT::run_blocks(const std::vector<Part>& parts, MossRefKV* fill, int l0, int l1) {
  if (l1 < 0) l1 = L_;
  if (fill && parts.size() != 1) FAIL("reference K/V are built in one part");
  QAct qa;
  const int F = F_;
  int Mx = 0;
  bool multi = false;
  for (auto& p : parts) {
    Mx = std::max(Mx, p.M);
    multi |= p.items->size() > 1;
  }
  // FFN hidden rows: padded like ffn_down's weights when the down GEMM reads them in place (16-bit activations)
  int64_t hld = 0;
  for (const Block& b : blocks) hld = std::max(hld, act_ld(b.down, WT::BF16));
  DBuf q((size_t)Mx * D * 2), o(act_in_bytes(Mx, D)), h(act_in_bytes(Mx, hld));
  DBuf qkv, vrow;  // unfused QKV path only (KORAT_QKV_FUSE=0)
  static const bool fuse_ok = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf kt, vt, skt, sq;
  // runtime LoRA branches: x A^T is computed first and (x A^T) B^T runs inside the layer's GEMM (low-rank tail),
  // so the fused QKV / GLU epilogues stay in use and no output is read back and rewritten
  DBuf lscratch;
  const bool a8 = fill ? fill->k8 : attn8_;
  if (a8) sq = DBuf((size_t)Mx * H * 4);
  for (auto& p : parts)
    for (auto& it : *p.items)
      if (it.rkv && it.rkv->R > 0 && it.rkv->k8 != a8) FAIL("reference K/V cache precision mismatch");
  const int mpad = (Mx + 63) / 64 * 64;  // V^T row stride of every part
  auto plain_kv = [&] {  // this pass's K / V^T where the QKV epilogue does not write them as attention ring tiles
    if (kt) return;
    kt = DBuf((size_t)Mx * D * (a8 ? 1 : 2));
    if (a8) skt = DBuf((size_t)Mx * H * 4);
    vt = DBuf((size_t)D * mpad * 2);
    vt.zero();
  };
  auto skipped = [&](const std::vector<AttItem>& items, int item, int l) {
    return items[item].skip && items[item].skip->count(l) > 0;
  };
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (run && run->force) return true;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  // Each item queries only its own rows: the attention kernel takes another (equally exact, differently rounded)
  // softmax path in waves that hold rows past the query count, so padding rows as queries would change the
  // results of the rows sharing their wave. The rows they leave (alignment padding, items skipping a block) keep
  // finite values (zeros, or an earlier part's), so their V^T columns stay finite where the next item's tiles read
  // past its keys.
  if (multi) o.zero();
  // ---- SnapRef: for the k-th adapter of the evaluations, every part's rows with the strengths its queries and its output projection are made with
  struct Drawn { LoraRun q, o; };
  std::vector<std::vector<Drawn>> drawn(parts.size());
  size_t nread = 0;
  for (size_t p = 0; p < parts.size(); p++) {
    size_t most = 0;
    for (auto& it : *parts[p].items)
      if (it.reads) most = std::max(most, it.reads->size());
    if (most && !parts[p].run) FAIL("SnapRef: the adapter's LoRAs have to be branches");
    nread = std::max(nread, most);
    drawn[p].resize(most);
    for (size_t k = 0; k < most; k++) {
      const std::vector<float> none(lora_.specs().size() + 1, 0.f);
      int at = 0;
      auto rows = [&](int n, const std::vector<float>* q, const std::vector<float>* o2) {
        if (n <= 0) return;
        std::vector<float> a = q ? *q : none, b = o2 ? *o2 : none;
        a.resize(none.size(), 0.f), b.resize(none.size(), 0.f);
        drawn[p][k].q.add(at, n, a), drawn[p][k].o.add(at, n, b);
        at += n;
      };
      for (auto& it : *parts[p].items)
        if (it.reads && k < it.reads->size()) rows(it.r0 - at, nullptr, nullptr), rows(it.T, (*it.reads)[k].q, (*it.reads)[k].o);
      rows(parts[p].M - at, nullptr, nullptr);
      drawn[p][k].q.upload_all(), drawn[p][k].o.upload_all();
    }
  }
  DBuf rq, rk, rv, rsq, rsk, rr, rl, rsum, rtail;
  if (nread) {
    if (!fuse_ok) FAIL("SnapRef runs on the fused QKV epilogue");
    rq = DBuf((size_t)Mx * D * 2), rk = DBuf((size_t)Mx * D * (a8 ? 1 : 2)), rv = DBuf((size_t)D * mpad * 2), rr = DBuf((size_t)Mx * D * 2);
    rv.zero();
    if (a8) rsq = DBuf((size_t)Mx * H * 4), rsk = DBuf((size_t)Mx * H * 4);
  }
  int last = L_ - 1;
  if (fill)
    while (last > 0 && skipped(*parts[0].items, 0, last)) last--;
  for (int l = l0; l < l1; l++) {
    acquire(l);
    bool all_skip = true;
    for (auto& p : parts)
      for (int i = 0; i < (int)p.items->size(); i++) all_skip &= skipped(*p.items, i, l);
    if (all_skip) {
      release(l);
      continue;
    }
    const Block& B = blocks[l];
    for (const Part& P : parts) {
      std::optional<LoraRun::Use> use;
      if (P.set_run) use.emplace(P.run);
      const std::vector<Drawn>& draws = drawn[&P - parts.data()];
      const bool reads = !draws.empty();
      struct Forced {  // (the tails of the queries' and the output's projections run whatever the rows' own strengths)
        const LoraRun* r;
        Forced(const LoraRun* r, bool on) : r(r) { if (r) r->force = on; }
        ~Forced() { if (r) r->force = false; }
      } forced(P.run, reads);
      const int M = P.M;
      float* xp = P.x;
      const std::vector<Seg>& segs = *P.segs;
      const std::vector<AttItem>& items = *P.items;
      const float* cs = P.cs;
      bool part_skip = true;
      for (int i = 0; i < (int)items.size(); i++) part_skip &= skipped(items, i, l);
      if (part_skip) continue;
      std::vector<int> starts;
      for (auto& it : items) starts.push_back(it.r0);
      LiteRun lrun;
      for (auto& it : items)
        if (it.lites) lrun.rows.push_back({it.r0, it.T, it.lites, it.sigma});
      LiteRun::Use luse(&lrun);
      auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
      const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
      const kern::Layout fo = reads ? kern::Layout::Rows : act_in_layout(B.out, act_[l], WT::BF16, lo);  // the attention output, read by B.out as it lies
      // --- attention ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a1.as<float>() + (size_t)l * D,
                        s.m->b1.as<float>(), 1e-6f, B.qkv, act_[l], lq);
      }
      g_prof.end();
      kern::GemmOut go;
      bf16_t *kd = nullptr, *vd = nullptr;  // this pass's K / V^T (/ scales) laid out plainly
      float* skd = nullptr;
      const int vstride = mpad;
      auto use_plain = [&] {
        const bool own = fill && !fill->tiled;
        if (!own) plain_kv();
        kd = own ? fill->k[l].as<bf16_t>() : kt.as<bf16_t>();
        vd = own ? fill->v[l].as<bf16_t>() : vt.as<bf16_t>();
        if (a8) skd = own ? fill->sk[l].as<float>() : skt.as<float>();
      };
      // attention of request i (K / V^T plainly in kd / vd; with ring tiles only Q, O and the lengths are read)
      auto self_args = [&](const AttItem& it) {
        const MossRefKV* rkv = it.rkv;
        kern::AttnArgs at;
        at.q = q.as<bf16_t>() + (size_t)it.r0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        at.a_ts = D; at.a_hs = HD; at.lenA = it.n;
        if (kd) { at.ka = kd + (size_t)it.r0 * D; at.va = vd + it.r0; }
        at.a_vhs = (int64_t)HD * vstride; at.a_vds = vstride;
        if (rkv && rkv->R > 0 && rkv->tiled) {
          at.b_ts = D; at.b_hs = HD; at.lenB = rkv->R;
        } else if (rkv && rkv->R > 0) {
          at.kb = rkv->k[l].as<bf16_t>(); at.vb = rkv->v[l].as<bf16_t>(); at.b_ts = D; at.b_hs = HD; at.lenB = rkv->R;
          at.b_vhs = (int64_t)HD * rkv->vpad; at.b_vds = rkv->vpad;
        } else {
          at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
        }
        if (a8) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)it.r0 * D; at.sq = sq.as<float>() + (size_t)it.r0 * H;
          at.kv_heads = H;
          if (kd) { at.ka8 = (const int8_t*)kd + (size_t)it.r0 * D; at.ska = skd + (size_t)it.r0 * H; }
          if (rkv && rkv->R > 0 && rkv->tiled) {}
          else if (rkv && rkv->R > 0) { at.kb8 = rkv->k[l].as<int8_t>(); at.skb = rkv->sk[l].as<float>(); }
          else { at.kb8 = at.ka8; at.skb = at.ska; }
        }
        attn_out(at, o, D, HD, it.r0, fo);
        at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        at.kbias = it.kbias;
        if (it.kbias) at.kb_lo = it.T, at.kb_hi = it.n;
        return at;
      };
      // the rows' K / V^T as ring tiles straight from the QKV epilogue (references being filled: into their cache),
      // unless plain reference keys need the plain kernel
      RingTiles rt_tiles;
      std::vector<RowRun> calls;
      bool ring_ok = !items.empty() && (!fill || fill->tiled);
      for (auto& it : items) {
        calls.push_back({it.r0, it.n, false});
        ring_ok = ring_ok && (!(it.rkv && it.rkv->R > 0) || it.rkv->tiled);
      }
      if (fuse_ok) {  // GEMM + per-head norm / RoPE + V^T in one kernel
        kern::QKVEpi qe;
        qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-6f; qe.cs = cs;
        if (a8) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); }
        else qe.q = q.as<bf16_t>();
        qe.ldq = D; qe.ldk = D;
        qe.vt_hs = (int64_t)HD * vstride; qe.vt_ds = vstride;
        g_prof.begin("gemm_qkv");
        const GemmExtra ex_q = lora(B.qkv);
        const std::vector<RowRun> runs = lora_runs(B.qkv, starts, M);
        for (auto& rr : runs) ring_ok = ring_ok && qkv_gemm_fuses(B.qkv, qa, rr.n, rr.lora ? ex_q : GemmExtra{});
        if (ring_ok) rt_tiles.plan(self_args(items.front()), calls, true, false, fill ? &fill->t[l] : nullptr, [&](int n) { return read_in_place(B.qkv) && qkv_gemm_fuses(B.qkv, qa, n, lq ? ex_q : GemmExtra{}); });
        if (rt_tiles.ring < 0) use_plain();
        qe.vt = vd;
        if (a8) { qe.k8 = (int8_t*)kd; qe.sk = skd; }
        else qe.k = kd;
        rt_tiles.produce(qe, calls, runs, [&](const RowRun& rr, const kern::QKVEpi& e) { linear_qkv_rows(B.qkv, qa, rr.r0, rr.n, e, rr.lora ? ex_q : GemmExtra{}); });
        g_prof.end();
      } else {
        use_plain();
        if (!qkv) { qkv = DBuf((size_t)Mx * 3 * D * 2); vrow = DBuf((size_t)Mx * D * 2); }
        g_prof.begin("gemm_qkv");
        for (auto& rr : lora_runs(B.qkv, starts, M)) {
          go.out = qkv.as<bf16_t>() + (size_t)rr.r0 * 3 * D; go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
          linear_rows(B.qkv, qa, rr.r0, rr.n, go, {}, !rr.lora);
        }
        g_prof.end();
        kern::QKVArgs qk;
        qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * D; qk.M = M; qk.Hq = H; qk.Hk = H; qk.D = HD;
        qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-6f; qk.cs = cs; qk.rope_half = 1;
        qk.q = q.as<bf16_t>(); qk.ldq = D; qk.k = kd; qk.ldk = D; qk.v = vrow.as<bf16_t>(); qk.ldv = D;
        if (a8) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = (int8_t*)kd; qk.sk = skd; }
        g_prof.begin("qk_norm_rope");
        kern::qkv_norm_rope(qk, st_main());
        g_prof.end();
        g_prof.begin("v_transpose");
        kern::transpose_bf16(vrow.as<bf16_t>(), M, D, D, vd, vstride, st_main());
        g_prof.end();
      }
      if (fill && fill->tiled && rt_tiles.ring < 0) fill->t[l].fill(self_args(items[0]), false);
      if (fill && l == last) continue;  // references: only K/V of the last block are needed
      g_prof.begin("attention");
      for (int i = 0; i < (int)items.size(); i++) {
        if (skipped(items, i, l)) continue;
        const AttItem& it = items[i];
        const KVTiles* refs = it.rkv && it.rkv->R > 0 && it.rkv->tiled ? &it.rkv->t[l] : nullptr;
        if (!it.words) {
          rt_tiles.attend(self_args(it), i, refs);
          continue;
        }
        const int whole = rt_tiles.ring;
        auto attend = [&](const kern::AttnArgs& at) {  // (each by a plan for its own rows)
          if (whole >= 0) rt_tiles.ring = std::max(0, rt::attention_ring_produced(at));  // (at most 64 rows over int8 keys: none of its own, but only tiles are there)
          rt_tiles.attend(at, i, refs);
          rt_tiles.ring = whole;
        };
        // the text's and the references' rows, then the picture's: with the words' weights on the scores and the signs of some words' values turned
        auto part = [&](int from, int n) {
          kern::AttnArgs at = self_args(it);
          at.q += (size_t)from * D; at.Mq = n;
          if (a8) at.q8 += (size_t)from * D, at.sq += (size_t)from * H;
          attn_out(at, o, D, HD, it.r0 + from, fo);
          return at;
        };
        if (it.n > it.T) attend(part(it.T, it.n - it.T));
        if (!it.words->minus.empty()) {
          if (rt_tiles.ring >= 0) {
            kern::ring_signs(rt_tiles.of(i), kern::ring128_hs(it.n, a8), H, it.n, a8, it.words->flips.as<uint16_t>(), st_main());
          } else {
            std::vector<uint16_t> s(vstride, f2bf(1.f));
            for (int k : it.words->minus) s[it.r0 + k] = f2bf(-1.f);
            const DBuf ds = upload(s);
            kern::scale_channels(vd, 1, D, vstride, ds.as<bf16_t>(), vd, st_main());
          }
        }
        kern::AttnArgs at = part(0, it.T);
        if (it.words->pic_bias) at.kbias = it.words->pic_bias.as<float>(), at.kb_lo = it.T, at.kb_hi = it.n;
        attend(at);
      }
      const int tail_r = reads && B.out.has_lora() ? B.out.loras[0].r : 0;
      if (reads) {
        // o += what each adapter's queries read; its A r into the output projection's tail
        if (tail_r) {
          if (rsum.size() < (size_t)M * tail_r * 2) rsum = DBuf((size_t)Mx * tail_r * 2);
          rsum.zero();
        }
        for (size_t k = 0; k < draws.size(); k++) {
          {
            LoraRun::Use uq(&draws[k].q);
            kern::QKVEpi qe;
            qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-6f; qe.cs = cs;
            if (a8) { qe.q8 = rq.as<int8_t>(); qe.sq = rsq.as<float>(); qe.k8 = rk.as<int8_t>(); qe.sk = rsk.as<float>(); }
            else { qe.q = rq.as<bf16_t>(); qe.k = rk.as<bf16_t>(); }
            qe.ldq = D; qe.ldk = D; qe.vt = rv.as<bf16_t>(); qe.vt_hs = (int64_t)HD * vstride; qe.vt_ds = vstride;
            const GemmExtra ex = lora_extra(B.qkv, qa.xbp, qa.ldb, M, rl);
            for (auto& it : items)
              if (it.reads && k < it.reads->size()) linear_qkv_rows(B.qkv, qa, it.r0, it.T, qe, ex);
          }
          for (auto& it : items) {
            if (!it.reads || k >= it.reads->size()) continue;
            const KVTiles& ref = (*it.reads)[k].r->t[l];
            kern::AttnArgs at = self_args(it);
            if (ref.q8 != at.qk8) FAIL("reference pictures read in another precision of the attention");
            at.q = rq.as<bf16_t>() + (size_t)it.r0 * D;
            if (a8) at.q8 = rq.as<int8_t>() + (size_t)it.r0 * D, at.sq = rsq.as<float>() + (size_t)it.r0 * H;
            at.Mq = it.T; at.lenA = ref.n; at.lenB = 0; at.kbias = nullptr;
            attn_out(at, rr, D, HD, it.r0, kern::Layout::Rows);
            kern::attention_ring2(at, ref.kv(), {}, std::max(0, rt::attention_ring_produced(at)), st_main());
            bf16_t *oo = o.as<bf16_t>() + (size_t)it.r0 * D, *r = rr.as<bf16_t>() + (size_t)it.r0 * D;
            kern::add_bf16(oo, r, oo, (int64_t)it.T * D, st_main());
          }
          if (tail_r) {
            LoraRun::Use uo(&draws[k].o);
            lora_extra(B.out, rr.as<bf16_t>(), D, M, rtail);
            for (auto& it : items)
              if (it.reads && k < it.reads->size()) {
                const size_t at = (size_t)it.r0 * tail_r;
                kern::add_bf16(rsum.as<bf16_t>() + at, rtail.as<bf16_t>() + at, rsum.as<bf16_t>() + at, (int64_t)it.T * tail_r, st_main());
              }
          }
        }
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_[l], lo, fo);
      g_prof.end();
      g_prof.begin("gemm_out");
      const GemmExtra ex_o = lora(B.out);
      if (tail_r) kern::add_bf16(lscratch.as<bf16_t>(), rsum.as<bf16_t>(), lscratch.as<bf16_t>(), (int64_t)M * tail_r, st_main());
      {
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          if (skipped(items, s.item, l)) continue;
          const bool ul = seg_lora(B.out, s);
          rows.push_back({&B.out, &qa, s.r0, s.n, s.m->g1.as<float>(), nullptr, nullptr, ul ? &ex_o : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();

      // --- FFN ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a2.as<float>() + (size_t)l * D,
                        s.m->b2.as<float>(), 1e-6f, B.gate_up, act_[l], lg);
      }
      g_prof.end();
      g_prof.begin("gemm_up_gate");
      const bool h16 = act_for(B.down.wt, act_[l]) == WT::F16;
      const kern::Layout fh = act_in_layout(B.down, act_[l], h16 ? WT::F16 : WT::BF16, ld, &B.gate_up);
      const int64_t hl = fh == kern::Layout::Rows ? hld : F;
      {
        const GemmExtra ex_g = lora(B.gate_up);
        for (auto& rr : lora_runs(B.gate_up, starts, M))
          linear_glu_rows(B.gate_up, qa, rr.r0, rr.n, h.get(), hl, h16, kern::Glu::Situ, rr.lora ? ex_g : GemmExtra{}, fh);
      }
      g_prof.end();

      g_prof.begin("norm_quant");
      quant_act(qa, h.get(), hl, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_[l], ld, fh);
      g_prof.end();
      g_prof.begin("gemm_down");
      const GemmExtra ex_d = lora(B.down);
      {
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          if (skipped(items, s.item, l)) continue;
          const bool ul = seg_lora(B.down, s);
          rows.push_back({&B.down, &qa, s.r0, s.n, s.m->g2.as<float>(), nullptr, nullptr, ul ? &ex_d : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();
    }
    release(l);
    if (fill && l == last) break;
    if (!fill && parts.size() == 1) {
      static const char* dd = getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
      if (dd) {
        auto hx = download<float>(parts[0].x, (size_t)parts[0].M * D);
        FILE* fp = fopen(strf("%s/moss_x_l%d.f32", dd, l).c_str(), "wb");
        fwrite(hx.data(), 4, hx.size(), fp);
        fclose(fp);
      }
    }
  }
}

void MossDiT::build_ref_kv(const std::vector<MossRef>& refs, MossRefKV& out, const std::vector<float>* strengths, bool plain, int place, float f, const std::vector<float>* role) {
  if (!loaded_) FAIL("DiT not loaded");
  int R = 0;
  for (auto& r : refs) R += r.h * r.w;
  out.R = R;
  out.k8 = attn8_;
  out.vpad = (R + 63) / 64 * 64;
  out.k.clear(); out.v.clear(); out.sk.clear(); out.t.clear();
  out.tiled = false;
  if (R == 0) return;
  const std::vector<float> st = strengths_of(strengths);
  const Linear& emb = embedder_for(st);
  DBuf x((size_t)R * D * 4);
  int row = 0;
  for (auto& r : refs) {
    embed(r.lat, nullptr, r.h * r.w, x.as<float>() + (size_t)row * D, emb, st);
    row += r.h * r.w;
  }
  std::vector<float> pos;
  ref_positions(pos, refs, place, f);
  DBuf dcs = upload(moss_rope_table(pos));
  if (mods_.size() > 32) mods_.clear();
  Mod own;
  if (role) modulation(0.f, own, st, role);
  const Mod& m0 = role ? own : mod_for(0.f, st);
  if (!plain) {  // the steps' attention (a request's rows on [its rows ; references]) runs on the ring: keep tiles
    kern::AttnArgs at;
    at.v_trans = true; at.qk8 = attn8_; at.lenA = at.Mq = at.lenB = R;
    at.heads = H; at.heads_per_kv = 1; at.d = HD; at.kv_heads = H;
    out.tiled = rt::attention_ring_produced(at) >= 0;
  }
  if (out.tiled) out.t.resize(L_);
  for (int l = 0; l < L_ && !out.tiled; l++) {
    out.k.emplace_back((size_t)R * D * (attn8_ ? 1 : 2), false);
    if (attn8_) out.sk.emplace_back((size_t)R * H * 4, false);
    out.v.emplace_back((size_t)out.vpad * D * 2, false);
    out.v.back().zero();
  }
  std::vector<Seg> segs = {{0, R, &m0, 0}};
  std::vector<AttItem> items = {{0, R, R, nullptr, nullptr, nullptr}};
  auto run = uniform_run(st, R);
  LoraRun::Use use(run.get());
  run_blocks({{x.as<float>(), R, &segs, dcs.as<float>(), &items, nullptr, false}}, &out);
  g_prof.report("refs");
  sync();
}

void MossDiT::read_refs(const std::vector<ReadIn>& refs, int step, float f, const std::vector<float>& role, const std::vector<float>& lam, const std::vector<float>* strengths, MossRead& out) {
  if ((int)lam.size() != L_ * H || (!role.empty() && (int)role.size() != D)) FAIL("SnapRef: an adapter of another size than the model");
  const int qb = attn8_ ? 1 : 2;
  int R = 0;
  for (auto& r : refs) {
    const int n = r.ref.h * r.ref.w;
    if (!r.keep.empty() && (int)r.keep.size() != n) FAIL("SnapRef: a mask of %zu tokens for a picture of %d", r.keep.size(), n);
    R += r.keep.empty() ? n : (int)std::count_if(r.keep.begin(), r.keep.end(), [](char c) { return c != 0; });
  }
  if (!R) FAIL("SnapRef: nothing of the reference pictures is left");
  const int pad = (R + 63) / 64 * 64;
  // (once a set of pictures: joined and scaled on the host)
  std::vector<std::vector<uint8_t>> k(L_, std::vector<uint8_t>((size_t)R * D * qb));
  std::vector<std::vector<uint16_t>> v(L_, std::vector<uint16_t>((size_t)D * pad, 0));
  std::vector<std::vector<float>> sk(L_, std::vector<float>(attn8_ ? (size_t)R * H : 0));
  int at = 0;
  for (size_t i = 0; i < refs.size(); i++) {
    MossRefKV kv;
    build_ref_kv({refs[i].ref}, kv, strengths, true, (int)i * step, f, role.empty() ? nullptr : &role);
    std::vector<int> from;
    for (int n = 0; n < kv.R; n++)
      if (refs[i].keep.empty() || refs[i].keep[n]) from.push_back(n);
    for (int l = 0; l < L_; l++) {
      const std::vector<uint8_t> hk = download<uint8_t>(kv.k[l].get(), (size_t)kv.R * D * qb);
      const std::vector<uint16_t> hv = download<uint16_t>(kv.v[l].get(), (size_t)D * kv.vpad);
      const std::vector<float> hs = attn8_ ? download<float>(kv.sk[l].get(), (size_t)kv.R * H) : std::vector<float>();
      parallel_for((int)from.size(), 64, [&](int n) {
        memcpy(&k[l][(size_t)(at + n) * D * qb], &hk[(size_t)from[n] * D * qb], (size_t)D * qb);
        if (attn8_) std::copy_n(&hs[(size_t)from[n] * H], H, &sk[l][(size_t)(at + n) * H]);
      });
      parallel_for(D, 64, [&](int d) {
        const float m = lam[(size_t)l * H + d / HD];
        for (size_t n = 0; n < from.size(); n++) v[l][(size_t)d * pad + at + n] = f2bf(bf2f(hv[(size_t)d * kv.vpad + from[n]]) * m);
      });
      kv.k[l] = DBuf(), kv.v[l] = DBuf();
    }
    at += (int)from.size();
  }
  out.t.clear();
  out.t.resize(L_);
  out.R = R;
  for (int l = 0; l < L_; l++) {
    DBuf dk = upload(k[l]), dv = upload(v[l]), ds;
    kern::AttnArgs a;
    a.v_trans = true; a.ka = dk.as<bf16_t>(); a.va = dv.as<bf16_t>(); a.a_ts = D; a.a_hs = HD; a.lenA = R; a.a_vhs = (int64_t)HD * pad; a.a_vds = pad;
    a.kb = a.ka; a.vb = a.va; a.b_ts = D; a.b_hs = HD; a.b_vhs = a.a_vhs; a.b_vds = a.a_vds;
    a.heads = H; a.heads_per_kv = 1; a.d = HD; a.kv_heads = H;
    if (attn8_) { ds = upload(sk[l]); a.qk8 = true; a.ka8 = dk.as<int8_t>(); a.ska = ds.as<float>(); a.kb8 = a.ka8; a.skb = a.ska; }
    out.t[l].fill(a, false);
    sync();
  }
}

void MossDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();  // before taking references into the map
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr), mods0(nI, nullptr);
  std::vector<int> nreal(nI);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const MossCond& c = *it.c;
    const int T = it.h * it.w;
    if (T != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, T);
    if (c.R > 0 && (!it.refs || it.refs->empty())) FAIL("in-sequence references missing");
    st[i] = strengths_of(it.strengths);
    mods[i] = &mod_for(it.sigma, st[i]);
    if (c.R > 0) mods0[i] = &mod_for(0.f, st[i]);
    nreal[i] = c.T + c.L + c.R;
  }
  // rows of the items idx stacked in this order: each but the last padded to a 16-row boundary (aligned K / V^T
  // columns for the attention loads)
  // (passes of different lengths: on whole tiles of the activations, where each one's part of the QKV projection can be a launch, RingTiles::produce)
  const int grid = std::any_of(nreal.begin(), nreal.end(), [&](int n) { return n != nreal[0]; }) ? kern::kFragRows : 16;
  auto rows_of = [&](const std::vector<int>& idx, std::vector<int>& r0, std::vector<int>& nalloc) {
    const int n = (int)idx.size();
    r0.resize(n);
    nalloc.resize(n);
    int M = 0;
    for (int k = 0; k < n; k++) {
      nalloc[k] = k + 1 < n ? (nreal[idx[k]] + grid - 1) / grid * grid : nreal[idx[k]];
      r0[k] = M;
      M += nalloc[k];
    }
    return M;
  };
  // one chunk laid out alone: rows, modulation segments, attention items, RoPE rows, LoRA strengths
  struct Lay {
    int M = 0;
    std::vector<int> r0, nalloc;
    std::vector<Seg> segs;
    std::vector<AttItem> att;
    DBuf dcs;
    const float* cs = nullptr;
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.M = rows_of(idx, o.r0, o.nalloc);
    if (n > 1) {
      o.dcs = DBuf((size_t)o.M * 128 * 4);
      o.dcs.zero();
      o.cs = o.dcs.as<float>();
    } else {
      o.cs = items[idx[0]].c->cs.as<float>();
    }
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const Item& it = items[i];
      const MossCond& c = *it.c;
      if (c.R > 0) {
        o.segs.push_back({o.r0[k], c.T + c.L, mods[i], k});
        o.segs.push_back({o.r0[k] + c.T + c.L, o.nalloc[k] - c.T - c.L, mods0[i], k});
      } else if (k > 0 && o.segs.back().m == mods[i] && st[i] == st[idx[k - 1]] && it.skip == items[idx[k - 1]].skip &&
                 o.segs.back().r0 + o.segs.back().n == o.r0[k]) {
        // consecutive items at one timestep with the same LoRA strengths and skipped blocks share a segment (one launch
        // of each op)
        o.segs.back().n += o.nalloc[k];
      } else {
        o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      }
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * 128, c.cs.get(), (size_t)nreal[i] * 128 * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], nreal[i], o.nalloc[k], c.kbias ? c.kbias.as<float>() : nullptr, it.rkv, &it.skip, it.lites, c.T, it.sigma, it.reads.empty() ? nullptr : &it.reads, c.words() ? &c : nullptr});
      if (lora_.dynamic()) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.run.upload_all();
  };
  // blocks run chunk by chunk (sched::dit_pass_rows): the items idx sit at rows r0s of xb
  const int cap = sched::dit_pass_rows();
  auto make_parts = [&](float* xb, const std::vector<int>& idx, const std::vector<int>& r0s, const std::vector<int>& nal,
                        std::vector<Lay>& lays, std::vector<Part>& parts) {
    const auto ch = pass_chunks(nal, cap);
    lays.clear();
    lays.resize(ch.size());
    parts.clear();
    for (size_t c = 0; c < ch.size(); c++) {
      layout(std::vector<int>(idx.begin() + ch[c].first, idx.begin() + ch[c].second), lays[c]);
      parts.push_back({xb + (size_t)r0s[ch[c].first] * D, lays[c].M, &lays[c].segs, lays[c].cs, &lays[c].att,
                       lora_.dynamic() ? &lays[c].run : nullptr, true});
    }
  };
  std::vector<int> all(nI), r0, nal;
  for (int i = 0; i < nI; i++) all[i] = i;
  const int M = rows_of(all, r0, nal);
  DBuf x((size_t)M * D * 4);
  if (nI > 1) x.zero();
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const MossCond& c = *it.c;
    const int T = c.T;
    const Linear& emb = embedder_for(st[i]);
    if (it.ctrl && emb.K == CIN) FAIL("control maps need the colour-depth control adapter enabled");
    float* xr = x.as<float>() + (size_t)r0[i] * D;
    embed(it.x, it.ctrl, T, xr, emb, st[i]);
    HIP_CHECK(hipMemcpyAsync(xr + (size_t)T * D, c.txt.get(), (size_t)c.L * D * 4, hipMemcpyDeviceToDevice, st_main()));
    if (c.R > 0) {
      int row = T + c.L;
      for (auto& r : *it.refs) {
        embed(r.lat, nullptr, r.h * r.w, xr + (size_t)row * D, emb, st[i]);
        row += r.h * r.w;
      }
      if (row != nreal[i]) FAIL("in-sequence references do not match the conditioning");
    }
  }
  std::vector<Lay> full_lays;
  std::vector<Part> full_parts;
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      if (full_parts.empty()) make_parts(x.as<float>(), all, r0, nal, full_lays, full_parts);
      run_blocks(full_parts, nullptr, l0, l1);
      return;
    }
    std::vector<int> pr0, pnal;
    const int pM = rows_of(*sub, pr0, pnal);
    DBuf xs((size_t)pM * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)pr0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)nreal[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      std::vector<Lay> lays;
      std::vector<Part> parts;
      make_parts(xs.as<float>(), *sub, pr0, pnal, lays, parts);
      run_blocks(parts, nullptr, l0, l1);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)pr0[k] * D,
                               (size_t)nreal[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++)
    cr[i] = {items[i].cache, items[i].cache_pass, r0[i], nreal[i], 0, items[i].c->T};
  run_cached(x, D, L_, cr, runner);
  g_prof.report("step");
  // final modulated norm + projection of each item's image rows
  for (int i = 0; i < nI; i++) {
    const int T = items[i].c->T;
    DBuf xn((size_t)T * D * 2);
    kern::QuantArgs qa;
    qa.x = x.as<float>() + (size_t)r0[i] * D; qa.ldx = D; qa.M = T; qa.K = D; qa.pro = kern::Pro::RMSNormAB;
    qa.vec = mods[i]->af.as<float>(); qa.vec2 = mods[i]->bf.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr;
    qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = items[i].v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
    auto frun = uniform_run(st[i], T);
    LoraRun::Use use(frun.get());
    small_fwd(final_lin, xn.as<bf16_t>(), D, T, o);
  }
}

void MossDiT::forward(const float* xin, const float* ctrl, int h, int w, float sigma, const MossCond& c,
                      const std::vector<MossRef>& refs, const MossRefKV* rkv, const std::set<int>& skip, float* v_out) {
  Item it;
  it.x = xin; it.ctrl = ctrl; it.h = h; it.w = w; it.sigma = sigma; it.c = &c; it.refs = &refs; it.rkv = rkv;
  it.skip = skip; it.v_out = v_out;
  forward_batch({it});
}

}  // namespace korat
