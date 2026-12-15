#include "models/moss_dit.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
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
void MossDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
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

  RowPlace glu, pad;
  glu.kind = RowPlace::SwigluUpFirst;  // [hidden; gate] -> [16 gate | 16 hidden]
  pad.pad = true;                      // ffn_down K = 8192: power-of-two rows
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("layers.%d.", i);
    const bool fused = has_linear(st, b + "proj.qkv");
    return {{fused ? std::vector<std::string>{b + "proj.qkv"} : std::vector<std::string>{b + "proj.q", b + "proj.k", b + "proj.v"},
             !fused, {}},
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
    stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)),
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
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(act_for(g.wt, act_)), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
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
  lora_specs_.clear();
  lora_merged_ = false;
  lora_dynamic_ = false;
  embedder_slot_ = -1;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {
struct Target {
  int block;   // >= 0 main block, -1 - i text block i, -100 small layer
  int which;   // main: 0 qkv 1 out 2 gate_up 3 down ; text: 0 qkv 1 proj 2 gate 3 up 4 down ; small: index
  int row0, rows;
};

std::string normalize_module(std::string k) {
  for (const char* p : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."})
    if (k.rfind(p, 0) == 0) k = k.substr(strlen(p));
  if (k.rfind("lora_unet_", 0) == 0) {
    k = k.substr(10);
    k = std::regex_replace(k, std::regex(R"(^layers_(\d+)_proj_)"), "layers.$1.proj.");
    k = std::regex_replace(k, std::regex(R"(^text_embedder_blocks_(\d+)_)"), "text_embedder.blocks.$1.");
    k = std::regex_replace(k, std::regex(R"(^text_embedder_proj$)"), "text_embedder.proj");
    k = std::regex_replace(k, std::regex(R"(^time_embedding_(\d+)$)"), "time_embedding.$1");
  }
  return k;
}

bool map_target(const std::string& mod, int D, int F, Target& t) {
  static const std::regex re(R"(^layers\.(\d+)\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)$)");
  static const std::regex rt(R"(^text_embedder\.blocks\.(\d+)\.(qkv|proj|ffn_gate|ffn_up|ffn_down)$)");
  std::smatch m;
  if (std::regex_match(mod, m, re)) {
    const int b = std::stoi(m[1]);
    const std::string w = m[2];
    if (w == "qkv") t = {b, 0, 0, 3 * D};
    else if (w == "q") t = {b, 0, 0, D};
    else if (w == "k") t = {b, 0, D, D};
    else if (w == "v") t = {b, 0, 2 * D, D};
    else if (w == "o") t = {b, 1, 0, D};
    else if (w == "ffn_up_gate") t = {b, 2, 0, 2 * F};
    else t = {b, 3, 0, D};
    return true;
  }
  if (std::regex_match(mod, m, rt)) {
    const int b = std::stoi(m[1]);
    const std::string w = m[2];
    const int which = w == "qkv" ? 0 : w == "proj" ? 1 : w == "ffn_gate" ? 2 : w == "ffn_up" ? 3 : 4;
    const int rows = which == 0 ? 3 * D : (which == 2 || which == 3) ? F : D;
    t = {-1 - b, which, 0, rows};
    return true;
  }
  static const char* small[] = {"video_embedder", "time_embedding.0", "time_embedding.2", "shared_block_modulation",
                                "video_head_modulation", "final_linear_video", "text_embedder.proj"};
  for (int i = 0; i < 7; i++)
    if (mod == small[i]) { t = {-100, i, 0, -1}; return true; }
  return false;
}

std::vector<MossDiT::LoraSpec> active_loras(const std::vector<MossDiT::LoraSpec>& in) {
  std::vector<MossDiT::LoraSpec> out;
  for (auto& l : in)
    if (l.strength != 0.f) out.push_back(l);
  return out;
}
}  // namespace

bool MossDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) const {
  return lora_merged_ && (dynamic || active_loras(loras) != lora_specs_);
}

void MossDiT::set_loras(const std::vector<LoraSpec>& in, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  // dynamic: every LoRA keeps its slot (index) whatever its default strength
  const std::vector<LoraSpec> loras = dynamic ? in : active_loras(in);
  if (loras == lora_specs_ && dynamic == lora_dynamic_) return;
  if (lora_merged_) {
    LOGI("MOSS DiT: changing merged LoRAs, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r);
  }
  Linear* smalls[7] = {&video_in, &t1, &t2, &mod_lin, &head_lin, &final_lin, &txt_proj};
  auto layer_of = [&](const Target& t) -> Linear& {
    if (t.block >= 0) {
      Block& B = blocks[t.block];
      return t.which == 0 ? B.qkv : t.which == 1 ? B.out : t.which == 2 ? B.gate_up : B.down;
    }
    if (t.block == -100) return *smalls[t.which];
    TBlock& B = tblocks[-1 - t.block];
    return t.which == 0 ? B.qkv : t.which == 1 ? B.proj : t.which == 2 ? B.gate : t.which == 3 ? B.up : B.down;
  };
  for (auto& B : blocks) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (auto& B : tblocks) { B.qkv.loras.clear(); B.proj.loras.clear(); B.gate.loras.clear(); B.up.loras.clear(); B.down.loras.clear(); }
  for (Linear* l : smalls) l->loras.clear();
  if (video_in_orig.w) {  // a control adapter's embedder was active: back to the checkpoint's
    video_in = std::move(video_in_orig);
    video_in_orig = Linear();
  }
  lora_specs_.clear();
  lora_dynamic_ = dynamic;
  embedder_slot_ = -1;
  mods_.clear();
  if (loras.empty()) return;
  Timer tm;
  const char* me = getenv("KORAT_LORA_MERGE");
  const bool merge_ok = !dynamic && !(me && !strcmp(me, "0"));
  struct Piece {
    const SafeTensors* st;
    std::string a, b;
    Target t;
    int r;
    float scale;  // (strength *) alpha / rank
    int slot;
  };
  std::map<std::pair<int, int>, std::vector<Piece>> per;
  std::vector<std::unique_ptr<SafeTensors>> files;
  for (size_t si = 0; si < loras.size(); si++) {
    const LoraSpec& spec = loras[si];
    files.push_back(std::make_unique<SafeTensors>(spec.path));
    const SafeTensors& st = *files.back();
    // colour / depth control adapters ship a full replacement video_embedder (wider input)
    for (const char* pre : {"", "diffusion_model.", "transformer.", "model.diffusion_model."}) {
      const std::string kw = std::string(pre) + "video_embedder.weight";
      if (!st.has(kw)) continue;
      Linear L = load_linear(st, std::string(pre) + "video_embedder", WConv{WT::BF16});
      if (L.N != D) FAIL("lora %s: video_embedder has %d outputs", spec.path.c_str(), L.N);
      if (!L.bias && video_in.bias) {  // keep the checkpoint bias
        L.bias = DBuf(video_in.bias.size(), false);
        HIP_CHECK(hipMemcpy(L.bias.get(), video_in.bias.get(), video_in.bias.size(), hipMemcpyDeviceToDevice));
      }
      if (!video_in_orig.w) video_in_orig = std::move(video_in);
      video_in = std::move(L);
      if (dynamic) embedder_slot_ = (int)si;
      LOGI("LoRA %s: video_embedder replaced (%d input channels)", spec.path.c_str(), video_in.K);
      break;
    }
    struct Mod { std::string a, b, alpha; };
    std::map<std::string, Mod> mods;
    for (auto& kv : st.all()) {
      const std::string& k = kv.first;
      std::string base, kind;
      for (const char* suf : {".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora_A", ".lora_B",
                              ".alpha"}) {
        const size_t n = strlen(suf);
        if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
      }
      if (base.empty()) continue;
      Mod& m = mods[normalize_module(base)];
      if (kind == ".lora_A.weight" || kind == ".lora_down.weight" || kind == ".lora_A") m.a = k;
      else if (kind == ".lora_B.weight" || kind == ".lora_up.weight" || kind == ".lora_B") m.b = k;
      else m.alpha = k;
    }
    // alpha without per-module tensors: Moss-Image-Edit adapter_config (modules.<name>.alpha) or a global "alpha"
    float meta_alpha = -1.f;
    nlohmann::json adapter;
    {
      const auto& md = st.metadata();
      for (const char* key : {"alpha", "lora_alpha", "ss_network_alpha"})
        if (md.count(key)) { try { meta_alpha = std::stof(md.at(key)); } catch (...) {} }
      if (md.count("adapter_config")) { try { adapter = nlohmann::json::parse(md.at("adapter_config")); } catch (...) {} }
    }
    int used = 0, skipped = 0;
    for (auto& kv : mods) {
      Target t;
      if (kv.second.a.empty() || kv.second.b.empty() || !map_target(kv.first, D, F_, t) ||
          (t.block >= 0 && t.block >= L_) || (t.block < 0 && t.block > -100 && -1 - t.block >= (int)tblocks.size())) {
        if (skipped < 8) LOGW("lora %s: module %s not applied", spec.path.c_str(), kv.first.c_str());
        skipped++;
        continue;
      }
      Linear& lin = layer_of(t);
      if (t.rows < 0) t.rows = lin.N;
      const TInfo& ia = st.info(kv.second.a);
      const TInfo& ib = st.info(kv.second.b);
      const int r = (int)ia.shape[0];
      if (ia.shape.size() != 2 || ib.shape.size() != 2 || (int)ia.shape[1] != lin.K || (int)ib.shape[0] != t.rows ||
          (int)ib.shape[1] != r) {
        LOGW("lora %s: shape mismatch for %s", spec.path.c_str(), kv.first.c_str());
        skipped++;
        continue;
      }
      float alpha = meta_alpha > 0.f ? meta_alpha : (float)r;
      if (adapter.is_object() && adapter.contains("modules") && adapter["modules"].contains(kv.first) &&
          adapter["modules"][kv.first].contains("alpha"))
        alpha = adapter["modules"][kv.first]["alpha"].get<float>();
      if (!kv.second.alpha.empty()) alpha = st.to_f32(kv.second.alpha)[0];
      per[{t.block, t.which}].push_back({&st, kv.second.a, kv.second.b, t, r, (dynamic ? 1.f : spec.strength) * alpha / r, (int)si});
      used++;
    }
    LOGI("LoRA %s (x%.2f): %d modules, %d skipped", spec.path.c_str(), spec.strength, used, skipped);
  }

  int n_merged = 0, n_branch = 0;
  auto unstage = [&] { stack_.edit_end(); };  // merged block images back to RAM
  bool touched_stream = false;
  for (auto& kv : per) {
    const int bl = kv.first.first, which = kv.first.second;
    Target t0 = kv.second[0].t;
    Linear& lin = layer_of(t0);
    int R = 0;
    for (auto& p : kv.second) R += p.r;
    R = (R + 7) / 8 * 8;  // zero rank padding: the GEMM's low-rank tail reads 16-byte rows
    const int K = lin.K, N = lin.N;
    std::vector<float> A((size_t)R * K), Bm((size_t)N * R, 0.f);
    int r0 = 0;
    const bool glu = bl >= 0 && which == 2;
    for (auto& p : kv.second) {
      const std::vector<float> a = p.st->to_f32(p.a), b = p.st->to_f32(p.b);
      std::copy(a.begin(), a.end(), A.begin() + (size_t)r0 * K);
      for (int row = 0; row < p.t.rows; row++) {
        int dst = p.t.row0 + row;
        if (glu) dst = glu_row(lin, RowPlace::SwigluUpFirst, dst);  // checkpoint [hidden F; gate F]
        for (int c = 0; c < p.r; c++) Bm[(size_t)dst * R + r0 + c] = b[(size_t)row * p.r + c] * p.scale;
      }
      r0 += p.r;
    }
    const bool streamed = bl >= 0 && stack_.ws().streamed(bl);
    const bool merge = merge_ok && (lin.wt == WT::BF16 || lin.wt == WT::F16) && lin.group == 0;
    if (merge) {
      void* w = lin.w.get();
      if (streamed) {  // merged in a device copy of the block's image (written back by unstage)
        w = stack_.edit(bl, which);
        touched_stream = true;
      }
      if (!w) FAIL("lora merge: weights not resident");
      DBuf dA = upload(A), dB = upload(Bm);
      kern::lora_merge(w, lin.wt, lin.wld(), N, K, dB.as<float>(), dA.as<float>(), R, st_main());
      sync();
      n_merged += (int)kv.second.size();
    } else {
      std::vector<uint16_t> Ab(A.size()), Bb(Bm.size());
      for (size_t i = 0; i < A.size(); i++) Ab[i] = f2bf(A[i]);
      for (size_t i = 0; i < Bm.size(); i++) Bb[i] = f2bf(Bm[i]);
      LoraPart part;
      part.r = R;
      part.a = DBuf(Ab.size() * 2, false);
      h2d(part.a.get(), Ab.data(), Ab.size() * 2);
      part.b = DBuf(Bb.size() * 2, false);
      h2d(part.b.get(), Bb.data(), Bb.size() * 2);
      if (dynamic) {
        part.slot.assign(R, -1);
        int c0 = 0;
        for (auto& p : kv.second) {
          for (int c = 0; c < p.r; c++) part.slot[c0 + c] = p.slot;
          c0 += p.r;
        }
        part.dslot = upload(part.slot, false);
      }
      lin.loras.push_back(std::move(part));
      n_branch += (int)kv.second.size();
    }
  }
  unstage();
  (void)touched_stream;  // the next pass copies the merged images again (edit_end)
  lora_merged_ = n_merged > 0;
  lora_specs_ = loras;
  LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", n_merged, kern::dt_name(weight_type()),
       n_branch, dynamic ? " (per-request strengths)" : "", tm.ms());
}

std::vector<float> MossDiT::strengths_of(const std::vector<float>* s) const {
  if (!lora_dynamic_) return {};
  if (s && s->size() == lora_specs_.size()) return *s;
  if (s && !s->empty()) FAIL("%zu LoRA strengths for %zu loaded LoRAs", s->size(), lora_specs_.size());
  std::vector<float> d;
  for (auto& l : lora_specs_) d.push_back(l.strength);
  return d;
}

const Linear& MossDiT::embedder_for(const std::vector<float>& st) const {
  if (!video_in_orig.w || !lora_dynamic_) return video_in;  // no adapter, or the fixed LoRA set includes it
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

// ---------------- small layers (bf16 activations, LoRA branch included) ----------------
static void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  QAct qa;
  const bool lo = lin.lora_active();
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lo);
  linear(lin, qa, o);
  if (lo) linear_lora(lin, qa.xbp, qa.ldb, M, o);
}

// ---------------- modulation ----------------
const MossDiT::Mod& MossDiT::mod_for(float sigma, const std::vector<float>& st) {
  std::string key = strf("%a", sigma);
  for (float v : st) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  Mod& m = mods_[key];
  modulation(sigma, m, st);
  return m;
}

void MossDiT::modulation(float sigma, Mod& m, const std::vector<float>& st) {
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
  for (int i = 0; i < D; i++) tb[i] = f2bf(th[i]);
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
    linear(B.qkv, qa, go);
    linear_lora(B.qkv, qa.xbp, qa.ldb, L, go);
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
    linear(B.proj, qa, go);
    linear_lora(B.proj, qa.xbp, qa.ldb, L, go);
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-6f, B.gate, WT::BF16,
              B.gate.has_lora() || B.up.has_lora());
    go.out = g.get(); go.ldo = Ft; go.mode = kern::OutMode::StoreBF16;
    linear(B.gate, qa, go);
    linear_lora(B.gate, qa.xbp, qa.ldb, L, go);
    if (B.up.group != B.gate.group || act_for(B.up.wt, WT::BF16) != act_for(B.gate.wt, WT::BF16))
      quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-6f, B.up, WT::BF16, B.up.has_lora());
    go.out = u.get();
    linear(B.up, qa, go);
    linear_lora(B.up, qa.xbp, qa.ldb, L, go);
    kern::glu_split(u.as<bf16_t>(), Ft, g.as<bf16_t>(), Ft, hh.as<bf16_t>(), Ft, L, Ft, kern::Glu::Situ, st_main());
    quant_act(qa, hh.get(), Ft, L, Ft, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16, B.down.has_lora());
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear(B.down, qa, go);
    linear_lora(B.down, qa.xbp, qa.ldb, L, go);
  }
}

static void ref_positions(std::vector<float>& pos, const std::vector<MossRef>& refs) {
  for (size_t i = 0; i < refs.size(); i++)
    for (int y = 0; y < refs[i].h; y++)
      for (int x = 0; x < refs[i].w; x++)
        pos.insert(pos.end(), {(float)(i + 1), 0.f, (float)(y - (refs[i].h - 1) / 2.0), (float)(x - (refs[i].w - 1) / 2.0)});
}

void MossDiT::prepare_cond(const float* txt, int L, int h, int w, RefMode mode, const std::vector<MossRef>& refs,
                           const std::vector<float>& text_bias, MossCond& out, const std::vector<float>* strengths) {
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
  // ai-toolkit formats place the references on the image's frame position; shifting image and text by -L keeps
  // the references at f = 0 (where their isolated K/V were computed). Moss-Image-Edit puts them at the text start.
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
// `segs` cover all M rows (each with its modulation and the evaluation it belongs to); `items` are the
// evaluations: rows [r0, r0 + nq) query the item's own n key rows (+ its isolated reference K/V). Rows of an item
// that skips a block keep their residual for that block.
void MossDiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, const std::vector<AttItem>& items,
                         MossRefKV* fill, int l0, int l1) {
  if (l1 < 0) l1 = L_;
  QAct qa;
  const int F = F_;
  // FFN hidden rows: padded like ffn_down's weights when the down GEMM reads them in place (16-bit activations)
  const int64_t hld = act_ld(blocks[0].down, WT::BF16);
  DBuf q((size_t)M * D * 2), o((size_t)M * D * 2), h((size_t)M * hld * 2);
  DBuf qkv, vrow;  // unfused QKV path only (KORAT_QKV_FUSE=0)
  static const bool fuse_ok = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf kt, vt, skt, sq;
  // runtime LoRA branches: x A^T is computed first and (x A^T) B^T runs inside the layer's GEMM (low-rank tail),
  // so the fused QKV / GLU epilogues stay in use and no output is read back and rewritten
  DBuf lscratch;
  auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
  const bool a8 = fill ? fill->k8 : attn8_;
  if (a8) sq = DBuf((size_t)M * H * 4);
  for (auto& it : items)
    if (it.rkv && it.rkv->R > 0 && it.rkv->k8 != a8) FAIL("reference K/V cache precision mismatch");
  const int mpad = (M + 63) / 64 * 64;
  if (!fill) {
    kt = DBuf((size_t)M * D * (a8 ? 1 : 2));
    if (a8) skt = DBuf((size_t)M * H * 4);
    vt = DBuf((size_t)D * mpad * 2);
    vt.zero();
  }
  auto skipped = [&](int item, int l) { return items[item].skip && items[item].skip->count(l) > 0; };
  // per layer: row runs of requests that do / don't use its LoRAs (see lora_runs)
  std::vector<int> starts;
  for (auto& it : items) starts.push_back(it.r0);
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  bool any_skip = false;
  for (auto& it : items) any_skip |= it.skip && !it.skip->empty();
  // Each item queries only its own rows: the attention kernel takes another (equally exact, differently rounded)
  // softmax path in waves that hold rows past the query count, so padding rows as queries would change the
  // results of the rows sharing their wave. The rows they leave (alignment padding, items skipping a block) keep
  // zeros: finite, so their V^T columns stay finite where the next item's tiles read past its keys.
  if (items.size() > 1) o.zero();
  (void)any_skip;
  int last = L_ - 1;
  if (fill)
    while (last > 0 && skipped(0, last)) last--;
  for (int l = l0; l < l1; l++) {
    acquire(l);
    bool all_skip = true;
    for (int i = 0; i < (int)items.size(); i++) all_skip &= skipped(i, l);
    if (all_skip) {
      release(l);
      continue;
    }
    const Block& B = blocks[l];
    const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
    // --- attention ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a1.as<float>() + (size_t)l * D,
                    s.m->b1.as<float>(), 1e-6f, B.qkv, act_, lq);
    g_prof.end();
    kern::GemmOut go;
    bf16_t* kd = fill ? fill->k[l].as<bf16_t>() : kt.as<bf16_t>();
    float* skd = a8 ? (fill ? fill->sk[l].as<float>() : skt.as<float>()) : nullptr;
    bf16_t* vd = fill ? fill->v[l].as<bf16_t>() : vt.as<bf16_t>();
    const int vstride = fill ? fill->vpad : mpad;
    if (fuse_ok) {  // GEMM + per-head norm / RoPE + V^T in one kernel
      kern::QKVEpi qe;
      qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-6f; qe.cs = cs;
      if (a8) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = (int8_t*)kd; qe.sk = skd; }
      else { qe.q = q.as<bf16_t>(); qe.k = kd; }
      qe.ldq = D; qe.ldk = D;
      qe.vt = vd; qe.vt_hs = (int64_t)HD * vstride; qe.vt_ds = vstride;
      g_prof.begin("gemm_qkv");
      const GemmExtra ex_q = lora(B.qkv);
      for (auto& rr : lora_runs(B.qkv, starts, M)) linear_qkv_rows(B.qkv, qa, rr.r0, rr.n, qe, rr.lora ? ex_q : GemmExtra{});
      g_prof.end();
    } else {
      if (!qkv) { qkv = DBuf((size_t)M * 3 * D * 2); vrow = DBuf((size_t)M * D * 2); }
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
    if (fill && l == last) {  // references: only K/V of the last block are needed
      release(l);
      break;
    }
    g_prof.begin("attention");
    for (int i = 0; i < (int)items.size(); i++) {
      if (skipped(i, l)) continue;
      const AttItem& it = items[i];
      const MossRefKV* rkv = it.rkv;
      kern::AttnArgs at;
      at.q = q.as<bf16_t>() + (size_t)it.r0 * D; at.q_ts = D; at.q_hs = HD;
      at.v_trans = true;
      at.ka = kd + (size_t)it.r0 * D; at.va = vd + it.r0; at.a_ts = D; at.a_hs = HD; at.lenA = it.n;
      at.a_vhs = (int64_t)HD * vstride; at.a_vds = vstride;
      if (rkv && rkv->R > 0) {
        at.kb = rkv->k[l].as<bf16_t>(); at.vb = rkv->v[l].as<bf16_t>(); at.b_ts = D; at.b_hs = HD; at.lenB = rkv->R;
        at.b_vhs = (int64_t)HD * rkv->vpad; at.b_vds = rkv->vpad;
      } else {
        at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
      }
      if (a8) {
        at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)it.r0 * D; at.sq = sq.as<float>() + (size_t)it.r0 * H;
        at.kv_heads = H;
        at.ka8 = (const int8_t*)kd + (size_t)it.r0 * D; at.ska = skd + (size_t)it.r0 * H;
        if (rkv && rkv->R > 0) { at.kb8 = rkv->k[l].as<int8_t>(); at.skb = rkv->sk[l].as<float>(); }
        else { at.kb8 = at.ka8; at.skb = at.ska; }
      }
      at.o = o.as<bf16_t>() + (size_t)it.r0 * D; at.o_ts = D; at.o_hs = HD;
      at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
      at.kbias = it.kbias;
      rt::attention(at, st_main());
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_, lo);
    g_prof.end();
    g_prof.begin("gemm_out");
    const GemmExtra ex_o = lora(B.out);
    for (auto& s : segs) {
      if (skipped(s.item, l)) continue;
      go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
      go.gate = s.m->g1.as<float>();
      const bool ul = seg_lora(B.out, s);
      linear_rows(B.out, qa, s.r0, s.n, go, ul ? ex_o : GemmExtra{}, !ul);
    }
    g_prof.end();

    // --- FFN ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a2.as<float>() + (size_t)l * D,
                    s.m->b2.as<float>(), 1e-6f, B.gate_up, act_, lg);
    g_prof.end();
    g_prof.begin("gemm_up_gate");
    const bool h16 = act_for(B.down.wt, act_) == WT::F16;
    {
      const GemmExtra ex_g = lora(B.gate_up);
      for (auto& rr : lora_runs(B.gate_up, starts, M))
        linear_glu_rows(B.gate_up, qa, rr.r0, rr.n, h.get(), hld, h16, kern::Glu::Situ, rr.lora ? ex_g : GemmExtra{});
    }
    g_prof.end();

    g_prof.begin("norm_quant");
    quant_act(qa, h.get(), hld, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_, ld);
    g_prof.end();
    g_prof.begin("gemm_down");
    const GemmExtra ex_d = lora(B.down);
    for (auto& s : segs) {
      if (skipped(s.item, l)) continue;
      go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
      go.gate = s.m->g2.as<float>();
      const bool ul = seg_lora(B.down, s);
      linear_rows(B.down, qa, s.r0, s.n, go, ul ? ex_d : GemmExtra{}, !ul);
    }
    g_prof.end();
    release(l);
    if (!fill) {
      static const char* dd = getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
      if (dd) {
        auto hx = download<float>(x.get(), (size_t)M * D);
        FILE* fp = fopen(strf("%s/moss_x_l%d.f32", dd, l).c_str(), "wb");
        fwrite(hx.data(), 4, hx.size(), fp);
        fclose(fp);
      }
    }
  }
}

void MossDiT::build_ref_kv(const std::vector<MossRef>& refs, MossRefKV& out, const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  int R = 0;
  for (auto& r : refs) R += r.h * r.w;
  out.R = R;
  out.k8 = attn8_;
  out.vpad = (R + 63) / 64 * 64;
  out.k.clear(); out.v.clear(); out.sk.clear();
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
  ref_positions(pos, refs);
  DBuf dcs = upload(moss_rope_table(pos));
  if (mods_.size() > 32) mods_.clear();
  const Mod& m0 = mod_for(0.f, st);
  for (int l = 0; l < L_; l++) {
    out.k.emplace_back((size_t)R * D * (attn8_ ? 1 : 2), false);
    if (attn8_) out.sk.emplace_back((size_t)R * H * 4, false);
    out.v.emplace_back((size_t)out.vpad * D * 2, false);
    out.v.back().zero();
  }
  std::vector<Seg> segs = {{0, R, &m0, 0}};
  std::vector<AttItem> items = {{0, R, R, nullptr, nullptr, nullptr}};
  auto run = uniform_run(st, R);
  LoraRun::Use use(run.get());
  run_blocks(x, R, segs, dcs.as<float>(), items, &out);
  g_prof.report("refs");
  sync();
}

void MossDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();  // before taking references into the map
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr), mods0(nI, nullptr);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const MossCond& c = *it.c;
    const int T = it.h * it.w;
    if (T != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, T);
    if (c.R > 0 && (!it.refs || it.refs->empty())) FAIL("in-sequence references missing");
    st[i] = strengths_of(it.strengths);
    mods[i] = &mod_for(it.sigma, st[i]);
    if (c.R > 0) mods0[i] = &mod_for(0.f, st[i]);
  }
  // stacked layout of the items idx (in this order): rows, modulation segments, attention items, RoPE rows, LoRA
  // strengths. The full pass lays out every item; a step cache runs some blocks on the items that need them only.
  struct Lay {
    int M = 0;
    std::vector<int> r0, nreal, nalloc;
    std::vector<Seg> segs;
    std::vector<AttItem> att;
    DBuf dcs;
    const float* cs = nullptr;
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.r0.resize(n); o.nreal.resize(n); o.nalloc.resize(n);
    for (int k = 0; k < n; k++) {
      const MossCond& c = *items[idx[k]].c;
      o.nreal[k] = c.T + c.L + c.R;
      // items after the first start on a 16-row boundary (aligned K / V^T columns for the attention loads)
      o.nalloc[k] = k + 1 < n ? (o.nreal[k] + 15) / 16 * 16 : o.nreal[k];
      o.r0[k] = o.M;
      o.M += o.nalloc[k];
    }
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
      } else {
        o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      }
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * 128, c.cs.get(), (size_t)o.nreal[k] * 128 * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], o.nreal[k], o.nalloc[k], c.kbias ? c.kbias.as<float>() : nullptr, it.rkv, &it.skip});
      if (lora_dynamic_) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.run.upload_all();
  };
  std::vector<int> all(nI);
  for (int i = 0; i < nI; i++) all[i] = i;
  Lay full;
  layout(all, full);
  const int M = full.M;
  const std::vector<int>& r0 = full.r0;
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
      if (row != full.nreal[i]) FAIL("in-sequence references do not match the conditioning");
    }
  }
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      LoraRun::Use use(lora_dynamic_ ? &full.run : nullptr);
      run_blocks(x, M, full.segs, full.cs, full.att, nullptr, l0, l1);
      return;
    }
    Lay part;
    layout(*sub, part);
    DBuf xs((size_t)part.M * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)part.r0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)part.nreal[k] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      LoraRun::Use use(lora_dynamic_ ? &part.run : nullptr);
      run_blocks(xs, part.M, part.segs, part.cs, part.att, nullptr, l0, l1);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)part.r0[k] * D,
                               (size_t)part.nreal[k] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++)
    cr[i] = {items[i].cache, items[i].cache_pass, r0[i], full.nreal[i], 0, items[i].c->T};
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
