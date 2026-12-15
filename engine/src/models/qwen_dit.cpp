#include "models/qwen_dit.h"
#include "runtime/ops.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <regex>

namespace korat {

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", ""})
    if (st.has(std::string(p) + "img_in.weight")) return p;
  FAIL("%s does not look like a Qwen-Image 2.1 transformer", st.path().c_str());
}

std::vector<float> dit_rope_table(const std::vector<float>& pos3) {
  const size_t n = pos3.size() / 3;
  std::vector<float> cs(n * 64 * 2);
  double inv[64];
  int axis[64];
  for (int i = 0; i < 64; i++) {
    if (i < 8) { axis[i] = 0; inv[i] = pow(10000.0, -2.0 * i / 16.0); }
    else if (i < 36) { axis[i] = 1; inv[i] = pow(10000.0, -2.0 * (i - 8) / 56.0); }
    else { axis[i] = 2; inv[i] = pow(10000.0, -2.0 * (i - 36) / 56.0); }
  }
  for (size_t t = 0; t < n; t++)
    for (int i = 0; i < 64; i++) {
      const double a = (double)pos3[t * 3 + axis[i]] * inv[i];
      cs[(t * 64 + i) * 2] = (float)cos(a);
      cs[(t * 64 + i) * 2 + 1] = (float)sin(a);
    }
  return cs;
}

static void image_positions(std::vector<float>& pos3, int frame, int h, int w) {
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      pos3.push_back((float)frame);
      pos3.push_back((float)(y - (h - h / 2)));
      pos3.push_back((float)(x - (w - w / 2)));
    }
}

void QwenImageDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  const WConv keep{WT::BF16};  // small layers stay as stored (16-bit or quantised)
  img_in = load_linear(st, P + "img_in", keep);
  txt_norm = load_vec_f32(st, P + "txt_in.text_norm.weight");
  txt_in1 = load_linear(st, P + "txt_in.in_layer", keep);
  txt_in2 = load_linear(st, P + "txt_in.out_layer", keep);
  t1 = load_linear(st, P + "time_text_embed.timestep_embedder.linear_1", keep);
  t2 = load_linear(st, P + "time_text_embed.timestep_embedder.linear_2", keep);
  mod_lin = load_linear(st, P + "modulation.1", keep);
  norm_out_lin = load_linear(st, P + "norm_out.linear", keep);
  proj_out = load_linear(st, P + "proj_out", keep);

  RowPlace swiglu;
  swiglu.kind = RowPlace::Swiglu;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("transformer_blocks.%d.", i);
    const bool fused = st.has(b + "img_mlp.gate_up.weight") || st.has(b + "img_mlp.gate_up._weight_qdata");
    return {{{b + "attn.to_q", b + "attn.to_k", b + "attn.to_v"}, true, {}},
            {{b + "attn.to_out.0"}, true, {}},
            {fused ? std::vector<std::string>{b + "img_mlp.gate_up"} : std::vector<std::string>{b + "img_mlp.gate_layer", b + "img_mlp.proj"},
             false, swiglu},
            {{b + "img_mlp.out"}, true, {}}};
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::vector<size_t> per = block_bytes(st, P + "transformer_blocks.", L, conv);  // device bytes of each block
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = "Qwen-Image DiT";
  blocks.resize(L);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L; i++) {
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
    for (int i = 0; i < L; i++) {
      const std::string b = P + strf("transformer_blocks.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      B.qn = load_vec_f32(st, b + "attn.norm_q.weight");
      B.kn = load_vec_f32(st, b + "attn.norm_k.weight");
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&img_in, &txt_in1, &txt_in2, &t1, &t2, &mod_lin, &norm_out_lin, &proj_out}) bytes_ += l->bytes();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  const Linear& g = blocks[0].gate_up;
  LOGI("DiT loaded from %s: blocks %s%s, %.2f GiB on GPU, %d/%d blocks streamed from host, %.0f ms", path.c_str(),
       kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), L, t.ms());
}

std::string QwenImageDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(act_for(g.wt, act_)), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L);
}



void QwenImageDiT::acquire(int l) { stack_.acquire(l); }

void QwenImageDiT::release(int l) { stack_.release(l); }

void QwenImageDiT::unload() {
  stack_.clear();
  blocks.clear();
  img_in = Linear(); txt_in1 = Linear(); txt_in2 = Linear(); t1 = Linear(); t2 = Linear();
  mod_lin = Linear(); norm_out_lin = Linear(); proj_out = Linear();
  txt_norm.reset();
  lora_specs_.clear();
  lora_merged_ = false;
  lora_dynamic_ = false;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {
struct LoraTarget {  // where a LoRA module lands in our fused layers
  int block;         // -1 for non-block
  int which;         // 0 qkv, 1 out, 2 gate_up, 3 down
  int row0, rows;    // row range in the fused weight (before swiglu interleave)
};

bool map_target(const std::string& mod, LoraTarget& t) {
  static const std::regex re(R"(transformer_blocks\.(\d+)\.(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|img_mlp\.gate_up|img_mlp\.gate_layer|img_mlp\.proj|img_mlp\.out))");
  std::smatch m;
  if (!std::regex_search(mod, m, re)) return false;
  t.block = std::stoi(m[1]);
  const std::string w = m[2];
  const int D = QwenImageDiT::D, F = QwenImageDiT::FF;
  if (w == "attn.to_q") t = {t.block, 0, 0, D};
  else if (w == "attn.to_k") t = {t.block, 0, D, D};
  else if (w == "attn.to_v") t = {t.block, 0, 2 * D, D};
  else if (w == "attn.to_out.0") t = {t.block, 1, 0, D};
  else if (w == "img_mlp.gate_up") t = {t.block, 2, 0, 2 * F};
  else if (w == "img_mlp.gate_layer") t = {t.block, 2, 0, F};
  else if (w == "img_mlp.proj") t = {t.block, 2, F, F};
  else t = {t.block, 3, 0, D};
  return true;
}

std::string normalize_module(std::string k) {
  for (const char* p : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."})
    if (k.rfind(p, 0) == 0) k = k.substr(strlen(p));
  if (k.rfind("lora_unet_", 0) == 0) {
    // kohya: lora_unet_transformer_blocks_0_attn_to_q -> transformer_blocks.0.attn.to_q
    k = k.substr(10);
    k = std::regex_replace(k, std::regex(R"(^transformer_blocks_(\d+)_)"), "transformer_blocks.$1.");
    k = std::regex_replace(k, std::regex(R"(attn_to_out_0)"), "attn.to_out.0");
    k = std::regex_replace(k, std::regex(R"(attn_to_(q|k|v))"), "attn.to_$1");
    k = std::regex_replace(k, std::regex(R"(img_mlp_(gate_up|gate_layer|proj|out))"), "img_mlp.$1");
  }
  return k;
}
}  // namespace

static std::vector<QwenImageDiT::LoraSpec> active_loras(const std::vector<QwenImageDiT::LoraSpec>& in) {
  std::vector<QwenImageDiT::LoraSpec> out;
  for (auto& l : in)
    if (l.strength != 0.f) out.push_back(l);
  return out;
}

bool QwenImageDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) const {
  return lora_merged_ && (dynamic || active_loras(loras) != lora_specs_);
}

std::vector<float> QwenImageDiT::strengths_of(const std::vector<float>* s) const {
  if (!lora_dynamic_) return {};
  if (s && s->size() == lora_specs_.size()) return *s;
  if (s && !s->empty()) FAIL("%zu LoRA strengths for %zu loaded LoRAs", s->size(), lora_specs_.size());
  std::vector<float> d;
  for (auto& l : lora_specs_) d.push_back(l.strength);
  return d;
}

void QwenImageDiT::set_loras(const std::vector<LoraSpec>& in, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<LoraSpec> loras = dynamic ? in : active_loras(in);
  if (loras == lora_specs_ && dynamic == lora_dynamic_) return;
  if (lora_merged_) {  // the weights carry the previous LoRAs: start again from the checkpoint
    LOGI("DiT: changing merged LoRAs, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r);
  }
  for (auto& B : blocks) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  lora_specs_.clear();
  lora_dynamic_ = dynamic;
  if (loras.empty()) return;
  Timer tm;
  const int F = FF;
  const char* me = getenv("KORAT_LORA_MERGE");
  const bool merge_ok = !dynamic && !(me && !strcmp(me, "0"));

  // ---- index the modules of every LoRA by target layer ----
  struct Piece {
    const SafeTensors* st;
    std::string a, b;  // tensor names
    LoraTarget t;
    int r;
    float scale;  // (strength *) alpha / rank
    int slot;
  };
  std::map<std::pair<int, int>, std::vector<Piece>> per;  // (block, which) -> pieces of all LoRAs
  std::vector<std::unique_ptr<SafeTensors>> files;
  for (size_t si = 0; si < loras.size(); si++) {
    const LoraSpec& spec = loras[si];
    files.push_back(std::make_unique<SafeTensors>(spec.path));
    const SafeTensors& st = *files.back();
    struct Mod { std::string a, b, alpha; };
    std::map<std::string, Mod> mods;
    for (auto& kv : st.all()) {
      const std::string& k = kv.first;
      std::string base, kind;
      for (const char* suf : {".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".alpha"}) {
        const size_t n = strlen(suf);
        if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
      }
      if (base.empty()) continue;
      Mod& m = mods[normalize_module(base)];
      if (kind == ".lora_A.weight" || kind == ".lora_down.weight") m.a = k;
      else if (kind == ".lora_B.weight" || kind == ".lora_up.weight") m.b = k;
      else m.alpha = k;
    }
    int used = 0, skipped = 0;
    for (auto& kv : mods) {
      LoraTarget t;
      if (kv.second.a.empty() || kv.second.b.empty() || !map_target(kv.first, t) || t.block >= L) { skipped++; continue; }
      const TInfo& ia = st.info(kv.second.a);
      const TInfo& ib = st.info(kv.second.b);
      const int r = (int)ia.shape[0];
      if (ia.shape.size() != 2 || ib.shape.size() != 2 || (int)ia.shape[1] != (t.which == 3 ? F : D) ||
          (int)ib.shape[0] != t.rows || (int)ib.shape[1] != r) {
        LOGW("lora %s: shape mismatch for %s", spec.path.c_str(), kv.first.c_str());
        skipped++;
        continue;
      }
      float alpha = (float)r;
      if (!kv.second.alpha.empty()) alpha = st.to_f32(kv.second.alpha)[0];
      per[{t.block, t.which}].push_back({&st, kv.second.a, kv.second.b, t, r, (dynamic ? 1.f : spec.strength) * alpha / r, (int)si});
      used++;
    }
    LOGI("LoRA %s (x%.2f): %d modules, %d skipped", spec.path.c_str(), spec.strength, used, skipped);
  }

  // ---- per layer: merge into 16-bit weights, or attach a runtime branch ----
  // A [R, K] and B [N, R] of all pieces stacked along the rank, scale folded into B, B rows placed in the
  // fused layout (q/k/v stacked, gate/up swiglu-interleaved).
  int n_merged = 0, n_branch = 0;
  auto unstage = [&] { stack_.edit_end(); };  // merged block images back to RAM
  bool touched_stream = false;
  for (auto& kv : per) {  // ordered by block, then layer
    const int l = kv.first.first, which = kv.first.second;
    Block& B = blocks[l];
    Linear& lin = which == 0 ? B.qkv : which == 1 ? B.out : which == 2 ? B.gate_up : B.down;
    int R = 0;
    for (auto& p : kv.second) R += p.r;
    const int K = lin.K, N = lin.N;
    std::vector<float> A((size_t)R * K), Bm((size_t)N * R, 0.f);
    int r0 = 0;
    for (auto& p : kv.second) {
      const std::vector<float> a = p.st->to_f32(p.a), b = p.st->to_f32(p.b);
      std::copy(a.begin(), a.end(), A.begin() + (size_t)r0 * K);
      for (int row = 0; row < p.t.rows; row++) {
        int dst = p.t.row0 + row;
        if (which == 2) dst = glu_row(lin, RowPlace::Swiglu, dst);  // [gate F; up F]
        for (int c = 0; c < p.r; c++) Bm[(size_t)dst * R + r0 + c] = b[(size_t)row * p.r + c] * p.scale;
      }
      r0 += p.r;
    }
    const bool merge = merge_ok && (lin.wt == WT::BF16 || lin.wt == WT::F16) && lin.group == 0;
    if (merge) {
      void* w = lin.w.get();
      if (stack_.ws().streamed(l)) {  // merged in a device copy of the block's image (written back by unstage)
        w = stack_.edit(l, which);
        touched_stream = true;
      }
      if (!w) FAIL("lora merge: block %d weights not resident", l);
      DBuf dA = upload(A), dB = upload(Bm);
      kern::lora_merge(w, lin.wt, K, N, K, dB.as<float>(), dA.as<float>(), R, st_main());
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
  LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", n_merged,
       kern::dt_name(weight_type()), n_branch, dynamic ? " (per-request strengths)" : "", tm.ms());
}

// ---------------- modulation ----------------
void QwenImageDiT::modulation(float sigma, Mod& m) {
  // the pipeline rounds t*1000 and t to bf16 before the sinusoidal projection
  const float tt = bf2f(f2bf(bf2f(f2bf(sigma * 1000.f)) / 1000.f));
  std::vector<uint16_t> emb(256);
  for (int i = 0; i < 128; i++) {
    const float fr = expf(-logf(10000.f) * i / 128.f);
    const float a = tt * 1000.f * fr;
    emb[i] = f2bf(cosf(a));
    emb[128 + i] = f2bf(sinf(a));
  }
  DBuf e = upload(emb);
  DBuf h1(D * 2), st(D * 2);
  kern::GemmOut o;
  o.out = h1.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::Silu;
  linear_any(t1, e.as<bf16_t>(), 256, 1, o);
  o.out = st.get();  // silu(temb): the input of both modulation and norm_out
  linear_any(t2, h1.as<bf16_t>(), D, 1, o);
  DBuf mod(4 * D * 4), so(D * 4);
  auto run_any = [&](const Linear& lin, DBuf& out) {
    kern::GemmOut oo;
    oo.out = out.get(); oo.ldo = lin.N; oo.mode = kern::OutMode::StoreF32;
    linear_any(lin, st.as<bf16_t>(), D, 1, oo);
  };
  run_any(mod_lin, mod);
  run_any(norm_out_lin, so);
  auto hm = download<float>(mod.get(), 4 * D);
  for (int i = 0; i < D; i++) { hm[D + i] = tanhf(hm[D + i]); hm[3 * D + i] = tanhf(hm[3 * D + i]); }
  m.s1 = upload(std::vector<float>(hm.begin(), hm.begin() + D));
  m.g1 = upload(std::vector<float>(hm.begin() + D, hm.begin() + 2 * D));
  m.s2 = upload(std::vector<float>(hm.begin() + 2 * D, hm.begin() + 3 * D));
  m.g2 = upload(std::vector<float>(hm.begin() + 3 * D, hm.end()));
  m.sout = std::move(so);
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

// ---------------- transformer blocks ----------------
// `segs` cover all M rows with their modulation; `items`: rows [r0, r0 + nq) attend to the item's prefix K/V and
// its own n rows (fill: building a prefix, one item attending to itself under kv_hi).
void QwenImageDiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs,
                              const std::vector<AttItem>& items, DitPrefix* fill, const int* kv_hi, int l0, int l1) {
  if (l1 < 0) l1 = L;
  QAct qa;
  DBuf qkv((size_t)M * 3 * D * 2), q((size_t)M * D * 2), o((size_t)M * D * 2), h((size_t)M * FF * 2);
  DBuf vrow((size_t)M * D * 2);  // V rows before the per-head transpose
  DBuf kt, vt, gu, skt, sq;
  const bool a8 = fill ? fill->k8 : (!items.empty() && items[0].pre && items[0].pre->k8);
  for (auto& it : items)
    if (!fill && (!it.pre || it.pre->k8 != a8)) FAIL("prefix K/V precision mismatch in a batch");
  if (a8) sq = DBuf((size_t)M * H * 4);
  const int mpad = (M + 63) / 64 * 64;
  if (!fill) {
    kt = DBuf((size_t)M * D * (a8 ? 1 : 2));
    if (a8) skt = DBuf((size_t)M * H * 4);
    vt = DBuf((size_t)D * mpad * 2);
    vt.zero();
  }
  // items query only their own rows (see MossDiT::run_blocks); alignment padding rows keep finite (zero) outputs
  if (items.size() > 1) o.zero();
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
    // --- attention ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::LayerNormMod, s.m->s1.as<float>(), nullptr, 1e-6f,
                    B.qkv, act_, lq);
    g_prof.end();
    kern::GemmOut go;
    go.out = qkv.get(); go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
    g_prof.begin("gemm_qkv");
    linear(B.qkv, qa, go);
    if (lq) linear_lora(B.qkv, qa.xbp, qa.ldb, M, go);
    g_prof.end();
    bf16_t* kd = fill ? fill->k[l].as<bf16_t>() : kt.as<bf16_t>();  // int8 rows when a8
    float* skd = a8 ? (fill ? fill->sk[l].as<float>() : skt.as<float>()) : nullptr;
    bf16_t* vd = fill ? fill->v[l].as<bf16_t>() : vt.as<bf16_t>();  // V^T [head][dim][mpad]
    kern::QKVArgs qk;
    qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * D; qk.M = M; qk.Hq = H; qk.Hk = H; qk.D = HD;
    qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-6f; qk.cs = cs; qk.rope_half = 0;
    qk.q = q.as<bf16_t>(); qk.ldq = D; qk.k = kd; qk.ldk = D; qk.v = vrow.as<bf16_t>(); qk.ldv = D;
    if (a8) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = (int8_t*)kd; qk.sk = skd; }
    g_prof.begin("qk_norm_rope");
    kern::qkv_norm_rope(qk, st_main());
    g_prof.end();
    g_prof.begin("v_transpose");
    kern::transpose_bf16(vrow.as<bf16_t>(), M, D, D, vd, mpad, st_main());
    g_prof.end();
    if (fill && l == L - 1) {  // prefix: only K/V of the last block are needed
      release(l);
      break;
    }
    g_prof.begin("attention");
    if (fill) {
      kern::AttnArgs at;
      at.q = q.as<bf16_t>(); at.q_ts = D; at.q_hs = HD;
      at.v_trans = true;
      if (a8) {
        at.qk8 = true; at.q8 = q.as<int8_t>(); at.sq = sq.as<float>(); at.kv_heads = H;
        at.ka8 = at.kb8 = (const int8_t*)kd; at.ska = at.skb = skd;
      }
      at.ka = kd; at.va = vd; at.a_ts = D; at.a_hs = HD; at.lenA = M;
      at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
      at.kb = kd; at.vb = vd; at.b_ts = D; at.b_hs = HD; at.lenB = 0;
      at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
      at.kv_lo = nullptr; at.kv_hi = kv_hi;
      at.o = o.as<bf16_t>(); at.o_ts = D; at.o_hs = HD;
      at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
      rt::attention(at, st_main());
    } else {
      for (auto& it : items) {
        const DitPrefix* pre = it.pre;
        kern::AttnArgs at;
        at.q = q.as<bf16_t>() + (size_t)it.r0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        if (a8) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)it.r0 * D; at.sq = sq.as<float>() + (size_t)it.r0 * H;
          at.kv_heads = H;
          at.ka8 = pre->k[l].as<int8_t>(); at.ska = pre->sk[l].as<float>();
          at.kb8 = (const int8_t*)kd + (size_t)it.r0 * D; at.skb = skd + (size_t)it.r0 * H;
        }
        at.ka = pre->k[l].as<bf16_t>(); at.va = pre->v[l].as<bf16_t>(); at.a_ts = D; at.a_hs = HD; at.lenA = pre->P;
        at.a_vhs = (int64_t)HD * pre->vpad; at.a_vds = pre->vpad;
        at.kb = kd + (size_t)it.r0 * D; at.vb = vd + it.r0; at.b_ts = D; at.b_hs = HD; at.lenB = it.n;
        at.b_vhs = (int64_t)HD * mpad; at.b_vds = mpad;
        at.o = o.as<bf16_t>() + (size_t)it.r0 * D; at.o_ts = D; at.o_hs = HD;
        at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        rt::attention(at, st_main());
      }
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_, lo);
    g_prof.end();
    g_prof.begin("gemm_out");
    for (auto& s : segs) {
      go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
      go.gate = s.m->g1.as<float>();
      linear_rows(B.out, qa, s.r0, s.n, go);
    }
    g_prof.end();
    // --- MLP ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::LayerNormMod, s.m->s2.as<float>(), nullptr, 1e-6f,
                    B.gate_up, act_, lg);
    g_prof.end();
    g_prof.begin("gemm_gate_up");
    const bool h16 = !lg && act_for(B.down.wt, act_) == WT::F16;  // down projection consumes fp16 rows
    if (lg) {
      if (!gu) gu = DBuf((size_t)M * 2 * FF * 2);
      kern::GemmOut g2;
      g2.out = gu.get(); g2.ldo = 2 * FF; g2.mode = kern::OutMode::StoreBF16;
      linear(B.gate_up, qa, g2);
      linear_lora(B.gate_up, qa.xbp, qa.ldb, M, g2);
      if (B.gate_up.wt == WT::GG)  // GGUF weights: [gate | up] halves
        kern::glu_split(gu.as<bf16_t>() + FF, 2 * FF, gu.as<bf16_t>(), 2 * FF, h.as<bf16_t>(), FF, M, FF, kern::Glu::Silu,
                        st_main());
      else
        kern::swiglu_interleaved(gu.as<bf16_t>(), M, FF, h.as<bf16_t>(), st_main());
    } else {
      linear_swiglu(B.gate_up, qa, h.get(), FF, h16);
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, h.get(), FF, M, FF, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_, ld);
    g_prof.end();
    g_prof.begin("gemm_down");
    for (auto& s : segs) {
      go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
      go.gate = s.m->g2.as<float>();
      linear_rows(B.down, qa, s.r0, s.n, go);
    }
    g_prof.end();
    release(l);
  }
}

void QwenImageDiT::build_prefix(const float* txt, int Lt, const std::vector<int>& slots_in,
                                const std::vector<DitRef>& refs, int target_h, int target_w, DitPrefix& out,
                                const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  std::vector<int> slots = slots_in;
  while (slots.size() < refs.size()) slots.push_back(Lt);
  slots.resize(refs.size());
  // ---- layout: text segments interleaved with reference images ----
  std::vector<int> txt_rows(Lt);
  std::vector<float> pos3;
  std::vector<int> kv_hi;
  std::vector<std::pair<int, int>> ref_rows;  // (row0, count)
  int row = 0, pos = 0, t0 = 0;
  for (size_t i = 0; i <= refs.size(); i++) {
    const int t1e = i < refs.size() ? std::min(std::max(slots[i], t0), Lt) : Lt;
    for (int t = t0; t < t1e; t++) {
      txt_rows[t] = row;
      pos3.insert(pos3.end(), {(float)pos, (float)pos, (float)pos});
      kv_hi.push_back(row + 1);
      row++;
      pos++;
    }
    t0 = t1e;
    if (i < refs.size()) {
      const int n = refs[i].h * refs[i].w;
      image_positions(pos3, pos, refs[i].h, refs[i].w);
      for (int k = 0; k < n; k++) kv_hi.push_back(row + n);
      ref_rows.push_back({row, n});
      row += n;
      pos += std::max(refs[i].h, refs[i].w);
    }
  }
  const int P = row;
  out.P = P;
  out.pos_after = pos;
  (void)target_h; (void)target_w;
  // ---- embed ----
  DBuf x((size_t)P * D * 4);
  {
    // txt_in: zero-centred RMSNorm -> in_layer -> gelu(tanh) -> out_layer
    DBuf xn((size_t)Lt * D * 2), h1((size_t)Lt * D * 2), te((size_t)Lt * D * 4);
    kern::QuantArgs qa;
    qa.x = txt; qa.ldx = D; qa.M = Lt; qa.K = D; qa.pro = kern::Pro::ZCRMSNorm; qa.vec = txt_norm.as<float>();
    qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = h1.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::GeluTanh;
    linear_any(txt_in1, xn.as<bf16_t>(), D, Lt, o);
    o.out = te.get(); o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
    linear_any(txt_in2, h1.as<bf16_t>(), D, Lt, o);
    DBuf idx = upload(txt_rows);
    kern::scatter_rows(te.as<float>(), D, idx.as<int>(), Lt, x.as<float>(), D, D, st_main());
  }
  for (size_t i = 0; i < refs.size(); i++) {
    const int n = ref_rows[i].second;
    DBuf lb((size_t)n * CIN * 2);
    kern::f32_to_bf16(refs[i].lat, lb.as<bf16_t>(), (int64_t)n * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)ref_rows[i].first * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    linear_any(img_in, lb.as<bf16_t>(), CIN, n, o);
  }
  // ---- blocks with t = 0 modulation ----
  Mod m0;
  modulation(0.f, m0);
  auto cs = dit_rope_table(pos3);
  DBuf dcs = upload(cs);
  DBuf dhi = upload(kv_hi);
  out.k.clear(); out.v.clear(); out.sk.clear();
  out.vpad = (P + 63) / 64 * 64;
  out.k8 = attn8_;
  for (int l = 0; l < L; l++) {
    out.k.emplace_back((size_t)P * D * (attn8_ ? 1 : 2), false);
    if (attn8_) out.sk.emplace_back((size_t)P * H * 4, false);
    out.v.emplace_back((size_t)out.vpad * D * 2, false);
    out.v.back().zero();
  }
  {
    const std::vector<float> st = strengths_of(strengths);
    LoraRun run;
    if (!st.empty()) {
      run.add(0, P, st);
      run.upload_all();
    }
    LoraRun::Use use(st.empty() ? nullptr : &run);
    run_blocks(x, P, {{0, P, &m0}}, dcs.as<float>(), {}, &out, dhi.as<int>());
  }
  g_prof.report("prefix");
  sync();
}

void QwenImageDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  std::vector<int> T(nI);
  for (int i = 0; i < nI; i++) T[i] = items[i].h * items[i].w;
  // modulation per distinct timestep (the Qwen-Image DiT has no LoRA outside its blocks)
  std::vector<std::unique_ptr<Mod>> mods;
  std::vector<float> mod_sigma;
  std::vector<const Mod*> mi(nI);
  for (int i = 0; i < nI; i++) {
    int k = 0;
    while (k < (int)mod_sigma.size() && mod_sigma[k] != items[i].sigma) k++;
    if (k == (int)mod_sigma.size()) {
      mods.push_back(std::make_unique<Mod>());
      modulation(items[i].sigma, *mods.back());
      mod_sigma.push_back(items[i].sigma);
    }
    mi[i] = mods[k].get();
  }
  // stacked layout of the items idx (in this order); a step cache runs some blocks on part of the items only
  struct Lay {
    int M = 0;
    std::vector<int> r0, nalloc;
    std::vector<Seg> segs;
    std::vector<AttItem> att;
    DBuf dcs;
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.r0.resize(n); o.nalloc.resize(n);
    for (int k = 0; k < n; k++) {
      const int Ti = T[idx[k]];
      o.nalloc[k] = k + 1 < n ? (Ti + 15) / 16 * 16 : Ti;  // later items start 16-row aligned
      o.r0[k] = o.M;
      o.M += o.nalloc[k];
    }
    std::vector<float> cs((size_t)o.M * 128, 0.f);
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const Item& it = items[i];
      std::vector<float> pos3;
      image_positions(pos3, it.pre->pos_after, it.h, it.w);
      auto c = dit_rope_table(pos3);
      std::copy(c.begin(), c.end(), cs.begin() + (size_t)o.r0[k] * 128);
      o.segs.push_back({o.r0[k], o.nalloc[k], mi[i]});
      o.att.push_back({o.r0[k], T[i], o.nalloc[k], it.pre});
      if (lora_dynamic_) o.run.add(o.r0[k], o.nalloc[k], strengths_of(it.strengths));
    }
    if (n == 1) cs.resize((size_t)T[idx[0]] * 128);
    o.dcs = upload(cs);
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
    DBuf lb((size_t)T[i] * CIN * 2);
    kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)T[i] * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)r0[i] * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    linear_any(img_in, lb.as<bf16_t>(), CIN, T[i], o);
  }
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      LoraRun::Use use(lora_dynamic_ ? &full.run : nullptr);
      run_blocks(x, M, full.segs, full.dcs.as<float>(), full.att, nullptr, nullptr, l0, l1);
      return;
    }
    Lay part;
    layout(*sub, part);
    DBuf xs((size_t)part.M * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)part.r0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)T[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      LoraRun::Use use(lora_dynamic_ ? &part.run : nullptr);
      run_blocks(xs, part.M, part.segs, part.dcs.as<float>(), part.att, nullptr, nullptr, l0, l1);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)part.r0[k] * D,
                               (size_t)T[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++) cr[i] = {items[i].cache, items[i].cache_pass, r0[i], T[i], 0, T[i]};
  run_cached(x, D, L, cr, runner);
  g_prof.report("step");
  // final adaptive norm (scale only) + projection, per item
  for (int i = 0; i < nI; i++) {
    DBuf xn((size_t)T[i] * D * 2);
    kern::QuantArgs qa;
    qa.x = x.as<float>() + (size_t)r0[i] * D; qa.ldx = D; qa.M = T[i]; qa.K = D; qa.pro = kern::Pro::LayerNormMod;
    qa.vec = mi[i]->sout.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = items[i].v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
    linear_any(proj_out, xn.as<bf16_t>(), D, T[i], o);
  }
}

void QwenImageDiT::forward(const float* xin, int h, int w, float sigma, const DitPrefix& pre, float* v_out) {
  Item it;
  it.x = xin; it.h = h; it.w = w; it.sigma = sigma; it.pre = &pre; it.v_out = v_out;
  forward_batch({it});
}

}  // namespace korat
