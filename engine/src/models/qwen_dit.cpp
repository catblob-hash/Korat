#include "models/qwen_control.h"
#include "models/qwen_dit.h"
#include "models/small_rows.h"
#include "models/stored_forms.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"
#include <algorithm>
#include <optional>
#include <tuple>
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

// ---------------- the blocks ----------------
void QwenBlocks::load(const std::shared_ptr<SafeTensors>& stp, const std::string& prefix, int n, const WConv& conv, size_t reserve,
                      const std::shared_ptr<GgTune>& tune, bool after) {
  const SafeTensors& st = *stp;
  RowPlace qkv, swiglu;
  qkv.use = sched::WeightUse::DitQkv;
  swiglu.kind = RowPlace::Swiglu;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string p = prefix + strf("%d.", i);
    const bool fused = st.has(p + "img_mlp.gate_up.weight") || st.has(p + "img_mlp.gate_up._weight_qdata");
    std::vector<LinearSpec> s = {{{p + "attn.to_q", p + "attn.to_k", p + "attn.to_v"}, true, qkv},
                                 {{p + "attn.to_out.0"}, true, {}},
                                 {fused ? std::vector<std::string>{p + "img_mlp.gate_up"} : std::vector<std::string>{p + "img_mlp.gate_layer", p + "img_mlp.proj"},
                                  false, swiglu},
                                 {{p + "img_mlp.out"}, true, {}}};
    return s;
  };
  auto lins = [&](QwenBlock& B) { return std::vector<Linear*>{&B.qkv, &B.out, &B.gate_up, &B.down}; };
  // ---- how many blocks fit next to `reserve` ----
  b.resize(n);
  std::vector<size_t> per = block_bytes(st, prefix, n, conv);  // device bytes of each block
  for (int i = 0; after && i < n; i++) {  // (16-bit whatever the blocks are: it reads the stream itself, whose largest numbers would leave nothing of a row in 8 bits)
    b[i].after = load_linear(st, prefix + strf("%d.after_proj", i), WConv{WT::BF16});
    per[i] -= std::min(per[i], b[i].after.bytes());
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = title_;
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> ls;
    for (int i = 0; i < n; i++) {
      specs.push_back(specs_of(i));
      ls.push_back(lins(b[i]));
    }
    const WConv laid = settled(st, specs[0][2].names[0], conv);
    stack.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs), std::move(ls)),
                datapath::UnitStack::plan(per, fit), true);
  }

  // Every block's reads are queued at once (they don't depend on each other) and land in their final layout:
  // resident blocks in VRAM, streamed ones in their pinned host images (allocated on a background thread).
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < n; i++) {
      const std::string p = prefix + strf("%d.", i);
      stack.load(i);
      b[i].qn = load_vec_f32(st, p + "attn.norm_q.weight");
      b[i].kn = load_vec_f32(st, p + "attn.norm_k.weight");
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < n; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack.streamed(i)) {
      stack.here(i);
      gg_calibrate(*tune, {&b[i].qkv, &b[i].out, &b[i].gate_up, &b[i].down}, st.path());
      break;
    }
  stack.finish();
}

size_t QwenBlocks::bytes() const {
  size_t n = stack.slot_bytes();
  for (auto& B : b) n += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes() + B.after.bytes();
  return n;
}

static const LoraNames& qwen_names();
void QwenImageDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  lora_.load(st, qwen_names());
  nf4_forms(st);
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
  D = img_in.N;
  H = D / HD;
  FF = linear_nk(st, P + "transformer_blocks.0.img_mlp.out").second;
  for (L = 0; st.has(P + strf("transformer_blocks.%d.attn.norm_q.weight", L));) L++;
  if (!L || D % HD) FAIL("%s: %d blocks of width %d", path.c_str(), L, D);
  net_.load(stp, P + "transformer_blocks.", L, conv, reserve, gg_scope.tune, false);
  bytes_ = net_.bytes();
  for (auto* l : {&img_in, &txt_in1, &txt_in2, &t1, &t2, &mod_lin, &norm_out_lin, &proj_out}) bytes_ += l->bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  const Linear& g = net_.b[0].gate_up;
  LOGI("DiT loaded from %s: blocks %s%s, %.2f GiB on GPU, %d/%d blocks streamed from host, %.0f ms", path.c_str(),
       kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", bytes_ / 1073741824.0,
       net_.stack.n_streamed(), L, t.ms());
}

std::string QwenImageDiT::mode_desc() const {
  if (net_.b.empty()) return "";
  const Linear& g = net_.b[0].gate_up;
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", weight_name(g).c_str(), g.group ? strf("+rot%d", g.group).c_str() : "",
              act_.ran(g.wt).c_str(), attn8_ ? "int8" : "bf16", net_.stack.n_streamed(), L);
}


// the norms' weights once more (LoraState::small_change)
void QwenImageDiT::load_small(const SafeTensors& st, const std::string& P) {
  txt_norm = load_vec_f32(st, P + "txt_in.text_norm.weight");
  for (int i = 0; i < L; i++) {
    const std::string p = P + strf("transformer_blocks.%d.attn.", i);
    net_.b[i].qn = load_vec_f32(st, p + "norm_q.weight");
    net_.b[i].kn = load_vec_f32(st, p + "norm_k.weight");
  }
  sync();
}

void QwenImageDiT::unload() {
  net_.clear();
  img_in = Linear(); txt_in1 = Linear(); txt_in2 = Linear(); t1 = Linear(); t2 = Linear();
  mod_lin = Linear(); norm_out_lin = Linear(); proj_out = Linear();
  txt_norm.reset();
  plain_.clear();
  heads_.clear();
  head_sigma_.clear();
  lora_.unload();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
// the module names of kohya's trainers (underscores) as the checkpoint writes them
static std::string qwen_module(std::string k) {
  static const std::pair<std::regex, const char*> re[] = {
      {std::regex(R"(^_?transformer_blocks_(\d+)_)"), "transformer_blocks.$1."},
      {std::regex(R"(\.attn_to_out_0$)"), ".attn.to_out.0"},
      {std::regex(R"(\.attn_(to_q|to_k|to_v|norm_q|norm_k)$)"), ".attn.$1"},
      {std::regex(R"(\.img_mlp_(gate_up|gate_layer|proj|out)$)"), ".img_mlp.$1"},
      {std::regex(R"(^_?txt_in_(in_layer|out_layer|text_norm)$)"), "txt_in.$1"},
      {std::regex(R"(^_?time_text_embed_timestep_embedder_linear_(\d)$)"), "time_text_embed.timestep_embedder.linear_$1"},
      {std::regex(R"(^_?modulation_1$)"), "modulation.1"},
      {std::regex(R"(^_?norm_out_linear$)"), "norm_out.linear"}};
  for (auto& [r, to] : re) k = std::regex_replace(k, r, to);
  return k;
}

static bool holds(const SafeTensors& st, const std::string& linear) { return st.has(linear + ".weight") || st.has(linear + "._weight_qdata"); }
static const LoraNames& qwen_names() {
  static const LoraNames n{
      [](const SafeTensors&) { return qwen_module; },
      [](const SafeTensors& ckpt, const std::string& module) -> std::vector<LoraRows> {
        const std::string P = find_prefix(ckpt);
        if (holds(ckpt, P + module)) return {{P + module}};
        // the SwiGLU's two halves: fused in the file or in the LoRA
        const size_t at = module.rfind('.');
        const std::string b = P + module.substr(0, at + 1), w = module.substr(at + 1);
        if ((w == "gate_layer" || w == "proj") && holds(ckpt, b + "gate_up")) {
          const int F = linear_nk(ckpt, b + "gate_up").first / 2;
          return {{b + "gate_up", w == "proj" ? F : 0, F, 0}};
        }
        if (w == "gate_up" && holds(ckpt, b + "gate_layer")) {
          const int F = linear_nk(ckpt, b + "gate_layer").first;
          return {{b + "gate_layer", 0, F, 0}, {b + "proj", 0, F, F}};
        }
        return {};
      },
      // (alibaba-pai's parallel decoding: read_heads)
      [](const std::string& key) {
        static const std::regex own(R"((^|\.)(proj_out|norm_q|norm_k|text_norm)\.weight$)");
        return std::regex_search(key, own);
      },
      true};
  return n;
}

bool QwenImageDiT::lora_place(const std::string& mod, LoraPlace& t) {
  static const std::regex re(R"(^transformer_blocks\.(\d+)\.(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|img_mlp\.gate_up|img_mlp\.gate_layer|img_mlp\.proj|img_mlp\.out)$)");
  std::smatch m;
  if (!std::regex_match(mod, m, re)) {
    static const std::map<std::string, Linear QwenImageDiT::*> small = {
        {"img_in", &QwenImageDiT::img_in}, {"txt_in.in_layer", &QwenImageDiT::txt_in1}, {"txt_in.out_layer", &QwenImageDiT::txt_in2},
        {"time_text_embed.timestep_embedder.linear_1", &QwenImageDiT::t1}, {"time_text_embed.timestep_embedder.linear_2", &QwenImageDiT::t2},
        {"modulation.1", &QwenImageDiT::mod_lin}, {"norm_out.linear", &QwenImageDiT::norm_out_lin}, {"proj_out", &QwenImageDiT::proj_out}};
    const auto it = small.find(mod);
    if (it == small.end()) return false;
    t.lin = &(this->*it->second);
    return true;
  }
  const int l = std::stoi(m[1]);
  if (l >= L) return false;
  QwenBlock& B = net_.b[l];
  const std::string w = m[2];
  t.stack = &net_.stack;
  t.unit = l;
  if (w == "attn.to_q") t.part = 0, t.row0 = 0, t.rows = D;
  else if (w == "attn.to_k") t.part = 0, t.row0 = D, t.rows = D;
  else if (w == "attn.to_v") t.part = 0, t.row0 = 2 * D, t.rows = D;
  else if (w == "attn.to_out.0") t.part = 1;
  else if (w == "img_mlp.gate_up") t.part = 2, t.rows = 2 * FF, t.glu = true;
  else if (w == "img_mlp.gate_layer") t.part = 2, t.rows = FF, t.glu = true;
  else if (w == "img_mlp.proj") t.part = 2, t.row0 = FF, t.rows = FF, t.glu = true;
  else t.part = 3;
  Linear* const lins[4] = {&B.qkv, &B.out, &B.gate_up, &B.down};
  t.lin = lins[t.part];
  return true;
}

void QwenImageDiT::set_vec(DBuf& at, const std::vector<float>& v) {
  auto it = std::find_if(plain_.begin(), plain_.end(), [&](auto& p) { return p.first == &at; });
  if (it == plain_.end()) plain_.push_back({&at, download<float>(at.get(), v.size())});
  h2d(at.get(), v.data(), v.size() * 4);
}

// one of the norms' weights
DBuf* QwenImageDiT::norm_of(const std::string& mod) {
  static const std::regex re(R"(^transformer_blocks\.(\d+)\.attn\.norm_(q|k)$)");
  std::smatch m;
  if (mod == "txt_in.text_norm") return &txt_norm;
  if (!std::regex_match(mod, m, re) || std::stoi(m[1]) >= L) return nullptr;
  return m[2] == "q" ? &net_.b[std::stoi(m[1])].qn : &net_.b[std::stoi(m[1])].kn;
}

// alibaba-pai's parallel-decoding LoRA (Qwen-Image-2.1-Fun-Acc): beside its pairs an output layer for each step [n, 64, 4096] and the norms whole.
// Its strength reaches the pairs; the layers and norms are what they are at any
bool QwenImageDiT::read_heads(const SafeTensors& st, float strength) {
  if (!st.has("proj_out.weight") || st.info("proj_out.weight").shape.size() != 3) return false;
  const TInfo& ti = st.info("proj_out.weight");
  const int n = (int)ti.shape[0];
  if (ti.shape[1] != CIN || ti.shape[2] != D || n < 1) FAIL("%s: output layers of another size", st.path().c_str());
  if (!heads_.empty()) FAIL("two LoRAs with output layers of their own (%s)", st.path().c_str());
  if (strength != 1.f) LOGW("%s: its output layers and norms are used whole, whatever the strength", st.path().c_str());
  const std::vector<float> w = st.to_f32("proj_out.weight");
  std::vector<uint16_t> h((size_t)CIN * D);
  for (int i = 0; i < n; i++) {
    for (size_t k = 0; k < h.size(); k++) h[k] = f2bf(w[(size_t)i * h.size() + k]);
    heads_.push_back(small_linear(h, CIN, D));
    if (proj_out.bias) heads_.back().bias = upload(download<float>(proj_out.bias.get(), CIN), false);
  }
  // (the step a layer is for: pdd_config.json beside the published file of four; others: even parts of the noise)
  static const float four[4] = {1.f, 0.9169867038726807f, 0.7861579060554504f, 0.5494909882545471f};
  for (int i = 0; i < n; i++) head_sigma_.push_back(n == 4 ? four[i] : 1.f - (float)i / n);
  for (auto& kv : st.all()) {
    const std::string& k = kv.first;
    const size_t cut = k.size() > 7 ? k.size() - 7 : 0;
    if (!cut || k.compare(cut, 7, ".weight") || k == "proj_out.weight" || kv.second.shape.size() != 1) continue;
    DBuf* const at = norm_of(k.substr(0, cut));
    const std::vector<float> v = st.to_f32(k);
    if (at && at->size() == v.size() * 4) set_vec(*at, v);
    else LOGW("%s: %s not applied", st.path().c_str(), k.c_str());
  }
  return true;
}

bool QwenImageDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, qwen_names(), loras, dynamic); }

void QwenImageDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  if (lora_.is(loras, dynamic)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r);
  }
  for (auto& B : net_.b) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (Linear* l : {&img_in, &txt_in1, &txt_in2, &t1, &t2, &mod_lin, &norm_out_lin, &proj_out}) l->loras.clear();
  for (auto& [at, v] : plain_) h2d(at->get(), v.data(), v.size() * 4);
  plain_.clear();
  heads_.clear();
  head_sigma_.clear();
  if (const auto st = lora_.small_change(path_, qwen_names(), loras, dynamic)) load_small(*st, find_prefix(*st));
  Timer tm;
  LoraHooks on;
  on.place = [this](const std::string& m, LoraPlace& t) { return lora_place(m, t); };
  const LoraDone done = lora_.apply(path_, qwen_names(), loras, dynamic, on);
  for (auto& l : lora_.specs())
    if (l.strength != 0.f) read_heads(SafeTensors(l.path), dynamic ? 1.f : l.strength);
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
}

// ---------------- modulation ----------------
void QwenImageDiT::modulation(float sigma, Mod& m, const std::vector<float>& strengths) {
  const auto run = uniform_lora_run(strengths, 1);
  LoraRun::Use use(run.get());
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
  small_rows(t1, e.as<bf16_t>(), 256, 1, o);
  o.out = st.get();  // silu(temb): the input of both modulation and norm_out
  small_rows(t2, h1.as<bf16_t>(), D, 1, o);
  DBuf mod(4 * D * 4), so(D * 4);
  auto run_any = [&](const Linear& lin, DBuf& out) {
    kern::GemmOut oo;
    oo.out = out.get(); oo.ldo = lin.N; oo.mode = kern::OutMode::StoreF32;
    small_rows(lin, st.as<bf16_t>(), D, 1, oo);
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
// Each part is a chunk of a stacked pass laid out alone: its `segs` cover its M rows with their modulation; its
// `items`: rows [r0, r0 + nq) attend to the item's prefix K/V and its own n rows (fill: building a prefix, one part of
// one item attending to itself under kv_hi). Every block runs on all parts before the next (its weights acquired once).
void QwenImageDiT::run_blocks(QwenBlocks& net, const std::vector<Part>& parts, DitPrefix* fill, const int* kv_hi, int l0, int l1, bool keys) {
  if (fill && parts.size() != 1) FAIL("a prefix is built in one part");
  QAct qa;
  int Mx = 0;
  bool multi = false;
  for (auto& p : parts) {
    Mx = std::max(Mx, p.M);
    multi |= p.items->size() > 1;
  }
  DBuf q((size_t)Mx * D * 2), o(act_in_bytes(Mx, D)), h(act_in_bytes(Mx, FF));
  // the fused QKV epilogue rounds the q / k norm and RoPE slightly differently from k_qkv (fast-math, another
  // reduction order); KORAT_QKV_FUSE=0 keeps the separate kernels, which need the two buffers below
  static const bool fuse_qkv = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf qkv, vrow;  // projection rows; V rows before the per-head transpose
  if (!fuse_qkv) { qkv = DBuf((size_t)Mx * 3 * D * 2); vrow = DBuf((size_t)Mx * D * 2); }
  DBuf kt, vt, skt, sq, lscratch;
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  const std::vector<AttItem>& items0 = *parts[0].items;
  const bool a8 = fill ? fill->k8 : (!items0.empty() && items0[0].pre && items0[0].pre->k8);
  for (auto& p : parts)
    for (auto& it : *p.items)
      if (!fill && (!it.pre || it.pre->k8 != a8)) FAIL("prefix K/V precision mismatch in a batch");
  if (a8) sq = DBuf((size_t)Mx * H * 4);
  const int mpad = (Mx + 63) / 64 * 64;  // V^T row stride of every part
  auto plain_kv = [&] {  // this pass's K / V^T where the QKV epilogue does not write them as attention ring tiles
    if (kt) return;
    kt = DBuf((size_t)Mx * D * (a8 ? 1 : 2));
    if (a8) skt = DBuf((size_t)Mx * H * 4);
    vt = DBuf((size_t)D * mpad * 2);
    vt.zero();
  };
  // items query only their own rows (see MossDiT::run_blocks); alignment padding rows keep finite outputs (zero, or
  // an earlier part's)
  if (multi) o.zero();
  for (int l = l0; l < l1; l++) {
    net.stack.acquire(l);
    const QwenBlock& B = net.b[l];
    const WT act = &net == &net_ ? act_[l] : act_.one;  // (a control network's blocks are none of the model's)
    for (const Part& P : parts) {
      std::optional<LoraRun::Use> use;
      if (P.set_run) use.emplace(P.run);
      const int M = P.M;
      float* xp = P.x;
      const std::vector<Seg>& segs = *P.segs;
      const std::vector<AttItem>& items = *P.items;
      const float* cs = P.cs;
      const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
      const kern::Layout fo = act_in_layout(B.out, act, WT::BF16, lo);  // the attention output, read by B.out as it lies
      // --- attention ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::LayerNormMod, s.m->s1.as<float>(), nullptr, 1e-6f, B.qkv, act, lq);
      }
      g_prof.end();
      kern::GemmOut go;
      // this pass's K / V^T (/ scales) laid out plainly: int8 K rows when a8, V^T [head][dim][mpad]
      bf16_t *kd = nullptr, *vd = nullptr;
      float* skd = nullptr;
      auto use_plain = [&] {
        const bool own = fill && !fill->tiled;
        if (!own) plain_kv();
        kd = own ? fill->k[l].as<bf16_t>() : kt.as<bf16_t>();
        vd = own ? fill->v[l].as<bf16_t>() : vt.as<bf16_t>();
        if (a8) skd = own ? fill->sk[l].as<float>() : skt.as<float>();
      };
      // attention of item i (a prefix being filled: all rows on themselves under kv_hi; else the item's rows on
      // [prefix ; its rows]). With ring tiles only Q, O and the lengths are read.
      auto att_args = [&](size_t i) {
        kern::AttnArgs at;
        const int r0 = fill ? 0 : items[i].r0, n = fill ? M : items[i].n;
        at.q = q.as<bf16_t>() + (size_t)r0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        const bf16_t* ck = kd ? kd + (size_t)r0 * D : nullptr;  // the rows' own K / V^T
        const bf16_t* cv = vd ? vd + r0 : nullptr;
        const int8_t* ck8 = kd ? (const int8_t*)kd + (size_t)r0 * D : nullptr;
        const float* cs8 = skd ? skd + (size_t)r0 * H : nullptr;
        at.kb = ck; at.vb = cv; at.b_ts = D; at.b_hs = HD; at.b_vhs = (int64_t)HD * mpad; at.b_vds = mpad;
        if (a8) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)r0 * D; at.sq = sq.as<float>() + (size_t)r0 * H; at.kv_heads = H;
          at.kb8 = ck8; at.skb = cs8;
        }
        at.a_ts = D; at.a_hs = HD;
        if (fill) {
          at.ka = ck; at.va = cv; at.a_vhs = at.b_vhs; at.a_vds = mpad; at.ka8 = at.kb8; at.ska = at.skb;
          at.lenA = M; at.lenB = 0;
          at.kv_hi = kv_hi;
        } else {
          const DitPrefix* pre = items[i].pre;
          at.lenA = pre->P; at.lenB = n;
          if (!pre->tiled) {
            at.ka = pre->k[l].as<bf16_t>(); at.va = pre->v[l].as<bf16_t>();
            at.a_vhs = (int64_t)HD * pre->vpad; at.a_vds = pre->vpad;
            if (a8) { at.ka8 = pre->k[l].as<int8_t>(); at.ska = pre->sk[l].as<float>(); }
          }
          if (pre->bias) at.kbias = pre->bias.as<float>(), at.kb_lo = pre->bias_lo, at.kb_hi = pre->P;
        }
        attn_out(at, o, D, HD, r0, fo);
        at.Mq = n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        return at;
      };
      RingTiles rt_tiles;
      rt_tiles.cur_b = !fill;  // (also where nothing is planned) the pass's own rows: segment B, after the prefix
      if (fuse_qkv) {  // GEMM (+ the runtime LoRA as its low-rank tail) + q / k RMSNorm + RoPE + V^T in one kernel
        kern::QKVEpi qe;
        qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-6f; qe.cs = cs; qe.rope_il = 1;
        if (a8) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); }
        else qe.q = q.as<bf16_t>();
        qe.ldq = D; qe.ldk = D;
        qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
        g_prof.begin("gemm_qkv");
        std::vector<int> starts;
        std::vector<RowRun> calls;
        for (auto& it : items) { starts.push_back(it.r0); calls.push_back({it.r0, it.n, false}); }
        if (fill) calls = {{0, M, false}};
        const GemmExtra ex = lora_extra(B.qkv, qa.xbp, qa.ldb, M, lscratch);
        const std::vector<RowRun> runs = lora_runs(B.qkv, starts, M);
        // K / V^T as ring tiles straight from the epilogue: into a tiled prefix being filled, or this step's keys next
        // to tiled prefixes
        bool ok = fill ? fill->tiled : !items.empty();
        for (auto& it : items) ok = ok && it.pre->tiled;
        for (auto& rr : runs) ok = ok && qkv_gemm_fuses(B.qkv, qa, rr.n, rr.lora ? ex : GemmExtra{});
        if (ok) rt_tiles.plan(att_args(0), calls, true, !fill, fill ? &fill->t[l] : nullptr);
        if (rt_tiles.ring < 0) use_plain();
        qe.vt = vd;
        if (a8) { qe.k8 = (int8_t*)kd; qe.sk = skd; }
        else qe.k = kd;
        rt_tiles.route(qe, calls);
        for (auto& rr : runs) linear_qkv_rows(B.qkv, qa, rr.r0, rr.n, qe, rr.lora ? ex : GemmExtra{});
        g_prof.end();
      } else {
        use_plain();
        go.out = qkv.get(); go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
        g_prof.begin("gemm_qkv");
        linear_tail(B.qkv, qa, M, go);
        g_prof.end();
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
      }
      if (fill && fill->tiled && rt_tiles.ring < 0) fill->t[l].fill(att_args(0), false);
      if (fill && keys && l == (int)net.b.size() - 1) continue;  // prefix: only K/V of the last block are needed
      g_prof.begin("attention");
      if (fill) rt_tiles.attend(att_args(0), 0);
      for (size_t i = 0; i < items.size(); i++) rt_tiles.attend(att_args(i), i, items[i].pre->tiled ? &items[i].pre->t[l] : nullptr);
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act, lo, fo);
      g_prof.end();
      g_prof.begin("gemm_out");
      {
        const GemmExtra ex = lora_extra(B.out, qa.xbp, qa.ldb, M, lscratch);
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          const bool ul = seg_lora(B.out, s);
          rows.push_back({&B.out, &qa, s.r0, s.n, s.m->g1.as<float>(), nullptr, nullptr, ul ? &ex : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();
      // --- MLP ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::LayerNormMod, s.m->s2.as<float>(), nullptr, 1e-6f, B.gate_up,
                        act, lg);
      }
      g_prof.end();
      g_prof.begin("gemm_gate_up");
      const bool h16 = act_for(B.down.wt, act) == WT::F16;  // down projection consumes fp16 rows
      const kern::Layout fh = act_in_layout(B.down, act, h16 ? WT::F16 : WT::BF16, ld, &B.gate_up);
      if (lg) {
        const GemmExtra ex = lora_extra(B.gate_up, qa.xbp, qa.ldb, M, lscratch);
        std::vector<int> starts;
        for (auto& it : items) starts.push_back(it.r0);
        for (auto& rr : lora_runs(B.gate_up, starts, M))
          linear_glu_rows(B.gate_up, qa, rr.r0, rr.n, h.get(), FF, h16, kern::Glu::Silu, rr.lora ? ex : GemmExtra{}, fh);
      } else {
        linear_swiglu(B.gate_up, qa, h.get(), FF, h16, fh);
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, h.get(), FF, M, FF, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act, ld, fh);
      g_prof.end();
      g_prof.begin("gemm_down");
      {
        const GemmExtra ex = lora_extra(B.down, qa.xbp, qa.ldb, M, lscratch);
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          const bool ul = seg_lora(B.down, s);
          rows.push_back({&B.down, &qa, s.r0, s.n, s.m->g2.as<float>(), nullptr, nullptr, ul ? &ex : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();
    }
    net.stack.release(l);
  }
}

void QwenImageDiT::build_prefix(const float* txt, int Lt, const std::vector<int>& slots_in,
                                const std::vector<DitRef>& refs, int target_h, int target_w, DitPrefix& out,
                                const std::vector<float>* strengths, const std::vector<ControlUse>& controls, const std::vector<DitPrefix*>& cout, const std::vector<float>& weights) {
  if (!loaded_) FAIL("DiT not loaded");
  if (cout.size() != controls.size()) FAIL("%zu prefixes for %zu ControlNets", cout.size(), controls.size());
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
  const std::vector<float> st = lora_.strengths_of(strengths);
  DBuf x((size_t)P * D * 4);
  {
    // txt_in: zero-centred RMSNorm -> in_layer -> gelu(tanh) -> out_layer
    const int Dt = txt_in1.K;  // the text encoder's width
    DBuf xn((size_t)Lt * Dt * 2), h1((size_t)Lt * D * 2), te((size_t)Lt * D * 4);
    kern::QuantArgs qa;
    qa.x = txt; qa.ldx = Dt; qa.M = Lt; qa.K = Dt; qa.pro = kern::Pro::ZCRMSNorm; qa.vec = txt_norm.as<float>();
    qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = Dt;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = h1.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::GeluTanh;
    const auto trun = uniform_lora_run(st, Lt);
    LoraRun::Use use(trun.get());
    small_rows(txt_in1, xn.as<bf16_t>(), Dt, Lt, o);
    o.out = te.get(); o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
    small_rows(txt_in2, h1.as<bf16_t>(), D, Lt, o);
    DBuf idx = upload(txt_rows);
    kern::scatter_rows(te.as<float>(), D, idx.as<int>(), Lt, x.as<float>(), D, D, st_main());
  }
  for (size_t i = 0; i < refs.size(); i++) {
    const int n = ref_rows[i].second;
    DBuf lb((size_t)n * CIN * 2);
    kern::f32_to_bf16(refs[i].lat, lb.as<bf16_t>(), (int64_t)n * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)ref_rows[i].first * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    const auto irun = uniform_lora_run(st, n);
    LoraRun::Use use(irun.get());
    small_rows(img_in, lb.as<bf16_t>(), CIN, n, o);
  }
  // ---- blocks with t = 0 modulation ----
  Mod m0;
  modulation(0.f, m0, st);
  auto cs = dit_rope_table(pos3);
  DBuf dcs = upload(cs);
  DBuf dhi = upload(kv_hi);
  // room for the keys of `layers` blocks. The steps' attention (target rows on [prefix ; target rows]) runs on the ring where it can: the prefix as its tiles
  auto room = [&](DitPrefix& o, int layers) {
    o.k.clear(); o.v.clear(); o.sk.clear(); o.t.clear();
    o.P = P;
    o.pos_after = pos;
    o.vpad = (P + 63) / 64 * 64;
    o.k8 = attn8_;
    kern::AttnArgs at;
    at.v_trans = true; at.qk8 = attn8_; at.lenA = P; at.lenB = at.Mq = target_h * target_w;
    at.heads = H; at.heads_per_kv = 1; at.d = HD; at.kv_heads = H;
    o.tiled = rt::attention_ring_produced(at) >= 0;
    if (o.tiled) o.t.resize(layers);
    for (int l = 0; l < layers && !o.tiled; l++) {
      o.k.emplace_back((size_t)P * D * (attn8_ ? 1 : 2), false);
      if (attn8_) o.sk.emplace_back((size_t)P * H * 4, false);
      o.v.emplace_back((size_t)o.vpad * D * 2, false);
      o.v.back().zero();
    }
  };
  room(out, L);
  {
    LoraRun run;
    if (!st.empty()) {
      run.add(0, P, st);
      run.upload_all();
    }
    LoraRun::Use use(st.empty() ? nullptr : &run);
    const std::vector<Seg> segs = {{0, P, &m0}};
    const std::vector<AttItem> none;
    const Part part{x.as<float>(), P, &segs, dcs.as<float>(), &none, nullptr, false};
    if (controls.empty()) {
      run_blocks(net_, {part}, &out, dhi.as<int>(), 0, L, true);
    } else {
      std::vector<Stream> nets(controls.size());
      for (size_t i = 0; i < controls.size(); i++) {
        room(*cout[i], controls[i].net->blocks());
        nets[i].use = &controls[i];
        nets[i].fill = cout[i];
      }
      run_controlled(part, nets, &out, dhi.as<int>(), 0, L);
    }
  }
  // ---- the words' weights: only the target's rows read the prefix from here on ----
  out.bias.reset();
  if (const WordWeights words = WordWeights::of(weights, Lt)) {
    if (!words.bias.empty()) {
      std::vector<float> b((size_t)(P + 63) / 64 * 64 + target_h * target_w + 64, 0.f);
      for (int i = 0; i < Lt; i++) b[txt_rows[i]] = words.bias[i];
      out.bias = upload(b, false);
      out.bias_lo = txt_rows[0];
    }
    if (!words.minus.empty()) {
      KeySigns off;
      std::vector<int> k;
      for (int i : words.minus) k.push_back(txt_rows[i]);
      off.set(std::move(k), P);
      for (int l = 0; l < L; l++) out.tiled ? off.turn(out.t[l].t.as<uint8_t>(), H, out.k8) : off.turn(out.v[l].as<bf16_t>(), D, out.vpad, 0);
    }
  }
  g_prof.report("prefix");
  sync();
}

const std::vector<float>& QwenImageDiT::rope_rows(int pos, int h, int w) {
  const auto key = std::make_tuple(pos, h, w);
  auto it = rope_.find(key);
  if (it != rope_.end()) return it->second;
  if (rope_.size() >= 16) rope_.clear();
  std::vector<float> pos3;
  image_positions(pos3, pos, h, w);
  return rope_[key] = dit_rope_table(pos3);
}

void QwenImageDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  if (std::any_of(items.begin(), items.end(), [](const Item& i) { return !i.controls.empty(); })) {
    std::vector<Item> plain;
    for (auto& i : items) i.controls.empty() ? plain.push_back(i) : forward_controlled(i);
    if (!plain.empty()) forward_batch(plain);
    return;
  }
  const int nI = (int)items.size();
  if (nI == 0) return;
  std::vector<int> T(nI);
  for (int i = 0; i < nI; i++) T[i] = items[i].h * items[i].w;
  // modulation per distinct timestep (and LoRA strengths)
  std::vector<std::unique_ptr<Mod>> mods;
  std::vector<int> mod_of;  // an item of each
  std::vector<const Mod*> mi(nI);
  std::vector<std::vector<float>> st(nI);
  for (int i = 0; i < nI; i++) {
    st[i] = lora_.strengths_of(items[i].strengths);
    size_t k = 0;
    while (k < mods.size() && !(items[mod_of[k]].sigma == items[i].sigma && st[mod_of[k]] == st[i])) k++;
    if (k == mods.size()) {
      mods.push_back(std::make_unique<Mod>());
      modulation(items[i].sigma, *mods.back(), st[i]);
      mod_of.push_back(i);
    }
    mi[i] = mods[k].get();
  }
  // rows of the items idx stacked in this order: each but the last padded to a 16-row boundary
  auto rows_of = [&](const std::vector<int>& idx, std::vector<int>& r0, std::vector<int>& nalloc) {
    const int n = (int)idx.size();
    r0.resize(n);
    nalloc.resize(n);
    int M = 0;
    for (int k = 0; k < n; k++) {
      const int Ti = T[idx[k]];
      nalloc[k] = k + 1 < n ? (Ti + 15) / 16 * 16 : Ti;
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
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.M = rows_of(idx, o.r0, o.nalloc);
    std::vector<float> cs(n == 1 ? (size_t)T[idx[0]] * 128 : (size_t)o.M * 128, 0.f);
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const Item& it = items[i];
      const std::vector<float>& c = rope_rows(it.pre->pos_after, it.h, it.w);
      std::copy(c.begin(), c.end(), cs.begin() + (size_t)o.r0[k] * 128);
      // consecutive items at one timestep with the same LoRA strengths share a segment (one launch of each op)
      if (k > 0 && o.segs.back().m == mi[i] && st[i] == st[idx[k - 1]]) o.segs.back().n += o.nalloc[k];
      else o.segs.push_back({o.r0[k], o.nalloc[k], mi[i]});
      o.att.push_back({o.r0[k], T[i], o.nalloc[k], it.pre});
      if (lora_.dynamic()) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.dcs = upload(cs);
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
      parts.push_back({xb + (size_t)r0s[ch[c].first] * D, lays[c].M, &lays[c].segs, lays[c].dcs.as<float>(), &lays[c].att,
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
    DBuf lb((size_t)T[i] * CIN * 2);
    kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)T[i] * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)r0[i] * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    const auto irun = uniform_lora_run(st[i], T[i]);
    LoraRun::Use use(irun.get());
    small_rows(img_in, lb.as<bf16_t>(), CIN, T[i], o);
  }
  std::vector<Lay> full_lays;
  std::vector<Part> full_parts;
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      if (full_parts.empty()) make_parts(x.as<float>(), all, r0, nal, full_lays, full_parts);
      run_blocks(net_, full_parts, nullptr, nullptr, l0, l1, false);
      return;
    }
    std::vector<int> pr0, pnal;
    const int pM = rows_of(*sub, pr0, pnal);
    DBuf xs((size_t)pM * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)pr0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)T[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      std::vector<Lay> lays;
      std::vector<Part> parts;
      make_parts(xs.as<float>(), *sub, pr0, pnal, lays, parts);
      run_blocks(net_, parts, nullptr, nullptr, l0, l1, false);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)pr0[k] * D,
                               (size_t)T[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++) cr[i] = {items[i].cache, items[i].cache_pass, r0[i], T[i], 0, T[i]};
  run_cached(x, D, L, cr, runner);
  g_prof.report("step");
  for (int i = 0; i < nI; i++) finish(x.as<float>() + (size_t)r0[i] * D, T[i], *mi[i], items[i].sigma, st[i], items[i].v_out);
}

// final adaptive norm (scale only) + projection
void QwenImageDiT::finish(const float* x, int T, const Mod& m, float sigma, const std::vector<float>& st, float* v_out) {
  DBuf xn((size_t)T * D * 2);
  kern::QuantArgs qa;
  qa.x = x; qa.ldx = D; qa.M = T; qa.K = D; qa.pro = kern::Pro::LayerNormMod;
  qa.vec = m.sout.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
  kern::quant_rows(qa, st_main());
  kern::GemmOut o;
  o.out = v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
  const Linear* out = &proj_out;
  if (!heads_.empty()) {  // the output layer of the step that starts here
    size_t i = heads_.size() - 1;
    while (i > 0 && head_sigma_[i] < sigma - 1e-4f) i--;
    out = &heads_[i];
  }
  const auto run = uniform_lora_run(st, T);
  LoraRun::Use use(run.get());
  small_rows(*out, xn.as<bf16_t>(), D, T, o);
}

// ---------------- ControlNets ----------------
void QwenImageDiT::run_controlled(const Part& part, std::vector<Stream>& nets, DitPrefix* fill, const int* kv_hi, int l0, int l1) {
  const int M = part.M;
  QAct qa;
  for (int l = l0; l < l1; l++) {
    std::vector<int> at(nets.size(), -1);  // each net's block beside this one
    for (size_t i = 0; i < nets.size(); i++) {
      Stream& s = nets[i];
      QwenControl& c = *s.use->net;
      const int step = L / c.blocks();
      if (l % step || l / step >= c.blocks()) continue;
      at[i] = l / step;
      if (!at[i]) {
        s.c = DBuf((size_t)M * D * 4);
        HIP_CHECK(hipMemcpyAsync(s.c.get(), part.x, s.c.size(), hipMemcpyDeviceToDevice, st_main()));
        c.enter(s.c.as<float>(), M, fill ? nullptr : s.use->rows);
        s.gate = upload(std::vector<float>(D, s.use->strength));
      }
      Part p = part;
      std::vector<AttItem> items = *part.items;
      for (auto& it : items) it.pre = s.use->pre;
      p.x = s.c.as<float>(); p.items = &items;
      // (from s.next on: blocks beside those a step cache passed over)
      if (s.next <= at[i]) run_blocks(c.net(), {p}, s.fill, kv_hi, s.next, at[i] + 1, false);
      s.next = at[i] + 1;
    }
    run_blocks(net_, {part}, fill, kv_hi, l, l + 1, true);
    if (fill && l == L - 1) break;
    for (size_t i = 0; i < nets.size(); i++) {
      if (at[i] < 0) continue;
      Stream& s = nets[i];
      QwenBlocks& b = s.use->net->net();
      const Linear& lin = b.b[at[i]].after;
      quant_act_seg(qa, s.c.as<float>(), D, M, D, 0, M, kern::Pro::F32, nullptr, nullptr, 0.f, lin, act_.one);
      kern::GemmOut o;
      o.out = part.x; o.ldo = D; o.mode = kern::OutMode::ResidGateF32; o.gate = s.gate.as<float>();
      linear_rows(lin, qa, 0, M, o);
    }
  }
}

void QwenImageDiT::forward_controlled(const Item& it) {
  const int T = it.h * it.w;
  const std::vector<float> st = lora_.strengths_of(it.strengths);
  Mod m;
  modulation(it.sigma, m, st);
  DBuf dcs = upload(rope_rows(it.pre->pos_after, it.h, it.w)), x((size_t)T * D * 4);
  const auto run = uniform_lora_run(st, T);
  {
    LoraRun::Use use(run.get());
    DBuf lb((size_t)T * CIN * 2);
    kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)T * CIN, st_main());
    kern::GemmOut o;
    o.out = x.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
    small_rows(img_in, lb.as<bf16_t>(), CIN, T, o);
  }
  const std::vector<Seg> segs = {{0, T, &m}};
  const std::vector<AttItem> att = {{0, T, T, it.pre}};
  std::vector<Stream> nets(it.controls.size());
  for (size_t i = 0; i < nets.size(); i++) {
    if (!it.controls[i].pre || it.controls[i].rows->size() != (size_t)T * D * 2) FAIL("a ControlNet's rows are for another picture");
    nets[i].use = &it.controls[i];
  }
  run_cached(x, D, L, {{it.cache, it.cache_pass, 0, T, 0, T}}, [&](int l0, int l1, const std::vector<int>*) {
    run_controlled({x.as<float>(), T, &segs, dcs.as<float>(), &att, run.get(), true}, nets, nullptr, nullptr, l0, l1);
  });
  g_prof.report("step");
  finish(x.as<float>(), T, m, it.sigma, st, it.v_out);
}

void QwenImageDiT::forward(const float* xin, int h, int w, float sigma, const DitPrefix& pre, float* v_out) {
  Item it;
  it.x = xin; it.h = h; it.w = w; it.sigma = sigma; it.pre = &pre; it.v_out = v_out;
  forward_batch({it});
}

}  // namespace korat
