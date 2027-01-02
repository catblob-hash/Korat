#include "models/wan_dit.h"
#include "arch/maps32.h"
#include "arch/wan.h"
#include "arch/wide_norm.h"
#include "models/wan_names.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <tuple>

namespace korat {

static constexpr float kEps = 1e-6f;

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "model."})
    if (st.has(std::string(p) + "blocks.0.self_attn.norm_q.weight") && st.has(std::string(p) + "patch_embedding.weight") &&
        st.has(std::string(p) + "blocks.0.cross_attn.norm_q.weight")) return p;
  return "?";
}
bool WanDiT::is_wan(const SafeTensors& st) {
  return find_prefix(st) != "?" || wan_sat_prefix(st) != "?" || ((st.has("blocks.0.attn1.norm_q.weight") || st.has("blocks.0.self_attn.to_q.weight")) && st.has("patch_embedding.weight") &&
                                    (st.has("condition_embedder.time_proj.weight") || st.has("time_projection.1.weight")));
}

// ---------------- load ----------------
void WanDiT::load(const std::string& path, const WConv& conv, size_t reserve, int rows, const std::vector<LoraSpec>& loras) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stacks (re-reads)
  SafeTensors& st = *stp;
  wan_dit_names(st);
  const std::string P = find_prefix(st);
  if (P == "?") FAIL("%s does not look like a Wan transformer", path.c_str());
  for (const char* n : {"vace_blocks.0.after_proj.weight", "control_adapter.conv.weight", "motion_encoder.enc.net_app.convs.0.conv.weight", "face_adapter.fuser_blocks.0.linear1_kv.weight",
                        "casual_audio_encoder.weights"})
    if (st.has(P + n)) FAIL("%s: a model made from Wan that is not supported (it has %s)", path.c_str(), n);
  prefix_ = P;
  lora_at_load(st, P, conv, active_loras(loras));
  const WConv keep{WT::BF16};
  auto small = [&](const std::string& n) { return load_linear(st, P + n, keep); };
  x1_ = small("text_embedding.0");
  x2_ = small("text_embedding.2");
  t1_ = small("time_embedding.0");
  t2_ = small("time_embedding.2");
  tp_ = small("time_projection.1");
  head_ = small(st.has(P + "head.head.weight") || !st.has(P + "head.proj.weight") ? "head.head" : "head.proj");
  hmod_ = st.to_f32(P + "head.modulation");
  D_ = t2_.N;
  H_ = D_ / HD;
  td_ = x1_.K;
  cout_ = head_.N / 4;
  load_embed(st, P + "patch_embedding", embed_[Video]);
  cin_ = embed_[Video].K / 4;
  if (st.has(P + "patch_embedding_pose.weight")) load_embed(st, P + "patch_embedding_pose", embed_[Pose]);
  if (st.has(P + "patch_embedding_mask.weight")) load_embed(st, P + "patch_embedding_mask", embed_[Mask]);
  while (st.has(P + strf("blocks.%d.self_attn.o.weight", L_))) L_++;
  F_ = linear_nk(st, P + "blocks.0.ffn.2").second;
  const bool sees = linear_nk(st, P + "blocks.0.cross_attn.k").first > 0 && st.has(P + "blocks.0.cross_attn.norm_k_img.weight");
  if (sees) {
    auto eye = [&](Eye& e, const std::string& name) {
      const std::string I = P + name + ".";
      e.a = small(name + ".proj.1");
      e.b = small(name + ".proj.3");
      for (int k = 0; k < 2; k++) {
        e.n0[k] = load_vec_f32(st, I + "proj.0" + (k ? ".bias" : ".weight"));
        e.n1[k] = load_vec_f32(st, I + "proj.4" + (k ? ".bias" : ".weight"));
      }
      if (st.has(I + "emb_pos")) e.pos = st.to_f32(I + "emb_pos");
      if (e.a.K != e.a.N || e.a.N != e.b.K || e.b.N != D_) FAIL("%s: unexpected projection of the picture", path.c_str());
    };
    eye(eye_, "img_emb");
  }
  if (D_ % (4 * HD) || tp_.N != 6 * D_ || hmod_.size() != (size_t)2 * D_ || L_ == 0) FAIL("%s: unexpected Wan dimensions", path.c_str());

  RowPlace qkv, dit;
  qkv.use = sched::WeightUse::DitQkv;
  auto pre = [&](int i) { return P + strf("blocks.%d.", i); };
  auto specs = [&](int i) -> std::vector<LinearSpec> {
    const std::string s = pre(i) + "self_attn.", c = pre(i) + "cross_attn.", f = pre(i) + "ffn.";
    return {{{s + "q", s + "k", s + "v"}, true, qkv}, {{s + "o"}, true, dit}, {{c + "q"}, true, qkv}, {{c + "o"}, true, dit}, {{f + "0"}, true, dit}, {{f + "2"}, true, dit}};
  };
  auto tspecs = [&](int i) -> std::vector<LinearSpec> {
    const std::string c = pre(i) + "cross_attn.";
    std::vector<LinearSpec> v{{{c + "k"}, true, qkv}, {{c + "v"}, true, dit}};
    if (sees) v.push_back({{c + "k_img"}, true, qkv}), v.push_back({{c + "v_img"}, true, dit});
    return v;
  };
  auto tlins = [&](int i) {
    std::vector<Linear*> v{&text_[i].k, &text_[i].v};
    if (sees) v.push_back(&image_[i].k), v.push_back(&image_[i].v);
    return v;
  };
  blocks_.resize(L_);
  text_.resize(L_);
  if (sees) image_.resize(L_);

  // ---- how many blocks fit next to `reserve`; the text's K / V weights go first, they run once a prompt ----
  const std::string S = wan_sat_prefix(st);  // (the makers' training file: other names, K and V stacked)
  std::vector<size_t> all = block_bytes(st, S == "?" ? P + "blocks." : S + "transformer.layers.", L_, conv), bt(L_), bs(L_);
  auto once = [&](const char* own, const char* other) {  // (block_bytes goes by the file's own names)
    const std::vector<size_t> n = block_bytes(st, P + "blocks.", L_, conv, (wan_file_part(st, P, own, other) + ".").c_str());
    for (int i = 0; i < L_; i++) bt[i] += all[i] - n[i];
  };
  if (S != "?") {
    const std::vector<size_t> n = block_bytes(st, S + "transformer.layers.", L_, conv, ".cross_attention.key_value."), img = block_bytes(st, S + "mixins.adaln_layer.clip_feature_key_value_list.", L_, conv);
    for (int i = 0; i < L_; i++) bt[i] = all[i] - n[i] + img[i], all[i] += img[i];
  } else {
    const bool wan_names = st.all().count(P + "blocks.0.cross_attn.norm_q.weight") > 0;
    once("cross_attn.k", wan_names ? "cross_attn.to_k" : "attn2.to_k");
    once("cross_attn.v", wan_names ? "cross_attn.to_v" : "attn2.to_v");
    if (sees) once("cross_attn.k_img", wan_names ? "cross_attn.add_k_proj" : "attn2.add_k_proj"), once("cross_attn.v_img", wan_names ? "cross_attn.add_v_proj" : "attn2.add_v_proj");
  }
  for (int i = 0; i < L_; i++) bs[i] = all[i] - bt[i];
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs(0));
  fit.what = "Wan DiT";
  {
    std::vector<std::vector<std::vector<LinearSpec>>> sp(2);
    std::vector<std::vector<Linear*>> la, lb;
    for (int i = 0; i < L_; i++) {
      sp[0].push_back(tspecs(i)); la.push_back(tlins(i));
      sp[1].push_back(specs(i)); lb.push_back(lins(blocks_[i]));
    }
    const BlockPlan placed = plan_blocks(st, sp, conv, {bt, bs}, {1.0, 4.0}, fit, rows);
    WConv laid = conv;
    if (!laid.act) laid.act = WT::BF16;  // (native_act)
    tstack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(sp[0]), std::move(la), placed.pack[0]), placed.streamed[0], false);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(sp[1]), std::move(lb), placed.pack[1]), placed.streamed[1], true);
  }
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      tstack_.load(i);
      text_[i].kn = load_vec_f32(st, pre(i) + "cross_attn.norm_k.weight");
      if (sees) image_[i].kn = load_vec_f32(st, pre(i) + "cross_attn.norm_k_img.weight");
    }
    for (int i = 0; i < L_; i++) {
      stack_.load(i);
      Block& B = blocks_[i];
      B.qn = load_vec_f32(st, pre(i) + "self_attn.norm_q.weight");
      B.kn = load_vec_f32(st, pre(i) + "self_attn.norm_k.weight");
      B.cqn = load_vec_f32(st, pre(i) + "cross_attn.norm_q.weight");
      B.n3a = load_vec_f32(st, pre(i) + "norm3.weight");
      B.n3b = load_vec_f32(st, pre(i) + "norm3.bias");
      B.mod = st.to_f32(pre(i) + "modulation");
      if (B.mod.size() != (size_t)6 * D_) FAIL("%s: unexpected modulation of block %d", path.c_str(), i);
    }
  }
  batch.wait();
  sync();
  device_trim();  // (as FluxDiT::load)
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      stack_.here(i);
      std::vector<const Linear*> pr;
      for (Linear* l : lins(blocks_[i])) pr.push_back(l);
      gg_calibrate(*gg_scope.tune, pr, path);
      break;
    }
  tstack_.finish();
  stack_.finish();
  bytes_ = stack_.slot_bytes() + tstack_.slot_bytes();
  for (auto& e : embed_) bytes_ += e.w.size();
  for (Linear* l : small_lins()) bytes_ += l->bytes();
  for (auto& B : blocks_) for (Linear* l : lins(B)) bytes_ += l->bytes();
  for (int i = 0; i < L_; i++) for (Linear* l : tlins(i)) bytes_ += l->bytes();
  conv_ = conv;
  path_ = path;
  reserve_ = reserve;
  loaded_ = true;
  const Linear& g = blocks_[0].up;
  LOGI("Wan DiT loaded from %s: %s, width %d, %d heads, %d blocks%s, %d -> %d channels, %.2f GiB on GPU, %d + %d blocks streamed, %.0f ms",
       path.c_str(), kern::dt_name(g.wt), D_, H_, L_, sees ? " that see a picture" : "", cin_, cout_, bytes_ / 1073741824.0, tstack_.n_streamed(), stack_.n_streamed(), t.ms());
}

void WanDiT::unload() {
  stack_.clear();
  tstack_.clear();
  blocks_.clear();
  text_.clear();
  image_.clear();
  for (Linear* l : small_lins()) *l = Linear();
  for (auto& e : embed_) e = Embed();
  eye_ = Eye();
  mods_.clear();
  lora_.unload();
  at_load_.clear();
  in_weights_.clear();
  remade_ = false;
  loaded_ = false;
  L_ = 0;
  path_.clear();
  bytes_ = 0;
}

std::string WanDiT::mode_desc() const {
  if (blocks_.empty()) return "";
  const Linear& g = blocks_[0].up;
  return strf("W %s%s / A %s / attn %s, %d of %d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              act_.ran(g.wt).c_str(), attn8_ ? "int8" : "bf16", streamed_blocks(), layers());
}

// ---------------- patch embeddings ----------------
// [D, C, 1, 2, 2] -> rows of (row, column, channel), the order of the head's outputs
static std::vector<float> patch_rows(const std::vector<float>& w, int D, int C) {
  std::vector<float> r(w.size());
  for (int n = 0; n < D; n++)
    for (int c = 0; c < C; c++)
      for (int p = 0; p < 4; p++) r[((size_t)n * 4 + p) * C + c] = w[((size_t)n * C + c) * 4 + p];
  return r;
}
void WanDiT::load_embed(const SafeTensors& st, const std::string& name, Embed& e) {
  const std::vector<float> w = st.to_f32(name + ".weight");
  const int C = (int)(w.size() / D_ / 4);
  if (!C || w.size() != (size_t)D_ * C * 4) FAIL("%s: unexpected %s", st.path().c_str(), name.c_str());
  e.w = upload(patch_rows(w, D_, C), false);
  e.b = load_vec_f32(st, name + ".bias");
  e.K = 4 * C;
}
void WanDiT::embed(Patches k, const float* x, int n, float* out, bool add) const {
  const Embed& e = embed_[k];
  if (!e.K) FAIL("%s has no patch embedding of that kind", path_.c_str());
  kern::gemm_f32(x, e.K, e.w.as<float>(), e.K, e.b.as<float>(), out, D_, n, D_, e.K, add, st_main());
}

// ---------------- small linears ----------------
// linear_any / linear_vec with a LoRA's tail (a checkpoint of quantised small layers keeps it)
static void small_fwd(const Linear& lin, const bf16_t* x, int M, const kern::GemmOut& o) {
  if (!lin.lora_active()) return linear_any(lin, x, lin.K, M, o);
  QAct qa;
  quant_act(qa, x, lin.K, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, true);
  DBuf s;
  linear_rows(lin, qa, 0, M, o, lora_extra(lin, qa.xbp, qa.ldb, M, s));
}
static std::vector<float> small_vec(const Linear& lin, std::vector<float> x, bool silu) {
  if (!lin.lora_active()) return linear_vec(lin, x, silu);
  if (silu)
    for (float& v : x) v = v / (1.f + expf(-v));
  const DBuf f = upload(x);
  DBuf b(x.size() * 2), y((size_t)lin.N * 4);
  kern::f32_to_bf16(f.as<float>(), b.as<bf16_t>(), (int64_t)x.size(), st_main());
  kern::GemmOut o;
  o.out = y.get(); o.ldo = lin.N; o.mode = kern::OutMode::StoreF32;
  small_fwd(lin, b.as<bf16_t>(), 1, o);
  return download<float>(y.get(), lin.N);
}

// ---------------- LoRA ----------------
namespace {
struct LoraSlot { const char* name; int part, third; bool once; };  // third: of [q | k | v]; once: of the text's (the picture's) K / V
constexpr LoraSlot kLoraSlots[] = {{"self_attn.q", 0, 0, false}, {"self_attn.k", 0, 1, false}, {"self_attn.v", 0, 2, false}, {"self_attn.o", 1, -1, false}, {"cross_attn.q", 2, -1, false},
                                   {"cross_attn.o", 3, -1, false}, {"ffn.0", 4, -1, false}, {"ffn.2", 5, -1, false}, {"cross_attn.k", 0, -1, true}, {"cross_attn.v", 1, -1, true},
                                   {"cross_attn.k_img", 2, -1, true}, {"cross_attn.v_img", 3, -1, true}};
const std::regex kBlockModule(R"(^blocks\.(\d+)\.(.+)$)");
// kohya's underscores, SCAIL-2's makers' -> Wan's names
std::string wan_lora_module(std::string k) {
  if (const std::string s = wan_sat_lora(k); !s.empty()) return s;
  for (const char* p : {"pipe.dit.", "lycoris_", "dit."})
    if (k.rfind(p, 0) == 0) k = k.substr(strlen(p));
  static const std::regex flat(R"(^_?blocks_(\d+)_(.+)$)");
  std::smatch m;
  if (std::regex_match(k, m, flat)) {
    static const std::pair<const char*, const char*> of_diffusers[] = {{"attn1_to_q", "self_attn.q"}, {"attn1_to_k", "self_attn.k"}, {"attn1_to_v", "self_attn.v"}, {"attn1_to_out_0", "self_attn.o"},
        {"attn2_to_q", "cross_attn.q"}, {"attn2_to_k", "cross_attn.k"}, {"attn2_to_v", "cross_attn.v"}, {"attn2_to_out_0", "cross_attn.o"}, {"attn2_add_k_proj", "cross_attn.k_img"},
        {"attn2_add_v_proj", "cross_attn.v_img"}, {"ffn_net_0_proj", "ffn.0"}, {"ffn_net_2", "ffn.2"}};
    const std::string t = m[2];
    for (auto& s : kLoraSlots) {
      std::string f = s.name;
      f[f.find('.')] = '_';
      if (f == t) return "blocks." + m[1].str() + "." + s.name;
    }
    for (auto [a, b] : of_diffusers)
      if (t == a) return "blocks." + m[1].str() + "." + b;
    return k;
  }
  static const std::pair<const char*, const char*> small[] = {{"text_embedding_0", "text_embedding.0"}, {"text_embedding_2", "text_embedding.2"}, {"time_embedding_0", "time_embedding.0"},
      {"time_embedding_2", "time_embedding.2"}, {"time_projection_1", "time_projection.1"}, {"head_head", "head.head"}, {"img_emb_proj_1", "img_emb.proj.1"}, {"img_emb_proj_3", "img_emb.proj.3"}};
  for (auto [a, b] : small)
    if (k == a) return b;
  return wan_module(k);
}
}  // namespace

bool WanDiT::lora_place(const std::string& mod, LoraPlace& t) {
  std::smatch m;
  if (!std::regex_match(mod, m, kBlockModule)) {
    const std::map<std::string, Linear*> small{{"text_embedding.0", &x1_}, {"text_embedding.2", &x2_}, {"time_embedding.0", &t1_}, {"time_embedding.2", &t2_}, {"time_projection.1", &tp_},
                                               {"head.head", &head_}, {"img_emb.proj.1", &eye_.a}, {"img_emb.proj.3", &eye_.b}};
    auto it = small.find(mod);
    if (it == small.end() || !it->second->N) return false;
    t.lin = it->second;
    return true;
  }
  const int i = std::stoi(m[1]);
  if (i >= L_) return false;
  for (auto& s : kLoraSlots) {
    if (m[2] != s.name) continue;
    if (s.once && s.part >= 2 && image_.empty()) return false;
    t.stack = s.once ? &tstack_ : &stack_;
    t.unit = i;
    t.part = s.part;
    TextKV* kv = !s.once ? nullptr : s.part < 2 ? &text_[i] : &image_[i];
    t.lin = kv ? (s.part % 2 ? &kv->v : &kv->k) : lins(blocks_[i])[s.part];
    if (s.third >= 0) t.row0 = s.third * D_, t.rows = D_;
    return true;
  }
  return false;
}

namespace {
LoraNames wan_lora_names(const std::string& P) {  // P: in front of the checkpoint's names
  LoraNames n;
  n.module = [](const SafeTensors&) -> std::function<std::string(std::string)> { return wan_lora_module; };
  n.at = [P](const SafeTensors& ckpt, const std::string& m) -> std::vector<LoraRows> {
    const TInfo* t = ckpt.find(P + m + ".weight");
    if (!t || t->shape.size() != 2) return {};
    return {{P + m}};
  };
  return n;
}
bool in_block(const std::string& module) {
  std::smatch m;
  return std::regex_match(module, m, kBlockModule) && std::any_of(std::begin(kLoraSlots), std::end(kLoraSlots), [&](const LoraSlot& s) { return m[2] == s.name; });
}
}  // namespace

// The low-rank pairs that go into the weights as those are read: of the blocks' linears whose weights are made anew then in fewer bits. (What is stored in 8 bits or fewer keeps its weights and
// gets a tail; what no tail can carry LoraState puts into the weights of any format.)
void WanDiT::lora_at_load(SafeTensors& st, const std::string& P, const WConv& conv, const std::vector<LoraSpec>& loras) {
  auto anew = [&](const std::string& lin) {
    const TInfo* t = st.find(lin + ".weight");
    return !st.is_gguf() && conv.quantizes() && t && (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32 || weight_remade(st, lin));
  };
  remade_ = anew(P + "blocks.0.ffn.0");
  at_load_ = loras;
  lora_.expect(loras);
  lora_.load(st, wan_lora_names(P));
  if (!remade_) return;
  const std::vector<LoraSet::File>& files = lora_.set().files();
  for (size_t i = 0; i < files.size(); i++)
    for (auto& p : files[i].pairs) {
      if (p.a.empty() || p.b.empty() || files[i].made.count(p.a) || !in_block(p.module) || !anew(P + p.module)) continue;
      const TInfo &a = files[i].st->info(p.a), &b = files[i].st->info(p.b);
      const auto [N, K] = linear_nk(st, P + p.module);
      if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != K || b.shape[0] != N || b.shape[1] != a.shape[0]) continue;  // (set_loras says so)
      SafeTensors::Adapter c;
      c.from = files[i].st; c.a = p.a; c.b = p.b;
      c.scale = files[i].spec.at(lora_block(p.module)) * p.alpha / (float)a.shape[0];
      st.change(P + p.module, c);
      in_weights_.insert({i, p.module});
    }
}

WanDiT::Tails WanDiT::tails_of(const std::string& path, const std::vector<LoraSpec>& loras) {
  Tails t;
  const std::vector<LoraSpec> on = active_loras(loras);
  if (on.empty()) return t;
  SafeTensors st(path);
  wan_dit_names(st);
  LoraSet set;
  set.open(on, wan_lora_names(find_prefix(st)), st);
  std::map<std::string, int> ranks;  // by linear, q, k and v being one
  for (const LoraSet::File& f : set.files())
    for (const LoraPair& p : f.pairs) {
      if (p.a.empty() || p.b.empty() || f.spec.at(lora_block(p.module)) == 0.f) continue;
      const auto a = f.made.find(p.a), b = f.made.find(p.b);
      const int r = a != f.made.end() ? a->second.first : (int)f.st->info(p.a).shape.at(0);
      t.bytes += 2 * (a != f.made.end() ? a->second.second.size() : (size_t)f.st->info(p.a).numel()) + 2 * (b != f.made.end() ? b->second.second.size() : (size_t)f.st->info(p.b).numel());
      const size_t q = p.module.find("self_attn.");
      t.ranks = std::max(t.ranks, ranks[q == std::string::npos || p.module.back() == 'o' ? p.module : p.module.substr(0, q)] += r);
    }
  return t;
}

bool WanDiT::lora_needs_reload(const std::vector<LoraSpec>& loras) {
  if (lora_.is(loras, false)) return false;
  return (remade_ && active_loras(loras) != at_load_) || lora_.needs_reload(path_, wan_lora_names(prefix_), loras, false);
}

void WanDiT::set_loras(const std::vector<LoraSpec>& in) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<LoraSpec> loras = active_loras(in);
  if (lora_.is(loras, false)) return;
  if (lora_needs_reload(loras)) {
    LOGI("Wan DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r, 0, loras);
  }
  for (Linear* l : small_lins()) l->loras.clear();
  for (auto& B : blocks_) for (Linear* l : lins(B)) l->loras.clear();
  for (auto* kv : {&text_, &image_}) for (auto& T : *kv) T.k.loras.clear(), T.v.loras.clear();
  mods_.clear();
  Timer tm;
  LoraHooks on;
  on.module = wan_lora_module;
  on.place = [this](const std::string& m, LoraPlace& t) { return lora_place(m, t); };
  on.done = [this](size_t i, const std::string& m) { return in_weights_.count({i, m}) > 0; };
  const LoraDone done = lora_.apply(path_, wan_lora_names(prefix_), loras, false, on);
  if (!loras.empty()) LOGI("LoRA: %d modules in the weights (%zu of them since they were loaded), %d as low-rank tails, %.0f ms", done.merged, in_weights_.size(), done.branches, tm.ms());
}

// ---------------- modulation ----------------
const WanDiT::Mod& WanDiT::mod_for(float t) {
  auto it = mods_.find(t);
  if (it != mods_.end()) return it->second;
  Mod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  const size_t D = D_;
  const int half = t1_.K / 2;
  std::vector<float> e(t1_.K);
  for (int i = 0; i < half; i++) {
    const float a = t * powf(10000.f, -(float)i / (float)half);
    e[i] = cosf(a);
    e[half + i] = sinf(a);
  }
  e = small_vec(t2_, small_vec(t1_, e, false), true);
  const std::vector<float> p = small_vec(tp_, e, true);
  std::vector<float> b((size_t)L_ * 6 * D);
  for (int l = 0; l < L_; l++)
    for (size_t k = 0; k < 6; k++)
      for (size_t i = 0; i < D; i++) b[((size_t)l * 6 + k) * D + i] = (k % 3 == 1 ? 1.f : 0.f) + (blocks_[l].mod[k * D + i] + p[k * D + i]);
  m.blk = upload(b, false);
  std::vector<float> s(D), a(D);
  for (size_t i = 0; i < D; i++) {
    s[i] = hmod_[i] + e[i];
    a[i] = 1.f + (hmod_[D + i] + e[i]);
  }
  m.fa = upload(a, false);
  m.fb = upload(s, false);
  return mods_[t] = std::move(m);
}

// ---------------- blocks ----------------
struct WanDiT::Work {
  QAct qa, qh;
  DBuf q, sq, ss, o, h;
  DBuf kt, sk, vt;  // K / V^T as plain matrices, where the QKV epilogue does not write the ring's tiles
  DBuf ls;          // a LoRA's x A^T
  void fit(DBuf& b, size_t n) { if (b.size() < n) b = DBuf(n); }
};

// rows of q (their scales with int8 codes) scaled by the norm over all heads
static void norm_rows(bool a8, const float* ss, int ldss, int M, int H, const DBuf& x, const DBuf& s) {
  kern::WideNorm n;
  n.ss = ss; n.ldss = ldss; n.M = M; n.H = H; n.eps = kEps; n.q8 = a8;
  n.x = a8 ? s.get() : x.get();
  n.ldx = H * WanDiT::HD;
  kern::wide_norm(n, st_main());
}

void WanDiT::self_attention(int l, const Block& B, Work& w, const Pass& p, const DBuf& o, kern::Layout fo, const QAct& qa, const GemmExtra& ex, const RowRun& mine) {
  const WanCond& c = p.places ? *p.places : *p.c;
  const int M = c.rows(), D = D_, H = H_, mpad = (M + 63) / 64 * 64;
  w.fit(w.q, (size_t)M * D * (attn8_ ? 1 : 2));
  w.fit(w.ss, (size_t)M * H * 2 * 4);
  if (attn8_) w.fit(w.sq, (size_t)M * H * 4);
  kern::AttnArgs at;
  at.q = w.q.as<bf16_t>(); at.q_ts = D; at.q_hs = HD;
  at.v_trans = true;
  at.a_ts = D; at.a_hs = HD; at.lenA = M; at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
  at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  if (attn8_) { at.qk8 = true; at.q8 = w.q.as<int8_t>(); at.sq = w.sq.as<float>(); at.kv_heads = H; }
  attn_out(at, o, D, HD, 0, fo);
  at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  const std::vector<RowRun> calls{{0, M, false}};
  RingTiles tiles;
  tiles.plan(at, calls, true);
  kern::QKVEpi qe;
  qe.H = H; qe.eps = kEps; qe.cs = c.cs.as<float>(); qe.rope_il = 1; qe.ss = w.ss.as<float>();
  qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>();
  if (attn8_) { qe.q8 = w.q.as<int8_t>(); qe.sq = w.sq.as<float>(); }
  else qe.q = w.q.as<bf16_t>();
  qe.ldq = D; qe.ldk = D; qe.vt_hs = at.a_vhs; qe.vt_ds = mpad;
  if (tiles.ring < 0) {
    w.fit(w.kt, (size_t)M * D * (attn8_ ? 1 : 2));
    if (w.vt.size() < (size_t)D * mpad * 2) w.vt = DBuf((size_t)D * mpad * 2);
    w.vt.zero();
    at.ka = w.kt.as<bf16_t>(); at.va = w.vt.as<bf16_t>(); at.kb = at.ka; at.vb = at.va;
    qe.vt = w.vt.as<bf16_t>();
    if (attn8_) {
      w.fit(w.sk, (size_t)M * H * 4);
      at.ka8 = w.kt.as<int8_t>(); at.ska = w.sk.as<float>(); at.kb8 = at.ka8; at.skb = at.ska;
      qe.k8 = w.kt.as<int8_t>(); qe.sk = w.sk.as<float>();
    } else {
      qe.k = w.kt.as<bf16_t>();
    }
  }
  tiles.route(qe, calls);
  // whole norms: q and k with their weights and rotation, then every row by its length
  linear_qkv_rows(B.qkv, qa, 0, M, qe, ex);
  if (tiles.ring < 0) {
    norm_rows(attn8_, w.ss.as<float>(), 2 * H, M, H, w.q, w.sq);
    norm_rows(attn8_, w.ss.as<float>() + H, 2 * H, M, H, w.kt, w.sk);
  } else {
    kern::WideNorm n;
    n.ss = w.ss.as<float>() + H; n.ldss = 2 * H; n.M = M; n.H = H; n.eps = kEps; n.q8 = attn8_;
    n.x = tiles.tiles; n.tiles = true; n.nt = qe.nt;
    kern::wide_norm(n, st_main());
    at.q_ss = w.ss.as<float>(); at.q_ldss = 2 * H; at.q_eps = kEps;  // (q's length: the ring takes it with q)
  }
  if (mine.n < M) {  // (queries of these rows alone, theirs the first rows of the output)
    const size_t r0 = mine.r0;
    at.Mq = mine.n;
    if (attn8_) at.q8 += r0 * D, at.sq += r0 * H;
    else at.q += r0 * D;
    if (at.q_ss) at.q_ss += r0 * at.q_ldss;
  }
  tiles.attend(at, 0);
}

kern::AttnArgs WanDiT::cross_args(int M, int n, const Work& w) const {
  const int D = D_;
  kern::AttnArgs at;
  at.q = w.q.as<bf16_t>(); at.q_ts = D; at.q_hs = HD;
  at.v_trans = true;
  at.a_vds = (n + 63) / 64 * 64;
  at.a_ts = D; at.a_hs = HD; at.lenA = n; at.a_vhs = (int64_t)HD * at.a_vds;
  at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  if (attn8_) { at.qk8 = true; at.q8 = w.q.as<int8_t>(); at.sq = w.sq.as<float>(); at.kv_heads = H_; }
  at.Mq = M; at.heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  return at;
}

void WanDiT::cross_attention(const Block& B, int l, Work& w, const WanCond& c, int M, const DBuf& o, kern::Layout fo, const QAct& qa, const GemmExtra& ex) {
  const int D = D_;
  kern::QKVEpi qe;
  qe.H = H_; qe.q_only = true; qe.eps = kEps; qe.qw = B.cqn.as<float>(); qe.ss = w.ss.as<float>(); qe.ldq = D;
  if (attn8_) { qe.q8 = w.q.as<int8_t>(); qe.sq = w.sq.as<float>(); }
  else qe.q = w.q.as<bf16_t>();
  linear_qkv_rows(B.cq, qa, 0, M, qe, ex);
  kern::AttnArgs at = cross_args(M, c.txt.n, w);
  attn_out(at, o, D, HD, 0, fo);
  if (c.txt.kv[l]) {
    const int var = rt::attention_ring_produced(at);
    if (var < 0) FAIL("Wan: the text's keys are tiles, but no ring kernel runs");
    at.q_ss = w.ss.as<float>(); at.q_ldss = H_; at.q_eps = kEps;
    if (!c.img) {
      kern::attention_ring2(at, c.txt.kv[l].kv(), {}, var, st_main());
      return;
    }
    at.lenB = c.img->n;
    kern::attention_pair(at, c.txt.kv[l].kv(), c.img->kv[l].kv(), var, st_main());
    return;
  }
  if (c.img && c.img->kv[l]) FAIL("Wan: the picture's keys are tiles, the text's are not");
  norm_rows(attn8_, w.ss.as<float>(), H_, M, H_, w.q, w.sq);
  auto plain = [&](kern::AttnArgs a, const WanKV& kv) {
    a.va = kv.vt[l].as<bf16_t>(); a.vb = a.va;
    a.ka = kv.k[l].as<bf16_t>(); a.kb = a.ka;
    if (attn8_) { a.ka8 = kv.k[l].as<int8_t>(); a.ska = kv.sk[l].as<float>(); a.kb8 = a.ka8; a.skb = a.ska; }
    rt::attention(a, st_main());
  };
  plain(at, c.txt);
  if (!c.img) return;
  const size_t n = (size_t)kern::lay_bytes(fo, M, (int64_t)D * 2);
  DBuf o2(n);
  kern::AttnArgs ai = cross_args(M, c.img->n, w);
  attn_out(ai, o2, D, HD, 0, fo);
  if (M % 64 && fo != kern::Layout::Rows) o2.zero();  // (the rows that fill the last tile)
  plain(ai, *c.img);
  kern::add_bf16(o.as<bf16_t>(), o2.as<bf16_t>(), o.as<bf16_t>(), n / 2, st_main());
}

// ---------------- conditioning ----------------
// 44 dims on the frame, 42 on the row, 42 on the column, float64 angles
DBuf WanDiT::rope(const std::vector<WanGrid>& grids) {
  const int ax[3] = {HD - 4 * (HD / 6), 2 * (HD / 6), 2 * (HD / 6)};
  size_t M = 0;
  for (auto& g : grids) M += g.rows();
  std::vector<float> cs(M * HD);
  float* o = cs.data();
  for (auto& g : grids) {
    const int n[3] = {g.f, g.h, g.w};
    const double from[3] = {g.t0, g.y0, g.x0};
    std::vector<float> tab[3];
    for (int a = 0; a < 3; a++)
      for (int p = 0; p < n[a]; p++)
        for (int i = 0; i < ax[a] / 2; i++) {
          const double f = pow(10000.0, (double)(2 * i) / ax[a]);
          if (g.half && a) {
            const double x = (from[a] + 2 * p) / f, y = (from[a] + 2 * p + 1) / f;
            tab[a].push_back((float)((cos(x) + cos(y)) / 2));
            tab[a].push_back((float)((sin(x) + sin(y)) / 2));
            continue;
          }
          const double v = (from[a] + p) / f;
          tab[a].push_back((float)cos(v));
          tab[a].push_back((float)sin(v));
        }
    for (int z = 0; z < g.f; z++)
      for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
          const int p[3] = {z, y, x};
          for (int a = 0; a < 3; a++) o = std::copy_n(tab[a].data() + (size_t)p[a] * ax[a], ax[a], o);
        }
  }
  return upload(cs, false);
}

// every block's K / V of L rows [L][D] (bf16), for passes of M rows
void WanDiT::make_kv(const std::vector<TextKV>& of, int M, const DBuf& rows, int L, WanKV& c) {
  const int D = D_, H = H_;
  c.n = L;
  c.k8 = attn8_;
  c.kv.clear(); c.k.clear(); c.sk.clear(); c.vt.clear();
  c.kv.resize(L_); c.k.resize(L_); c.sk.resize(L_); c.vt.resize(L_);
  Work wk;
  kern::AttnArgs at = cross_args(M, L, wk);
  const bool ring = rt::attention_ring_produced(at) >= 0;
  QAct qa;
  DBuf ss((size_t)L * H * 4), v((size_t)L * D * 2);
  kern::GemmOut go;
  go.mode = kern::OutMode::StoreBF16;
  for (int l = 0; l < L_; l++) {
    tstack_.acquire(l);
    const TextKV& T = of[l];
    quant_act(qa, rows.get(), D, L, D, kern::Pro::BF16, nullptr, 0.f, T.k, act_[l], T.k.lora_active());
    DBuf k((size_t)L * D * (attn8_ ? 1 : 2), false), sk, vt((size_t)D * at.a_vds * 2, false);
    vt.zero();
    kern::QKVEpi qe;
    qe.H = H; qe.q_only = true; qe.eps = kEps; qe.qw = T.kn.as<float>(); qe.ss = ss.as<float>(); qe.ldq = D;
    if (attn8_) {
      sk = DBuf((size_t)L * H * 4, false);
      qe.q8 = k.as<int8_t>(); qe.sq = sk.as<float>();
    } else {
      qe.q = k.as<bf16_t>();
    }
    linear_qkv_rows(T.k, qa, 0, L, qe, lora_extra(T.k, qa.xbp, qa.ldb, L, wk.ls));
    norm_rows(attn8_, ss.as<float>(), H, L, H, k, sk);
    quant_act(qa, rows.get(), D, L, D, kern::Pro::BF16, nullptr, 0.f, T.v, act_[l], T.v.lora_active());
    go.out = v.get(); go.ldo = D;
    linear_rows(T.v, qa, 0, L, go, lora_extra(T.v, qa.xbp, qa.ldb, L, wk.ls));
    kern::transpose_bf16(v.as<bf16_t>(), L, D, D, vt.as<bf16_t>(), at.a_vds, st_main());
    tstack_.release(l);
    if (ring) {
      at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>();
      if (attn8_) { at.ka8 = k.as<int8_t>(); at.ska = sk.as<float>(); }
      c.kv[l].alloc(L, H, attn8_);
      c.kv[l].fill(at, false);
      sync();  // (the plain copies go)
    } else {
      c.k[l] = std::move(k);
      c.sk[l] = std::move(sk);
      c.vt[l] = std::move(vt);
    }
  }
  sync();
}

void WanDiT::prepare_cond(const float* ctx, int L, const std::vector<WanGrid>& grids, std::shared_ptr<WanKV> img, WanCond& c) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1 || grids.empty() || grids[0].rows() < 1) FAIL("empty conditioning");
  if (!img != image_.empty() || (img && img->k8 != attn8_)) FAIL("%s %s", path_.c_str(), img ? "sees no picture" : "needs a picture's rows");
  const int D = D_;
  c.L = L;
  prepare_places(grids, c);
  c.img = std::move(img);
  // ---- the text at the model's width ----
  DBuf t0((size_t)L * td_ * 2), t1((size_t)L * D * 2), t2((size_t)L * D * 2);
  kern::f32_to_bf16(ctx, t0.as<bf16_t>(), (int64_t)L * td_, st_main());
  kern::GemmOut go;
  go.out = t1.get(); go.ldo = D; go.mode = kern::OutMode::StoreBF16; go.act = kern::Act::GeluTanh;
  small_fwd(x1_, t0.as<bf16_t>(), L, go);
  go.out = t2.get(); go.act = kern::Act::None;
  small_fwd(x2_, t1.as<bf16_t>(), L, go);
  make_kv(text_, c.M, t2, L, c.txt);
}

void WanDiT::prepare_places(const std::vector<WanGrid>& grids, WanCond& c) const {
  if (grids.empty() || grids[0].rows() < 1) FAIL("a pass without tokens");
  c.f = grids[0].f; c.h = grids[0].h; c.w = grids[0].w;
  c.M = 0;
  for (auto& g : grids) c.M += g.rows();
  c.cs = rope(grids);
}

DBuf WanDiT::see(const float* clip, int n) {
  const Eye& e = eye_;
  if (!e.a.N) FAIL("%s sees no picture", path_.c_str());
  const int K = e.a.K, D = D_;
  constexpr float eps = 1e-5f;  // (torch's own)
  DBuf x, y((size_t)n * K * 2), z((size_t)n * K * 2), f((size_t)n * D * 4), out((size_t)n * D * 2);
  if (!e.pos.empty()) {
    if ((size_t)n * K > e.pos.size()) FAIL("%s takes the rows of a first and a last frame", path_.c_str());
    x = upload(std::vector<float>(e.pos.begin(), e.pos.begin() + (size_t)n * K));
    kern::axpby(clip, 1.f, x.as<float>(), 1.f, (int64_t)n * K, st_main());
    clip = x.as<float>();
  }
  kern::layernorm(clip, false, K, n, K, e.n0[0].as<float>(), e.n0[1].as<float>(), eps, y.as<bf16_t>(), K, st_main());
  kern::GemmOut go;
  go.out = z.get(); go.ldo = K; go.mode = kern::OutMode::StoreBF16; go.act = kern::Act::GeluErf;
  small_fwd(e.a, y.as<bf16_t>(), n, go);
  go.out = f.get(); go.ldo = D; go.mode = kern::OutMode::StoreF32; go.act = kern::Act::None;
  small_fwd(e.b, z.as<bf16_t>(), n, go);
  kern::layernorm(f.as<float>(), false, D, n, D, e.n1[0].as<float>(), e.n1[1].as<float>(), eps, out.as<bf16_t>(), D, st_main());
  sync();
  return out;
}

std::shared_ptr<WanKV> WanDiT::image_kv(const DBuf& rows, int n) {
  if (image_.empty()) FAIL("%s sees no picture", path_.c_str());
  auto kv = std::make_shared<WanKV>();
  make_kv(image_, 4096, rows, n, *kv);  // (a video has more rows than the 64 that would make a difference)
  return kv;
}

// ---------------- one step ----------------
void WanDiT::forward(const Pass& p) {
  if (!loaded_) FAIL("DiT not loaded");
  const WanCond &c = *p.c, &at = p.places ? *p.places : c;
  if (c.txt.k8 != attn8_ || (int)c.txt.kv.size() != L_) FAIL("conditioning prepared for another model or attention type");
  if (mods_.size() > 64) mods_.clear();
  const int M = at.rows(), D = D_, F = F_, T0 = at.h * at.w * p.first_frames;
  std::vector<Seg> segs{{0, M, nullptr}};
  if (p.t_first >= 0.f && p.t_first != p.t && M > T0) segs = {{0, T0, &mod_for(p.t_first)}, {T0, M - T0, nullptr}};
  segs.back().m = &mod_for(p.t);
  DBuf xb((size_t)M * D * 4);
  float* x = xb.as<float>();
  // the rows the pass makes, between those that are the same in every step
  std::vector<RowRun> own;
  {
    int at = 0;
    for (auto& f : p.fixed) {
      if (f.at < at || f.at + f.n > M) FAIL("Wan: rows [%d, %d) of %d", f.at, f.at + f.n, M);
      if (f.at > at) own.push_back({at, f.at - at, false});
      HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)(x + (size_t)f.at * D), (hipDeviceptr_t)f.rows, (size_t)f.n * D * 4, st_main()));
      at = f.at + f.n;
    }
    if (at < M) own.push_back({at, M - at, false});
    const float* in = p.x;
    for (auto& r : own) {
      float* y = x + (size_t)r.r0 * D;
      embed(Video, in, r.n, y, false);
      if (p.plain_mask) kern::add_row_vec(y, D, r.n, D, embed_[Mask].b.as<float>(), st_main());
      in += (size_t)r.n * 4 * cin_;
    }
  }
  Work w;
  w.fit(w.o, act_in_bytes(M, D));
  w.fit(w.q, (size_t)M * D * (attn8_ ? 1 : 2));  // (the queries, their norms: a first self-attention that is taken over would leave them to nobody)
  w.fit(w.ss, (size_t)M * H_ * 2 * 4);
  if (attn8_) w.fit(w.sq, (size_t)M * H_ * 4);
  // the feed-forward in row chunks of 8192 at most: [rows, F] of a whole video is gigabytes. Even ones (27280 rows: 0.999 of a
  // short one at the end); smaller ones only cost (1408: 1.007), the hidden rows do not stay in the last-level cache
  const int fcn = (M + 8191) / 8192, FCH = std::min(M, ((M + fcn - 1) / fcn + 63) / 64 * 64);
  // of the last block only what the head reads is worked out: the pass's own rows as queries, over all of them
  const bool trim = own.size() == 1 && own[0].n < M && segs.size() == 1;
  const auto blocks = [&](int l0, int l1) {
   for (int l = l0; l < l1; l++) {
    stack_.acquire(l);
    const Block& B = blocks_[l];
    const RowRun mine = trim && l == L_ - 1 ? own[0] : RowRun{0, M, false};  // behind the self-attention
    auto vec = [&](const Seg& s, int k) { return s.m->blk.as<float>() + ((size_t)l * 6 + k) * D; };
    kern::GemmOut go;
    go.ldo = D;
    const int m = mine.n;
    float* y = x + (size_t)mine.r0 * D;
    std::vector<Seg> sets = segs;
    if (m < M) sets[0].n = m;
    GemmExtra ex;
    kern::Layout fo;
    // ---- self-attention ----
    const size_t xn = (size_t)M * D * 4;
    if (l == 0 && p.first && p.first->ready) {
      HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)x, (hipDeviceptr_t)p.first->x.get(), xn, st_main()));
    } else {
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(w.qa, x, D, M, D, s.r0, s.n, kern::Pro::LayerNormAB, vec(s, 1), vec(s, 0), kEps, B.qkv, act_[l], B.qkv.lora_active());
      }
      ex = lora_extra(B.qkv, w.qa.xbp, w.qa.ldb, M, w.ls);
      fo = act_in_layout(B.so, act_[l], WT::BF16, B.so.lora_active());
      self_attention(l, B, w, p, w.o, fo, w.qa, ex, mine);
      quant_act(w.qa, w.o.get(), D, m, D, kern::Pro::BF16, nullptr, 0.f, B.so, act_[l], B.so.lora_active(), fo);
      ex = lora_extra(B.so, w.qa.xbp, w.qa.ldb, m, w.ls);
      go.mode = kern::OutMode::ResidGateF32;
      go.out = y;
      std::vector<RowSet> so;
      for (auto& s : sets) so.push_back({&B.so, &w.qa, s.r0, s.n, vec(s, 2), nullptr, nullptr, &ex});
      linear_sets(std::move(so), go);
      if (l == 0 && p.first && m == M) {
        if (p.first->x.size() != xn) p.first->x = DBuf(xn);
        HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)p.first->x.get(), (hipDeviceptr_t)x, xn, st_main()));
        p.first->ready = true;
      }
    }
    // ---- cross-attention to the text (and the picture) ----
    {
      QuantBatch qb;
      quant_act_seg(w.qa, y, D, m, D, 0, m, kern::Pro::LayerNormAB, B.n3a.as<float>(), B.n3b.as<float>(), kEps, B.cq, act_[l], B.cq.lora_active());
    }
    fo = act_in_layout(B.co, act_[l], WT::BF16, B.co.lora_active());
    cross_attention(B, l, w, c, m, w.o, fo, w.qa, lora_extra(B.cq, w.qa.xbp, w.qa.ldb, m, w.ls));
    quant_act(w.qa, w.o.get(), D, m, D, kern::Pro::BF16, nullptr, 0.f, B.co, act_[l], B.co.lora_active(), fo);
    go.out = y; go.gate = nullptr; go.mode = kern::OutMode::AddF32;
    linear_rows(B.co, w.qa, 0, m, go, lora_extra(B.co, w.qa.xbp, w.qa.ldb, m, w.ls));
    // ---- feed-forward ----
    const kern::Layout fh = act_in_layout(B.down, act_[l], WT::BF16, B.down.lora_active(), &B.up);
    const int64_t hl = fh == kern::Layout::Rows ? act_ld(B.down, WT::BF16) : F;
    w.fit(w.h, act_in_bytes(FCH, hl));
    for (int c0 = 0; c0 < m; c0 += FCH) {
      const int cn = std::min(FCH, m - c0);
      auto each = [&](auto&& f) {  // the segments' rows in this chunk
        for (auto& s : sets) {
          const int a = std::max(s.r0, c0), b = std::min(s.r0 + s.n, c0 + cn);
          if (a < b) f(s, a - c0, b - a);
        }
      };
      {
        QuantBatch qb;
        each([&](const Seg& s, int r0, int n) {
          quant_act_seg(w.qa, y + (size_t)c0 * D, D, cn, D, r0, n, kern::Pro::LayerNormAB, vec(s, 4), vec(s, 3), kEps, B.up, act_[l], B.up.lora_active());
        });
      }
      kern::GemmOut gh;
      gh.out = w.h.get(); gh.ldo = hl; gh.mode = kern::OutMode::StoreBF16; gh.ol = fh; gh.act = kern::Act::GeluTanh;
      linear_rows(B.up, w.qa, 0, cn, gh, lora_extra(B.up, w.qa.xbp, w.qa.ldb, cn, w.ls));
      quant_act(w.qh, w.h.get(), hl, cn, F, kern::Pro::BF16, nullptr, 0.f, B.down, act_[l], B.down.lora_active(), fh);
      ex = lora_extra(B.down, w.qh.xbp, w.qh.ldb, cn, w.ls);
      go.mode = kern::OutMode::ResidGateF32;
      go.out = y + (size_t)c0 * D;
      std::vector<RowSet> dn;
      each([&](const Seg& s, int r0, int n) { dn.push_back({&B.down, &w.qh, r0, n, vec(s, 5), nullptr, nullptr, &ex}); });
      linear_sets(std::move(dn), go);
    }
    stack_.release(l);
   }
  };
  if (p.cache) {
    const RowRun r = own.size() == 1 ? own[0] : RowRun{0, M, false};
    run_cached(xb, D, L_, {{p.cache, p.cache_pass, 0, M, r.r0, r.n}}, [&](int l0, int l1, const std::vector<int>*) { blocks(l0, l1); });
  } else {
    blocks(0, L_);
  }
  // ---- head ----
  int most = 0;
  for (auto& r : own) most = std::max(most, r.n);
  DBuf xn((size_t)most * D * 2);
  float* out = p.v_out;
  for (auto& r : own) {
    for (auto& s : segs) {
      const int a = std::max(s.r0, r.r0), b = std::min(s.r0 + s.n, r.r0 + r.n);
      if (a >= b) continue;
      kern::QuantArgs qa;
      qa.x = x + (size_t)a * D; qa.ldx = D; qa.M = b - a; qa.K = D; qa.pro = kern::Pro::LayerNormAB; qa.vec = s.m->fa.as<float>();
      qa.vec2 = s.m->fb.as<float>(); qa.eps = kEps; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>() + (size_t)(a - r.r0) * D; qa.ldxo = D;
      kern::quant_rows(qa, st_main());
    }
    kern::GemmOut o;
    o.out = out; o.ldo = 4 * cout_; o.mode = kern::OutMode::StoreF32;
    small_fwd(head_, xn.as<bf16_t>(), r.n, o);
    out += (size_t)r.n * 4 * cout_;
  }
}

}  // namespace korat
