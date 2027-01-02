#include "models/ltx_dit.h"
#include "arch/wan.h"
#include "arch/wide_norm.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

namespace korat {

static constexpr float kEps = 1e-6f;

// ---------------- names ----------------
// (torchao's layout, unsloth's files: the rows under another name)
static const TInfo* rows_of(const SafeTensors& st, const std::string& linear) {
  const TInfo* t = st.find(linear + ".weight");
  return t ? t : st.find(linear + "._weight_qdata");
}
static std::string find_prefix(const SafeTensors& st, bool& diffusers) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "model."}) {
    if (!rows_of(st, std::string(p) + "transformer_blocks.0.audio_to_video_attn.to_q")) continue;
    for (int d = 0; d < 2; d++)
      if (st.has(std::string(p) + (d ? "audio_proj_in.weight" : "audio_patchify_proj.weight"))) {
        diffusers = d;
        return p;
      }
  }
  return "?";
}
bool LtxDiT::is_ltx(const SafeTensors& st) {
  bool d;
  return find_prefix(st, d) != "?";
}

static std::string diffusers_name(const std::string& o);
std::string LtxDiT::nm(const std::string& o) const { return pre_ + (diffusers_ ? diffusers_name(o) : o); }
static std::string diffusers_name(const std::string& o) {
  static const std::pair<const char*, const char*> kStart[] = {
      {"patchify_proj", "proj_in"}, {"audio_patchify_proj", "audio_proj_in"},
      {"av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"}, {"av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"},
      {"av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"}, {"av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"},
      {"audio_prompt_adaln_single", "audio_prompt_adaln"}, {"prompt_adaln_single", "prompt_adaln"},
      {"audio_adaln_single", "audio_time_embed"}, {"adaln_single", "time_embed"}};
  static const std::pair<const char*, const char*> kEnd[] = {
      {"scale_shift_table_a2v_ca_video", "video_a2v_cross_attn_scale_shift_table"}, {"scale_shift_table_a2v_ca_audio", "audio_a2v_cross_attn_scale_shift_table"},
      {".q_norm.weight", ".norm_q.weight"}, {".k_norm.weight", ".norm_k.weight"}};
  std::string n = o;
  for (auto& [a, b] : kStart)
    if (n.rfind(a, 0) == 0) { n = b + n.substr(strlen(a)); break; }
  for (auto& [a, b] : kEnd)
    if (n.size() >= strlen(a) && n.compare(n.size() - strlen(a), std::string::npos, a) == 0) { n = n.substr(0, n.size() - strlen(a)) + b; break; }
  return n;
}

// ---------------- LoRA ----------------
// whether a linear's weights stay in the 8 bits or fewer they are stored in (else they are 16 bits wide, or made anew at load)
static bool kept(const SafeTensors& st, const std::string& linear) {
  static const char* merge = getenv("KORAT_LORA_MERGE");  // 0: never into the weights (as models/lora_files.cpp)
  if (st.is_gguf() || (merge && !strcmp(merge, "0"))) return true;
  const TInfo* t = rows_of(st, linear);
  return t && t->dt != DT::BF16 && t->dt != DT::F16 && t->dt != DT::F32 && !weight_remade(st, linear);
}

void LtxDiT::read_loras(const SafeTensors& st) {
  changes_.clear();
  tails_.clear();
  tail_bytes_ = 0;
  tail_rank_ = 0;
  if (loras_.empty()) return;
  // every linear under the names files call it by: the original one, diffusers', both with kohya's underscores
  std::map<std::string, std::string> at;
  auto add = [&](const std::string& o) {
    const std::string n = nm(o);
    if (!rows_of(st, n)) return;
    for (std::string k : {o, diffusers_name(o)}) {
      at[k] = n;
      std::replace(k.begin(), k.end(), '.', '_');
      at[k] = n;
    }
  };
  for (const char* n : {"patchify_proj", "audio_patchify_proj", "proj_out", "audio_proj_out", "caption_projection.linear_1", "caption_projection.linear_2",
                        "audio_caption_projection.linear_1", "audio_caption_projection.linear_2"}) add(n);
  for (const char* n : {"adaln_single", "audio_adaln_single", "prompt_adaln_single", "audio_prompt_adaln_single", "av_ca_video_scale_shift_adaln_single",
                        "av_ca_audio_scale_shift_adaln_single", "av_ca_a2v_gate_adaln_single", "av_ca_v2a_gate_adaln_single"})
    for (const char* e : {".emb.timestep_embedder.linear_1", ".emb.timestep_embedder.linear_2", ".linear"}) add(std::string(n) + e);
  for (int i = 0; rows_of(st, nm(strf("transformer_blocks.%d.attn1.to_q", i))); i++) {
    const std::string b = strf("transformer_blocks.%d.", i);
    for (const char* a : {"attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn"})
      for (const char* l : {".to_q", ".to_k", ".to_v", ".to_out.0", ".to_gate_logits"}) add(b + a + l);
    for (const char* f : {"ff.net.0.proj", "ff.net.2", "audio_ff.net.0.proj", "audio_ff.net.2"}) add(b + f);
  }
  // what makes the sound: its own stream, and what that takes from the picture
  auto sounds = [](const std::string& n) { return (n.find("audio_") != std::string::npos && n.find("audio_to_video") == std::string::npos) || n.find("v2a_gate") != std::string::npos || n.find("audio_v2a") != std::string::npos; };
  std::map<std::string, std::vector<Tail>> pairs;
  for (const LoraSpec& spec : loras_) {
    auto from = std::make_shared<SafeTensors>(spec.path);
    std::vector<LoraChange> whole;
    std::vector<std::string> rest;
    int used = 0, skipped = 0;
    auto skip = [&](const std::string& what, const char* why) {
      if (skipped < 8) LOGW("lora %s: %s %s", spec.path.c_str(), what.c_str(), why);
      skipped++;
    };
    auto same = [](std::string k) { return k; };
    auto strength = [&](const std::string& n) {  // (a block's own share, too)
      const size_t b = n.find("transformer_blocks.");
      const float part = spec.strength != 0.f ? spec.at(b == std::string::npos ? -1 : atoi(n.c_str() + b + 19)) / spec.strength : 1.f;
      return (spec.sound && sounds(n) ? *spec.sound : spec.strength) * part;
    };
    std::vector<LoraPair> plain = lora_pairs(*from, same, &whole, &rest);
    const std::vector<LoraWide> wides = lora_wides(*from, same, plain, rest);  // (LoKr, LoHa, DoRA)
    for (const LoraPair& p : plain) {
      const auto it = at.find(p.module);
      if (p.a.empty() || p.b.empty() || it == at.end()) { skip(p.module, "not applied"); continue; }
      const std::vector<int64_t>&a = from->info(p.a).shape, &b = from->info(p.b).shape;
      const auto [N, K] = linear_nk(st, it->second);
      if (a.size() != 2 || b.size() != 2 || a[0] != b[1] || a[1] != K || b[0] != N) { skip(p.module, "is of another size"); continue; }
      used++;
      if (const float f = strength(it->second); f != 0.f) pairs[it->second].push_back({from, p.a, p.b, (int)a[0], f * p.alpha / a[0]});
    }
    for (const LoraWide& w : wides) {
      const auto it = at.find(w.module);
      if (it == at.end()) { skip(w.module, "not applied"); continue; }
      const auto [N, K] = linear_nk(st, it->second);
      if (w.a.kron && (w.a.kron->N1 * w.a.kron->N2 != N || w.a.kron->K1 * w.a.kron->K2 != K)) { skip(w.module, "is of another size"); continue; }
      used++;
      SafeTensors::Adapter a = w.a;
      a.from = from;
      const float f = strength(it->second);
      if (a.mag.empty()) a.scale *= f;
      else a.strength = f;
      if (f != 0.f) changes_.push_back({it->second, std::move(a)});
    }
    for (const LoraChange& w : whole) skip(w.key, "not applied");
    for (const std::string& k : rest)
      if (k.find("slot_embedding.") == std::string::npos) skip(k, "not applied");  // (MSR's: pipeline/engine_ltx_inputs.cpp)
    if (!used) FAIL("%s: nothing in it is of an LTX-2 transformer", spec.path.c_str());
    LOGI("LoRA %s (x%.2f%s): %d linears, %d skipped", spec.path.c_str(), spec.strength, spec.sound ? strf(", sound x%.2f", *spec.sound).c_str() : "", used, skipped);
  }
  for (auto& [linear, ts] : pairs) {
    int R = 0;
    for (const Tail& t : ts) R += t.r;
    const bool block = linear.find("transformer_blocks.") != std::string::npos;
    if (block && kept(st, linear) && (R <= kTail || st.is_gguf())) {
      const auto [N, K] = linear_nk(st, linear);
      if (block && (!sound_only_ || linear.find(".audio_attn") != std::string::npos || linear.find(".audio_ff") != std::string::npos)) tail_bytes_ += (size_t)(R + 15) / 16 * 16 * (N + K) * 2;
      tail_rank_ = std::max(tail_rank_, R);
      tails_[linear] = std::move(ts);
      continue;
    }
    for (const Tail& t : ts) {
      SafeTensors::Adapter a;
      a.from = t.from, a.a = t.a, a.b = t.b, a.scale = t.scale;
      changes_.push_back({linear, std::move(a)});
    }
  }
  if (!tails_.empty()) LOGI("LoRA: %zu linears with a tail (rank %d at most, %.2f GiB), %zu changed as they load", tails_.size(), tail_rank_, tail_bytes_ / 1073741824.0, changes_.size());
}

void LtxDiT::change(SafeTensors& st) const {
  for (auto& [linear, a] : changes_) st.change(linear, a);
}

void LtxDiT::attach(Linear& l, const std::vector<std::string>& names) const {
  l.loras.clear();
  int R = 0;
  for (auto& n : names)
    if (auto it = tails_.find(n); it != tails_.end())
      for (const Tail& t : it->second) R += t.r;
  if (!R) return;
  std::vector<float> A((size_t)R * l.K), B((size_t)l.N * R, 0.f);
  int r0 = 0, row = 0;
  for (auto& n : names) {
    const int N = names.size() == 1 ? l.N : l.N / (int)names.size();  // (stacked ones are of one size)
    if (auto it = tails_.find(n); it != tails_.end())
      for (const Tail& t : it->second) {
        const std::vector<float> a = t.from->to_f32(t.a), b = t.from->to_f32(t.b);
        if (a.size() != (size_t)t.r * l.K || b.size() != (size_t)N * t.r) FAIL("internal: a LoRA of another size on %s", n.c_str());
        std::copy(a.begin(), a.end(), A.begin() + (size_t)r0 * l.K);
        for (int i = 0; i < N; i++)
          for (int c = 0; c < t.r; c++) B[(size_t)(row + i) * R + r0 + c] = b[(size_t)i * t.r + c] * t.scale;
        r0 += t.r;
      }
    row += N;
  }
  l.loras.push_back(make_lora_part(A, B, R, l.N, l.K, {}, false));
}

std::vector<float> LtxDiT::changed(const SafeTensors& st, const std::string& linear) const {
  std::vector<float> w;
  if (const TInfo* q = st.find(linear + "._weight_qdata")) {
    w = st.to_f32(q->name);
    const std::vector<float> scale = st.to_f32(linear + "._weight_scale");
    if (scale.empty() || w.size() % scale.size()) FAIL("%s: %zu scales for %s", st.path().c_str(), scale.size(), linear.c_str());
    for (size_t i = 0, k = w.size() / scale.size(); i < w.size(); i++) w[i] *= scale[i / k];
  } else {
    w = st.to_f32(linear + ".weight");
  }
  const auto* all = st.adapters(linear);
  if (!all) return w;
  const auto [N, K] = linear_nk(st, linear);
  auto product = [&, N = N, K = K](const SafeTensors& f, const std::string& a, const std::string& b) {  // b a, [N, K]
    const std::vector<float> down = f.to_f32(a), up = f.to_f32(b);
    const size_t r = f.info(a).shape[0];
    std::vector<float> o((size_t)N * K, 0.f);
    for (size_t n = 0; n < (size_t)N; n++)
      for (size_t i = 0; i < r; i++) {
        const float u = up[n * r + i];
        for (size_t k = 0; k < (size_t)K; k++) o[n * K + k] += u * down[i * K + k];
      }
    return o;
  };
  for (auto& a : *all) {
    if (!a.mag.empty() || !a.diff.empty()) FAIL("%s: a LoRA that sets the length of %s (DoRA) is read on the blocks' linears alone", st.path().c_str(), linear.c_str());
    std::vector<float> d;
    if (a.kron) {
      const auto& q = *a.kron;
      std::vector<float> w2 = q.w2;
      if (q.rank) {
        w2.assign((size_t)q.N2 * q.K2, 0.f);
        for (int n = 0; n < q.N2; n++)
          for (int i = 0; i < q.rank; i++)
            for (int k = 0; k < q.K2; k++) w2[(size_t)n * q.K2 + k] += q.a2[(size_t)n * q.rank + i] * q.b2[(size_t)i * q.K2 + k];
      }
      d.resize(w.size());
      for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) d[(size_t)n * K + k] = q.w1[(size_t)(n / q.N2) * q.K1 + k / q.K2] * w2[(size_t)(n % q.N2) * q.K2 + k % q.K2];
    } else {
      d = product(*a.from, a.a, a.b);
      if (!a.a2.empty()) {
        const std::vector<float> e = product(*a.from, a.a2, a.b2);
        for (size_t i = 0; i < d.size(); i++) d[i] *= e[i];
      }
    }
    for (size_t i = 0; i < w.size(); i++) w[i] += a.scale * d[i];
  }
  return w;
}

// a linear outside the blocks: 16 bits wide. (A GGUF file's blocks are read by their own way, which knows no changes)
Linear LtxDiT::small(const SafeTensors& st, const std::string& linear) const {
  if (!st.has(linear + "._weight_qdata") && (!st.is_gguf() || !st.adapters(linear))) return load_linear(st, linear, WConv{WT::BF16});
  Linear l;
  std::tie(l.N, l.K) = linear_nk(st, linear);
  const std::vector<float> w = changed(st, linear);
  std::vector<uint16_t> b(w.size());
  for (size_t i = 0; i < w.size(); i++) b[i] = f2bf(w[i]);
  l.w = upload(b);
  if (st.has(linear + ".bias")) l.bias = load_vec_f32(st, linear + ".bias");
  return l;
}

// ---------------- load ----------------
// Whether the streamed blocks will not all fit in RAM: those that do not are read from the model file.
static bool short_of_ram(const std::vector<size_t>& blocks, const datapath::UnitStack::Fit& f) {
  size_t want = f.reserve, most = 0;
  for (size_t b : blocks) want += b, most = std::max(most, b);
  want += 2 * most;
  const auto& hm = datapath::HostMem::get();
  return want > f.free && want - f.free + hm.high() > hm.mem_available();
}

void LtxDiT::load(const std::string& path, const WConv& conv, size_t reserve, int rows, const std::vector<LoraSpec>& loras, bool sound_only) {
  if (loaded_ && path == path_ && conv == conv_ && active_loras(loras) == loras_ && sound_only == sound_only_) return;
  unload();
  sound_only_ = sound_only;
  GgTuneScope gg_scope;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *stp;
  pre_ = find_prefix(st, diffusers_);
  if (pre_ == "?") FAIL("%s does not look like an LTX-2 transformer", path.c_str());
  loras_ = active_loras(loras);
  read_loras(st);
  change(st);
  reserve += tail_bytes_ + (size_t)rows * tail_rank_ * 2;
  auto small = [&](const std::string& n) { return this->small(st, nm(n)); };
  auto host = [&](const std::string& n, size_t want) {
    std::vector<float> v = st.to_f32(nm(n));
    if (v.size() != want) FAIL("%s: unexpected size of %s", path.c_str(), nm(n).c_str());
    return v;
  };
  while (rows_of(st, nm(strf("transformer_blocks.%d.attn1.to_q", L_)))) L_++;
  std::tie(D_, cv_) = linear_nk(st, nm("patchify_proj"));
  std::tie(A_, ca_) = linear_nk(st, nm("audio_patchify_proj"));
  gated_ = rows_of(st, nm("transformer_blocks.0.attn1.to_gate_logits"));
  prompt_time_ = rows_of(st, nm("prompt_adaln_single.linear"));
  const bool text_mod = st.has(nm("transformer_blocks.0.prompt_scale_shift_table"));
  const int H = D_ / HD, HS = A_ / HA;
  if (D_ % (4 * HD) || A_ % (4 * HA) || L_ == 0 || linear_nk(st, nm("transformer_blocks.0.audio_to_video_attn.to_q")).first != A_ ||
      (gated_ && (linear_nk(st, nm("transformer_blocks.0.attn1.to_gate_logits")).first != H || H > 32 || HS > 32)))
    FAIL("%s: unexpected LTX-2 dimensions", path.c_str());
  {
    pw_ = upload(changed(st, nm("patchify_proj")), false);
    pb_ = load_vec_f32(st, nm("patchify_proj.bias"));
    aw_ = upload(changed(st, nm("audio_patchify_proj")), false);
    ab_ = load_vec_f32(st, nm("audio_patchify_proj.bias"));
  }
  head_v_ = small("proj_out");
  head_a_ = small("audio_proj_out");
  hv_ = host("scale_shift_table", (size_t)2 * D_);
  ha_ = host("audio_scale_shift_table", (size_t)2 * A_);
  if (st.has(nm("keyframes_abs_pos_embedding"))) {
    kf_ = host("keyframes_abs_pos_embedding", D_);
    if (std::all_of(kf_.begin(), kf_.end(), [](float v) { return v == 0.f; })) kf_.clear();
    else kfb_ = upload(kf_, false);
  }
  if (rows_of(st, nm("caption_projection.linear_1"))) {
    cap_v1_ = small("caption_projection.linear_1");
    cap_v2_ = small("caption_projection.linear_2");
    cap_a1_ = small("audio_caption_projection.linear_1");
    cap_a2_ = small("audio_caption_projection.linear_2");
    td_ = cap_v1_.K;
    ta_ = cap_a1_.K;
  } else {
    td_ = D_;
    ta_ = A_;
  }

  RowPlace qkv, dit;
  qkv.use = sched::WeightUse::DitQkv;
  auto pre = [&](int i) { return strf("transformer_blocks.%d.", i); };
  auto lins = [&](Block& B) {
    std::vector<Linear*> l;
    for (Stream* s : {&B.v, &B.a}) {
      if (!here(s == &B.a)) continue;
      for (Linear* x : {&s->self.q, &s->self.gate, &s->self.out, &s->text.q, &s->text.gate, &s->text.kv, &s->text.out, &s->cross.q, &s->cross.gate, &s->cross.kv,
                        &s->cross.out, &s->up, &s->down}) {
        if (!gated_ && (x == &s->self.gate || x == &s->text.gate || x == &s->cross.gate)) continue;
        if (sound_only_ && x >= &s->cross.q && x <= &s->cross.kv) continue;
        l.push_back(x);
      }
    }
    return l;
  };
  // (cross.kv of a stream: this stream's rows' keys, for the other's queries)
  auto specs = [&](int i) {
    std::vector<LinearSpec> v;
    for (int a = sound_only_; a < 2; a++) {
      const std::string p = nm(pre(i) + (a ? "audio_attn1." : "attn1.")), x = nm(pre(i) + (a ? "audio_attn2." : "attn2.")),
                        mine = nm(pre(i) + (a ? "video_to_audio_attn." : "audio_to_video_attn.")), theirs = nm(pre(i) + (a ? "audio_to_video_attn." : "video_to_audio_attn.")),
                        f = nm(pre(i) + (a ? "audio_ff.net." : "ff.net."));
      const bool fb = st.has(f + "0.proj.bias");
      auto g = [&](const std::string& q) { if (gated_) v.push_back({{q + "to_gate_logits"}, true, dit}); };
      v.push_back({{p + "to_q", p + "to_k", p + "to_v"}, true, qkv});
      g(p);
      v.push_back({{p + "to_out.0"}, true, dit});
      v.push_back({{x + "to_q"}, true, qkv});
      g(x);
      v.push_back({{x + "to_k", x + "to_v"}, true, qkv});
      v.push_back({{x + "to_out.0"}, true, dit});
      if (!sound_only_) {
        v.push_back({{mine + "to_q"}, true, qkv});
        g(mine);
        v.push_back({{theirs + "to_k", theirs + "to_v"}, true, qkv});
        v.push_back({{mine + "to_out.0"}, true, dit});
      }
      v.push_back({{f + "0.proj"}, fb, dit});
      v.push_back({{f + "2"}, fb, dit});
    }
    return v;
  };
  blocks_.resize(L_);

  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs(0)) + st.tail_bytes();
  fit.what = "LTX DiT";
  {
    std::vector<std::vector<std::vector<LinearSpec>>> sp(1);
    std::vector<std::vector<Linear*>> lb;
    for (int i = 0; i < L_; i++) {
      sp[0].push_back(specs(i));
      lb.push_back(lins(blocks_[i]));
    }
    std::vector<size_t> bb = block_bytes(st, pre_ + "transformer_blocks.", L_, conv);
    if (sound_only_)
      for (int i = 0; i < L_; i++) {
        bb[i] = 0;
        for (const LinearSpec& l : specs(i))
          for (const std::string& n : l.names)
            for (const char* e : {".weight", ".weight_scale", ".weight_s_rel", "._weight_qdata", "._weight_scale"})
              if (const TInfo* x = st.find(n + e))
                bb[i] += (x->dt == DT::BF16 || x->dt == DT::F16 || x->dt == DT::F32) && x->shape.size() == 2 ? (size_t)x->numel() * kern::dt_bits(conv.to_at(i)) / 8 : stored_gpu_bytes(st, n + e, *x);
      }
    size_t most = 0, stored = 0;
    for (size_t b : bb) most = std::max(most, b);
    for (auto& [n, t] : st.all())
      if (n.rfind(pre_ + pre(0), 0) == 0 && t.shape.size() == 2) stored += t.nbytes;
    bool direct = true;  // read as it is, into the slot
    for (const LinearSpec& l : specs(0)) direct &= placed_direct(st, l.names, conv, l.place);
    reread_ = direct ? 0 : 2 * most + (stored > most + most / 4 ? stored / 4 : 0);
    if (short_of_ram(bb, fit)) fit.margin = reread_;
    const BlockPlan placed = plan_blocks(st, sp, conv, {bb}, {1.0}, fit, rows);
    WConv laid = conv;
    if (!laid.act) laid.act = WT::BF16;  // (native_act)
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(sp[0]), std::move(lb), placed.pack[0]), placed.streamed[0], true);
  }
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      stack_.load(i);
      Block& B = blocks_[i];
      for (int a = sound_only_; a < 2; a++) {
        Stream& s = a ? B.a : B.v;
        const std::string p = pre(i) + (a ? "audio_attn1." : "attn1."), x = pre(i) + (a ? "audio_attn2." : "attn2."),
                          mine = pre(i) + (a ? "video_to_audio_attn." : "audio_to_video_attn."), theirs = pre(i) + (a ? "audio_to_video_attn." : "video_to_audio_attn.");
        s.self.qn = load_vec_f32(st, nm(p + "q_norm.weight"));
        s.self.kn = load_vec_f32(st, nm(p + "k_norm.weight"));
        s.text.qn = load_vec_f32(st, nm(x + "q_norm.weight"));
        s.text.kn = load_vec_f32(st, nm(x + "k_norm.weight"));
        if (!sound_only_) {
          s.cross.qn = load_vec_f32(st, nm(mine + "q_norm.weight"));
          s.cross.kn = load_vec_f32(st, nm(theirs + "k_norm.weight"));
        }
        const size_t W = a ? A_ : D_;
        std::vector<float>& T = a ? B.ta : B.tv;
        T.assign(R * W, 0.f);
        auto put = [&](const std::string& n, int from, int rows, int to) {
          const std::vector<float> v = st.to_f32(nm(pre(i) + n));
          if (v.size() < (size_t)(from + rows) * W) FAIL("%s: unexpected size of %s", path.c_str(), nm(pre(i) + n).c_str());
          std::copy_n(v.data() + from * W, rows * W, T.data() + to * W);
        };
        const char* sa = a ? "audio_" : "";
        put(std::string(sa) + "scale_shift_table", 0, text_mod ? 9 : 6, ShSelf);
        if (text_mod) put(std::string(sa) + "prompt_scale_shift_table", 0, 2, ShKV);
        else std::fill_n(T.data() + GText * W, W, 1.f);  // (plain residual)
        put(a ? "scale_shift_table_a2v_ca_audio" : "scale_shift_table_a2v_ca_video", 0, 5, ScA2V);
      }
    }
  }
  batch.wait();
  if (!tails_.empty())
    for (int i = 0; i < L_; i++) {
      const std::vector<LinearSpec> sp = specs(i);
      const std::vector<Linear*> l = lins(blocks_[i]);
      for (size_t k = 0; k < l.size(); k++) attach(*l[k], sp[k].names);
    }
  sync();
  device_trim();
  for (int i = 0; i < L_; i++)
    if (!stack_.streamed(i)) {
      stack_.here(i);
      std::vector<const Linear*> pr;
      for (Linear* l : lins(blocks_[i])) pr.push_back(l);
      gg_calibrate(*gg_scope.tune, pr, path);
      break;
    }
  stack_.finish();
  bytes_ = pw_.size() + aw_.size() + stack_.slot_bytes();
  for (auto* l : {&cap_v1_, &cap_v2_, &cap_a1_, &cap_a2_, &head_v_, &head_a_}) bytes_ += l->bytes();
  for (auto& B : blocks_) for (Linear* l : lins(B)) bytes_ += l->bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  LOGI("LTX DiT loaded from %s: %s, widths %d + %d, %d blocks%s%s%s, %.2f GiB on GPU, %d blocks streamed, %.0f ms", path.c_str(),
       kern::dt_name(blocks_[0].a.up.wt), D_, A_, L_, gated_ ? ", gates" : "", kf_.empty() ? "" : ", keyframe vector", sound_only_ ? ", the sound's half" : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), t.ms());
}

void LtxDiT::unload() {
  stack_.clear();
  blocks_.clear();
  for (auto* l : {&cap_v1_, &cap_v2_, &cap_a1_, &cap_a2_, &head_v_, &head_a_}) *l = Linear();
  for (auto* b : {&pw_, &pb_, &aw_, &ab_, &kfb_}) *b = DBuf();
  hv_.clear(); ha_.clear(); kf_.clear();
  temb_.clear();
  mods_.clear();
  loras_.clear();
  changes_.clear();
  tails_.clear();
  tail_bytes_ = 0;
  loaded_ = false;
  L_ = 0;
  path_.clear();
  bytes_ = 0;
}

std::string LtxDiT::mode_desc() const {
  if (blocks_.empty()) return "";
  const Linear& g = sound_only_ ? blocks_[0].a.up : blocks_[0].v.up;
  return strf("W %s%s / A %s / attn %s, %d of %d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              act_.ran(g.wt).c_str(), attn8_ ? "int8" : "bf16", streamed_blocks(), layers());
}

// ---------------- times ----------------
void LtxDiT::prepare_times(const std::vector<float>& ts) {
  if (!loaded_) FAIL("DiT not loaded");
  std::vector<float> todo;
  for (float t : ts)
    if (!temb_.count(t) && std::find(todo.begin(), todo.end(), t) == todo.end()) todo.push_back(t);
  if (todo.empty()) return;
  SafeTensors st(path_);
  change(st);
  struct Mlp { Linear a, b, c; };
  auto load = [&](const char* n) {
    const std::string p = nm(n);
    Mlp m;
    m.a = small(st, p + ".emb.timestep_embedder.linear_1");
    m.b = small(st, p + ".emb.timestep_embedder.linear_2");
    m.c = small(st, p + ".linear");
    return m;
  };
  struct Part { const char* n; bool audio; int from, rows; bool embed; };
  const int text_rows = prompt_time_ ? 2 : 0;
  const Part parts[] = {{"adaln_single", false, ShSelf, 0, true}, {"audio_adaln_single", true, ShSelf, 0, true},
                        {"prompt_adaln_single", false, ShKV, text_rows, false}, {"audio_prompt_adaln_single", true, ShKV, text_rows, false},
                        {"av_ca_video_scale_shift_adaln_single", false, ScA2V, 4, false}, {"av_ca_audio_scale_shift_adaln_single", true, ScA2V, 4, false},
                        {"av_ca_a2v_gate_adaln_single", false, GCross, 1, false}, {"av_ca_v2a_gate_adaln_single", true, GCross, 1, false}};
  std::map<float, Temb> made;  // (kept once they are whole: where the card has no room the job goes back and starts over. Half of them were kept before: zeros, or a crash)
  for (float t : todo) {
    Temb& e = made[t];
    e.v.assign((size_t)R * D_, 0.f);
    e.a.assign((size_t)R * A_, 0.f);
  }
  for (const Part& p : parts) {
    if (!p.rows && !p.embed) continue;
    if (sound_only_ && (!p.audio || p.from >= ScA2V)) continue;
    const Mlp m = load(p.n);
    const size_t W = p.audio ? A_ : D_;
    const int rows = p.embed ? m.c.N / (int)W : p.rows;
    if (m.c.N != (int)(rows * W) || (p.embed && rows != 6 && rows != 9)) FAIL("%s: unexpected %s", path_.c_str(), p.n);
    for (float t : todo) {
      const int half = m.a.K / 2;
      std::vector<float> s(m.a.K);
      for (int i = 0; i < half; i++) {
        const float w = expf(-logf(10000.f) * (float)i / (float)half) * t;
        s[i] = cosf(w);
        s[half + i] = sinf(w);
      }
      const std::vector<float> e = linear_vec(m.b, linear_vec(m.a, s, false), true), v = linear_vec(m.c, e, true);
      Temb& o = made[t];
      std::copy(v.begin(), v.end(), (p.audio ? o.a : o.v).begin() + p.from * W);
      if (p.embed) (p.audio ? o.ea : o.ev) = e;
    }
  }
  sync();
  temb_.merge(made);
}

const LtxDiT::Mod& LtxDiT::mod_for(float t) {
  auto it = mods_.find(t);
  if (it != mods_.end()) return it->second;
  if (!temb_.count(t)) prepare_times({t});
  const Temb& e = temb_.at(t);
  Mod m;
  static constexpr bool kOne[R] = {false, true, false, false, true, false, false, true, false, false, true, true, false, true, false, false};
  for (int a = sound_only_; a < 2; a++) {
    const size_t W = a ? A_ : D_;
    const std::vector<float>&g = a ? e.a : e.v, &h = a ? ha_ : hv_, &he = a ? e.ea : e.ev;
    std::vector<float> b(L_ * R * W);
    for (int l = 0; l < L_; l++) {
      const std::vector<float>& T = a ? blocks_[l].ta : blocks_[l].tv;
      for (int r = 0; r < R; r++) {
        const float one = kOne[r] ? 1.f : 0.f;
        float* o = b.data() + (l * (size_t)R + r) * W;
        const float *x = T.data() + r * W, *y = g.data() + r * W;
        for (size_t i = 0; i < W; i++) o[i] = one + (x[i] + y[i]);
      }
    }
    (a ? m.a : m.v) = upload(b, false);
    std::vector<float> f(2 * W);
    for (size_t i = 0; i < W; i++) {
      f[i] = 1.f + (h[W + i] + he[i]);
      f[W + i] = h[i] + he[i];
    }
    (a ? m.ha : m.hv) = upload(f, false);
  }
  return mods_[t] = std::move(m);
}

// ---------------- positions ----------------
// places[a]: the axes' values as a share of their largest, a row of the table each; row: the table's rows of every token
static void make_rope(int W, const std::vector<std::vector<float>>& places, const std::vector<uint32_t>& row, LtxRope& r) {
  const int na = (int)places.size(), pairs = W / 2, n = W / (2 * na), pad = pairs - na * n;
  std::vector<float> f(n);
  for (int i = 0; i < n; i++) {
    const double e = n > 1 ? (double)i / (n - 1) : 0.0;
    f[i] = (float)(pow(10000.0, e) * M_PI / 2.0);
  }
  size_t rows = 1;  // (the last one: zeros)
  for (auto& p : places) rows += p.size();
  std::vector<float> t(rows * W, 0.f);
  size_t k = 0;
  for (int a = 0; a < na; a++)
    for (float p : places[a]) {
      float* o = t.data() + k++ * W;
      if (a == 0)
        for (int i = 0; i < pad; i++) o[2 * i] = 1.f;
      const float x = p * 2.f - 1.f;
      for (int i = 0; i < n; i++) {
        const float g = x * f[i];
        o[2 * (pad + i * na + a)] = cosf(g);
        o[2 * (pad + i * na + a) + 1] = sinf(g);
      }
    }
  r.tab = upload(t, false);
  r.ax = upload(row, false);
}

// middles in seconds; the first latent frame is one picture frame, the first sound latent one hop of 10 ms
std::vector<float> LtxDiT::times(int f, float fps) {
  std::vector<float> t;
  for (int i = 0; i < f; i++) {
    const float a = std::max(0.f, (float)(i * 8 + 1 - 8)) / fps, b = std::max(0.f, (float)((i + 1) * 8 + 1 - 8)) / fps;
    t.push_back((a + b) / 2.f);
  }
  return t;
}
std::vector<float> LtxDiT::audio_times(int n) {
  std::vector<float> t;
  for (int i = 0; i < n; i++) {
    const float a = std::max(0.f, (float)(i * 4 + 1 - 4)) * 160.f / 16000.f, b = std::max(0.f, (float)((i + 1) * 4 + 1 - 4)) * 160.f / 16000.f;
    t.push_back((a + b) / 2.f);
  }
  return t;
}

// The rows of `n` tokens so that every time's lie side by side: as they come where that is so already (or takes two runs), else sorted by how far they are the
// sampler's, those with the keyframe vector last of a kind
static void runs_of(int n, const std::function<float(int)>& mask, const std::function<bool(int)>& key, std::vector<int>& order, std::vector<LtxGrid::Run>& runs, const std::vector<int>& kind = {}) {
  std::vector<float> m(n);
  std::vector<float> kinds;
  size_t natural = 0;
  for (int i = 0; i < n; i++) {
    m[i] = mask(i);
    if (!(m[i] >= 0.f && m[i] <= 1.f)) FAIL("LTX: a token is %g the sampler's (0 .. 1)", m[i]);
    natural += !i || m[i] != m[i - 1];
    if (std::find(kinds.begin(), kinds.end(), m[i]) == kinds.end() && kinds.size() <= 64) kinds.push_back(m[i]);
  }
  if (kinds.size() > 16)  // (soft masks: a time costs its own scales, shifts and launches)
    for (float& v : m) v = v == 0.f ? 0.f : std::max(1.f, rintf(v * 15.f)) / 15.f;
  order.clear();
  if (natural > 2 || !std::is_sorted(kind.begin(), kind.end())) {
    order.resize(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return !kind.empty() && kind[a] != kind[b] ? kind[a] < kind[b] : m[a] != m[b] ? m[a] < m[b] : key(a) < key(b); });
  }
  runs.clear();
  for (int r = 0; r < n; r++) {
    const float v = m[order.empty() ? r : order[r]];
    if (runs.empty() || runs.back().mask != v) runs.push_back({r, 0, v});
    runs.back().n++;
  }
}

void LtxDiT::prepare_grid(int f, int h, int w, int na, float fps, LtxGrid& g) const {
  if (f < 1 || h < 1 || w < 1 || na < 1 || !(fps > 0)) FAIL("empty video");
  LtxClip c;
  c.f = f; c.h = h; c.w = w; c.t = times(f, fps);
  LtxSound s;
  s.t = audio_times(na);
  prepare_grid({c}, {s}, g);
}

void LtxDiT::prepare_grid(const std::vector<LtxClip>& clips, const std::vector<LtxSound>& sounds, LtxGrid& g) const {
  if (!loaded_) FAIL("DiT not loaded");
  g = LtxGrid();
  struct Tok { uint32_t t, y, x; bool key; float mask; };
  std::vector<Tok> v;
  std::vector<std::vector<float>> p(3);  // the axes' places: a row of the table each
  std::vector<int> side;                 // (a kind of grid: its share of a side and where its places begin)
  auto place = [&](int a, float x) {     // (a number of places a job; equal ones once)
    for (size_t i = p[a].size(); i-- > 0;)
      if (p[a][i] == x) return (uint32_t)i;
    p[a].push_back(x);
    return (uint32_t)p[a].size() - 1;
  };
  for (size_t k = 0; k < clips.size(); k++) {
    const LtxClip& c = clips[k];
    if (c.f < 1 || c.h < 1 || c.w < 1 || c.space < 1 || c.t.size() != (size_t)c.f) FAIL("LTX: an empty clip");
    if (c.mask.size() != 1 && c.mask.size() != (size_t)c.f && c.mask.size() != (size_t)c.rows()) FAIL("LTX: %zu numbers for a clip of %d x %d x %d", c.mask.size(), c.f, c.h, c.w);
    std::vector<uint32_t> t, y, x;
    for (float q : c.t) t.push_back(place(0, q / 20.f));
    for (int i = 0; i < c.h; i++) y.push_back(place(1, ((float)((i * 32 + 16) * c.space) + c.y0) / 2048.f));
    for (int i = 0; i < c.w; i++) x.push_back(place(2, ((float)((i * 32 + 16) * c.space) + c.x0) / 2048.f));
    int i = 0;
    for (int z = 0; z < c.f; z++)
      for (int a = 0; a < c.h; a++)
        for (int b = 0; b < c.w; b++) v.push_back({t[z], y[a], x[b], c.key || (!k && !z), c.mask_at(i++)});
  }
  std::vector<float> st, sm;
  for (const LtxSound& s : sounds) {
    if (s.mask.size() != 1 && s.mask.size() != s.t.size()) FAIL("LTX: %zu numbers for %zu sound tokens", s.mask.size(), s.t.size());
    for (int i = 0; i < s.rows(); i++) st.push_back(s.t[i] / 20.f), sm.push_back(s.mask_at(i));
  }
  g.M = (int)v.size();
  g.N = (int)st.size();
  if (!g.M && !g.N) FAIL("empty video");
  if (sound_only_ && g.M) FAIL("internal: pictures for the sound's half of LTX");
  if (g.M) {

    std::vector<int> kind;
    std::vector<float> with;  // a token's part in what the video sees, log2
    std::vector<std::pair<size_t, float>> kinds{{0, 1.f}};
    size_t first = 1;
    while (first < clips.size() && !clips[first].dim()) first++;
    if (first < clips.size()) {
      for (size_t k = 0; k < clips.size(); k++) {
        const LtxClip& c = clips[k];
        const bool many = c.attention.size() != 1;
        if (many && c.attention.size() != (size_t)c.rows()) FAIL("LTX: %zu attention strengths for a clip of %d tokens", c.attention.size(), c.rows());
        const size_t group = !k ? 0 : k < first ? 1 : k - first + (first > 1 ? 2 : 1);
        for (int i = 0; i < c.rows(); i++) {
          const float s = k ? c.attention[many ? i : 0] : 1.f, q = many ? rintf(s * 15.f) / 15.f : s;  // (a strength costs the clip's rows a launch of their own)
          if (!(s >= 0.f && s <= 1.f)) FAIL("LTX: an attention strength of %g (0 .. 1)", s);
          const std::pair<size_t, float> me{group, q};
          const size_t at = std::find(kinds.begin(), kinds.end(), me) - kinds.begin();
          if (at == kinds.size()) kinds.push_back(me);
          kind.push_back((int)at);
          with.push_back(q > 0.f ? log2f(q) : kern::kNoKey);
        }
      }
    }
    runs_of(g.M, [&](int i) { return v[i].mask; }, [&](int i) { return v[i].key; }, g.order, g.runs, kind);
    if (!kind.empty()) {
      auto of = [&](int r) { return g.order.empty() ? r : g.order[r]; };
      for (int r = 0, e; r < g.M; r = e) {
        const int me = kind[of(r)];
        for (e = r; e < g.M && kind[of(e)] == me;) e++;
        std::vector<float> b(g.M);
        for (int j = 0; j < g.M; j++) {
          const int i = of(j), it = kind[i];
          b[j] = !me ? with[i] : !it ? with[of(r)] : kinds[it].first == kinds[me].first ? 0.f : kern::kNoKey;
        }
        LtxGrid::Look l{r, e - r, {}};
        for (int q8 = 0; q8 < 2; q8++) l.tab[q8] = upload(kern::attn_bias_table(b, q8));
        g.looks.push_back(std::move(l));
      }
    }
    const uint32_t f = (uint32_t)p[0].size(), h = (uint32_t)p[1].size();
    std::vector<uint32_t> r((size_t)g.M * 4), c((size_t)g.M * 4);
    for (int m = 0; m < g.M; m++) {
      const Tok& k = v[g.order.empty() ? m : g.order[m]];
      r[m * 4] = k.t; r[m * 4 + 1] = f + k.y; r[m * 4 + 2] = f + h + k.x; r[m * 4 + 3] = 0;
      c[m * 4] = k.t; c[m * 4 + 1] = c[m * 4 + 2] = f; c[m * 4 + 3] = 0;
      if (!k.key) continue;
      if (g.keys.empty() || g.keys.back().first + g.keys.back().second != m) g.keys.push_back({m, 0});
      g.keys.back().second++;
    }
    make_rope(D_, p, r, g.v);
    make_rope(A_, {p[0]}, c, g.cv);
  }
  if (!g.N) return;
  runs_of(g.N, [&](int i) { return sm[i]; }, [](int) { return false; }, g.a_order, g.a_runs);
  std::vector<uint32_t> q((size_t)g.N * 4, 0);
  for (int i = 0; i < g.N; i++) {
    q[i * 4] = g.a_order.empty() ? i : g.a_order[i]; q[i * 4 + 1] = q[i * 4 + 2] = g.N;
  }
  make_rope(A_, {st}, q, g.a);
  if (g.M) make_rope(A_, {st}, q, g.ca);
}

// ---------------- text ----------------
void LtxDiT::prepare_text(const float* video, const float* audio, int L, LtxText& t) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1) FAIL("empty text");
  t.L = L;
  auto side = [&](const float* x, int K, const Linear& l1, const Linear& l2, int W) {
    DBuf b = upload(std::vector<float>(x, x + (size_t)L * K)), r((size_t)L * K * 2, false);
    kern::f32_to_bf16(b.as<float>(), r.as<bf16_t>(), (int64_t)L * K, st_main());
    if (!l1.N) {
      sync();
      return r;
    }
    DBuf h((size_t)L * W * 2), o((size_t)L * W * 2, false);
    kern::GemmOut go;
    go.out = h.get(); go.ldo = W; go.mode = kern::OutMode::StoreBF16; go.act = kern::Act::GeluTanh;
    linear_any(l1, r.as<bf16_t>(), K, L, go);
    go.out = o.get(); go.act = kern::Act::None;
    linear_any(l2, h.as<bf16_t>(), W, L, go);
    sync();
    return o;
  };
  if (video) t.v = side(video, td_, cap_v1_, cap_v2_, D_);
  t.a = side(audio, ta_, cap_a1_, cap_a2_, A_);
}

// ---------------- blocks ----------------
struct LtxDiT::Keys {
  int n = 0, H = 0, hd = 0;
  bool q8 = false;
  int64_t vds = 0;
  KVTiles t;                 // hd 128, where the ring kernel runs
  DBuf k, sk, vt, ss;
};
struct LtxDiT::Query {        // a projection's queries, not yet divided by their length: codes with their scales or bf16, a head's sum of squares
  DBuf q, s, ss;
  int ldss = 0;
};
struct LtxDiT::Work {
  QAct qa, qb, qh, qg;
  Query q, qs;
  DBuf ss, p, o, h, g, tx, lx;
  Keys ks[2], kt[2], kc[2];                  // a stream's own keys, its text's, the ones it gives to the other
  void fit(DBuf& b, size_t n) { if (b.size() < n) b = DBuf(n); }
};

// q | k | v of M rows with what follows a projection (arch/ltx.h). q: where the queries go (null: none); keys: k and v (null: none), for Mq queries
void LtxDiT::project(const Linear& l, const QAct& qa, int M, int hd, int H, int Hk, const Attn& w, const LtxRope* r, Work& k, Query* q, Keys* keys, int Mq) {
  const bool a8 = attn8_ && hd == HD;
  kern::LtxEpi e;
  e.hd = hd; e.H = q ? H : 0; e.Hk = keys ? Hk : 0;
  const int W = H * hd, hs = e.H + e.Hk;
  DBuf& ss = q ? q->ss : k.ss;
  k.fit(ss, (size_t)M * hs * 4);
  e.ss = ss.as<float>();
  e.qw = w.qn.as<float>(); e.kw = w.kn.as<float>();
  if (r) { e.rope = r->tab.as<float>(); e.ax = r->ax.as<uint32_t>(); }
  if (q) {
    k.fit(q->q, (size_t)M * W * (a8 ? 1 : 2));
    q->ldss = hs;
    e.ldq = W;
    if (a8) {
      k.fit(q->s, (size_t)M * H * 4);
      e.q8 = q->q.as<int8_t>(); e.sq = q->s.as<float>();
    } else {
      e.q = q->q.as<bf16_t>();
    }
  }
  bool ring = false;
  if (keys) {
    kern::AttnArgs at;  // (what decides: the shapes alone)
    at.v_trans = true; at.d = hd; at.heads = Hk; at.heads_per_kv = 1; at.Mq = Mq; at.lenA = M; at.lenB = 0; at.qk8 = a8; at.kv_heads = Hk;
    ring = rt::attention_ring_produced(at) >= 0;
    Keys& y = *keys;
    const bool same = y.n == M && y.H == Hk && y.hd == hd && y.q8 == a8;
    y.n = M; y.H = Hk; y.hd = hd; y.q8 = a8; y.vds = (M + 63) / 64 * 64;
    e.k8 = a8;
    if (ring) {
      if (!same || !y.t) y.t.alloc(M, Hk, a8);
      e.tiles = y.t.t.as<uint8_t>();
      e.hs = kern::ring128_hs(M, a8);
    } else {
      y.t = KVTiles();
      k.fit(y.k, (size_t)M * W * (a8 ? 1 : 2));
      if (!same || !y.vt) {
        y.vt = DBuf((size_t)W * y.vds * 2);
        y.vt.zero();
      }
      if (a8) k.fit(y.sk, (size_t)M * Hk * 4);
      e.k = y.k.get(); e.ldk = W; e.sk = y.sk.as<float>();
      e.vt = y.vt.as<bf16_t>(); e.vt_hs = hd * y.vds; e.vt_ds = y.vds;
    }
  }
  linear_ltx(l, qa, M, e, k.p, lora_extra(l, qa.xbp, qa.ldb, M, k.lx));
  if (!keys) return;
  kern::WideNorm n;
  n.ss = ss.as<float>() + e.H; n.ldss = hs; n.M = M; n.H = Hk; n.hd = hd; n.eps = kEps; n.q8 = a8;
  n.x = a8 ? keys->sk.get() : keys->k.get(); n.ldx = W;
  if (ring) { n.x = e.tiles; n.tiles = true; n.nt = (M + kern::ring128_bk(a8) - 1) / kern::ring128_bk(a8); }
  kern::wide_norm(n, st_main());
}

// the attention, its output through the gates of w.g
void LtxDiT::attend(int hd, int H, int M, const Query& q, const Keys& y, Work& k, const DBuf& o, kern::Layout fo, const std::vector<LtxGrid::Look>* looks) {
  const int W = H * hd;
  kern::AttnArgs at;
  at.q = q.q.as<bf16_t>(); at.q_ts = W; at.q_hs = hd;
  at.v_trans = true;
  at.ka = y.k.as<bf16_t>(); at.va = y.vt.as<bf16_t>(); at.kb = at.ka; at.vb = at.va;
  at.a_ts = W; at.a_hs = hd; at.lenA = y.n; at.a_vhs = hd * y.vds; at.a_vds = y.vds;
  at.b_ts = W; at.b_hs = hd; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  if (y.q8) {
    at.qk8 = true; at.q8 = q.q.as<int8_t>(); at.sq = q.s.as<float>(); at.kv_heads = H;
    at.ka8 = y.k.as<int8_t>(); at.ska = y.sk.as<float>(); at.kb8 = at.ka8; at.skb = at.ska;
  }
  attn_out(at, o, W, hd, 0, fo);
  at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = hd; at.scale = 1.f / sqrtf((float)hd);
  // the ring kernels take the queries' norm with their load and the gates with their store
  const int ring = y.t ? rt::attention_ring_produced(at) : hd == HA ? sched::dit_attn_ring(at, sched::dit_attn_cfg(at)) : -1;
  if (y.t && ring < 0) FAIL("LTX: keys as tiles, but no ring kernel runs");
  if (looks && !looks->empty()) {  // (each kind of rows by itself; the norm and the gates as passes where the kernels do not take them)
    if (hd != HD) FAIL("internal: attention strengths on heads of %d", hd);
    kern::WideNorm n;
    n.ss = q.ss.as<float>(); n.ldss = q.ldss; n.M = M; n.H = H; n.hd = hd; n.eps = kEps; n.q8 = y.q8;
    n.x = y.q8 ? q.s.get() : q.q.get(); n.ldx = W;
    if (ring < 0) kern::wide_norm(n, st_main());
    for (const LtxGrid::Look& l : *looks) {
      kern::AttnArgs a = at;
      if (y.q8) a.q8 += (size_t)l.r0 * W, a.sq += (size_t)l.r0 * H;
      else a.q += (size_t)l.r0 * W;
      attn_out(a, o, W, hd, l.r0, fo);
      a.Mq = l.n;
      a.btab = l.tab[y.q8].as<float>();
      if (ring >= 0) {
        a.q_ss = q.ss.as<float>() + (size_t)l.r0 * q.ldss; a.q_ldss = q.ldss; a.q_eps = kEps;
        kern::attention_frames(a, y.t.kv(), {}, {1, 1, 0}, sched::ring128_plan(l.n > 512 ? kern::RING128_TWO : kern::RING128_ONE), st_main());
      } else {
        kern::attention(a, y.q8 ? 2 : 1, st_main());
      }
    }
    if (gated_) gates(o.as<bf16_t>(), W, fo, M, H, hd, k);
    return;
  }
  if (ring >= 0) {
    at.q_ss = q.ss.as<float>(); at.q_ldss = q.ldss; at.q_eps = kEps;
    if (gated_) { at.hgate = k.g.as<bf16_t>(); at.hg_ts = H; }
    if (y.t) kern::attention_ring2(at, y.t.kv(), {}, ring, st_main());
    else kern::attention_ring(at, nullptr, ring, st_main());
    return;
  }
  kern::WideNorm n;
  n.ss = q.ss.as<float>(); n.ldss = q.ldss; n.M = M; n.H = H; n.hd = hd; n.eps = kEps; n.q8 = y.q8;
  n.x = y.q8 ? q.s.get() : q.q.get(); n.ldx = W;
  kern::wide_norm(n, st_main());
  if (gated_ && device::nvidia()) {  // (its attention has the gates itself, or a pass behind it: src/nv/attn.cpp)
    at.hgate = k.g.as<bf16_t>(); at.hg_ts = H;
    rt::attention(at, st_main());
    return;
  }
  rt::attention(at, st_main());
  if (gated_) gates(o.as<bf16_t>(), W, fo, M, H, hd, k);
}

void LtxDiT::gates(bf16_t* o, int64_t ldo, kern::Layout fo, int M, int H, int hd, Work& k) {
  kern::HeadGate g;
  g.o = o; g.ldo = ldo; g.ol = fo; g.g = k.g.as<bf16_t>(); g.ldg = H; g.M = M; g.H = H; g.hd = hd;
  kern::head_gate(g, st_main());
}

// Whether the gates read the rows that are made for the projection beside them. Not where one of the two is turned (ConvRot) or stored narrower and the other is not: most
// quantised files leave the gates in bf16
bool LtxDiT::shares(const Linear& g, const Linear& beside, WT act) const { return !gated_ || (g.group == beside.group && act_for(g.wt, act) == act_for(beside.wt, act)); }

// same: the rows as `beside` takes them, kept in bf16 too where the gates do not share them
void LtxDiT::gate(const Linear& g, const Linear& beside, const QAct& same, int M, int H, Work& k, WT act) {
  if (!gated_) return;
  if (!shares(g, beside, act) && same.ldb < 0) FAIL("internal: the gates' rows lie in fragments");
  if (!shares(g, beside, act)) quant_act(k.qg, same.xbp, same.ldb, M, g.K, kern::Pro::BF16, nullptr, 0.f, g, act, !tails_.empty());
  const QAct& qa = shares(g, beside, act) ? same : k.qg;
  k.fit(k.g, (size_t)M * H * 2);
  kern::GemmOut go;
  go.out = k.g.get(); go.ldo = H; go.mode = kern::OutMode::StoreBF16;
  linear_rows(g, qa, 0, M, go, lora_extra(g, qa.xbp, qa.ldb, M, k.lx));
}

// ---------------- one step ----------------
void LtxDiT::forward(const float* xin, const float* ain, float t, const LtxGrid& g, const std::vector<Pass>& passes, bool still_v, bool still_a, StepCache* cache) {
  if (!loaded_) FAIL("DiT not loaded");
  const int M = g.M, N = g.N, D = D_, A = A_, H = D / HD, S = A / HA;
  if ((M <= 0 && N <= 0) || passes.empty()) FAIL("nothing to do");
  if (M && sound_only_) FAIL("internal: pictures for the sound's half of LTX");
  if (mods_.size() > 4) mods_.clear();
  // the rows' own times, and the stream's: the prompt's scales and shifts and the gates of what the other stream gets from it
  auto segs = [&](const std::vector<LtxGrid::Run>& runs, bool still) {
    std::vector<Seg> v;
    for (const LtxGrid::Run& r : runs) v.push_back({r.r0, r.n, &mod_for(still ? 0.f : r.mask == 1.f ? t : r.mask * t)});
    return v;
  };
  const std::vector<Seg> vs = segs(g.runs, still_v), as = segs(g.a_runs, still_a);
  const Mod &now = mod_for(still_v && M ? 0.f : t), &snd = still_a ? mod_for(0.f) : still_v && M ? mod_for(t) : now;
  const std::vector<Seg> whole{{0, M, &now}};
  const std::vector<Seg>& cs = gated_ && !cross_own_ ? whole : vs;  // (2.0: the attentions between the streams go by the token's time)
  const std::vector<Seg> gvs{{0, M, &snd}}, gas{{0, N, &now}};      // their gates by the other stream's
  const std::vector<Seg>& gv = &snd != &now || cross_own_ ? gvs : cs;

  const size_t P = passes.size();
  std::vector<DBuf> xs(P), ys(P);
  for (size_t p = 0; p < P; p++) {
    if (M) {
      xs[p] = DBuf((size_t)M * D * 4);
      kern::gemm_f32(xin, cv_, pw_.as<float>(), cv_, pb_.as<float>(), xs[p].as<float>(), D, M, D, cv_, false, st_main());
      if (kfb_)
        for (auto& [r0, n] : g.keys) kern::add_row_vec(xs[p].as<float>() + (size_t)r0 * D, D, n, D, kfb_.as<float>(), st_main());
    }
    if (N) {
      ys[p] = DBuf((size_t)N * A * 4);
      kern::gemm_f32(ain, ca_, aw_.as<float>(), ca_, ab_.as<float>(), ys[p].as<float>(), A, N, A, ca_, false, st_main());
    }
  }
  Work w;
  const bool kb = !tails_.empty();  // (their products read the rows in bf16)
  w.fit(w.o, std::max(act_in_bytes(M, D), act_in_bytes(N, A)));

  std::vector<int> all(P);
  for (size_t p = 0; p < P; p++) all[p] = (int)p;
  auto run = [&](int l0, int l1, const std::vector<int>* some) { for (int l = l0; l < l1; l++) {
    stack_.acquire(l);
    const Block& B = blocks_[l];
    const WT act = act_[l];
    for (const int p : some ? *some : all) {
      const Pass& ps = passes[p];
      float *x = xs[p].as<float>(), *y = ys[p].as<float>();
      auto vec = [&](bool a, const Seg& s, int k) { return (a ? s.m->a.as<float>() + ((size_t)l * R + k) * A : s.m->v.as<float>() + ((size_t)l * R + k) * D); };
      // rows of a stream, normed and scaled, as the activations of a linear
      auto rows = [&](QAct& qa, bool a, const std::vector<Seg>& segs, int sc, int sh, const Linear& lin, const Linear* gates = nullptr) {
        const bool kb = !tails_.empty() || (gates && !shares(*gates, lin, act));
        const int m = a ? N : M, W = a ? A : D;
        QuantBatch qb;
        for (auto& s : segs) quant_act_seg(qa, a ? y : x, W, m, W, s.r0, s.n, kern::Pro::RMSNormAB, vec(a, s, sc), vec(a, s, sh), kEps, lin, act, kb);
      };
      // an attention's output through its last projection, onto the stream
      auto leave = [&](bool a, const Linear& out, const DBuf& o, int hd, int heads, kern::Layout fo, const std::vector<Seg>& segs, int gv) {
        const int m = a ? N : M, W = a ? A : D, K = hd * heads;
        quant_act(w.qa, o.get(), K, m, K, kern::Pro::BF16, nullptr, 0.f, out, act, kb, fo);
        const GemmExtra ex = lora_extra(out, w.qa.xbp, w.qa.ldb, m, w.lx);
        kern::GemmOut go;
        go.ldo = W; go.mode = kern::OutMode::ResidGateF32; go.out = a ? y : x;
        std::vector<RowSet> so;
        for (auto& s : segs) so.push_back({&out, &w.qa, s.r0, s.n, vec(a, s, gv), nullptr, nullptr, &ex});
        linear_sets(std::move(so), go);
      };
      for (int a = 0; a < 2; a++) {
        const Stream& s = a ? B.a : B.v;
        const int m = a ? N : M, W = a ? A : D, hd = a ? HA : HD, heads = a ? S : H;
        if (!m) continue;
        const std::vector<Seg>& segs = a ? as : vs;
        // ---- self-attention ----
        rows(w.qa, a, segs, ScSelf, ShSelf, s.self.q, &s.self.gate);
        const bool values = (a ? ps.stg_a : ps.stg) >> l & 1;  // its values in place of the attention, without the heads' gates (ltx-core since 1.6; diffusers: with them)
        if (!values) gate(s.self.gate, s.self.q, w.qa, m, heads, w, act);
        if (values) {
          w.fit(w.p, (size_t)m * 3 * W * 2);
          kern::GemmOut go;
          go.out = w.p.get(); go.ldo = 3 * W; go.mode = kern::OutMode::StoreBF16;
          linear_rows(s.self.q, w.qa, 0, m, go, lora_extra(s.self.q, w.qa.xbp, w.qa.ldb, m, w.lx));
          bf16_t* v = w.p.as<bf16_t>() + 2 * W;
          quant_act(w.qb, v, 3 * W, m, W, kern::Pro::BF16, nullptr, 0.f, s.self.out, act, kb);
          const GemmExtra ex = lora_extra(s.self.out, w.qb.xbp, w.qb.ldb, m, w.lx);
          go.out = a ? y : x; go.ldo = W; go.mode = kern::OutMode::ResidGateF32;
          std::vector<RowSet> so;
          for (auto& sg : segs) so.push_back({&s.self.out, &w.qb, sg.r0, sg.n, vec(a, sg, GSelf), nullptr, nullptr, &ex});
          linear_sets(std::move(so), go);
        } else {
          project(s.self.q, w.qa, m, hd, heads, heads, s.self, a ? &g.a : &g.v, w, &w.q, &w.ks[a], m);
          const kern::Layout fo = act_in_layout(s.self.out, act, WT::BF16, kb);
          attend(hd, heads, m, w.q, w.ks[a], w, w.o, fo, a ? nullptr : &g.looks);
          leave(a, s.self.out, w.o, hd, heads, fo, segs, GSelf);
        }
        // ---- cross-attention to the text ----
        {
          const int L = ps.text->L;
          const bf16_t* tx = (a ? ps.text->a : ps.text->v).as<bf16_t>();
          if (gated_) {
            w.fit(w.tx, (size_t)L * W * 2);
            const Seg ts{0, L, a ? &snd : &now};
            kern::row_affine(tx, W, L, W, vec(a, ts, ScKV), vec(a, ts, ShKV), w.tx.as<bf16_t>(), W, st_main());
            tx = w.tx.as<bf16_t>();
          }
          quant_act(w.qa, tx, W, L, W, kern::Pro::BF16, nullptr, 0.f, s.text.kv, act, kb);
          project(s.text.kv, w.qa, L, hd, heads, heads, s.text, nullptr, w, nullptr, &w.kt[a], m);
          rows(w.qa, a, segs, ScText, ShText, s.text.q, &s.text.gate);
          gate(s.text.gate, s.text.q, w.qa, m, heads, w, act);
          project(s.text.q, w.qa, m, hd, heads, 0, s.text, nullptr, w, &w.q, nullptr, m);
          const kern::Layout fo = act_in_layout(s.text.out, act, WT::BF16, kb);
          attend(hd, heads, m, w.q, w.kt[a], w, w.o, fo);
          leave(a, s.text.out, w.o, hd, heads, fo, segs, GText);
        }
      }
      // ---- between the streams, both from the rows as they are now ----
      if (ps.cross && M && N) {
        rows(w.qa, false, cs, ScV2A, ShV2A, B.v.cross.kv);
        project(B.v.cross.kv, w.qa, M, HA, S, S, B.v.cross, &g.cv, w, nullptr, &w.kc[0], N);     // the picture's keys
        rows(w.qa, true, as, ScA2V, ShA2V, B.a.cross.kv);
        project(B.a.cross.kv, w.qa, N, HA, S, S, B.a.cross, &g.ca, w, nullptr, &w.kc[1], M);     // the sound's
        rows(w.qb, true, as, ScV2A, ShV2A, B.a.cross.q, &B.a.cross.gate);
        project(B.a.cross.q, w.qb, N, HA, S, 0, B.a.cross, &g.ca, w, &w.qs, nullptr, N);      // (its gates below: w.g is in use till then)
        rows(w.qa, false, cs, ScA2V, ShA2V, B.v.cross.q, &B.v.cross.gate);
        gate(B.v.cross.gate, B.v.cross.q, w.qa, M, S, w, act);
        project(B.v.cross.q, w.qa, M, HA, S, 0, B.v.cross, &g.cv, w, &w.q, nullptr, M);
        kern::Layout fo = act_in_layout(B.v.cross.out, act, WT::BF16, kb);
        attend(HA, S, M, w.q, w.kc[1], w, w.o, fo);
        leave(false, B.v.cross.out, w.o, HA, S, fo, gv, GCross);
        gate(B.a.cross.gate, B.a.cross.q, w.qb, N, S, w, act);
        fo = act_in_layout(B.a.cross.out, act, WT::BF16, kb);
        attend(HA, S, N, w.qs, w.kc[0], w, w.o, fo);
        leave(true, B.a.cross.out, w.o, HA, S, fo, gas, GCross);
      }
      // ---- feed-forward ----
      for (int a = 0; a < 2; a++) {
        const Stream& s = a ? B.a : B.v;
        const int m = a ? N : M, W = a ? A : D, F = s.up.N;
        if (!m) continue;
        const std::vector<Seg>& segs = a ? as : vs;
        float* z = a ? y : x;
        const int fcn = (m + 8191) / 8192, FCH = std::min(m, ((m + fcn - 1) / fcn + 63) / 64 * 64);  // (chunks as in WanDiT::forward)
        const kern::Layout fh = act_in_layout(s.down, act, WT::BF16, kb, &s.up);
        const int64_t hl = fh == kern::Layout::Rows ? act_ld(s.down, WT::BF16) : F;
        w.fit(w.h, act_in_bytes(FCH, hl));
        for (int c0 = 0; c0 < m; c0 += FCH) {
          const int cn = std::min(FCH, m - c0);
          auto each = [&](auto&& f) {
            for (auto& sg : segs) {
              const int lo = std::max(sg.r0, c0), hi = std::min(sg.r0 + sg.n, c0 + cn);
              if (lo < hi) f(sg, lo - c0, hi - lo);
            }
          };
          {
            QuantBatch qb;
            each([&](const Seg& sg, int r0, int n) {
              quant_act_seg(w.qa, z + (size_t)c0 * W, W, cn, W, r0, n, kern::Pro::RMSNormAB, vec(a, sg, ScFF), vec(a, sg, ShFF), kEps, s.up, act, kb);
            });
          }
          kern::GemmOut gh;
          gh.out = w.h.get(); gh.ldo = hl; gh.mode = kern::OutMode::StoreBF16; gh.ol = fh; gh.act = kern::Act::GeluTanh;
          linear_rows(s.up, w.qa, 0, cn, gh, lora_extra(s.up, w.qa.xbp, w.qa.ldb, cn, w.lx));
          quant_act(w.qh, w.h.get(), hl, cn, F, kern::Pro::BF16, nullptr, 0.f, s.down, act, kb, fh);
          const GemmExtra ex = lora_extra(s.down, w.qh.xbp, w.qh.ldb, cn, w.lx);
          kern::GemmOut go;
          go.ldo = W; go.mode = kern::OutMode::ResidGateF32; go.out = z + (size_t)c0 * W;
          std::vector<RowSet> dn;
          each([&](const Seg& sg, int r0, int n) { dn.push_back({&s.down, &w.qh, r0, n, vec(a, sg, GFF), nullptr, nullptr, &ex}); });
          linear_sets(std::move(dn), go);
        }
      }
    }
    stack_.release(l);
  } };
  // the step cache measures the picture's rows (the sound's where there is no picture) of every pass, which decide together, and keeps what the skipped blocks add
  // to both streams
  std::vector<CacheRows> cr(P);
  for (size_t p = 0; p < P; p++) {
    CacheRows& r = cr[p];
    r.c = cache; r.pass = (int)p;
    r.x = (M ? xs[p] : ys[p]).as<float>();
    r.n = r.T = M ? M : N;
    if (M && N) r.y = ys[p].as<float>(), r.ny = N, r.Dy = A;
  }
  DBuf none;
  run_cached(none, M ? D : A, L_, cr, run);
  // ---- heads ----
  for (size_t p = 0; p < P; p++)
    for (int a = 0; a < 2; a++) {
      const int m = a ? N : M, W = a ? A : D;
      if (!m || !(a ? passes[p].a : passes[p].v)) continue;
      DBuf xn((size_t)m * W * 2);
      for (auto& s : a ? as : vs) {
        const float* f = (a ? s.m->ha : s.m->hv).as<float>();
        kern::QuantArgs qa;
        qa.x = (a ? ys[p] : xs[p]).as<float>() + (size_t)s.r0 * W; qa.ldx = W; qa.M = s.n; qa.K = W; qa.pro = kern::Pro::LayerNormAB;
        qa.vec = f; qa.vec2 = f + W; qa.eps = kEps; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>() + (size_t)s.r0 * W; qa.ldxo = W;
        kern::quant_rows(qa, st_main());
      }
      const Linear& hd = a ? head_a_ : head_v_;
      kern::GemmOut o;
      o.out = a ? passes[p].a : passes[p].v; o.ldo = hd.N; o.mode = kern::OutMode::StoreF32;
      linear_any(hd, xn.as<bf16_t>(), W, m, o);
    }
}

}  // namespace korat
