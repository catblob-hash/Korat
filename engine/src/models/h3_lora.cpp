#include "models/h3_lora.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include "core/parallel.h"

namespace korat {

namespace {
constexpr int D = 5376, HD = 128, INNER = 56 * HD;
// a linear of the network under the names files call it by
struct Known { std::string name; H3Loras::Rows rows; int block, lin; };  // block -1: not a block's, -2: one that this model lacks

// full: the file's blocks have the numbers of the full model
std::map<std::string, Known> known(const H3Loras::Net& net, bool full) {
  using R = H3Loras::Rows;
  std::map<std::string, Known> at;
  auto add = [&](std::string k, const Known& t) {
    at.emplace(k, t);
    std::replace(k.begin(), k.end(), '.', '_');  // kohya's
    at.emplace(k, t);
  };
  auto unit = [&](const std::string& own, const std::string& hf, int block) {
    add(own + "attn.qkv_proj", {own + "attn.qkv_proj", R::Same, block, H3Loras::Qkv});
    const std::pair<const char*, R> parts[] = {{"attn.to_q", R::Q}, {"attn.to_k", R::K}, {"attn.to_v", R::V}};
    for (auto& [n, r] : parts) add(hf + n, {own + "attn.qkv_proj", r, block, H3Loras::Qkv}), add(own + "attn." + (n + 8) + "_proj", {own + "attn.qkv_proj", r, block, H3Loras::Qkv});  // (attn.q_proj: WanGP's)
    for (const std::string& n : {own + "attn.out_proj", hf + "attn.to_out.0", hf + "attn.to_out"}) add(n, {own + "attn.out_proj", R::Same, block, H3Loras::Out});
    add(own + "mlp.fc1", {own + "mlp.fc1", R::Same, block, H3Loras::Fc1});
    add(hf + "ff.net.0.proj", {own + "mlp.fc1", R::ValueGate, block, H3Loras::Fc1});
    for (const std::string& n : {own + "mlp.fc2", hf + "ff.net.2"}) add(n, {own + "mlp.fc2", R::Same, block, H3Loras::Fc2});
  };
  auto numbered = [&](int in_file, int l) {  // the block's own name, its names in the file
    const std::string own = strf("blocks.%d.", l), a = strf("blocks.%d.", in_file), hf = strf("transformer_blocks.%d.", in_file);
    if (in_file == l) {
      unit(own, hf, l);
    } else {
      std::map<std::string, Known> as;
      std::swap(as, at);
      unit(a, hf, l);
      for (auto& [k, t] : at) {
        if (t.name.rfind(a, 0) == 0) t.name = own + t.name.substr(a.size());
        as.emplace(k, t);
      }
      std::swap(as, at);
    }
    for (const std::string& n : {a, hf}) add(n + "adaln_proj.linear", {own + "adaln_proj.linear", R::Same, l < 0 ? -2 : -1, 0});
  };
  if (full) {
    for (int k = 0, l = 0; l < net.layers || k < net.layers + (int)net.dropped.size(); k++)
      if (std::find(net.dropped.begin(), net.dropped.end(), k) != net.dropped.end()) numbered(k, -2);
      else numbered(k, l++);
  } else {
    for (int l = 0; l < net.layers; l++) numbered(l, l);
  }
  for (int i = 0; i < net.refiners; i++) unit(strf("token_refiner.blocks.%d.", i), strf("token_refiner.refiner_blocks.%d.", i), -1);
  const std::pair<const char*, const char*> rest[] = {
      {"condition_proj", "context_embedder"}, {"final_layer.adaln_proj.linear", "norm_out.linear"}, {"final_layer.video_out", "proj_out"}, {"final_layer.audio_out", "audio_proj_out"},
      {"video_patch_proj", "proj_in"}, {"audio_patch_proj", "audio_proj_in"}, {"time_embedder.proj_in", "time_embedder.linear_1"}, {"time_embedder.proj_out", "time_embedder.linear_2"}};
  for (auto& [own, hf] : rest)
    for (const char* n : {own, hf}) add(n, {own, R::Same, -1, 0});
  return at;
}

bool ends(const std::string& s, const char* e) { return s.size() >= strlen(e) && s.compare(s.size() - strlen(e), std::string::npos, e) == 0; }

// whether a weight stays in the 8 bits or fewer it is stored in (else it is 16 bits wide, or made anew at load)
bool kept(const SafeTensors& st, const std::string& linear) {
  static const char* merge = getenv("KORAT_LORA_MERGE");  // 0: never into the weights (as models/lora_files.cpp)
  if (merge && !strcmp(merge, "0")) return true;
  const TInfo* t = st.find(linear + ".weight");
  if (!t) return st.has(linear + "._weight_qdata") || st.is_gguf();  // (torchao's)
  if (t->dt == DT::BF16 || t->dt == DT::F16 || t->dt == DT::F32) return false;
  return !weight_remade(st, linear);
}
}  // namespace

int H3Loras::at(Rows rows, int s, int F) {
  switch (rows) {
    case Rows::Q: return s < INNER ? s : -1;
    case Rows::K: return s >= INNER && s < 2 * INNER ? s - INNER : -1;
    case Rows::V: return s >= 2 * INNER ? s - 2 * INNER : -1;
    case Rows::ValueGate: return s < F ? s + F : s - F;
    case Rows::Heads: return s % INNER / HD * 3 * HD + s / INNER * HD + s % HD;
    default: return s;
  }
}

void H3Loras::open(const std::vector<LoraSpec>& loras, const Net& net) {
  *this = H3Loras();
  specs_ = active_loras(loras);
  ffn_ = net.ffn;
  interleaved_ = net.interleaved;
  beside_ = net.st->is_gguf() || net.split;
  for (const LoraSpec& s : specs_) read(s, net);
  for (auto& [k, pieces] : tails_) {
    int r = 0;
    for (const Piece& p : pieces) r += (p.r + 15) / 16 * 16;
    // (a fused projection's columns by thirds where the file has one LoRA for each of them: no more than this)
    tail_bytes_ += (size_t)r * (k.second == Qkv ? D + 3 * INNER : k.second == Out ? INNER + D : k.second == Fc1 ? D + 2 * ffn_ : ffn_ + D) * 2;
    tail_rank_ = std::max(tail_rank_, r);
  }
}

void H3Loras::read(const LoraSpec& spec, const Net& net) {
  auto st = std::make_shared<SafeTensors>(spec.path);
  files_.push_back(st);
  const auto last = std::filesystem::u8path(spec.path).filename().u8string();
  const std::string file(last.begin(), last.end());
  bool full = false;  // (its blocks go on behind this model's)
  if (!net.dropped.empty())
    for (auto& kv : st->all())
      for (const char* n : {"blocks.", "blocks_"})
        if (const size_t i = kv.first.find(n); i != std::string::npos) full |= atoi(kv.first.c_str() + i + 7) >= net.layers;
  const std::map<std::string, Known> names = known(net, full);
  auto same = [](std::string k) { return k; };
  std::vector<LoraChange> whole;
  std::vector<std::string> rest, no_place;
  std::vector<LoraPair> pairs = lora_pairs(*st, same, &whole, &rest);
  for (size_t i = 0; i < rest.size(); i++)  // (LMS Sharp's changes of the pruned files' time modulation, whose input is the curve: curve_B curve_A)
    if (const size_t e = rest[i].find(".curve_A.weight"); e != std::string::npos) {
      LoraPair p;
      p.module = rest[i].substr(0, e);
      if (p.module.rfind("transformer.", 0) == 0) p.module = p.module.substr(12);
      p.a = rest[i], p.b = rest[i].substr(0, e) + ".curve_B.weight";
      auto b = std::find(rest.begin(), rest.end(), p.b);
      if (b == rest.end()) continue;
      p.alpha = (float)st->info(p.a).shape[0];
      pairs.push_back(p);
      rest.erase(b);
      rest.erase(std::find(rest.begin(), rest.end(), p.a));
      i = (size_t)-1;
    }
  const std::vector<LoraWide> wides = lora_wides(*st, same, pairs, rest);
  int used = 0;
  const auto& md = st->metadata();
  if (auto it = md.find("hyperflow_sigmas"); it != md.end() && schedule_.empty()) schedule_ = nlohmann::json::parse(it->second).get<std::vector<float>>();

  // ---- heads of a grid's intervals (alibaba-pai's Acc: the diffusers names; fbjr's copy of it for ComfyUI: h3_pdd.bank.*)
  auto take = [&](const std::string& k) {
    auto it = std::find(rest.begin(), rest.end(), k);
    if (it == rest.end()) return false;
    rest.erase(it);
    return true;
  };
  auto bank = [&](const std::string& w, const std::string& b, int N, std::vector<float>& ow, std::vector<float>& ob) {
    if (!st->has(w) || !st->has(b)) return;
    const std::vector<int64_t> s = st->info(w).shape;
    if (s.size() != 3 || s[1] != N || s[2] != D || st->info(b).numel() != s[0] * N) return;
    if (bank_.n && bank_.n != (int)s[0]) FAIL("LoRA %s: %d output heads beside another file's %d", file.c_str(), (int)s[0], bank_.n);
    if (!ow.empty()) FAIL("LoRA %s: a second LoRA with output heads of its own", file.c_str());
    bank_.n = (int)s[0];
    bank_.strength = spec.strength;
    ow = st->to_f32(w), ob = st->to_f32(b);
    take(w), take(b);
    used++;
  };
  for (const char* p : {"", "transformer.", "diffusion_model."}) {
    bank(p + std::string("proj_out.weight"), p + std::string("proj_out.bias"), 96, bank_.vw, bank_.vb);
    bank(p + std::string("audio_proj_out.weight"), p + std::string("audio_proj_out.bias"), 32, bank_.aw, bank_.ab);
  }
  bank("h3_pdd.bank.video.weight", "h3_pdd.bank.video.bias", 96, bank_.vw, bank_.vb);
  bank("h3_pdd.bank.audio.weight", "h3_pdd.bank.audio.bias", 32, bank_.aw, bank_.ab);
  if (bank_.n && net.heads > 1) FAIL("LoRA %s brings output heads for the video model; this one has %d of its own", file.c_str(), net.heads);
  if (bank_.n && bank_.vw.empty()) FAIL("LoRA %s: output heads for the sound alone", file.c_str());
  if (!bank_.aw.empty() && !net.audio) FAIL("LoRA %s is for the audio-video model", file.c_str());
  if (st->has("h3_pdd.adaln_table")) {
    // its AdaLN is a change of a pruned file's: of this one's, if the curves are the same
    if (!net.curve || st->to_f32("h3_pdd.adaln_table") != net.table) FAIL("LoRA %s is for another pruned file of the model (its time curve is not this one's)", file.c_str());
    for (const char* k : {"h3_pdd.adaln_table", "h3_pdd.backbone_probe", "h3_pdd.backbone_probe_scale", "h3_pdd.backbone_probe_base", "h3_pdd.backbone_probe_base_scale", "h3_pdd.base_video_out"}) take(k);
  }

  // ---- low-rank pairs and LoKr
  std::vector<std::string> time_form;  // AdaLN changes in the other form than the file's
  auto place = [&](const std::string& module, Piece p, int N, int K) {
    auto it = names.find(module);
    if (it == names.end()) { no_place.push_back(module); return; }
    const Known& t = it->second;
    if (t.block == -2) { used++; return; }
    const std::string own = net.prefix + t.name;
    const bool pair = t.block >= 0 && net.pairs.count({t.block, t.lin});
    if (p.wide && pair) FAIL("LoRA %s is a LoKr, LoHa or DoRA (%s): that layer is a product of two in this model file, only plain LoRAs go onto it", file.c_str(), module.c_str());
    if (p.wide && beside_) FAIL("LoRA %s is a LoKr, LoHa or DoRA (%s): it does not go onto a %s model file, take ComfyUI's or MiniMax's own", file.c_str(), module.c_str(), net.split ? "diffusers" : "GGUF");
    p.from = st;
    p.rows = t.rows;
    // (trained on the makers' code: their row order)
    if (t.rows == Rows::Same && ends(t.name, "attn.qkv_proj") && p.b.rfind(module + ".lora_B.default", 0) == 0) p.rows = Rows::Heads;
    if (!net.audio && t.name.find("audio") != std::string::npos) FAIL("LoRA %s is for the audio-video model (%s)", file.c_str(), module.c_str());
    // the size it has to be of
    int n = 0, k = 0;
    const bool ada = ends(t.name, "adaln_proj.linear"), head = ends(t.name, "_out") && t.name[0] == 'f';
    if (t.name.rfind("time_embedder.", 0) == 0) {
      if (net.curve) FAIL("LoRA %s changes the time embedder (%s), which a pruned model file does not have: take the LoRA's version for pruned files, or the full model", file.c_str(), module.c_str());
      n = (int)net.st->info(own + ".weight").shape[0], k = (int)net.st->info(own + ".weight").shape[1];
    } else if (head) {
      n = t.name == "final_layer.audio_out" ? 32 : 96, k = D;
    } else if (pair) {
      n = t.lin == Qkv ? 3 * INNER : t.lin == Fc1 ? 2 * net.ffn : D, k = t.lin == Out ? INNER : t.lin == Fc2 ? net.ffn : D;
    } else if (net.split && (ends(t.name, "attn.qkv_proj") || ends(t.name, "mlp.fc1"))) {
      n = t.lin == Qkv && !ends(t.name, "fc1") ? 3 * INNER : 2 * net.ffn, k = D;
    } else {
      std::tie(n, k) = linear_nk(*net.st, own);
    }
    if (p.rows == Rows::Q || p.rows == Rows::K || p.rows == Rows::V) n = INNER;
    if (ada && N == n && K != k) { time_form.push_back(module); return; }
    if (K != k || (N != n && !(head && N == n * net.heads))) FAIL("LoRA %s: %s is %d x %d where the model has %d x %d: it is for another model", file.c_str(), module.c_str(), N, K, n, k);
    used++;
    if (p.hops) {
      if (hops_ && hops_ != p.hops) FAIL("LoRA %s has LoRAs of their own for %d steps, another file for %d", file.c_str(), p.hops, hops_);
      hops_ = p.hops;
      if (ada || head || t.name.find("patch_proj") != std::string::npos || t.name.rfind("time_embedder.", 0) == 0) FAIL("LoRA %s: %s changes from step to step", file.c_str(), module.c_str());
    }
    if (t.block >= 0 && !spec.blocks.empty()) {  // (a strength of its own a block)
      const float part = spec.at(t.block) / spec.strength;
      if (part == 0.f) return;
      if (p.wide) {
        auto a = std::make_shared<SafeTensors::Adapter>(*p.wide);
        (a->mag.empty() ? a->scale : a->strength) *= part;
        p.wide = a;
      }
      p.scale *= part;
    }
    if (pair) {
      if (p.hops) FAIL("LoRA %s changes from step to step: it does not go onto a model file with layers that are products of two", file.c_str());
      paired_[{t.block, t.lin}].push_back(std::move(p));
    } else if (t.block >= 0) {
      if (!p.wide && (beside_ || p.hops || kept(*net.st, own))) tails_[{t.block, t.lin}].push_back(std::move(p));
      else merged_[own].push_back(std::move(p));
    } else if (ada && !net.curve && !p.wide) {
      ada_[t.name].push_back(std::move(p));
    } else if (head || t.name.find("patch_proj") != std::string::npos || t.name.rfind("time_embedder.", 0) == 0 || (ada && net.curve)) {
      host_[t.name + ".weight"].push_back(std::move(p));
    } else {
      small_[own].push_back(std::move(p));
    }
  };
  for (const LoraPair& p : pairs) {
    if (p.a.empty() || p.b.empty()) FAIL("LoRA %s: %s has only one of its two matrices", file.c_str(), p.module.c_str());
    std::vector<int64_t> a = st->info(p.a).shape, b = st->info(p.b).shape;
    Piece x;
    if (a.size() == 3 && b.size() == 3 && a[0] == b[0]) {
      x.hops = (int)a[0];
      a.erase(a.begin()), b.erase(b.begin());
    }
    if (a.size() != 2 || b.size() != 2 || a[0] != b[1]) FAIL("LoRA %s: %s is no low-rank pair", file.c_str(), p.module.c_str());
    x.a = p.a, x.b = p.b;
    x.r = (int)a[0];
    // (a file that says no alpha has it at the rank, which of one LoRA a step is the second number of the shape)
    x.scale = spec.strength * (x.hops && p.alpha == (float)x.hops && !st->has(p.a.substr(0, p.a.find(".lora_")) + ".alpha") ? 1.f : p.alpha / x.r);
    if (std::string m = p.module; m.rfind("endpoint_time_embedder.", 0) == 0) {  // HyperFlow's second time embedder: the model's own with these changes
      if (net.curve) FAIL("LoRA %s adds a second time embedder, which a pruned model file has no first one for: take the LoRA's version for pruned files, or the full model", file.c_str());
      m = m.substr(23);
      m = m == "linear_1" ? "proj_in" : m == "linear_2" ? "proj_out" : m;
      if (m != "proj_in" && m != "proj_out") { no_place.push_back(p.module); continue; }
      const std::string own = net.prefix + "time_embedder." + m + ".weight";
      if (net.st->info(own).shape[0] != b[0] || net.st->info(own).shape[1] != a[1]) FAIL("LoRA %s: %s does not fit the time embedder", file.c_str(), p.module.c_str());
      auto g = md.find("hyperflow_gate");
      if (g == md.end()) FAIL("LoRA %s has a second time embedder and does not say how much of it counts", file.c_str());
      endpoint_ = {true, spec.strength * (float)atof(g->second.c_str())};
      x.scale /= spec.strength;  // (a part of it: the gate's)
      x.from = st;
      endpoint_of_[m].push_back(std::move(x));
      used++;
      continue;
    }
    place(p.module, std::move(x), (int)b[0], (int)a[1]);
  }
  for (const LoraWide& w : wides) {
    auto a = std::make_shared<SafeTensors::Adapter>(w.a);
    a->from = st;
    int N = 0, K = 0;
    if (a->kron) N = a->kron->N1 * a->kron->N2, K = a->kron->K1 * a->kron->K2;
    else if (!a->diff.empty()) N = (int)st->info(a->diff).shape[0], K = (int)st->info(a->diff).shape[1];
    else N = (int)st->info(a->b).shape[0], K = (int)st->info(a->a).shape[1];
    if (a->mag.empty()) a->scale *= spec.strength;
    else a->strength = spec.strength;
    Piece x;
    x.wide = a;
    place(w.module, std::move(x), N, K);
  }
  if (!time_form.empty())
    FAIL("LoRA %s changes the time modulation (%zu layers, %s ..) of %s model file, this one is %s: take the LoRA's version for %s files, or the other model file", file.c_str(), time_form.size(),
         time_form[0].c_str(), net.curve ? "the full" : "a pruned", net.curve ? "a pruned one" : "the full one", net.curve ? "pruned" : "full");

  // ---- changes of whole tensors
  for (const LoraChange& w : whole) {
    std::string m = w.module;
    if (m.rfind("h3_pdd.adaln_baked.", 0) == 0) m = m.substr(19) + ".adaln_proj.linear";
    auto it = names.find(m);
    std::string t = it != names.end() ? it->second.name : m;
    if (t.rfind("transformer_blocks.", 0) == 0) t = t.substr(12);
    const std::string full = t + (w.bias ? ".bias" : ".weight");
    const bool norm = !w.bias && (t.find("norm") != std::string::npos);
    const bool ada = ends(t, "adaln_proj.linear"), small = t.rfind("final_layer.", 0) == 0 || t.find("patch_proj") != std::string::npos;
    if (it != names.end() && !w.bias && !norm && !ada && !small && it->second.lin >= 0) {  // a linear's whole change
      auto a = std::make_shared<SafeTensors::Adapter>();
      a->from = st, a->diff = w.key, a->scale = spec.strength;
      Piece x;
      x.wide = a;
      place(w.module, std::move(x), (int)st->info(w.key).shape[0], (int)(st->info(w.key).numel() / st->info(w.key).shape[0]));
      continue;
    }
    if (!(norm || ada || small) || (it != names.end() && it->second.rows != Rows::Same) || !net.st->has(net.prefix + full)) { no_place.push_back(w.key); continue; }
    if (ada && !w.bias && !net.curve) FAIL("LoRA %s: %s is a change of a pruned model file, this one is the full one", file.c_str(), w.key.c_str());
    const int64_t have = net.st->info(net.prefix + full).numel(), n = st->info(w.key).numel();
    if (n != have && !(ends(t, "_out") && n * net.heads == have)) FAIL("LoRA %s: %s has %lld values, the model %lld", file.c_str(), w.key.c_str(), (long long)n, (long long)have);
    whole_[full].push_back({st, {w.key, spec.strength}});
    used++;
  }
  for (const std::string& k : rest) no_place.push_back(k);
  if (!no_place.empty()) {
    std::string some;
    for (size_t i = 0; i < std::min<size_t>(no_place.size(), 3); i++) some += (i ? ", " : "") + no_place[i];
    if (!used) FAIL("%s is no LoRA of MiniMax H3 (%s ..)", file.c_str(), some.c_str());
    FAIL("LoRA %s changes %zu things that MiniMax H3 does not have or that do not run here: %s%s", file.c_str(), no_place.size(), some.c_str(), no_place.size() > 3 ? " .." : "");
  }
  if (!used) FAIL("%s: no LoRA in it", file.c_str());
  if (bank_.n && !bank_.per_step) {
    if (md.count("pdd_block_size")) bank_.per_step = atoi(md.at("pdd_block_size").c_str());
  }
  LOGI("LoRA %s (x%.2f): %d changes", file.c_str(), spec.strength, used);
}

static std::shared_ptr<const std::vector<int>> row_map(H3Loras::Rows rows, int N, int F, bool interleaved) {
  if (rows == H3Loras::Rows::Same && !interleaved) return nullptr;
  auto m = std::make_shared<std::vector<int>>(N);
  for (int n = 0; n < N; n++) {
    const int s = interleaved ? n / HD % 3 * INNER + n / (3 * HD) * HD + n % HD : n;  // the stacked row that lies here
    (*m)[n] = H3Loras::at(rows, s, F);
  }
  return m;
}

void H3Loras::change(SafeTensors& st) const {
  for (auto* set : {&merged_, &small_})
    for (auto& [linear, pieces] : *set) {
      if (beside_) continue;  // (small_tail)
      const bool qkv = ends(linear, "attn.qkv_proj");
      const int N = linear_nk(st, linear).first;
      for (const Piece& p : pieces) {
        SafeTensors::Adapter a;
        if (p.wide) a = *p.wide;
        else if (p.hops) continue;  // (small_tail)
        else a.from = p.from, a.a = p.a, a.b = p.b, a.scale = p.scale;
        a.rows = row_map(p.rows, N, ffn_, interleaved_ && qkv);
        st.change(linear, std::move(a));
      }
    }
}

bool H3Loras::tail(int l, Lin what, Linear& lin, const std::vector<int>& rows) const {
  lin.loras.clear();
  auto it = tails_.find({l, (int)what});
  if (it == tails_.end()) return false;
  attach(it->second, lin, rows);
  return true;
}
bool H3Loras::small_tail(const std::string& linear, Linear& lin, const std::vector<int>& rows) const {
  auto it = small_.find(linear);
  if (it == small_.end()) return false;
  std::vector<Piece> v;
  for (const Piece& p : it->second)
    if (beside_ || p.hops) v.push_back(p);
  if (v.empty()) return false;
  attach(v, lin, rows);
  return true;
}

std::pair<std::vector<float>, std::vector<float>> H3Loras::factors(const Piece& p) const {
  if (!p.hops) return {p.from->to_f32(p.a), p.from->to_f32(p.b)};
  auto own = [&](const std::string& of) {  // (this step's alone: a file of them is 5 to 11 GB)
    const int h = std::min(hop_, p.hops - 1);
    const std::string n = of + strf("@%d", h);
    if (!p.from->has(n)) p.from->alias(n, of, h, 1);
    return p.from->to_f32(n);
  };
  return {own(p.a), own(p.b)};
}

std::vector<H3Loras::Low> H3Loras::ada(const std::string& name) const {
  std::vector<Low> v;
  if (auto it = ada_.find(name); it != ada_.end())
    for (const Piece& p : it->second) {
      Low l;
      l.r = p.r;
      std::tie(l.a, l.b) = factors(p);
      l.K = (int)(l.a.size() / p.r), l.N = (int)(l.b.size() / p.r);
      for (float& x : l.b) x *= p.scale;
      v.push_back(std::move(l));
    }
  return v;
}

static void add_low(std::vector<float>& w, const std::vector<float>& a, const std::vector<float>& b, int r, float scale) {
  const size_t N = b.size() / r, K = a.size() / r;
  for (size_t n = 0; n < N; n++) {
    std::vector<double> d(K, 0.0);
    for (int i = 0; i < r; i++) {
      const double u = (double)scale * b[n * r + i];
      if (u != 0.0)
        for (size_t k = 0; k < K; k++) d[k] += u * a[(size_t)i * K + k];
    }
    for (size_t k = 0; k < K; k++) w[n * K + k] = (float)(w[n * K + k] + d[k]);
  }
}

void H3Loras::endpoint_weights(std::vector<float>& w1, std::vector<float>& w2) const {
  for (auto& [name, pieces] : endpoint_of_)
    for (const Piece& p : pieces) {
      const auto [a, b] = factors(p);
      add_low(name == "proj_in" ? w1 : w2, a, b, p.r, p.scale);
    }
}

H3Loras::Low H3Loras::stacked(const std::vector<Piece>& pieces, int N, int K, const std::vector<int>& rows) const {
  Low l;
  int& R = l.r;
  for (const Piece& p : pieces) R += p.r;
  l.N = N, l.K = K;
  std::vector<float>&A = l.a, &B = l.b;
  A.resize((size_t)R * K), B.resize((size_t)N * R, 0.f);
  int r0 = 0;
  for (const Piece& p : pieces) {
    const auto [a, b] = factors(p);
    std::copy(a.begin(), a.end(), A.begin() + (size_t)r0 * K);
    const std::vector<float>& u = b;  // (a structured binding is not for a lambda)
    parallel_ranges(N, 256, [&](int64_t n0, int64_t n1) {
      for (int n = (int)n0; n < (int)n1; n++) {
        const int s = at(p.rows, rows.empty() ? n : rows[n], ffn_);
        if (s < 0) continue;
        for (int c = 0; c < p.r; c++) B[(size_t)n * R + r0 + c] = u[(size_t)s * p.r + c] * p.scale;
      }
    });
    r0 += p.r;
  }
  return l;
}
void H3Loras::attach(const std::vector<Piece>& pieces, Linear& lin, const std::vector<int>& rows) const {
  const Low l = stacked(pieces, lin.N, lin.K, rows);
  lin.loras.push_back(make_lora_part(l.a, l.b, l.r, l.N, l.K, {}, lin.glu_split));
}
H3Loras::Low H3Loras::pair_low(int l, Lin what, int N, int K) const {
  auto it = paired_.find({l, (int)what});
  return it == paired_.end() ? Low() : stacked(it->second, N, K, {});
}

void H3Loras::host(const std::string& name, std::vector<float>& w, int N, int K) const {
  const size_t have = w.size() / ((size_t)N * K);  // (fused heads: this many)
  if (have * N * K != w.size()) FAIL("internal: %s of %zu values", name.c_str(), w.size());
  if (auto it = host_.find(name); it != host_.end())
    for (const Piece& p : it->second) {
      if (p.wide) FAIL("a LoKr, LoHa or DoRA on %s does not run here", name.c_str());
      const std::vector<float> a = p.from->to_f32(p.a), b = p.from->to_f32(p.b);
      const int rows = (int)(b.size() / p.r);
      std::vector<float> d((size_t)rows * K, 0.f);
      for (int n = 0; n < rows; n++)
        for (int i = 0; i < p.r; i++) {
          const float u = p.scale * b[(size_t)n * p.r + i];
          if (u != 0.f)
            for (int k = 0; k < K; k++) d[(size_t)n * K + k] += u * a[(size_t)i * K + k];
        }
      for (size_t h = 0; h < have; h++)
        for (size_t i = 0; i < (size_t)N * K; i++) w[h * N * K + i] += d[i] + (h && rows > N ? d[h * N * K + i] : 0.f);  // (heads behind the first: what they are off it)
    }
  if (auto it = whole_.find(name); it != whole_.end())
    for (auto& [st, what] : it->second) {
      const std::vector<float> d = st->to_f32(what.first);
      for (size_t h = 0; h < have; h++)
        for (size_t i = 0; i < (size_t)N * K; i++) w[h * N * K + i] += what.second * (d[i] + (h && d.size() > (size_t)N * K ? d[h * N * K + i] : 0.f));
    }
}

}  // namespace korat
