// See network.h.
#include "llm/network.h"
#include <nlohmann/json.hpp>
#include <set>
#include "core/common.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {

const char* const kForms[] = {"qwen3_5", "qwen3_5_moe", "qwen4", "qwen3", "gemma4", "muse"};

struct Write {
  json j = json::object();
  template <class T>
  void operator()(const char* k, T& v, const T& none) {
    if (!(v == none)) j[k] = v;
  }
  void operator()(const char* k, std::vector<bool>& v, const std::vector<bool>&) {
    if (v.empty()) return;
    std::string s;
    for (bool b : v) s += b ? '1' : '0';
    j[k] = s;
  }
  template <class F>
  void group(const char* k, F f) {
    Write w;
    f(w);
    if (!w.j.empty()) j[k] = std::move(w.j);
  }
};

struct Read {
  const json& j;
  std::string at;
  std::set<std::string> known;
  const json* find(const char* k) {
    known.insert(k);
    auto it = j.find(k);
    return it == j.end() ? nullptr : &*it;
  }
  template <class T>
  void operator()(const char* k, T& v, const T&) {
    if (const json* p = find(k)) {
      try {
        v = p->get<T>();
      } catch (const json::exception&) {
        FAIL("network: %s%s = %s", at.c_str(), k, p->dump().substr(0, 80).c_str());
      }
    }
  }
  void operator()(const char* k, std::vector<bool>& v, const std::vector<bool>&) {
    if (const json* p = find(k)) {
      if (!p->is_string()) FAIL("network: %s%s: a letter 0 or 1 for each layer", at.c_str(), k);
      v.clear();
      for (char c : p->get<std::string>()) {
        if (c != '0' && c != '1') FAIL("network: %s%s: a letter 0 or 1 for each layer", at.c_str(), k);
        v.push_back(c == '1');
      }
    }
  }
  template <class F>
  void group(const char* k, F f) {
    static const json none = json::object();
    const json* p = find(k);
    if (p && !p->is_object()) FAIL("network: %s%s is no group", at.c_str(), k);
    Read r{p ? *p : none, at + k + ".", {}};
    f(r);
    r.end();
  }
  void end() const {
    for (auto& [k, v] : j.items())
      if (!known.count(k)) FAIL("network: nobody knows %s%s", at.c_str(), k.c_str());
  }
};

template <class V>
void rope(V& v, Rope& r) {
  const Rope d;
  v("type", r.type, d.type), v("factor", r.factor, d.factor), v("context", r.orig_ctx, d.orig_ctx);
  v("low", r.low_freq_factor, d.low_freq_factor), v("high", r.high_freq_factor, d.high_freq_factor);
  v("beta_fast", r.beta_fast, d.beta_fast), v("beta_slow", r.beta_slow, d.beta_slow);
  v("attention", r.attention_factor, d.attention_factor), v("mscale", r.mscale, d.mscale), v("mscale_all", r.mscale_all_dim, d.mscale_all_dim);
  v("truncate", r.truncate, d.truncate), v("by", r.by, d.by);
}

// Every field once, for both ways
template <class V>
void fields(V& v, Config& c) {
  const Config d;
  v("name", c.model_type, d.model_type), v("pattern", c.pattern, d.pattern);
  v("hidden", c.hidden, d.hidden), v("layers", c.layers, d.layers), v("vocab", c.vocab, d.vocab), v("eps", c.eps, d.eps), v("ends", c.eos, d.eos), v("tied", c.tie_embed, d.tie_embed);
  v("next_layers", c.mtp_layers, d.mtp_layers);
  v.group("attention", [&](auto& a) {
    a("heads", c.heads, d.heads), a("kv_heads", c.kv_heads, d.kv_heads), a("width", c.head_dim, d.head_dim), a("turned", c.rot_dim, d.rot_dim), a("norm", c.qk_norm, d.qk_norm);
    a("theta", c.rope_theta, d.rope_theta), a("window", c.window, d.window), a("windowed", c.windowed, d.windowed);
    a.group("rope", [&](auto& r) { rope(r, c.rope); });
    a.group("axes", [&](auto& m) { m("time", c.mrope.part[0], d.mrope.part[0]), m("row", c.mrope.part[1], d.mrope.part[1]), m("column", c.mrope.part[2], d.mrope.part[2]); });
    a.group("index", [&](auto& i) { i("heads", c.idx_heads, d.idx_heads), i("width", c.idx_dim, d.idx_dim), i("budget", c.idx_budget, d.idx_budget), i("ratio", c.idx_ratio, d.idx_ratio); });
  });
  v.group("delta", [&](auto& g) {
    g("layers", c.linear, d.linear), g("key_heads", c.lin_nk, d.lin_nk), g("value_heads", c.lin_nv, d.lin_nv), g("key", c.lin_dk, d.lin_dk), g("value", c.lin_dv, d.lin_dv);
    g("conv", c.conv_k, d.conv_k), g("sigmoid", c.gdn_gate_sigmoid, d.gdn_gate_sigmoid);
  });
  v("mlp", c.ffn, d.ffn);
  v.group("experts", [&](auto& e) {
    e("n", c.experts, d.experts), e("top", c.topk, d.topk), e("width", c.moe_ffn, d.moe_ffn), e("shared", c.shared_ffn, d.shared_ffn), e("sums_to_one", c.norm_topk, d.norm_topk);
    e("dense", c.mla.dense, d.mla.dense), e("shared_experts", c.mla.shared, d.mla.shared), e("softmax", c.mla.softmax, d.mla.softmax), e("groups", c.mla.groups, d.mla.groups);
    e("groups_kept", c.mla.keep, d.mla.keep), e("scale", c.mla.route_scale, d.mla.route_scale);
  });
  v.group("streams", [&](auto& s) { s("n", c.hc, d.hc), s("rank", c.hc_rank, d.hc_rank); });
  v.group("ngrams", [&](auto& n) {
    n("layers", c.ple_layers, d.ple_layers), n("width", c.ple_dim, d.ple_dim), n("conv", c.ple_conv_k, d.ple_conv_k), n("n", c.ngram, d.ngram), n("heads", c.heads_per_ngram, d.heads_per_ngram);
    n("divisible", c.ngram_div, d.ngram_div), n("seed", c.seed, d.seed), n("end", c.ple_eos, d.ple_eos), n("rows", c.ngram_base, d.ngram_base);
  });
  v("deep", c.deep, d.deep);
  v.group("gemma", [&](auto& g) {
    g("full_width", c.gm.full_dim, d.gm.full_dim), g("full_kv", c.gm.full_kv, d.gm.full_kv), g("local_theta", c.gm.theta_local, d.gm.theta_local), g("partial", c.gm.partial, d.gm.partial);
    g("scale", c.gm.scale, d.gm.scale), g("cap", c.gm.cap, d.gm.cap), g("value_norm", c.gm.vnorm, d.gm.vnorm), g("same_kv", c.gm.kv_same, d.gm.kv_same), g("scalar", c.gm.scalar, d.gm.scalar);
    g.group("local", [&](auto& r) { rope(r, c.gm.rope_local); });
  });
  v.group("muse", [&](auto& m) {
    m("windowed_theta", c.ms.theta[0], d.ms.theta[0]), m("full_theta", c.ms.theta[1], d.ms.theta[1]), m("query", c.ms.qf, d.ms.qf), m("post_eps", c.ms.post_eps, d.ms.post_eps), m("out", c.ms.out, d.ms.out);
  });
  v.group("frames", [&](auto& f) {
    f("on", c.frames.on, d.frames.on), f("codes", c.frames.V, d.frames.V), f("shared", c.frames.shared, d.frames.shared), f("fed", c.frames.fed, d.frames.fed), f("mlp", c.frames.ffn, d.frames.ffn);
    f("eps", c.frames.eps, d.frames.eps), f("theta", c.frames.theta, d.frames.theta), f("first", c.frames.first, d.frames.first), f("end", c.frames.end, d.frames.end), f("line", c.frames.line, d.frames.line);
  });
  v.group("wide", [&](auto& w) { w("on", c.wide.on, d.wide.on), w("full_heads", c.wide.full_heads, d.wide.full_heads), w("set", c.wide.set, d.wide.set), w("loops", c.wide.loops, d.wide.loops); });
  v.group("parts", [&](auto& s) {
    s("on", c.ssm.on, d.ssm.on), s("of", c.ssm.parts, d.ssm.parts), s("single", c.ssm.single, d.ssm.single), s("H", c.ssm.H, d.ssm.H), s("P", c.ssm.P, d.ssm.P), s("N", c.ssm.N, d.ssm.N), s("G", c.ssm.G, d.ssm.G);
    s("norm", c.ssm.norm, d.ssm.norm), s("norm_eps", c.ssm.norm_eps, d.ssm.norm_eps), s("apart", c.ssm.apart, d.ssm.apart), s("relu2", c.ssm.relu2, d.ssm.relu2), s("latent", c.ssm.latent, d.ssm.latent);
    s("experts_at", c.ssm.moe_at, d.ssm.moe_at);
  });
  v.group("nemochonk", [&](auto& k) {
    k("on", c.chonk.on, d.chonk.on), k("streams", c.chonk.streams, d.chonk.streams), k("forget", c.chonk.forget, d.chonk.forget), k("cap", c.chonk.cap, d.chonk.cap), k("heads", c.chonk.H, d.chonk.H);
    k("floor", c.chonk.floor, d.chonk.floor), k("best", c.chonk.best, d.chonk.best), k("index_eps", c.chonk.idx_eps, d.chonk.idx_eps), k("kv8", c.chonk.kv8, d.chonk.kv8);
    k("shortcut", c.chonk.shortcut, d.chonk.shortcut), k("places", c.chonk.places, d.chonk.places), k("drafts", c.chonk.drafts, d.chonk.drafts), k("next_kv8", c.chonk.mtp_kv8, d.chonk.mtp_kv8);
    k("next_shortcut", c.chonk.mtp_shortcut, d.chonk.mtp_shortcut);
  });
  v.group("loop", [&](auto& l) { l("from", c.loop.lo, d.loop.lo), l("to", c.loop.hi, d.loop.hi), l("times", c.loop.times, d.loop.times), l("eps", c.loop.eps, d.loop.eps); });
}

}  // namespace

bool is_network(const json& j) { return j.is_object() && j.contains("network"); }
bool is_network(const std::string& config) { return !config.empty() && config[0] == '{' && is_network(json::parse(config, nullptr, false)); }

// Numbers a network can have: whoever wrote them, nothing is sized or divided by one that is none
static void check(const Config& c) {
  auto in = [](const char* what, long long v, long long lo, long long hi) {
    if (v < lo || v > hi) FAIL("network: %s = %lld", what, v);
  };
  in("hidden", c.hidden, 1, 1 << 20), in("layers", c.layers, 1, 4096), in("vocab", c.vocab, 1, 1 << 26), in("next_layers", c.mtp_layers, 0, 64), in("mlp", c.ffn, 0, 1 << 20);
  in("attention.heads", c.heads, 1, 1024), in("attention.kv_heads", c.kv_heads, 1, c.heads), in("attention.width", c.head_dim, 1, 4096), in("attention.turned", c.rot_dim, 0, c.head_dim), in("attention.window", c.window, 0, 1 << 24);
  in("experts.n", c.experts, 0, 1 << 16), in("experts.top", c.topk, 0, c.experts ? c.experts : 1 << 16), in("experts.width", c.moe_ffn, 0, 1 << 20), in("experts.shared", c.shared_ffn, 0, 1 << 20), in("streams.n", c.hc, 0, 16), in("streams.rank", c.hc_rank, 0, 1 << 16);
  if (c.n_linear()) {
    in("delta.key_heads", c.lin_nk, 1, 1024), in("delta.value_heads", c.lin_nv, 1, 1024), in("delta.key", c.lin_dk, 1, 4096), in("delta.value", c.lin_dv, 1, 4096), in("delta.conv", c.conv_k, 1, 64);
    if (c.lin_nv % c.lin_nk) FAIL("network: %d value heads on %d of keys", c.lin_nv, c.lin_nk);
  }
  for (int l : c.ple_layers) in("ngrams.layers", l, 0, c.layers - 1);
  if (!c.ple_layers.empty()) in("ngrams.width", c.ple_dim, 1, 1 << 20), in("ngrams.conv", c.ple_conv_k, 1, 64), in("ngrams.n", c.ngram, 2, 16), in("ngrams.heads", c.heads_per_ngram, 1, 256), in("ngrams.divisible", c.ngram_div, 1, 1 << 20), in("ngrams.rows", c.ngram_base, 1, 1ll << 40);
  if (c.qsa()) in("attention.index.width", c.idx_dim, 1, 4096), in("attention.index.budget", c.idx_budget, 1, 1 << 24), in("attention.index.ratio", c.idx_ratio, 1, 1 << 16);
  if (c.gemma()) in("gemma.full_width", c.gm.full_dim, 1, 4096), in("gemma.full_kv", c.gm.full_kv, 1, c.heads);
  if (c.ssm.on) {
    if ((int)c.ssm.parts.size() != c.layers) FAIL("network: parts.of names %zu of %d layers", c.ssm.parts.size(), c.layers);
    for (int l : c.ssm.moe_at) in("parts.experts_at", l, 0, c.layers);
  }
  if (c.wide.on && (int)c.wide.set.size() != c.layers) FAIL("network: wide.set names %zu of %d layers", c.wide.set.size(), c.layers);
  if (c.chonk.on) in("nemochonk.streams", c.chonk.streams, 1, 4), in("nemochonk.heads", c.chonk.H, 1, 1024), in("nemochonk.best", c.chonk.best, 16, 2048), in("nemochonk.drafts", c.chonk.drafts, 0, 64);
  if (c.loop.lo || c.loop.hi || c.loop.times != 1)
    if (c.loop.lo < 1 || c.loop.hi <= c.loop.lo || c.loop.hi > c.layers || c.loop.times < 1 || c.loop.times > 8 || c.hc || c.moe()) FAIL("network: layers %d to %d, %d times", c.loop.lo, c.loop.hi, c.loop.times);
}

json network_of(const Config& c) {
  Write w;
  fields(w, const_cast<Config&>(c));  // (it only looks)
  w.j["network"] = 1;
  w.j["form"] = kForms[(int)c.arch];
  return std::move(w.j);
}

Config config_of(const json& j) {
  Config c;
  Read r{j, "", {"network", "form", "sight"}};  // (how it sees: sight.h)
  if (j.value("network", 0) != 1) FAIL("network: a form of number %d; this engine knows 1", j.value("network", 0));
  const std::string form = j.value("form", "");
  int a = 0;
  while (a < 6 && form != kForms[a]) a++;
  if (a == 6) FAIL("network: no form of layers \"%s\"", form.c_str());
  c.arch = (Arch)a;
  fields(r, c);
  r.end();
  if (c.linear.empty()) c.linear.assign(std::max(0, c.layers), false);
  if (c.hidden < 1 || c.layers < 1 || c.vocab < 1 || c.layers > 4096 || c.hidden > 1 << 20 || (int)c.linear.size() != c.layers) FAIL("network: %d layers of width %d, %zu of them said, %d tokens", c.layers, c.hidden, c.linear.size(), c.vocab);
  if (!c.windowed.empty() && (int)c.windowed.size() != c.layers) FAIL("network: attention.windowed names %zu of %d layers", c.windowed.size(), c.layers);
  check(c);
  return c;
}

}  // namespace korat::llm
