// Looped language models: some layers run several times a token on the same weights (Config::Loop), every visit with K / V pages and a recurrent state of its own, and
// where a round begins the residual is made anew (arch/ace_flash.h loop_enter). ACE-Music V1 Flash: Qwen3.5-2B whose layers 8 to 15 run once, twice or three times.
//
// Beside the model's own file:
//   loop/config.json {"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps"}, loop/weights.safetensors {projection.weight, log_a, dt_bias}, and
//   loop/initial_state.safetensors where there is one; or, in ComfyUI's one file, projection.weight, scale, decay and initial_state.weight
//   (made from the same: scale = softplus(dt_bias), decay = exp(-scale exp(log_a))); audio.cpp's GGUF has these too, Serveurperso's the first three as loop.*, HOT-Step's (scragnog) projection, scale and decay. The table of first states in the last is not
//   taken: its converter draws another one (numpy's seed 42) where the makers' programs draw theirs
// The table of first states by position is not published: the makers' Transformers and nanovllm programs draw it, torch.randn(24576, hidden) on the CPU with seed 42,
// over sqrt(hidden).
#include <cmath>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <random>
#include "arch/ace_flash.h"
#include "core/os.h"
#include "core/parallel.h"
#include "llm/rows.h"
#include "llm/planner.h"
#include "runtime/ops.h"

namespace korat::llm {

namespace {
constexpr int kLoopTable = 24576;

float to_bf(float x) { return bf2f(f2bf(x)); }  // (the makers keep both vectors in the weights' type)
}  // namespace

// torch.randn(rows, H) / sqrt(H) of the CPU's generator, as bf16 (core/torch_rng.h's numbers, the blocks of 16 by several threads)
std::vector<uint16_t> loop_first_states(int rows, int H) {
  const size_t n = (size_t)rows * H;
  std::vector<uint32_t> u(n);
  std::mt19937 g(42);
  for (uint32_t& x : u) x = (uint32_t)g() & 0xffffffu;
  std::vector<uint16_t> t(n);
  const float r = std::sqrt((float)H);
  parallel_ranges((int64_t)n / 16, 1 << 14, [&](int64_t a, int64_t b) {
    for (int64_t i = a * 16; i < b * 16; i += 16)
      for (int j = 0; j < 8; j++) {
        const float l = std::sqrt(-2.f * std::log(1.f - (float)u[i + j] * 0x1p-24f)), th = 2.f * (float)M_PI * ((float)u[i + j + 8] * 0x1p-24f);
        t[i + j] = f2bf(l * std::cos(th) / r);
        t[i + j + 8] = f2bf(l * std::sin(th) / r);
      }
  });
  return t;
}

// which layers run several times, by the folder beside a model's file and the tensors it has
void loop_config(const std::string& at, const std::function<bool(const char*)>& has, Config& c_) {
  if (c_.arch != Arch::Qwen35) return;
  const std::string dir = at + "/loop";
  Config::Loop& L = c_.loop;
  if (std::ifstream f(dir + "/config.json"); f) {
    const nlohmann::json j = nlohmann::json::parse(f);
    const std::vector<int> at = j.value("layout", std::vector<int>{8, 8, 8});
    if (at.size() != 3 || at[0] + at[1] + at[2] != c_.layers) FAIL("%s/config.json: not a layout of %d layers", dir.c_str(), c_.layers);
    L.lo = at[0]; L.hi = at[0] + at[1];
    L.times = j.value("depth", 2);
    if (j.value("injection", "") == "orthoinj") L.eps = j.at("ortho_eps").get<float>();
  } else if ((has("projection.weight") && (has("initial_state.weight") || has("scale"))) || has("loop.projection.weight")) {
    L.lo = c_.layers / 3; L.hi = 2 * c_.layers / 3;
    L.times = 2;
    L.eps = 1e-6f;
  } else {
    return;
  }
  if (L.lo < 1 || L.hi <= L.lo || L.hi > c_.layers || L.times < 1 || L.times > 8 || c_.hc || c_.moe()) FAIL("%s: layers %d to %d, %d times", dir.c_str(), L.lo, L.hi, L.times);
}

void Model::loop_load() {
  // (every visit's place in the pools; a model without a loop: its layers' own)
  visits_.clear();
  int na = 0, nl = 0;
  if (!c_.loop.on()) return;
  for (int l : c_.visits()) {
    Visit v;
    v.l = l;
    if (c_.linear[l]) v.lin = nl++;
    else v.attn = na++;
    v.enter = l == c_.loop.lo;
    visits_.push_back(v);
  }
  n_once_ = n_full_ = na;
  const int H = c_.hidden;
  loop_ = std::make_unique<LoopIn>();
  LoopIn& P = *loop_;
  const std::string dir = src_->dir() + "/loop";
  const WConv keep{WT::BF16};
  std::vector<float> scale, decay;
  if (src_->has("projection.weight")) {
    P.proj = load_lin(*src_, {"projection"}, keep, llm_place());
    scale = host_f32(*src_, "scale");
    decay = host_f32(*src_, "decay");
    for (auto* v : {&scale, &decay}) for (float& x : *v) x = to_bf(x);  // (HOT-Step's file has them in fp32; the others' are such numbers already)
  } else {
    std::unique_ptr<Source> beside;  // (or in the model's own file: Serveurperso's GGUF)
    const std::string in = src_->has("loop.projection.weight") ? "loop." : "";
    if (in.empty()) beside = std::make_unique<Source>(dir + "/weights.safetensors");
    const Source& s = beside ? *beside : *src_;
    P.proj = load_lin(s, {in + "projection"}, keep, llm_place());
    const std::vector<float> a = host_f32(s, in + "log_a"), d = host_f32(s, in + "dt_bias");
    for (size_t i = 0; i < d.size(); i++) {
      const float step = d[i] > 20.f ? d[i] : (float)std::log1p((double)(float)std::exp((double)d[i]));  // (functions in fp64, rounded once: a C library's fp32 ones round as they like)
      scale.push_back(to_bf(step));
      decay.push_back(to_bf((float)std::exp((double)(-step * (float)std::exp((double)a.at(i))))));
    }
  }
  if (P.proj.N != H || P.proj.K != H || (int)scale.size() != H || (int)decay.size() != H) FAIL("%s: the loop's weights do not fit a width of %d", dir.c_str(), H);
  P.scale = upload(scale, false);
  P.decay = upload(decay, false);
  const std::string table = dir + "/initial_state.safetensors";
  const auto take = [&](const Source& s, const std::string& n) {
    const TInfo& t = s.info(n);
    if (t.shape.size() != 2 || t.shape[1] != H) FAIL("%s: not a table of rows of %d", n.c_str(), H);
    P.rows = (int)t.shape[0];
    std::vector<uint16_t> v;
    if (t.dt == DT::BF16) {
      v.resize((size_t)P.rows * H);
      s.file(n).read(s.file(n).info(s.full(n)), v.data());
    } else {
      for (float x : host_f32(s, n)) v.push_back(f2bf(x));
    }
    P.table = upload(v, false);
  };
  if (src_->has("initial_state.weight")) {
    take(*src_, "initial_state.weight");
  } else if (std::ifstream(table).good()) {
    take(Source(table), "initial_state");
  } else {
    Timer t;
    P.rows = std::min<int>(kLoopTable, (int)cap_);
    P.table = upload(loop_first_states(P.rows, H), false);
    LOGI("first states of the loop: %d positions in %.0f ms", P.rows, t.ms());
  }
  if (P.rows < (int)cap_) FAIL("sequences of %lld tokens, first states of the loop for %d", (long long)cap_, P.rows);
  sync();
}

// the residual x [M][H] where a round begins
void Model::loop_enter(float* x, bool first, const Rows& R) {
  const int M = R.M, H = c_.hidden;
  LoopIn& P = *loop_;
  DBuf p;
  if (first) {
    QAct qa;
    quant_act(qa, x, H, M, H, kern::Pro::F32, nullptr, 0.f, P.proj, WT::BF16);
    p = DBuf((size_t)M * H * 4);
    lin(P.proj, qa, M, p.get(), H, kern::OutMode::StoreF32);
    P.w = DBuf((size_t)M * H * 4);
  }
  kern::LoopEnter a;
  a.x = x; a.p = p.as<float>(); a.w = P.w.as<float>(); a.scale = P.scale.as<float>(); a.decay = P.decay.as<float>();
  a.table = P.table.as<bf16_t>(); a.pos = R.d_pos.as<int>(); a.M = M; a.H = H; a.eps = c_.loop.eps;
  kern::loop_enter(a, st_main());
}

}  // namespace korat::llm
