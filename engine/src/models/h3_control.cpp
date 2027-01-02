#include "models/h3_control.h"
#include "models/h3_names.h"
#include "runtime/ops.h"
#include <algorithm>
#include <nlohmann/json.hpp>

namespace korat {

constexpr int D = H3DiT::D;

bool H3Control::is(const SafeTensors& st) { return st.has("blocks.0.control.before_proj.weight") || st.has("control_proj_in.weight") && st.has("control_blocks.0.after_proj.weight") && st.has("control_blocks.0.before_proj.weight"); }

// bytes a block takes, by the file's own names: WanGP's stand under the blocks they are attached to
static std::vector<size_t> control_bytes(const SafeTensors& st, int L, const WConv& conv) {
  if (st.all().count("control_blocks.0.norm1.weight")) return block_bytes(st, "control_blocks.", L, conv, "adaln_proj");
  std::vector<size_t> v = block_bytes(st, "blocks.", 1000, conv, "adaln_proj");
  v.erase(std::remove(v.begin(), v.end(), size_t(0)), v.end());
  if ((int)v.size() != L) FAIL("%s: %zu blocks of a control network, %d by their norms", st.path().c_str(), v.size(), L);
  return v;
}

size_t H3Control::load_bytes(const std::string& path, const WConv& conv) {
  SafeTensors st(path);
  h3_wangp_control(st);
  if (!is(st)) FAIL("%s is no control network of MiniMax H3", path.c_str());
  int L = 0;
  while (st.has(strf("control_blocks.%d.norm1.weight", L))) L++;
  size_t n = 0;
  for (size_t b : control_bytes(st, L, conv)) n = std::max(n, b);
  return n;
}

void H3Control::load(const std::string& path, const WConv& conv, size_t reserve, const H3DiT& base) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  Timer t;
  st_ = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *st_;
  if (!is(st)) FAIL("%s is no control network of MiniMax H3", path.c_str());
  const bool wangp = h3_wangp_control(st);
  if (!wangp) h3_own_names(st);
  int L = 0;
  while (st.has(strf("control_blocks.%d.norm1.weight", L))) L++;
  // the transformer's blocks it is attached to: said in the file, else evenly from the first on (v1: 0, 10 .. 40; 2.0: 0, 5 .. 45)
  places_.clear();
  if (const std::string at = st.meta("control_blocks_places"); !at.empty()) places_ = nlohmann::json::parse(at).get<std::vector<int>>();
  else
    for (int i = 0; i < L; i++) places_.push_back(i * 50 / L);
  if ((int)places_.size() != L || places_[0] != 0 || !std::is_sorted(places_.begin(), places_.end()) || places_.back() >= base.layers())
    FAIL("%s: %d control blocks do not fit a transformer of %d", path.c_str(), L, base.layers());
  const std::string holes = st.meta("inpaint_masked_pixel_mode");
  grey_ = holes.empty() ? L == 10 : holes == "post_norm";
  const TInfo& wi = st.info("control_proj_in.weight");
  if (wi.shape.size() != 2 || wi.shape[0] != D || wi.shape[1] % 4 || (wi.shape[1] != 4 * 49 && wi.shape[1] != 4 * 24)) FAIL("%s: a control network of another kind (%lld values a row)", path.c_str(), (long long)wi.shape[1]);
  in_ = (int)wi.shape[1] / 4;
  in_w_ = st.upload_f32("control_proj_in.weight");
  in_b_ = st.upload_f32("control_proj_in.bias");
  // ---- AdaLN: in the same form as the transformer's ----
  const int E = (int)st.info("control_blocks.0.adaln_proj.linear.weight").shape[1];
  full_ = E > 64;
  if (full_ == base.curve()) FAIL("%s goes with the %s transformer files, this one is %s: take the control network's version for %s files, or the other model file", path.c_str(), full_ ? "full" : "pruned",
                                  base.curve() ? "a pruned one" : "a full one", base.curve() ? "pruned" : "full");
  if (!full_ && E != base.curve_rank()) FAIL("%s is for another pruned file of the model (%d values of its time curve, this one has %d)", path.c_str(), E, base.curve_rank());
  ada_ = H3Ada();
  ada_.L = L;
  auto put = [](std::vector<float>& to, const std::vector<float>& v) { to.insert(to.end(), v.begin(), v.end()); };
  for (int l = 0; l < L; l++) {
    const std::string b = strf("control_blocks.%d.", l);
    put(ada_.n1, st.to_f32(b + "norm1.weight")), put(ada_.n2, st.to_f32(b + "norm2.weight"));
    if (!full_) put(ada_.w, st.to_f32(b + "adaln_proj.linear.weight")), put(ada_.b, st.to_f32(b + "adaln_proj.linear.bias"));
  }
  // ---- the blocks: into VRAM as far as it goes beside the passes, the rest streamed ----
  std::vector<std::vector<LinearSpec>> specs;
  std::vector<std::vector<Linear*>> lins;
  blocks_.resize(L);
  after_.resize(L);
  auto parts = [&](const std::string& b) {
    std::vector<LinearSpec> v = base.block_specs(b, wangp);  // (names of its own file)
    v[0].names = h3_parts(st, b + "attn.qkv_proj"), v[2].names = h3_parts(st, b + "mlp.fc1");
    v.push_back({{b + "after_proj"}, false, {}});
    return v;
  };
  for (int l = 0; l < L; l++) {
    specs.push_back(parts(strf("control_blocks.%d.", l)));
    lins.push_back({&blocks_[l].qkv, &blocks_[l].out, &blocks_[l].gate_up, &blocks_[l].down, &after_[l]});
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve;
  fit.margin = 512ull << 20;
  fit.what = "H3 control network";
  stack_.begin(std::make_shared<LinearBlockSource>(st_, conv, std::move(specs), std::move(lins)), datapath::UnitStack::plan(control_bytes(st, L, conv), fit), true);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int l = 0; l < L; l++) stack_.load(l);
  }
  batch.wait();
  sync();
  stack_.finish();
  for (int l = 0; l < L; l++) {
    const std::string b = strf("control_blocks.%d.", l);
    blocks_[l].qn = H3DiT::head_norm(st.to_f32(b + "attn.q_norm.weight"));
    blocks_[l].kn = H3DiT::head_norm(st.to_f32(b + "attn.k_norm.weight"));
    after_[l].bias = load_vec_f32(st, b + "after_proj.bias");
    if (blocks_[l].qkv.N != 3 * H3DiT::INNER || blocks_[l].qkv.K != D || after_[l].N != D || after_[l].K != D) FAIL("%s: unexpected shapes", path.c_str());
  }
  before_ = load_linear(st, "control_blocks.0.before_proj", WConv{WT::BF16}, true);
  bytes_ = in_w_.size() + before_.bytes() + stack_.slot_bytes();
  for (int l = 0; l < L; l++)
    if (!stack_.streamed(l)) bytes_ += blocks_[l].qkv.bytes() + blocks_[l].out.bytes() + blocks_[l].gate_up.bytes() + blocks_[l].down.bytes() + after_[l].bytes();
  sync();
  path_ = path;
  conv_ = conv;
  loaded_ = true;
  LOGI("H3 control network loaded from %s: %d blocks %s, %d values a cell, AdaLN %s, %.2f GiB on GPU, %d/%d blocks streamed, %.0f ms", path.c_str(), L, kern::dt_name(blocks_[0].qkv.wt), in_,
       full_ ? "full" : "curve", bytes_ / 1073741824.0, stack_.n_streamed(), L, t.ms());
}

void H3Control::unload() {
  if (!st_) return;
  sync();
  stack_.clear();
  blocks_.clear();
  after_.clear();
  before_ = Linear();
  in_w_.reset(), in_b_.reset();
  ada_ = H3Ada();
  places_.clear();
  st_.reset();
  path_.clear();
  loaded_ = false;
  bytes_ = 0;
}

DBuf H3Control::begin(const DBuf& x, int M, const std::vector<Rows>& pictures, const float* rows) const {
  const int C = 8192, W = 4 * in_;
  DBuf c((size_t)M * D * 4), y((size_t)std::min(C, M) * D * 4), none((size_t)std::min(C, M) * W * 4);
  none.zero();
  HIP_CHECK(hipMemcpyAsync(c.get(), x.get(), (size_t)M * D * 4, hipMemcpyDeviceToDevice, st_main()));
  QAct qa;
  for (int c0 = 0; c0 < M; c0 += C) {
    const int cn = std::min(C, M - c0);
    HIP_CHECK(hipMemcpyAsync(y.get(), x.as<float>() + (size_t)c0 * D, (size_t)cn * D * 4, hipMemcpyDeviceToDevice, st_main()));
    for (const Rows& p : pictures) {
      const int a = std::max(p.r0, c0), b = std::min(p.r0 + p.n, c0 + cn);
      if (a >= b) continue;
      // (rows that are given have no control: zeros go in)
      const float* in = p.made < 0 ? none.as<float>() : rows + (size_t)(p.made + a - p.r0) * W;
      kern::gemm_f32(in, W, in_w_.as<float>(), W, in_b_.as<float>(), y.as<float>() + (size_t)(a - c0) * D, D, b - a, D, W, false, st_main());
    }
    quant_act(qa, y.get(), D, cn, D, kern::Pro::F32, nullptr, 0.f, before_, WT::BF16);
    kern::GemmOut go;
    go.out = c.as<float>() + (size_t)c0 * D; go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear(before_, qa, go);
  }
  return c;
}

void H3Control::step(int k, DBuf& c, DBuf& x, int M, const std::vector<H3DiT::Mod>& mods, const std::vector<std::pair<int, int>>& to, const float* cs, WT act, bool attn8, H3DiT::Work& w,
                     float strength) {
  stack_.acquire(k);
  H3DiT::run_block(blocks_[k], c, M, mods, cs, act, attn8, w);
  const DBuf gate = upload(std::vector<float>(D, strength), false);
  QAct qa;
  const int C = 16384;
  for (auto& [r0, n] : to)
    for (int c0 = r0; c0 < r0 + n; c0 += C) {
      const int cn = std::min(C, r0 + n - c0);
      quant_act(qa, c.as<float>() + (size_t)c0 * D, D, cn, D, kern::Pro::F32, nullptr, 0.f, after_[k], WT::BF16);
      kern::GemmOut go;
      go.out = x.as<float>() + (size_t)c0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32; go.gate = gate.as<float>();
      linear(after_[k], qa, go);
    }
  stack_.release(k);
}

void H3Control::project(const DBuf& x, int E, int nt, std::vector<std::vector<float>>& dst) const {
  if (!full_) FAIL("internal: a control network on a time curve asked for its projections");
  for (int l = 0; l < ada_.L; l++) h3_project(*st_, strf("control_blocks.%d.adaln_proj.linear", l), H3DiT::ADA, x, E, nt, dst, (size_t)l * H3DiT::ADA, nullptr, "");
}

}  // namespace korat
