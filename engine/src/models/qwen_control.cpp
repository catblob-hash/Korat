#include "models/qwen_control.h"
#include "arch/wan.h"
#include "runtime/ops.h"

namespace korat {

static std::string prefix_of(const SafeTensors& st) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "transformer."})
    if (st.has(std::string(p) + "control_img_in.weight") && st.has(std::string(p) + "control_blocks.0.img_mlp.out.weight")) return p;
  return "?";
}
bool QwenControl::is_control(const SafeTensors& st) { return prefix_of(st) != "?"; }

void QwenControl::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  const std::string P = prefix_of(*stp);
  if (P == "?") FAIL("%s is not a ControlNet for Qwen-Image 2.1", path.c_str());
  const WConv keep{WT::BF16};
  RowPlace wide;
  wide.to_k = CPAD;
  if (linear_nk(*stp, P + "control_img_in").second != CIN) FAIL("%s: a ControlNet of another size", path.c_str());
  in_ = load_linear_placed(*stp, {P + "control_img_in"}, keep, true, wide);
  before_ = load_linear(*stp, P + "control_blocks.0.before_proj", keep);
  const int D = in_.N;
  if (in_.K != CPAD || before_.N != D || before_.K != D) FAIL("%s: a ControlNet of another size", path.c_str());
  int n = 0;
  while (stp->has(P + strf("control_blocks.%d.img_mlp.out.weight", n))) n++;
  zero_.assign(D, 0);
  if (before_.bias) {
    const std::vector<float> b = download<float>(before_.bias.get(), D);
    for (int i = 0; i < D; i++) zero_[i] = f2bf(b[i]);
  }
  net_.load(stp, P + "control_blocks.", n, conv, reserve, gg_scope.tune, true);
  bytes_ = net_.bytes() + in_.bytes() + before_.bytes();
  path_ = path;
  conv_ = conv;
  loaded_ = true;
  LOGI("ControlNet loaded from %s: %d blocks, %s, %.2f GiB on GPU, %d streamed, %.0f ms", path.c_str(), n, kern::dt_name(weight_type()),
       bytes_ / 1073741824.0, net_.stack.n_streamed(), t.ms());
}

void QwenControl::unload() {
  net_.clear();
  in_ = Linear();
  before_ = Linear();
  zero_.clear();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

DBuf QwenControl::embed(const float* given, int T) const {
  const int D = in_.N;
  DBuf g((size_t)T * CPAD * 2), h((size_t)T * D * 2), out((size_t)T * D * 2, false);
  kern::f32_to_bf16(given, g.as<bf16_t>(), (int64_t)T * CPAD, st_main());
  kern::GemmOut o;
  o.out = h.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16;
  linear_any(in_, g.as<bf16_t>(), CPAD, T, o);
  o.out = out.get();
  linear_any(before_, h.as<bf16_t>(), D, T, o);
  return out;
}

void QwenControl::enter(float* x, int M, const DBuf* rows) const {
  const int D = in_.N;
  if (rows) return kern::add_bf16_rows(x, rows->as<bf16_t>(), (int64_t)M * D, st_main());
  std::vector<uint16_t> b((size_t)M * D);
  for (int i = 0; i < M; i++) std::copy(zero_.begin(), zero_.end(), b.begin() + (size_t)i * D);
  DBuf d = upload(b);
  kern::add_bf16_rows(x, d.as<bf16_t>(), (int64_t)M * D, st_main());
}

}  // namespace korat
