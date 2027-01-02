#include "models/zimage_control.h"
#include "arch/wan.h"
#include "models/zimage_dit.h"
#include "runtime/ops.h"

namespace korat {

static std::string prefix_of(const SafeTensors& st) { return key_prefix(st, "control_all_x_embedder.2-1.weight"); }
bool ZImageControl::is_control(const SafeTensors& st) { return prefix_of(st) != "?"; }

void ZImageControl::load(const std::string& path, const WConv& conv, size_t reserve, int rows) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *stp;
  const std::string P = prefix_of(st);
  if (P == "?") FAIL("%s is not a ControlNet for Z-Image", path.c_str());
  const WConv keep{WT::BF16};
  const auto [n_in, k_in] = linear_nk(st, P + "control_all_x_embedder.2-1");
  if (k_in != 64 && k_in != WIDE) FAIL("%s: a ControlNet that is given %d values a token", path.c_str(), k_in);
  RowPlace wide;
  if (k_in == WIDE) wide.to_k = PADDED;
  in_ = load_linear_placed(st, {P + "control_all_x_embedder.2-1"}, keep, true, wide);
  D_ = n_in;
  heads_ = Heads();
  heads_.q = D_ / HD;
  eps_ = heads_.eps = 1e-5f;
  if (D_ % HD) FAIL("%s: a ControlNet of width %d", path.c_str(), D_);
  auto count = [&](const std::string& p) {
    int n = 0;
    while (st.has(P + p + strf("%d.attention_norm1.weight", n))) n++;
    return n;
  };
  nref_ = count("control_noise_refiner.");
  main_ = count("control_layers.");
  plain_ = !st.has(P + "control_noise_refiner.0.after_proj.weight");
  if (!main_ || 30 % main_ || !st.has(P + "control_layers.0.before_proj.weight")) FAIL("%s: %d blocks", path.c_str(), main_);
  if (!plain_) {  // 2.0's own refiner blocks were never trained: their skips are zero
    twice_ = true;
    for (float v : st.to_f32(P + "control_noise_refiner.0.after_proj.weight")) twice_ = twice_ && v == 0.f;
    before_ref_ = load_linear(st, P + (twice_ ? "control_layers.0.before_proj" : "control_noise_refiner.0.before_proj"), keep);
  }
  if (twice_) nref_ = 0;
  before_ = load_linear(st, P + "control_layers.0.before_proj", keep);

  std::vector<std::string> names;
  for (int i = 0; i < nref_; i++) names.push_back(P + strf("control_noise_refiner.%d.", i));
  for (int i = 0; i < main_; i++) names.push_back(P + strf("control_layers.%d.", i));
  {
    std::vector<std::string> ada;
    for (auto& b : names) ada.push_back(b + "adaLN_modulation.0");
    ada_ = load_linear_placed(st, ada, keep, true, {});
    if (ada_.N != (int)names.size() * 4 * D_) FAIL("%s: unexpected block modulation", path.c_str());
  }
  F_ = linear_nk(st, names[0] + "feed_forward.w2").second;
  run_.resize(names.size());
  after_.resize(names.size());
  std::vector<std::vector<std::vector<LinearSpec>>> specs(1);
  std::vector<std::vector<Linear*>> to;
  for (size_t i = 0; i < names.size(); i++) {
    specs[0].push_back(zimage_block_specs(st, names[i]));
    to.push_back(lins(run_[i]));
    // (16-bit whatever the blocks are: it reads the stream itself, whose largest numbers would leave nothing of a row in 8 bits)
    if (st.has(names[i] + "after_proj.weight")) after_[i] = load_linear(st, names[i] + "after_proj", keep);
  }
  std::vector<std::vector<size_t>> per(1);
  for (auto [p, n] : {std::pair<const char*, int>{"control_noise_refiner.", nref_}, {"control_layers.", main_}}) {
    const std::vector<size_t> b = block_bytes(st, P + p, n, conv, "adaLN_modulation");
    per[0].insert(per[0].end(), b.begin(), b.end());
  }
  for (size_t i = 0; i < names.size(); i++) per[0][i] -= std::min(per[0][i], after_[i].bytes());
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs[0][0]);
  fit.what = title();
  const BlockPlan placed = plan_blocks(st, specs, conv, per, {1.0}, fit, rows);
  stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs[0]), std::move(to), placed.pack[0]), placed.streamed[0], true);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    std::vector<float>* const dst[4] = {&norms_.n1, &norms_.n2, &norms_.n3, &norms_.n4};
    for (size_t i = 0; i < run_.size(); i++) stack_.load((int)i), zimage_block_norms(st, names[i], D_, true, run_[i].qn, run_[i].kn, dst);
  }
  batch.wait();
  sync();
  device_trim();
  for (size_t i = 0; i < run_.size(); i++)
    if (!stack_.streamed((int)i)) {
      stack_.here((int)i);
      std::vector<const Linear*> pr;
      for (Linear* l : lins(run_[i])) pr.push_back(l);
      gg_calibrate(*gg_scope.tune, pr, path);
      break;
    }
  stack_.finish();
  bytes_ = stack_.slot_bytes() + in_.bytes() + before_.bytes() + before_ref_.bytes() + ada_.bytes();
  for (size_t i = 0; i < run_.size(); i++) {
    bytes_ += after_[i].bytes();
    for (Linear* l : lins(run_[i])) bytes_ += l->bytes();
  }
  finish_load(path, conv);
  LOGI("Z-Image ControlNet loaded from %s: %d + %d blocks%s, %s, %.2f GiB on GPU, %d blocks streamed, %.0f ms", path.c_str(), nref_, main_,
       plain_ ? " (1.0)" : twice_ ? " (2.0: run twice)" : "", kern::dt_name(weight_type()), bytes_ / 1073741824.0, streamed_blocks(), t.ms());
}

void ZImageControl::unload() {
  stack_.clear();
  run_.clear();
  after_.clear();
  for (Linear* l : {&in_, &before_ref_, &before_, &ada_}) *l = Linear();
  norms_.clear();
  mods_.clear();
  nref_ = main_ = 0;
  plain_ = twice_ = false;
  ImageDiT::unload();
}

DBuf ZImageControl::rows(const float* given, int T, int I, const DBuf& pad) const {
  if (!loaded_) FAIL("ControlNet not loaded");
  DBuf out((size_t)I * D_ * 4, false);
  embed(in_, given, T, out.as<float>());
  copy_rows(out.as<float>() + (size_t)T * D_, pad.get(), (size_t)(I - T) * D_ * 4);
  return out;
}

ZImageControl::Stream ZImageControl::start(const DBuf& given, float strength, float sigma, const std::vector<float>& e, int I, int M) {
  if (given.size() != (size_t)I * D_ * 4) FAIL("a ControlNet's rows are for another picture");
  if (mods_.size() > 64) mods_.clear();
  // (the time embedding is the DiT's: a LoRA on it reaches this net too)
  std::string key = strf("%a|", sigma);
  key.append((const char*)e.data(), e.size() * 4);
  auto it = mods_.find(key);
  if (it == mods_.end()) it = mods_.emplace(key, make_mod(norms_, linear_vec(ada_, e, false).data(), (int)run_.size(), D_)).first;
  Stream s;
  s.net = this;
  s.given = &given;
  s.m = &it->second;
  s.I = I;
  s.M = M;
  s.c = DBuf((size_t)M * D_ * 4);
  s.gate = upload(std::vector<float>(D_, strength));
  return s;
}

void ZImageControl::run(Stream& s, int b0, int b1, int M, const float* cs, Work& w) {
  run_blocks(run_, stack_, b0, b1, s.c.as<float>(), M, {{0, M, s.m}}, cs, w, "c");
}

void ZImageControl::add(const Linear& lin, const float* c, int M, float* x, const DBuf* gate, Work& w) {
  quant_act_seg(w.qb, c, D_, M, D_, 0, M, kern::Pro::F32, nullptr, nullptr, 0.f, lin, act_.one);
  kern::GemmOut o;
  o.out = x; o.ldo = D_; o.mode = gate ? kern::OutMode::ResidGateF32 : kern::OutMode::AddF32;
  if (gate) o.gate = gate->as<float>();
  linear_rows(lin, w.qb, 0, M, o);
}

void ZImageControl::refine_start(Stream& s, const float* x, const float* cs, Work& w) {
  copy_rows(s.c.get(), plain_ ? s.given->get() : x, (size_t)s.I * D_ * 4);
  if (plain_) return run(s, 0, nref_, s.I, cs, w);
  add(before_ref_, s.given->as<float>(), s.I, s.c.as<float>(), nullptr, w);
}

bool ZImageControl::refine(Stream& s, int l, const float* cs, Work& w) {
  s.skip = -1;
  if (plain_ || l >= (twice_ ? main_ : nref_)) return false;
  run(s, l, l + 1, s.I, cs, w);
  s.skip = l;
  return true;
}

void ZImageControl::refine_end(Stream& s, const float* cs, Work& w) {
  s.skip = -1;
  if (twice_) run(s, 2, main_, s.I, cs, w);
}

void ZImageControl::enter(Stream& s, const float* x, const float* text, Work& w) {
  // [stream | text] through before_proj, onto the DiT's rows
  copy_rows(s.c.as<float>() + (size_t)s.I * D_, text, (size_t)(s.M - s.I) * D_ * 4);
  DBuf c((size_t)s.M * D_ * 4);
  copy_rows(c.get(), x, c.size());
  add(before_, s.c.as<float>(), s.M, c.as<float>(), nullptr, w);
  s.c = std::move(c);
  s.next = 0;
}

void ZImageControl::step(Stream& s, int l, int n, const float* cs, Work& w) {
  s.skip = -1;
  if (!beside(l, n)) return;
  const int k = l / (n / main_);
  // (blocks a step cache passed over: their skips are in what it reused)
  if (s.next <= k) run(s, nref_ + s.next, nref_ + k + 1, s.M, cs, w);
  s.next = k + 1;
  s.skip = nref_ + k;
}

void ZImageControl::join(Stream& s, float* x, int M, Work& w) {
  if (s.skip < 0) return;
  add(after_[s.skip], s.c.as<float>(), M, x, &s.gate, w);
  s.skip = -1;
}

}  // namespace korat
