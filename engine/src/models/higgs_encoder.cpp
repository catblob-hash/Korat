// Higgs audio tokenizer v2, encoder: see higgs_encoder.h.
#include "models/higgs_encoder.h"
#include "core/os.h"
#include "runtime/ops.h"

namespace korat {

bool HiggsAudioEncoder::is_higgs(const SafeTensors& st) {
  return st.has("quantizer.quantizers.0.project_in.weight") && st.has("semantic_model.encoder.layer_norm.weight") && st.has("encoder_semantic.conv.weight") &&
         st.has("acoustic_encoder.snake1.alpha") && st.has("fc.weight");
}

void HiggsAudioEncoder::load(const std::string& path) {
  unload();
  Timer t;
  SafeTensors st(path);
  if (!is_higgs(st)) FAIL("%s has no encoder of the Higgs audio tokenizer v2: a voice cannot be read", path.c_str());
  dac_.load(st, "acoustic_encoder.");
  hub_.load(st, "semantic_model.");
  const std::string e = "encoder_semantic.";
  sem_ = load_conv1d(st, e + "conv", 1, false, 2);
  // (it reads every second row of HuBERT's: the same convolution with both steps doubled)
  sem_.pads = 0; sem_.dil = 2; sem_.in_off = -(sem_.taps / 2) * 2;
  for (int b = 0; st.has(e + strf("conv_blocks.%d.conv.weight", b)); b++) {
    const std::string p = e + strf("conv_blocks.%d.", b);
    Block B;
    for (int u = 0; st.has(p + strf("res_units.%d.conv1.weight", u)); u++)
      B.units.push_back({load_conv1d(st, p + strf("res_units.%d.conv1", u)), load_conv1d(st, p + strf("res_units.%d.conv2", u))});
    B.conv = load_conv1d(st, p + "conv");
    if (B.units.empty() || B.conv.cin != hub_.width() || B.conv.cout != hub_.width()) FAIL("%s: unexpected convolutions behind HuBERT", path.c_str());
    blocks_.push_back(std::move(B));
  }
  auto mat = [&](const std::string& p) {
    RvqSearch::Mat m;
    const auto& s = st.info(p + ".weight").shape;
    m.n = (int)s[0]; m.k = (int)s[1];
    m.w = st.to_f32(p + ".weight");
    if (st.has(p + ".bias")) m.b = st.to_f32(p + ".bias");
    return m;
  };
  const RvqSearch::Mat fc = mat("fc");
  fc_ = make_linear1d(fc.w, fc.b, fc.n, fc.k);
  if (fc.k != dac_.channels() + hub_.width()) FAIL("%s: a linear over %d values for %d + %d", path.c_str(), fc.k, dac_.channels(), hub_.width());
  std::vector<std::vector<float>> books;
  std::vector<RvqSearch::Mat> in, out;
  int V = 0;
  for (int q = 0; st.has(strf("quantizer.quantizers.%d.codebook.embed", q)); q++) {
    const std::string p = strf("quantizer.quantizers.%d.", q);
    V = (int)st.info(p + "codebook.embed").shape[0];
    books.push_back(st.to_f32(p + "codebook.embed"));
    in.push_back(mat(p + "project_in"));
    out.push_back(mat(p + "project_out"));
  }
  rvq_.build(std::move(books), V, in, out);
  first_ = make_linear1d(rvq_.first().w, rvq_.first().b, rvq_.first().n, rvq_.first().k);
  sync();
  bytes_ = dac_.bytes() + hub_.bytes() + sem_.bytes() + fc_.bytes() + first_.bytes() + rvq_.bytes();
  for (auto& B : blocks_) {
    bytes_ += B.conv.bytes();
    for (auto& u : B.units) bytes_ += u.c1.bytes() + u.c2.bytes();
  }
  LOGI("Higgs audio encoder loaded from %s: %.0f MB, %.0f ms", path.c_str(), bytes_ / 1048576.0, t.ms());
}

std::vector<int> HiggsAudioEncoder::encode(const std::vector<float>& x) const {
  if (!loaded()) FAIL("the audio encoder is not loaded");
  if (x.empty() || x.size() % kHop) FAIL("a voice of %zu samples: not whole frames of %d", x.size(), kHop);
  const int T = (int)(x.size() / kHop), A = dac_.channels(), S = hub_.width();
  auto see = [&](const char* n, const float* v, int C, int L) {
    if (tap) tap(n, download<float>(v, (size_t)C * L).data(), C, L);
  };
  DBuf all((size_t)(A + S) * T * 4);
  {
    DBuf in = upload(x);
    // (officially padded by half a frame when both halves would not agree in length: with whole frames they do)
    if (dac_.out_len((int)x.size()) != T) FAIL("a DAC encoder that makes %d frames of %d", dac_.out_len((int)x.size()), T);
    DBuf a = dac_.encode(in.as<float>(), 1, (int)x.size());
    see("acoustic", a.as<float>(), A, T);
    HIP_CHECK(hipMemcpyAsync(all.get(), a.get(), (size_t)A * T * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  {
    std::vector<float> low = resample(x, kRate, 16000);
    low.insert(low.begin(), 160, 0.f);
    low.resize(low.size() + 160, 0.f);
    int T2 = 0;
    DBuf m = hub_.mean_states(low, T2);
    see("states", m.as<float>(), S, T2);
    if ((T2 + 1) / 2 != T) FAIL("HuBERT made %d rows of %d frames", T2, T);
    const size_t n = (size_t)S * T * 4;
    DBuf y(n), sy(n), y2(n), tmp(n);
    auto elu = [](kern::Conv1dStep& c, DBuf& to) { c.act = kern::Act1d::Elu; c.cap = 1.f; c.sy = to.as<float>(); };
    kern::Conv1dStep c = sem_.step(m.as<float>(), 1, T2);
    c.N = T;
    c.y = y.as<float>();
    elu(c, sy);
    run_conv1d(c);
    for (size_t b = 0; b < blocks_.size(); b++) {
      const Block& B = blocks_[b];
      const bool end = b + 1 == blocks_.size();
      for (size_t u = 0; u < B.units.size(); u++) {
        c = B.units[u].c1.step(sy.as<float>(), 1, T);
        elu(c, tmp);
        run_conv1d(c);
        c = B.units[u].c2.step(tmp.as<float>(), 1, T);
        c.resid = y.as<float>(); c.y = y2.as<float>();
        if (u + 1 < B.units.size()) elu(c, sy);
        run_conv1d(c);
        std::swap(y, y2);
      }
      c = B.conv.step(y.as<float>(), 1, T);
      c.y = end ? all.as<float>() + (size_t)A * T : y2.as<float>();
      if (!end) elu(c, sy);
      run_conv1d(c);
      std::swap(y, y2);
    }
    see("semantic", all.as<float>() + (size_t)A * T, S, T);
  }
  const int Q = rvq_.levels(), K = first_.cout;
  DBuf z((size_t)fc_.cout * T * 4), p((size_t)K * T * 4);
  kern::Conv1dStep c = fc_.step(all.as<float>(), 1, T);
  c.y = z.as<float>();
  run_conv1d(c);
  see("joined", z.as<float>(), fc_.cout, T);
  c = first_.step(z.as<float>(), 1, T);
  c.y = p.as<float>();
  run_conv1d(c);
  std::vector<int> codes = rvq_.search(p.as<float>(), T);
  if ((int)codes.size() != T * Q) FAIL("%zu codes for %d frames", codes.size(), T);
  return codes;
}

}  // namespace korat
