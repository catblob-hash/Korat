#include "models/yue2_ears.h"
#include <algorithm>
#include <cmath>
#include "arch/speech.h"
#include "runtime/ops.h"

namespace korat {

bool Yue2Ears::is(const SafeTensors& st) { return st.has("inp.weight") && st.has("pos") && st.has("enc.layers.0.self_attn.in_proj_weight") && st.has("head.weight"); }

void Yue2Ears::unload() {
  mert_.unload();
  vit_.unload();
  in_ = Linear(); head_ = Linear();
  path_.clear();
}

void Yue2Ears::load(const std::string& path, const std::string& mert, const StagePrec& prec, size_t reserve) {
  unload();
  Timer timer;
  auto stp = std::make_shared<SafeTensors>(path);
  if (!is(*stp)) FAIL("%s turns no sound into YuE2's codes", path.c_str());
  auto enc = std::make_shared<SafeTensors>(mert);
  if (!mert2_names(*enc) || enc->has("decoder.layers.0.fc1.weight")) FAIL("%s is not MERT-v2-FullSong as it was published", mert.c_str());
  asked_ = prec_ = prec;
  mert_.load(enc, prec, reserve);
  if (mert_.layers() < kState) FAIL("%s: %d blocks", mert.c_str(), mert_.layers());
  int L = 0;
  for (; stp->has(strf("enc.layers.%d.linear1.weight", L)); L++) {
    const std::string a = strf("enc.layers.%d.self_attn.in_proj", L);
    stp->alias(a + ".weight", a + "_weight");
    stp->alias(a + ".bias", a + "_bias");
  }
  const WConv conv = prec.conv(WT::BF16);
  in_ = load_linear(*stp, "inp", conv);
  head_ = load_linear(*stp, "head", conv);
  pos_ = stp->to_f32("pos");
  VitNames nm;
  nm.block = "enc.layers.";
  nm.norm1 = "norm1"; nm.norm2 = "norm2";
  nm.qkv = {"self_attn.in_proj"};
  nm.out = "self_attn.out_proj"; nm.up = {"linear1"}; nm.down = "linear2";
  VitShape sh;
  sh.heads = 8; sh.eps = 1e-5f;
  vit_.load(stp, nm, sh, prec, reserve, "YuE2's ears");
  norm_.load(*stp, "norm", 1e-5f);
  if (vit_.dim() != kDim || in_.K != Mert2::kDim || in_.N != kDim || head_.N != kCodes || pos_.size() != (size_t)kWindow * kDim) FAIL("%s: a head of another size", path.c_str());
  path_ = path;
  parent_ = mert;
  LOGI("what hears YuE2's codes loaded from %s: %d layers, %.2f GiB with MERT-v2, %.0f ms", path.c_str(), L, bytes() / 1073741824.0, timer.ms());
}

std::vector<float> Yue2Ears::features(const float* pcm, int64_t n, const std::function<bool()>& go) {
  constexpr int64_t piece = (int64_t)30 * Mert2::kRate;
  constexpr int C = Mert2::kDim;
  std::vector<float> rows;
  for (int64_t s = 0; s < n; s += piece) {
    const int64_t have = std::min(piece, n - s);
    if (have < Mert2::kRate) break;                                // (a last piece under a second is left out)
    if (go && !go()) return {};
    const float* o = mert_.run(pcm + s, have, kState);
    const int M = Mert2::rows(have);
    const std::vector<float> a = download<float>(o, (size_t)M * mert_.ld());
    for (int m = 0; m < M; m++) rows.insert(rows.end(), a.begin() + (size_t)m * mert_.ld(), a.begin() + (size_t)m * mert_.ld() + C);
  }
  const int from = (int)(rows.size() / C), T = (int)std::rint((double)n / Mert2::kRate * Mert2::kRowsPerSecond);
  if (!from || !T) FAIL("a recording of less than a second");
  std::vector<float> out((size_t)T * C);
  const double scale = (double)from / T;
  for (int t = 0; t < T; t++) {                                    // (torch's interpolate, linear, corners not aligned)
    const double at = std::max(0.0, (t + 0.5) * scale - 0.5);
    const int a = std::min((int)at, from - 1), b = std::min(a + 1, from - 1);
    const float w = (float)(at - a);
    for (int c = 0; c < C; c++) out[(size_t)t * C + c] = (1.f - w) * rows[(size_t)a * C + c] + w * rows[(size_t)b * C + c];
  }
  for (int c = 0; c < C; c++) {
    double sum = 0, sq = 0;
    for (int t = 0; t < T; t++) sum += out[(size_t)t * C + c];
    const double mean = sum / T;
    for (int t = 0; t < T; t++) { const double d = out[(size_t)t * C + c] - mean; sq += d * d; }
    const double by = 1 / (std::sqrt(sq / T) + 1e-5);
    for (int t = 0; t < T; t++) out[(size_t)t * C + c] = (float)((out[(size_t)t * C + c] - mean) * by);
  }
  return out;
}

std::vector<int> Yue2Ears::codes(const std::vector<float>& x, const std::function<bool()>& go) {
  constexpr int C = Mert2::kDim, W = kWindow, kSide = 8;           // (so many windows side by side: none sees another)
  const int T = (int)(x.size() / C), past = std::max(0, T - W);    // rows behind the first window
  // A window every half of one, the last moved back until it ends with the rows
  std::vector<int> starts(1 + (past + W / 2 - 1) / (W / 2));
  for (size_t i = 0; i < starts.size(); i++) starts[i] = std::min((int)i * (W / 2), past);
  // the first row a window answers for: near its ends it knows one side only, so each takes over a quarter behind its start and keeps the rows until the next one does
  auto from = [&](size_t i) { return i == starts.size() ? T : i ? starts[i] + W / 4 : 0; };
  std::vector<int> out(T, 0);
  const int64_t ld = vit_.ldx();
  Vit::Work work;
  for (size_t i0 = 0; i0 < starts.size(); i0 += kSide) {
    if (go && !go()) return {};
    const int B = (int)std::min<size_t>(kSide, starts.size() - i0), M = B * W;
    std::vector<uint16_t> in((size_t)M * C, 0);
    std::vector<float> h((size_t)M * ld, 0.f);
    std::vector<int> lo(M), hi(M);
    for (int b = 0; b < B; b++)
      for (int r = 0; r < W; r++) {
        const int t = starts[i0 + b] + r, m = b * W + r;
        lo[m] = b * W; hi[m] = b * W + W;
        for (int c = 0; c < C && t < T; c++) in[(size_t)m * C + c] = f2bf(x[(size_t)t * C + c]);
        std::copy_n(&pos_[(size_t)r * kDim], kDim, &h[(size_t)m * ld]);
      }
    DBuf in_d = upload(in), h_d = upload(h), y((size_t)M * kDim * 2), l((size_t)M * head_.N * 4), pick((size_t)M * 4);
    kern::GemmOut o;
    o.out = h_d.get(); o.ldo = ld; o.mode = kern::OutMode::AddF32;
    linear_any(in_, in_d.as<bf16_t>(), C, M, o, prec_.act(in_.wt));
    vit_.run(h_d.as<float>(), vit_.seq(M, {}, B > 1 ? lo : std::vector<int>(), B > 1 ? hi : std::vector<int>()), 0, vit_.layers(), work);
    norm_.run(h_d.as<float>(), ld, M, kDim, y.as<bf16_t>(), kDim);
    o = kern::GemmOut();
    o.out = l.get(); o.ldo = head_.N; o.mode = kern::OutMode::StoreF32;
    linear_any(head_, y.as<bf16_t>(), kDim, M, o, prec_.act(head_.wt));
    kern::argmax_rows(l.as<float>(), head_.N, M, kCodes, pick.as<int>(), st_main());
    const std::vector<int> best = download<int>(pick.get(), M);
    for (int b = 0; b < B; b++) {
      const size_t i = i0 + b;
      for (int t = from(i); t < from(i + 1); t++) out[t] = best[b * W + t - starts[i]];
    }
  }
  return out;
}

std::vector<int> Yue2Ears::run(const float* pcm, int64_t n, const std::function<bool()>& go) {
  const std::vector<float> x = features(pcm, n, go);
  mert_.release();
  return x.empty() ? std::vector<int>() : codes(x, go);
}

}  // namespace korat
