// Small helpers S3Gen's parts share.
#pragma once
#include <algorithm>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/s3gen.h"
#include "runtime/ops.h"

namespace korat::s3 {

inline DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
inline int up_to(int n, int k) { return (n + k - 1) / k * k; }
// a vector the kernels read by whole groups of 64
inline DBuf vec(std::vector<float> v) {
  v.resize((size_t)up_to((int)v.size(), 64), 0.f);
  return upload_vec1d(std::move(v));
}
// LayerNorm; by: a factor over its result
inline S3Norm norm(const SafeTensors& st, const std::string& name, float eps, float by = 1.f) {
  S3Norm n;
  std::vector<float> w = st.to_f32(name + ".weight"), b = st.to_f32(name + ".bias");
  for (auto* v : {&w, &b}) for (float& x : *v) x *= by;
  n.C = (int)w.size(); n.eps = eps;
  n.w = vec(std::move(w)); n.b = vec(std::move(b));
  return n;
}
inline Conv1dLayer linear(const SafeTensors& st, const std::string& name, bool kept = false) {
  const auto& sh = st.info(name + ".weight").shape;
  return make_linear1d(st.to_f32(name + ".weight"), st.has(name + ".bias") ? st.to_f32(name + ".bias") : std::vector<float>(), (int)sh[0], (int)sh[1], kept);
}
// several linears of one input as one; a missing bias: zeros. kept: make_linear1d's
inline Conv1dLayer linears(const SafeTensors& st, const std::vector<std::string>& names, const std::vector<float>& more = {}, bool kept = false) {
  std::vector<float> w, b;
  int K = 0;
  for (auto& n : names) {
    const std::vector<float> x = st.to_f32(n + ".weight");
    const auto& sh = st.info(n + ".weight").shape;
    K = (int)sh[1];
    w.insert(w.end(), x.begin(), x.end());
    std::vector<float> y = st.has(n + ".bias") ? st.to_f32(n + ".bias") : std::vector<float>((size_t)sh[0], 0.f);
    b.insert(b.end(), y.begin(), y.end());
  }
  for (size_t i = 0; i < more.size(); i++) b[i] += more[i];  // (added to the first one's)
  return make_linear1d(w, b, (int)b.size(), K, kept);
}
inline void run(const Conv1dLayer& l, const float* x, int B, int L, float* y, const float* resid = nullptr) {
  kern::Conv1dStep c = l.step(x, B, L);
  c.y = y; c.resid = resid;
  run_conv1d(c);
}
// ... with an activation behind it
inline void run(const Conv1dLayer& l, const float* x, int B, int L, float* sy, kern::Act1d act, float a = 0.f, const float* resid = nullptr, const float* ab = nullptr) {
  kern::Conv1dStep c = l.step(x, B, L);
  c.sy = sy; c.act = act; c.cap = a; c.resid = resid; c.ab = ab;
  run_conv1d(c);
}
inline void layer_norm(const S3Norm& n, const float* x, int B, int T, float* y, kern::NormAct act = kern::NormAct::None, const float* e = nullptr) {
  kern::NormAct1d a;
  a.x = x; a.y = y; a.w = n.w.as<float>(); a.b = n.b.as<float>(); a.e = e; a.B = B; a.C = n.C; a.T = T; a.eps = n.eps; a.act = (int)act;
  kern::norm_act1d(a, st_main());
}
// y = W x + b on the host
inline std::vector<float> times(const std::vector<float>& w, const std::vector<float>& b, const std::vector<float>& x) {
  const size_t K = x.size(), N = w.size() / K;
  std::vector<float> y(N);
  for (size_t r = 0; r < N; r++) {
    const float* p = &w[r * K];
    double s[4] = {};
    size_t i = 0;
    for (; i + 4 <= K; i += 4) for (int j = 0; j < 4; j++) s[j] += (double)p[i + j] * x[i + j];
    for (; i < K; i++) s[0] += (double)p[i] * x[i];
    y[r] = (float)((s[0] + s[1]) + (s[2] + s[3]) + (b.empty() ? 0.0 : (double)b[r]));
  }
  return y;
}
inline void copy(float* to, const float* from, int64_t n) { HIP_CHECK(hipMemcpyAsync(to, from, (size_t)n * 4, hipMemcpyDeviceToDevice, st_main())); }

}  // namespace korat::s3
