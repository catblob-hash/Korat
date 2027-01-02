#include "models/ltx_duration.h"
#include <algorithm>
#include <cmath>
#include "core/common.h"
#include "core/safetensors.h"

namespace korat {

namespace {
struct Lin {
  std::vector<float> w, b;
  int N = 0, K = 0;
  void run(const float* x, float* y) const {
    for (int n = 0; n < N; n++) {
      double s = b.empty() ? 0.0 : b[n];
      const float* r = &w[(size_t)n * K];
      for (int k = 0; k < K; k++) s += (double)r[k] * x[k];
      y[n] = (float)s;
    }
  }
};
}  // namespace

double ltx_duration(const std::string& path, const std::vector<float>& video, const std::vector<float>& audio) {
  SafeTensors st(path);
  std::string pre;
  for (const char* p : {"duration_head.", "model.duration_head.", ""})
    if (st.has(std::string(p) + "video_input_proj.weight")) { pre = p; break; }
  if (!st.has(pre + "video_input_proj.weight")) FAIL("%s is not LTX's duration head", path.c_str());
  auto lin = [&](const std::string& n) {
    Lin l;
    l.w = st.to_f32(pre + n + ".weight");
    l.b = st.to_f32(pre + n + ".bias");
    l.N = (int)l.b.size();
    l.K = (int)(l.w.size() / std::max<size_t>(1, l.b.size()));
    if (!l.N || (size_t)l.N * l.K != l.w.size()) FAIL("%s: %s has %zu values", path.c_str(), n.c_str(), l.w.size());
    return l;
  };
  // ---- both streams' rows to one width, with a vector that says which
  std::vector<float> t;
  int D = 0;
  for (int a = 0; a < 2; a++) {
    const std::vector<float>& x = a ? audio : video;
    if (x.empty()) continue;
    const std::string n = a ? "audio" : "video";
    const Lin l = lin(n + "_input_proj");
    const std::vector<float> e = st.to_f32(pre + n + "_modality_emb");
    D = l.N;
    if (x.size() % l.K || (int)e.size() != D) FAIL("%s: text rows of another model", path.c_str());
    const size_t L = x.size() / l.K, at = t.size();
    t.resize(at + L * D);
    for (size_t i = 0; i < L; i++) {
      l.run(&x[i * l.K], &t[at + i * D]);
      for (int c = 0; c < D; c++) t[at + i * D + c] += e[c];
    }
  }
  if (t.empty()) FAIL("no text rows");
  // ---- learnt queries over them (torch's MultiheadAttention, 4 heads), then two layers
  constexpr int H = 4;
  const std::vector<float> q0 = st.to_f32(pre + "attention_pooler.query_tokens"), iw = st.to_f32(pre + "attention_pooler.cross_attn.in_proj_weight"),
                           ib = st.to_f32(pre + "attention_pooler.cross_attn.in_proj_bias");
  if (D % H || q0.size() % D || iw.size() != (size_t)3 * D * D || ib.size() != (size_t)3 * D) FAIL("%s: an unexpected pooler", path.c_str());
  const Lin out = lin("attention_pooler.cross_attn.out_proj"), h1 = lin("mlp_hidden"), h2 = lin("mlp_out");
  auto part = [&](int i) {
    Lin l;
    l.N = l.K = D;
    l.w.assign(iw.begin() + (size_t)i * D * D, iw.begin() + (size_t)(i + 1) * D * D);
    l.b.assign(ib.begin() + (size_t)i * D, ib.begin() + (size_t)(i + 1) * D);
    return l;
  };
  const Lin wq = part(0), wk = part(1), wv = part(2);
  const size_t L = t.size() / D, Q = q0.size() / D, hd = D / H;
  std::vector<float> k(t.size()), v(t.size()), pooled(q0.size());
  for (size_t i = 0; i < L; i++) wk.run(&t[i * D], &k[i * D]), wv.run(&t[i * D], &v[i * D]);
  for (size_t j = 0; j < Q; j++) {
    std::vector<float> q(D), y(D);
    wq.run(&q0[j * D], q.data());
    for (int h = 0; h < H; h++) {
      std::vector<double> s(L);
      double top = -1e300, sum = 0;
      for (size_t i = 0; i < L; i++) {
        for (size_t c = 0; c < hd; c++) s[i] += (double)q[h * hd + c] * k[i * D + h * hd + c];
        s[i] /= sqrt((double)hd);
        top = std::max(top, s[i]);
      }
      for (double& x : s) sum += x = exp(x - top);
      for (size_t c = 0; c < hd; c++) {
        double o = 0;
        for (size_t i = 0; i < L; i++) o += s[i] * v[i * D + h * hd + c];
        y[h * hd + c] = (float)(o / sum);
      }
    }
    out.run(y.data(), &pooled[j * D]);
  }
  if ((size_t)h1.K != pooled.size() || h2.K != h1.N || h2.N != 1) FAIL("%s: an unexpected head", path.c_str());
  std::vector<float> x(h1.N);
  h1.run(pooled.data(), x.data());
  for (float& c : x) c = (float)(0.5 * c * (1.0 + tanh(sqrt(2.0 / M_PI) * (c + 0.044715 * (double)c * c * c))));
  float o = 0;
  h2.run(x.data(), &o);
  return exp((double)o);
}

}  // namespace korat
