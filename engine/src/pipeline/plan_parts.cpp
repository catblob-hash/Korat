#include "pipeline/plan_parts.h"
#include <algorithm>
#include <cstring>
#include "core/common.h"
#include "arch/kernels.h"
#include "core/parallel.h"
#include "llm/planner.h"
#include "llm/rows.h"
#include "llm/weights.h"
#include "models/rows.h"
#include "pipeline/engine_util.h"
#include "pipeline/row_ops.h"
#include "runtime/runtime.h"

namespace korat::plan {

namespace {
// y = a b: [N][K] [K][M], sums in fp64
std::vector<float> product(const std::vector<float>& a, const std::vector<float>& b, size_t N, size_t K, size_t M) {
  std::vector<float> y(N * M);
  parallel_ranges((int64_t)N, 16, [&](int64_t from, int64_t to) {
    std::vector<double> s(M);
    for (size_t n = (size_t)from; n < (size_t)to; n++) {
      std::fill(s.begin(), s.end(), 0.0);
      for (size_t k = 0; k < K; k++) {
        const double f = a[n * K + k];
        const float* r = &b[k * M];
        for (size_t m = 0; m < M; m++) s[m] += f * r[m];
      }
      for (size_t m = 0; m < M; m++) y[n * M + m] = (float)s[m];
    }
  });
  return y;
}
struct Flat { std::vector<float> w; size_t N = 0, K = 0; };
Flat matrix(const SafeTensors& st, const json& x) {
  const std::string n = x.at("w").get<std::string>();
  const std::vector<int64_t>& sh = st.info(n).shape;
  std::vector<float> v = st.to_f32(n);
  Flat f;
  f.N = (size_t)sh.at(0); f.K = v.size() / std::max<size_t>(f.N, 1);
  if (sh.size() < 2 || !f.N || f.N * f.K != v.size()) FAIL("%s: no matrix", n.c_str());
  if (x.value("across", false)) {
    std::vector<float> t(v.size());
    for (size_t i = 0; i < f.N; i++) for (size_t k = 0; k < f.K; k++) t[k * f.N + i] = v[i * f.K + k];
    v = std::move(t);
    std::swap(f.N, f.K);
  }
  const size_t from = x.value("from", (size_t)0), some = x.value("n", f.K);
  if (from > f.K || some < 1 || some > f.K - from) FAIL("%s: columns it does not have", n.c_str());
  if (some != f.K) {
    std::vector<float> t(f.N * some);
    for (size_t i = 0; i < f.N; i++) std::copy_n(&v[i * f.K + from], some, &t[i * some]);
    v = std::move(t);
    f.K = some;
  }
  f.w = std::move(v);
  return f;
}

// a convolution over images of a file as torch has it: [out][in][times][bins], a transposed one [in][out][times][bins]
struct Taps { std::vector<float> w; int64_t shape[4]; };
Taps taps(const SafeTensors& st, const std::string& of, bool back, int sy, int sx) {
  Taps t;
  const std::string split = of.substr(0, of.rfind('.')) + ".upsample.weight";
  if (back && !st.has(of + ".weight") && st.has(split)) {

    const std::vector<float> v = st.to_f32(split);
    const size_t c = (size_t)st.info(split).shape.at(1), kh = (size_t)std::max(3, 2 * sy), kw = (size_t)std::max(3, 2 * sx);
    struct Phase { size_t slot; std::vector<size_t> taps; };
    const auto cut = [](int s) {
      if (s == 1) return std::vector<Phase>{{0, {2, 1, 0}}};
      std::vector<Phase> l;
      for (size_t k = 0, pad = (size_t)s / 2; k < (size_t)s; k++) l.push_back({(k + pad) % s, k < pad ? std::vector<size_t>{k + pad + s, k + pad} : std::vector<size_t>{k + pad, k + pad - s}});
      return l;
    };
    const std::vector<Phase> py = cut(sy), px = cut(sx);
    const size_t T = py[0].taps.size(), F = px[0].taps.size();
    if (v.size() != c * sy * sx * c * T * F) FAIL("%s: another shape than a convolution's", split.c_str());
    t.w.assign(c * c * kh * kw, 0.f);
    for (size_t o = 0; o < c; o++)
      for (const Phase& a : py)
        for (const Phase& b : px)
          for (size_t y = 0; y < T; y++)
            for (size_t x = 0; x < F; x++)
              for (size_t i = 0; i < c; i++) t.w[((i * c + o) * kh + a.taps[y]) * kw + b.taps[x]] = v[(((b.slot + sx * (a.slot + sy * o)) * c + i) * T + y) * F + x];
    const int64_t s[4] = {(int64_t)c, (int64_t)c, (int64_t)kh, (int64_t)kw};
    std::copy_n(s, 4, t.shape);
    return t;
  }
  std::vector<int64_t> s = st.info(of + ".weight").shape;
  std::vector<float> v = st.to_f32(of + ".weight");
  if (s.size() == 2) s = {s[0], s[1], 1, 1};
  if (s.size() != 4) FAIL("%s: no convolution over images", of.c_str());
  // (the makers' own files have the inputs last in both kinds: [out][times][bins][in]. Taps are few, channels are not)
  if (s[1] >= 16) {
    t.w = std::move(v);
    std::copy_n(s.begin(), 4, t.shape);
    return t;
  }
  const size_t co = (size_t)s[0], kh = (size_t)s[1], kw = (size_t)s[2], ci = (size_t)s[3];
  t.w.resize(v.size());
  for (size_t o = 0; o < co; o++)
    for (size_t y = 0; y < kh; y++)
      for (size_t x = 0; x < kw; x++)
        for (size_t i = 0; i < ci; i++) t.w[(((back ? i * co + o : o * ci + i)) * kh + y) * kw + x] = v[((o * kh + y) * kw + x) * ci + i];
  const int64_t to[4] = {(int64_t)(back ? ci : co), (int64_t)(back ? co : ci), (int64_t)kh, (int64_t)kw};
  std::copy_n(to, 4, t.shape);
  return t;
}
}  // namespace

void load_parts(const Parts& p) {
  Model& m = p.m;
  const auto each = [&](const char* kind, auto&& f) {
    if (const auto at = p.j.find("matrices"); at != p.j.end())
      for (auto& [name, x] : at->items()) if (x.value("kind", "") == kind) f(name, x);
  };
  const auto fresh = [&](const std::string& name) { if (m.data.count(name) || m.weights.count(name)) FAIL("%s: two things of one name", name.c_str()); };
  const auto keep = [&](const std::string& name, DBuf d) { fresh(name); m.bytes += d.size(); m.data[name] = std::move(d); };
  const auto put = [&](const std::string& name, std::shared_ptr<Matrix> w) {
    fresh(name);
    m.bytes += w->lin.bytes();
    Weight& to = m.weights[name];
    to.w.kind = -1;
    to.w.shape[0] = w->words ? w->words->of.rows : w->host ? w->host->N : w->lin.N; to.w.shape[1] = w->words ? w->words->of.cols : w->host ? w->host->K : w->lin.K;
    to.w.own = w.get();
    to.matrix = std::move(w);
  };
  const auto rows_of = [&](const json& x) {
    std::shared_ptr<std::vector<int>> r;
    if (!x.contains("rows")) return r;
    const uint64_t at = x["rows"].at(0).get<uint64_t>(), n = x["rows"].at(1).get<uint64_t>();
    if (at % 4 || n > p.size / 4 || at > p.size - n * 4) FAIL("the order of a matrix' rows is not in the data that came with it");
    r = std::make_shared<std::vector<int>>((size_t)n);
    memcpy(r->data(), p.blob + at, (size_t)n * 4);
    std::vector<bool> seen((size_t)n, false);
    for (int i : *r) { if (i < 0 || (uint64_t)i >= n || seen[i]) FAIL("an order of rows that is none"); seen[i] = true; }
    return r;
  };
  each("laid", [&](const std::string& name, const json& x) {
    const auto st = p.file(x);
    const auto of = x.at("of").get<std::vector<std::string>>();
    const std::string use = x.value("use", ""), as = x.value("as", "");
    const auto map = rows_of(x);
    int64_t N = 0;
    for (auto& n : of) N += as == "fp16" ? st->info(n + ".weight").shape.at(0) : linear_nk(*st, n).first;
    if (map && (int64_t)map->size() != N) FAIL("%s: %lld rows in an order of %zu", name.c_str(), (long long)N, map->size());
    auto w = std::make_shared<Matrix>();
    w->prec = p.prec;
    w->glu = x.value("glu", false);
    if (use.empty() && as == "fp16") {
      const std::vector<float> v = st->to_f32(of.at(0) + ".weight");
      const size_t K = v.size() / (size_t)N;
      std::vector<uint16_t> h(v.size());
      parallel_ranges(N, 64, [&](int64_t a, int64_t e) {
        for (size_t r = (size_t)a; r < (size_t)e; r++) for (size_t k = 0; k < K; k++) h[(map ? (size_t)(*map)[r] : r) * K + k] = f2half(v[r * K + k]);
      });
      w->lin = linear_of_rows(h.data(), true, (int)N, (int)K, WConv{WT::F16});
      w->prec = StagePrec{WT::F16, WT::F16};
      return put(name, std::move(w));
    }
    if (use != "dit" && use != "llm") FAIL("%s: a matrix for %s", name.c_str(), use.c_str());
    RowPlace at;
    at.use = use == "dit" ? sched::WeightUse::Dit : sched::WeightUse::Llm;
    at.dense = true;
    at.map = map;
    if (w->glu) at.kind = RowPlace::Swiglu;
    if (as == "bf16") w->prec = StagePrec{WT::BF16, WT::BF16};
    else if (!as.empty()) FAIL("%s: a matrix in %s", name.c_str(), as.c_str());
    w->lin = load_linear_placed(*st, of, as.empty() ? p.prec.conv() : WConv{WT::BF16}, false, at);
    if (use == "llm" && as == "bf16") llm::narrow_linear(w->lin);
    put(name, std::move(w));
  });
  each("heads", [&](const std::string& name, const json& x) {
    if (x.contains("part")) return;
    const auto st = p.file(x);
    auto w = std::make_shared<Matrix>();
    w->prec = p.prec;
    w->lin = llm::head_of(*st, x.at("of").get<std::string>(), p.prec);
    put(name, std::move(w));
  });
  each("heads", [&](const std::string& name, const json& x) {
    if (!x.contains("part")) return;
    const auto of = m.weights.find(x["part"].get<std::string>());
    if (of == m.weights.end() || !of->second.matrix) FAIL("%s: no such head to take rows of", name.c_str());
    auto w = std::make_shared<Matrix>();
    w->prec = p.prec;
    int r0 = 0, n = 0;
    w->lin = llm::head_rows(of->second.matrix->lin, x.at("from").get<int>(), x.at("n").get<int>(), r0, n);
    put(name, std::move(w));
  });
  each("words", [&](const std::string& name, const json& x) {
    auto w = std::make_shared<Matrix>();
    w->words = std::make_shared<Words>();
    w->words->st = p.file(x);
    w->words->of.open(*w->words->st, x.at("of").get<std::string>());
    if (x.contains("norm")) {
      const json& n = x["norm"];
      w->words->norm = p.file(n)->to_f32(n.at("of").get<std::string>());
      w->words->eps = n.value("eps", 1e-6f);
      if ((int)w->words->norm.size() != w->words->of.cols) FAIL("%s: a norm of %zu values", name.c_str(), w->words->norm.size());
    }
    put(name, std::move(w));
  });
  each("steps", [&](const std::string& name, const json& x) {
    auto w = std::make_shared<Matrix>();
    w->prec = StagePrec{WT::BF16, WT::BF16};
    w->glu = x.value("glu", false);
    const auto of = x.at("of").get<std::vector<std::string>>();
    if (of.empty() || (w->glu && of.size() != 2)) FAIL("%s: a matrix of %zu", name.c_str(), of.size());
    w->lin = rows::load(*p.file(x), of, w->prec, false, w->glu);
    put(name, std::move(w));
  });
  each("blocks", [&](const std::string& name, const json& x) {
    const auto st = p.file(x);
    const std::string of = x.at("of").get<std::string>();
    const std::vector<int64_t> sh = st->info(of).shape;
    const int64_t r0 = x.at("rows").at(0).get<int64_t>(), n = x["rows"].at(1).get<int64_t>(), k0 = x.at("columns").at(0).get<int64_t>(), K = x["columns"].at(1).get<int64_t>();
    if (sh.size() != 2 || r0 < 0 || r0 >= sh[0] || n < 1 || n > 1 << 20 || k0 < 0 || K < 1 || K > sh[1] || k0 > sh[1] - K) FAIL("%s: no such part of %s", name.c_str(), of.c_str());
    const std::vector<float> v = st->to_f32(of);
    std::vector<uint16_t> h((size_t)(n * K), 0);
    parallel_ranges(std::min(n, sh[0] - r0), 256, [&](int64_t a, int64_t b) {
      for (int64_t r = a; r < b; r++) for (int64_t k = 0; k < K; k++) h[(size_t)(r * K + k)] = f2bf(v[(size_t)((r0 + r) * sh[1] + k0 + k)]);
    });
    auto w = std::make_shared<Matrix>();
    w->prec = StagePrec{WT::BF16, WT::BF16};
    w->lin = linear_of_rows(h.data(), false, (int)n, (int)K, w->prec.conv(WT::BF16));
    w->lin.use = sched::WeightUse::Llm;
    (void)rows::pack(w->lin, false);
    put(name, std::move(w));
  });
  each("chains", [&](const std::string& name, const json& x) {
    const auto st = p.file(x);
    Flat y;
    std::vector<float> b;
    const json& l = x.at("of");
    for (size_t i = l.size(); i--;) {
      Flat a = matrix(*st, l[i]);
      if (!y.w.empty()) {
        if (a.K != y.N) FAIL("%s: linears that do not follow each other", name.c_str());
        if (!b.empty()) b = product(a.w, b, a.N, a.K, 1);
        const size_t K = y.K;
        y.w = product(a.w, y.w, a.N, a.K, K);
        y.N = a.N;
        y.K = K;
      } else y = std::move(a);
      if (l[i].contains("b") && l[i]["b"].is_string()) {
        const std::vector<float> own = st->to_f32(l[i]["b"].get<std::string>());
        if (own.size() != y.N) FAIL("%s: a bias of %zu values", name.c_str(), own.size());
        if (b.empty()) b = own;
        else for (size_t k = 0; k < b.size(); k++) b[k] += own[k];
      }
    }
    if (y.w.empty()) FAIL("%s: a chain of nothing", name.c_str());
    if (const auto map = rows_of(x)) {
      if (map->size() != y.N) FAIL("%s: %zu rows in an order of %zu", name.c_str(), y.N, map->size());
      std::vector<float> t(y.w.size()), c(b.size());
      for (size_t r = 0; r < y.N; r++) {
        std::copy_n(&y.w[r * y.K], y.K, &t[(size_t)(*map)[r] * y.K]);
        if (!b.empty()) c[(size_t)(*map)[r]] = b[r];
      }
      y.w = std::move(t);
      b = std::move(c);
    }
    keep(name, upload(y.w, false));
    if (!b.empty()) keep(name + ".b", upload(b, false));
    sync();
  });
  each("images", [&](const std::string& name, const json& x) {
    const auto st = p.file(x);
    const std::string of = x.at("of").get<std::string>();
    const bool back = x.value("back", false), apart = x.value("apart", false);
    const auto stride = x.value("stride", std::vector<int>{1, 1});
    if (stride.size() != 2 || stride[0] < 1 || stride[1] < 1 || stride[0] > 64 || stride[1] > 64 || (apart && back)) FAIL("%s: no such convolution", name.c_str());
    Taps t = taps(*st, of, back, stride[0], stride[1]);
    if (apart) {  // [out][in][times][bins] -> [out + bins' tap x outs][in][times][1]
      const size_t co = (size_t)t.shape[0], ci = (size_t)t.shape[1], kh = (size_t)t.shape[2], kw = (size_t)t.shape[3];
      std::vector<float> w(t.w.size());
      for (size_t o = 0; o < co; o++) for (size_t i = 0; i < ci; i++) for (size_t y = 0; y < kh; y++) for (size_t k = 0; k < kw; k++) w[((k * co + o) * ci + i) * kh + y] = t.w[((o * ci + i) * kh + y) * kw + k];
      t.w = std::move(w);
      t.shape[0] = (int64_t)(co * kw); t.shape[3] = 1;
    }
    fresh(name);
    Weight to;
    const KoratKernels& k = library();
    for (int i = 0; i < k.weights; i++) if (!strcmp(k.weight[i].name, back ? "spec_conv_transpose" : "spec_conv")) to.w.kind = i;
    std::copy_n(t.shape, 4, to.w.shape);
    to.w.shape[back ? 5 : 4] = std::max(1, x.value("bins", 1));
    if (back) to.w.shape[4] = stride[0] * 4096 + stride[1];
    m.bytes += p.prepare(name, t.w.data(), t.w.size(), to);
    m.weights.emplace(name, std::move(to));
    const size_t out = (size_t)t.shape[back ? 1 : 0];
    std::vector<float> b(out, 0.f);
    if (!apart && st->has(of + ".bias")) b = st->to_f32(of + ".bias");
    if (b.size() != out) FAIL("%s: a bias of %zu values", name.c_str(), b.size());
    b.resize((out + 15) / 16 * 16, 0.f);
    keep(name + ".b", upload(b, false));
    sync();
  });
  each("hosted", [&](const std::string& name, const json& x) {
    const auto st = p.file(x);
    const std::string of = x.at("of").get<std::string>();
    auto w = std::make_shared<Matrix>();
    w->host = std::make_shared<HostRows>();
    HostRows& h = *w->host;
    h.w = st->to_f32(of + ".weight");
    h.N = (int)st->info(of + ".weight").shape.at(0);
    h.K = (int)(h.w.size() / (size_t)std::max(h.N, 1));
    h.b = st->has(of + ".bias") ? st->to_f32(of + ".bias") : std::vector<float>((size_t)h.N, 0.f);
    const size_t taps = x.value("taps", (size_t)1), in = (size_t)h.K / std::max<size_t>(taps, 1);
    if (!h.N || (size_t)h.N * h.K != h.w.size() || (int)h.b.size() != h.N || !taps || in * taps != (size_t)h.K) FAIL("%s: a matrix of another shape", of.c_str());
    if (taps > 1) {
      std::vector<float> r(h.w.size());
      for (size_t o = 0; o < (size_t)h.N; o++) for (size_t i = 0; i < in; i++) for (size_t k = 0; k < taps; k++) r[(o * taps + k) * in + i] = h.w[(o * in + i) * taps + k];
      h.w = std::move(r);
    }
    put(name, std::move(w));
  });
  for (const char* kind : {"patches", "filters"})
    each(kind, [&](const std::string& name, const json& x) {
      const auto st = p.file(x);
      const std::string of = x.at("of").get<std::string>();
      const std::vector<int64_t> sh = st->info(of + ".weight").shape;
      const std::vector<float> w = st->to_f32(of + ".weight"), b = st->to_f32(of + ".bias");
      const bool filter = kind[0] == 'f';
      if (sh.size() != 4 || (int64_t)b.size() != sh[0] || (filter && (sh[2] != 3 || sh[3] != 3 || sh[1] % 16))) FAIL("%s: a convolution of another shape", of.c_str());
      if (filter) {
        const DBuf raw = upload(w);
        DBuf d(w.size() * 4, false);
        kern::vidu::conv_wt(raw.as<float>(), (int)sh[0], (int)sh[1], 1, d.as<float>(), st_main());
        sync();
        keep(name, std::move(d));
      } else {
        const size_t co = (size_t)sh[0], ci = (size_t)sh[1], taps = (size_t)(sh[2] * sh[3]);
        std::vector<float> r(w.size());
        for (size_t o = 0; o < co; o++) for (size_t c = 0; c < ci; c++) for (size_t k = 0; k < taps; k++) r[(o * taps + k) * ci + c] = w[(o * ci + c) * taps + k];
        keep(name, upload(r, false));
      }
      keep(name + ".b", upload(b, false));
      sync();
    });
  each("normals", [&](const std::string& name, const json& x) {
    const int64_t n = x.at("rows").get<int64_t>(), H = x.at("wide").get<int64_t>();
    if (n < 1 || H < 16 || H % 16 || n > (1 << 20) || n * H > (int64_t)1 << 30) FAIL("%s: a table of %lld x %lld", name.c_str(), (long long)n, (long long)H);
    keep(name, upload(llm::loop_first_states((int)n, (int)H), false));
    sync();
  });
  each("sums", [&](const std::string& name, const json& x) {
    std::vector<float> v = p.file(x)->to_f32(x.at("of").get<std::string>());
    for (float& f : v) f += x.at("plus").get<float>();
    keep(name, upload(v, false));
    sync();
  });
}

}  // namespace korat::plan
