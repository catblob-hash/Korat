#include "pipeline/plan_linears.h"
#include <numeric>
#include "models/host_rows.h"
#include "models/lora_files.h"
#include "pipeline/engine_util.h"
#include "runtime/datapath/shape.h"
#include "runtime/sched/gemm.h"

namespace korat::plan {

namespace {
int64_t rows_of(const TInfo& t) { return t.shape.empty() ? 0 : t.shape[0]; }
void add_as_it_loads(const Files& file, SafeTensors& st, const std::vector<std::string>& of, const json& c) {
  std::vector<int> N;
  int K = 0;
  for (auto& n : of) { const auto nk = linear_nk(st, n); N.push_back(nk.first); K = nk.second; }
  const auto from = file(c.at("file").get<std::string>());
  SafeTensors::Adapter a;
  a.from = from; a.a = c.at("a").get<std::string>(); a.b = c.at("b").get<std::string>(); a.scale = c.at("scale").get<float>() * c.value("strength", 1.f);
  const TInfo &ia = from->info(a.a), &ib = from->info(a.b);
  const int64_t all = std::accumulate(N.begin(), N.end(), (int64_t)0), row = c.value("row", (int64_t)0), f0 = c.value("from", (int64_t)0), n = c.value("rows", rows_of(ib) - f0);
  if (ia.shape.size() != 2 || ib.shape.size() != 2 || ia.shape[1] != K || ib.shape[1] != ia.shape[0] || row < 0 || f0 < 0 || n < 1 || row > all - n || f0 > rows_of(ib) - n)
    FAIL("%s: %s does not go with %lld x %d of %s", from->path().c_str(), a.b.c_str(), (long long)all, K, of[0].c_str());
  int64_t at = 0;
  for (size_t i = 0; i < of.size(); at += N[i++]) {
    if (at + N[i] <= row || at >= row + n) continue;
    SafeTensors::Adapter p = a;
    if (row != at || f0 || n != N[i] || n != rows_of(ib)) {
      auto rows = std::make_shared<std::vector<int>>((size_t)N[i], -1);
      for (int64_t r = std::max(row, at); r < std::min(row + n, at + N[i]); r++) (*rows)[(size_t)(r - at)] = (int)(f0 + r - row);
      p.rows = rows;
    }
    st.change(of[i], p);
  }
}
}  // namespace

std::vector<std::string> parts_of(const Files& file, const json& x) {
  SafeTensors& st = *file(x.at("file").get<std::string>());
  std::vector<std::string> of;
  for (auto& p : x.at("of")) {
    if (p.is_string()) {
      of.push_back(p.get<std::string>());
      // (torch's MultiheadAttention: in_proj_weight, in_proj_bias; tables without the word)
      if (const std::string n = of.back(); !st.has(n + ".weight")) {
        if (st.has(n + "_weight")) st.alias(n + ".weight", n + "_weight");
        else if (st.has(n)) st.alias(n + ".weight", n);
        if (st.has(n + "_bias")) st.alias(n + ".bias", n + "_bias");
      }
      // (a convolution of one tap)
      if (const TInfo* t = st.find(of.back() + ".weight"); t && t->shape.size() == 3 && t->shape[2] == 1) {
        const std::string flat = of.back() + "#";
        if (!st.has(flat + ".weight")) st.alias_matrix(flat + ".weight", of.back() + ".weight");
        if (!st.has(flat + ".bias") && st.has(of.back() + ".bias")) st.alias(flat + ".bias", of.back() + ".bias");
        of.back() = flat;
      }
      continue;
    }
    const std::string name = p.at(0).get<std::string>();
    const int64_t r0 = p.at(1).get<int64_t>(), n = p.at(2).get<int64_t>();
    of.push_back(name + "@" + std::to_string(r0) + "+" + std::to_string(n));
    st.split_rows(of.back(), name, r0, n);
  }
  if (of.empty()) FAIL("a matrix of nothing");
  if (!x.value("after", false)) for (auto& c : x.value("adds", json::array())) add_as_it_loads(file, st, of, c);
  return of;
}

namespace {
// Rows under 256 bytes the loader leaves as rows: as the products of whole tiles read them
void as_frags(Linear& l) {
  const size_t rb = (size_t)l.K * 2;
  if (l.wt != WT::BF16 || l.wl != kern::Layout::Rows || l.ldw || !l.w || rb % 128 || !sched::gemm_use_asm()) return;
  DBuf f((size_t)kern::lay_bytes(kern::Layout::Frag, l.N, (int64_t)rb), false);
  datapath::shape_device(f.get(), kern::Layout::Frag, l.w.get(), l.N, rb, nullptr, st_main());
  sync();
  l.w = std::move(f);
  l.wl = kern::Layout::Frag;
}
}  // namespace

std::shared_ptr<Matrix> laid_matrix(const Files& file, const json& x, const StagePrec& of) {
  const std::vector<std::string> parts = parts_of(file, x);
  const SafeTensors& st = *file(x.at("file").get<std::string>());
  const std::string lay = x.at("lay").get<std::string>();
  auto w = std::make_shared<Matrix>();
  w->prec = parse_stage(x, "precision", of);
  w->glu = x.value("glu", false);
  RowPlace at;
  at.use = lay == "qkv" ? sched::WeightUse::DitQkv : lay == "tiles" ? sched::WeightUse::Dit : lay == "steps" ? sched::WeightUse::Llm : sched::WeightUse::Other;
  if (lay == "table") {  // a table of rows as the head of its model: 16 bits, rows of zeros up to a whole 32
    const std::string n = parts.at(0) + ".weight";
    const std::vector<float> e = matrix_f32(st, n);
    Conv v;
    v.cin = v.cin_p = (int)st.info(n).shape.at(1); v.cout = (int)st.info(n).shape.at(0); v.cout_p = pad32(v.cout); v.k = 1;
    if (v.cin % 32) FAIL("%s: rows of %d", n.c_str(), v.cin);
    conv_weights(v, true, [&](int r, uint16_t* d) { for (int k = 0; k < v.cin; k++) d[k] = f2bf(e[(size_t)r * v.cin + k]); });
    w->lin = conv_linear(std::move(v));
    return w;
  }
  if (lay != "qkv" && lay != "tiles" && lay != "plain" && lay != "steps") FAIL("a matrix laid out as %s", lay.c_str());
  at.pad = x.value("pad", false);
  if (w->glu) at.kind = RowPlace::Swiglu;
  WConv conv = w->prec.conv(WT::BF16);
  if (x.contains("lead")) conv = settled(st, x["lead"].get<std::string>(), conv);
  w->lin = load_linear_placed(st, parts, conv, x.value("bias", false), at);
  return w;
}

std::shared_ptr<Matrix> small_matrix(const json& x, const uint8_t* blob, size_t size) {
  auto numbers = [&](const json& j, uint64_t want) {
    const uint64_t at = j.at(0).get<uint64_t>(), n = j.at(1).get<uint64_t>();
    if (n != want || at % 4 || at > size || n > (size - at) / 4) FAIL("a matrix of %llu numbers, not in the data that came with it", (unsigned long long)want);
    const float* p = (const float*)(blob + at);
    return std::vector<float>(p, p + n);
  };
  const int64_t N = x.at("shape").at(0).get<int64_t>(), K = x["shape"].at(1).get<int64_t>();
  if (N < 1 || K < 1 || N > 1 << 20 || K > 1 << 20 || N * K > 1 << 26) FAIL("a small matrix of %lld x %lld", (long long)N, (long long)K);
  auto w = std::make_shared<Matrix>();
  const std::vector<float> v = numbers(x.at("values"), (uint64_t)(N * K));
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); i++) h[i] = f2bf(v[i]);
  w->lin.N = (int)N; w->lin.K = (int)K;
  w->lin.w = upload(h, false);
  if (x.contains("bias")) w->lin.bias = upload(numbers(x["bias"], (uint64_t)N), false);
  as_frags(w->lin);
  return w;
}

void adds_behind(const Files& file, const json& matrices, Model& m) {
  struct Place { Linear* lin; int row, rows; bool glu; };
  std::vector<Place> to;
  std::map<std::string, std::pair<LoraSpec, std::vector<LoraPair>>> by;  // file by file, in the order of their names
  for (auto& [name, x] : matrices.items()) {
    if (!x.value("after", false)) continue;
    Matrix& w = *m.weights.at(name).matrix;
    for (auto& c : x.value("adds", json::array())) {
      const std::string f = c.at("file").get<std::string>(), a = c.at("a").get<std::string>();
      const float strength = c.value("strength", 1.f);
      if (c.value("from", 0)) FAIL("%s: a part of a LoRA's rows goes into weights as they load, not behind", name.c_str());
      auto& e = by.try_emplace(f, LoraSpec{file(f)->path(), strength}, std::vector<LoraPair>()).first->second;
      if (e.first.strength != strength) FAIL("%s: one strength a file", f.c_str());
      const int row = c.value("row", 0), rows = c.value("rows", -1);
      if (row < 0 || (rows >= 0 && row > w.lin.N - rows)) FAIL("%s: rows %d to %d of %d", name.c_str(), row, row + rows, w.lin.N);
      to.push_back({&w.lin, row, rows, w.glu});
      e.second.push_back({std::to_string(to.size() - 1), a, c.at("b").get<std::string>(), c.at("scale").get<float>() * rows_of(file(f)->info(a))});
    }
  }
  if (by.empty()) return;
  std::vector<LoraSpec> specs;
  for (auto& [f, e] : by) specs.push_back(e.first);
  auto next = by.begin();
  LoraHooks on;
  on.pairs = [&](SafeTensors&) { return (next++)->second.second; };
  on.place = [&](const std::string& n, LoraPlace& t) {
    const Place& p = to[(size_t)atoi(n.c_str())];
    t.lin = p.lin; t.row0 = p.row; t.rows = p.rows; t.glu = p.glu;
    return true;
  };
  (void)apply_loras(specs, false, on);
  sync();
}

}  // namespace korat::plan
