// Execution plans, see plan.h.
#include "pipeline/plan.h"
#include <algorithm>
#include <cstring>
#include <optional>
#include <set>
#include "core/common.h"
#include "core/safetensors.h"
#include "kernels/graph.h"
#include "models/codec1d_enc.h"
#include "models/depth_loop.h"
#include "models/model_file.h"
#include "models/rows.h"
#include "models/speech_lora.h"
#include "pipeline/engine_util.h"
#include "pipeline/plan_parts.h"
#include "pipeline/plan_linears.h"
#include "pipeline/row_ops.h"
#include "runtime/datapath/copy.h"
#include "runtime/sched/common.h"
#include "runtime/seg.h"

namespace korat::plan {

// Plugin manifests and the binary plan agree on this version. The engine negotiates the native module table separately.
static constexpr int kPlanAbi = 1;

const KoratKernels& library() {
  static const KoratKernels* k = korat_kernels(KORAT_KERNELS_ABI);
  if (!k) FAIL("the kernel library requires ABI %d", KORAT_KERNELS_ABI);
  return *k;
}

// All a plan may name: the library's ops, and behind them the trunk's own over rows (row_ops.h). An op's number counts through both
namespace {
struct Ops {
  const KoratKernels& lib = library();
  const kernels::Table& rows = row_ops();
  const std::vector<uint8_t> adjacent = rows.adjacency();
  int ops = lib.ops + (int)rows.c_ops.size();
  Ops() {
    // A plan names its ops by name alone. Do not let an entry silently replace a different contract.
    std::set<std::string> names;
    for (int i = 0; i < ops; i++)
      if (!names.insert(op(i).name).second) FAIL("duplicate kernel op: %s", op(i).name);
  }
  static constexpr int spans = std::max(160, kernels::Table::kSpans);
  const KoratOp& op(int i) const { return i < lib.ops ? lib.op[i] : rows.c_ops[i - lib.ops]; }
  bool ours(int i) const { return i >= lib.ops; }
  bool follows(int a, int b) const {
    if (ours(a) != ours(b)) return false;
    if (ours(a)) return adjacent[(a - lib.ops) * rows.ops.size() + b - lib.ops];
    return lib.adjacent[a * lib.ops + b];
  }
  int check(KoratItem it, KoratSpan* out, char* why, size_t room) const {
    if (!ours(it.op)) return lib.check(&it, out, why, room);
    it.op -= lib.ops;
    return rows.check(it, out, why, room);
  }
  // The row table uses the same planner. A version 1 module only exposes its prefix matcher. Keep its ABI and use the widths it shipped with.
  void plan(const KoratItem* it, int n, const KoratLife* life, std::vector<int32_t>& cuts, bool one) const {
    cuts.resize(n);
    int used = 0;
    for (int i = 0, end; i < n; i = end) {
      const bool row = ours(it[i].op);
      for (end = i + 1; end < n && ours(it[end].op) == row; end++) {}
      if (end == i + 1) { cuts[used++] = 1; continue; }
      // A plugin's explicit single dispatch asks about legality, even when
      // another partition is cheaper. Use the unpriced cover in that case.
      if (!one && !row) used += lib.plan(it + i, end - i, i, life, cuts.data() + used);
      else used += kernels::cover(it + i, end - i, i, life, cuts.data() + used, row ? rows.width() : 6,
          [&](int id) { return op(id).fields; }, [&](const KoratItem* a, int m) { return row ? together(a, m).second : lib.fused(a, m); });
    }
    cuts.resize(used);
  }
  std::vector<kernels::It> items(const KoratItem* it, int n) const {
    std::vector<kernels::It> l;
    for (int i = 0; i < n; i++) l.push_back({op(it[i].op), it[i].v});
    return l;
  }
  std::pair<const kernels::Fused*, int> together(const KoratItem* it, int n) const {
    std::pair<const kernels::Fused*, int> b{nullptr, 1};
    if (n > 1) for (auto& f : rows.fused) if (const int m = f.match(items(it, n)); m > b.second) b = {&f, m};
    return b;
  }
  void launch(const KoratItem* it, int n) const {
    if (n > 1) return together(it, n).first->launch(items(it, n), nullptr, nullptr);
    rows.ops[it->op - lib.ops].launch({op(it->op), it->v}, nullptr, nullptr);
  }
};
const Ops& ops() {
  static const Ops o;
  return o;
}
}  // namespace

json describe() {
  const Ops& k = ops();
  static const char* const kinds[] = {"in", "out", "weight", "table", "int", "float"};
  json ops = json::object(), weights = json::object();
  for (int i = 0; i < k.ops; i++) {
    json f = json::array();
    for (int n = 0; n < k.op(i).fields; n++) {
      const KoratField& d = k.op(i).field[n];
      json x = {{"name", d.name}, {"kind", kinds[d.kind]}};
      if (d.flags & KORAT_MAY_MISS) d.kind >= KORAT_INT ? x["default"] = d.value : x["optional"] = true;
      f.push_back(x);
    }
    ops[k.op(i).name] = {{"version", k.op(i).version}, {"about", k.op(i).about}, {"fields", f}};
  }
  auto weight = [&](const KoratWeightKind& w) {
    json d = json::array();
    for (int n = 0; n < w.dims + w.extra; n++) d.push_back(w.dim[n]);
    weights[w.name] = {{"shape", d}, {"about", w.about}};
  };
  for (int i = 0; i < k.lib.weights; i++) weight(k.lib.weight[i]);
  for (auto& w : k.rows.c_weights) weight(w);
  return {{"abi", kPlanAbi}, {"module_abi", k.lib.abi}, {"card", k.lib.card}, {"ops", ops}, {"weights", weights}};
}

namespace {
// An object of it, or an empty one. (By reference: what `value()` gives would be gone before a loop over its items() begins.)
const json& part(const json& j, const char* name) {
  static const json none = json::object();
  const auto at = j.find(name);
  return at == j.end() ? none : *at;
}
constexpr size_t kLargest = (size_t)1 << 36;
// n values at `at` of a blob
size_t span(const json& j, size_t size, const std::string& name, size_t* bytes) {
  const uint64_t at = j.at(0).get<uint64_t>(), n = j.at(1).get<uint64_t>();
  if (at % 4 || n < 1 || n > kLargest / 4 || at > size || n * 4 > size - at) FAIL("%s: not in the data that came with it", name.c_str());
  *bytes = (size_t)n * 4;
  return (size_t)at;
}
}  // namespace

namespace {
// The plain matrix of a weight (kind and shape are set) as the kernels read it, on the card; -> its bytes there
size_t prepared(const KoratKernels& k, const std::string& name, const float* w, size_t n, Weight& to) {
  char why[256];
  if (k.prepare(w, n, &to.w, why, sizeof(why))) FAIL("%s: %s", name.c_str(), why);
  size_t all = 0;
  for (int p = 0; p < 4; p++) {
    if (!to.w.bytes[p]) { to.w.at[p] = nullptr; continue; }
    to.part[p] = DBuf(to.w.bytes[p], false);
    h2d(to.part[p].get(), to.w.at[p], to.w.bytes[p]);
    to.w.at[p] = to.part[p].get();
    all += to.w.bytes[p];
  }
  k.drop(&to.w);
  return all;
}
// The sizes [N, K, 1] of a matrix or a convolution of one tap. (GGUF files leave out sizes of 1, and weight_normed takes two for a convolution to one channel)
std::vector<int64_t> matrix_shape(const SafeTensors& st, const std::string& p) {
  std::string n = p + ".weight";
  for (const char* e : {".weight_v", ".parametrizations.weight.original1"}) if (st.has(p + e)) n = p + e;
  std::vector<int64_t> s = st.info(n).shape;
  if (s.size() == 1) s.insert(s.begin(), 1);
  if (s.size() == 2) s.push_back(1);
  if (s.size() != 3 || s[2] != 1) FAIL("%s: no matrix", n.c_str());
  return s;
}
// What a model takes from its files: matrices in the precision asked for, vectors in fp32, tables of bf16 rows
void from_files(const json& j, Model& m, const uint8_t* blob, size_t size) {
  const StagePrec prec = parse_stage(j, "precision", StagePrec());
  std::map<std::string, std::shared_ptr<SafeTensors>> files;
  const Files open = [&](const std::string& n) {
    auto& f = files[n];
    if (!f) {
      const json& d = part(j, "files").at(n);
      f = open_model_file(d.at("path").get<std::string>(), d.value("beside", ""));
      std::vector<LoraSpec> loras;
      for (auto& l : d.value("loras", json::array())) loras.push_back({l.at("path").get<std::string>(), l.value("strength", 1.f)});
      if (!loras.empty()) add_speech_loras(*f, loras, d.value("lora_prefixes", std::vector<std::string>{""}));
    }
    return f;
  };
  auto file = [&](const json& x) -> const SafeTensors& { return *open(x.at("file").get<std::string>()); };
  auto fresh = [&](const std::string& name) { if (m.data.count(name) || m.weights.count(name)) FAIL("%s: two things of one name", name.c_str()); };
  for (auto& [name, x] : part(j, "matrices").items()) {
    if (x.contains("kind")) continue;  // (plan_parts.h)
    fresh(name);
    auto put = [&](std::shared_ptr<Matrix> w) {
      m.bytes += w->lin.bytes();
      Weight& to = m.weights[name];
      to.w.kind = -1;
      to.w.shape[0] = w->lin.N; to.w.shape[1] = w->lin.K;
      to.w.own = w.get();
      to.matrix = std::move(w);
    };
    if (x.contains("values")) { put(small_matrix(x, blob, size)); continue; }
    if (x.contains("lay")) { put(laid_matrix(open, x, prec)); continue; }
    auto w = std::make_shared<Matrix>();
    if (x.contains("ones")) {
      const int n = x["ones"].at(0).get<int>(), times = x["ones"].at(1).get<int>();
      if (n < 1 || times < 1 || n > 1 << 16 || (int64_t)n * times > 1 << 16) FAIL("%s: ones of %d x %d", name.c_str(), n, times);
      w->lin = ones(n, times);
      put(std::move(w));
      continue;
    }
    const SafeTensors& st = file(x);
    w->prec = parse_stage(x, "precision", prec);
    w->glu = x.value("glu", false);
    const auto of = parts_of(open, x);
    if (w->glu && of.size() > 2) FAIL("%s: a matrix of %zu", name.c_str(), of.size());
    if (x.value("own", false)) {
      RowPlace any;
      any.dense = true;
      if (x.value("steps", false)) any.use = sched::WeightUse::Llm, any.to_n = x.value("room", 0);
      w->prec = StagePrec();
      w->lin = load_linear_placed(st, of, w->prec.conv(), x.value("bias", false), any);
    } else if (const int up = x.value("tall", 0)) {
      // (rows of zeros behind it, up to a multiple of so many: a head of an odd number of tokens is multiplied in tiles)
      const auto& sh = st.info(of[0] + ".weight").shape;
      if (of.size() != 1 || sh.size() != 2 || up < 1 || up > 1024 || st.adapters(of[0])) FAIL("%s: a matrix that cannot be made taller", name.c_str());
      const std::vector<float> f = st.to_f32(of[0] + ".weight");
      std::vector<uint16_t> r((size_t)((sh[0] + up - 1) / up * up * sh[1]), 0);
      for (size_t i = 0; i < f.size(); i++) r[i] = f2bf(f[i]);
      w->lin = rows::of(r.data(), (int)(r.size() / sh[1]), (int)sh[1], w->prec);
    } else if (const std::string use = x.value("whole", ""); !use.empty()) {  // (row_ops_whole.cpp's)
      RowPlace p;
      p.kind = w->glu ? RowPlace::Swiglu : RowPlace::Keep;
      p.use = use == "qkv" ? sched::WeightUse::DitQkv : use == "block" ? sched::WeightUse::Dit : sched::WeightUse::Other;
      w->lin = load_linear_placed(st, of, w->prec.conv(WT::BF16), x.value("bias", false), p);
    } else w->lin = x.value("turned", false) ? rows::turned(st, of[0], w->prec) : rows::load(st, of, w->prec, x.value("bias", false), w->glu);
    put(std::move(w));
  }
  adds_behind(open, part(j, "matrices"), m);
  load_parts({j, blob, size, m, prec, [&](const json& x) { return open(x.at("file").get<std::string>()); }, [](const std::string& name, const float* w, size_t n, Weight& to) { return prepared(library(), name, w, n, to); }});
  // sound (models/codec1d.h): convolutions as the library's kernels read them, their biases as <name>.b, and what goes with them
  const KoratKernels& k = library();
  for (auto& [name, x] : part(j, "convs").items()) {
    fresh(name);
    const SafeTensors& st = file(x);
    const bool back = x.value("transposed", false);
    const float by = x.value("by", 1.f), of_x = x.value("of_x", 1.f);
    std::vector<float> w, b;
    bool biased = false;
    std::vector<int64_t> all;
    for (auto& of : x.at("of")) {  // (several of the same inputs, one behind the other)
      const std::string p = of.get<std::string>();
      std::vector<int64_t> sh;
      const std::vector<float> one = weight_normed(st, p, sh);
      if (x.value("linear", false)) sh = matrix_shape(st, p);
      if (sh.size() == 2) sh.push_back(1);
      if (sh.size() != 3 || (!all.empty() && (back || all[1] != sh[1] || all[2] != sh[2]))) FAIL("%s: no convolution, or one that does not go with the others", p.c_str());
      if (all.empty()) all = sh;
      else all[0] += sh[0];
      w.insert(w.end(), one.begin(), one.end());
      if (st.has(p + ".bias")) { const std::vector<float> v = st.to_f32(p + ".bias"); biased = true; b.insert(b.end(), v.begin(), v.end()); }
      else b.resize(b.size() + (size_t)sh[back ? 1 : 0], 0.f);  // (of several one may have none)
    }
    if (!biased) b.clear();
    if (by * of_x != 1.f) for (float& v : w) v *= by * of_x;
    if (by != 1.f) for (float& v : b) v *= by;
    Weight to;
    to.w.kind = -1;
    for (int i = 0; i < k.weights; i++) if (!strcmp(k.weight[i].name, back ? "conv_transpose1d" : "conv1d")) to.w.kind = i;
    for (int i = 0; i < 3; i++) to.w.shape[i] = all[i];
    to.w.shape[3] = x.value("stride", 1);
    m.bytes += prepared(k, name, w.data(), w.size(), to);
    m.weights.emplace(name, std::move(to));
    if (!b.empty()) {
      if ((int64_t)b.size() != all[back ? 1 : 0]) FAIL("%s: a bias of another size", name.c_str());
      fresh(name + ".b");
      DBuf v = upload_vec1d(b);
      m.bytes += v.size();
      m.data[name + ".b"] = std::move(v);
    }
  }
  for (auto& [name, x] : part(j, "depthwise").items()) {  // [c][1][taps] -> [taps][c]
    fresh(name);
    const SafeTensors& st = file(x);
    const std::string p = x.at("of").get<std::string>();
    std::vector<int64_t> sh;
    (void)weight_normed(st, p, sh);
    int taps = 0;
    m.data[name] = load_depthwise1d(st, p, (int)sh.at(0), taps);
    m.bytes += m.data[name].size();
    if (st.has(p + ".bias")) m.data[name + ".b"] = upload_vec1d(st.to_f32(p + ".bias"));
  }
  // residual quantisers: their levels multiplied out through what stands behind them (a table and a bias), or what a search of them reads
  for (auto& [name, x] : part(j, "books").items()) {
    fresh(name);
    const SafeTensors& st = file(x);
    auto matrix = [&](const json& p) {
      RvqTable::Mat a;
      if (!p.is_string()) return a;
      const std::string n = p.get<std::string>();
      std::vector<int64_t> sh;
      a.w = weight_normed(st, n, sh);
      sh = matrix_shape(st, n);
      a.n = (int)sh.at(0); a.k = (int)sh.at(1);
      if (st.has(n + ".bias")) a.b = st.to_f32(n + ".bias");
      return a;
    };
    std::vector<std::vector<float>> levels;
    std::vector<RvqTable::Mat> in, out;
    int V = 0;
    for (auto& l : x.at("of")) {  // {"table"} | {"sum", "count"}, "in", "out"
      std::vector<float> e;
      if (l.contains("table")) {
        const std::string n = l["table"].get<std::string>();
        V = (int)st.info(n).shape.at(0);
        e = st.to_f32(n);
      } else {
        e = st.to_f32(l.at("sum").get<std::string>());
        const std::vector<float> c = st.to_f32(l.at("count").get<std::string>());
        V = (int)c.size();
        const size_t each = e.size() / c.size();
        for (size_t i = 0; i < e.size(); i++) e[i] /= std::max(c[i / each], 1e-5f);
      }
      levels.push_back(std::move(e));
      in.push_back(matrix(l.value("in", json())));
      out.push_back(matrix(l.value("out", json())));
    }
    if (levels.empty()) FAIL("%s: a quantiser without levels", name.c_str());
    auto keep = [&](const std::string& n, DBuf d) { if (d) m.bytes += d.size(), m.data[n] = std::move(d); };
    if (x.value("search", false)) {
      RvqSearch s;
      s.build(levels, V, in, out, x.value("cosine", false));
      keep(name, std::move(s.books())); keep(name + ".half", std::move(s.half())); keep(name + ".cross", std::move(s.cross()));
      if (const RvqTable::Mat& f = s.first(); f.n) {  // (every level's own view of the input: one linear)
        Weight to;
        for (int i = 0; i < k.weights; i++) if (!strcmp(k.weight[i].name, "conv1d")) to.w.kind = i;
        to.w.shape[0] = f.n; to.w.shape[1] = f.k; to.w.shape[2] = to.w.shape[3] = 1;
        m.bytes += prepared(k, name, f.w.data(), f.w.size(), to);
        m.weights.emplace(name + ".in", std::move(to));
        if (!f.b.empty()) keep(name + ".in.b", upload_vec1d(f.b));
      }
    } else {
      RvqTable t;
      t.build(levels, V, out, matrix(x.value("post", json())));
      keep(name, std::move(t.table)); keep(name + ".b", std::move(t.bias));
    }
  }
  for (auto& [name, x] : part(j, "snakes").items()) {
    fresh(name);
    m.data[name] = load_snake(file(x), x.at("of").get<std::string>());
    m.bytes += m.data[name].size();
  }
  for (auto& [name, x] : part(j, "vectors").items()) {
    fresh(name);
    if (x.value("planes", false)) {  // (as the kernels over planes read them: with room behind)
      m.data[name] = upload_vec1d(file(x).to_f32(x.at("of").get<std::string>()));
      m.bytes += m.data[name].size();
      continue;
    }
    DBuf v = load_vec_f32(file(x), x.at("of").get<std::string>(), x.value("room", 0));
    m.bytes += v.size();
    m.data[name] = std::move(v);
  }
  for (auto& [name, x] : part(j, "tables").items()) {
    fresh(name);
    const Linear* through = nullptr;
    if (x.contains("through")) {
      const auto w = m.weights.find(x["through"].get<std::string>());
      if (w == m.weights.end() || !w->second.matrix || w->second.matrix->words || w->second.matrix->host)
        FAIL("%s: no such matrix to go through", name.c_str());
      through = &w->second.matrix->lin;
    }
    CodeTables t;
    t.load(file(x), x.at("of").get<std::vector<std::string>>(), through);
    m.bytes += t.rows.size();
    m.data[name] = std::move(t.rows);
  }
  sync();
}
}  // namespace

std::shared_ptr<Model> load(const json& j, const uint8_t* blob, size_t size) {
  const KoratKernels& k = library();
  auto m = std::make_shared<Model>();
  for (auto& [name, x] : part(j, "data").items()) {
    size_t n = 0;
    const size_t at = span(x, size, name, &n);
    DBuf d(n, false);
    h2d(d.get(), blob + at, n);
    m->bytes += n;
    m->data[name] = std::move(d);
  }
  for (auto& [name, x] : part(j, "weights").items()) {
    if (m->data.count(name)) FAIL("%s: two things of one name", name.c_str());
    const std::string kind = x.at("kind").get<std::string>();
    Weight w;
    w.w.kind = -1;
    for (int i = 0; i < k.weights; i++) if (kind == k.weight[i].name) w.w.kind = i;
    if (w.w.kind < 0) FAIL("%s: the kernel library has no weight %s", name.c_str(), kind.c_str());
    const KoratWeightKind& d = k.weight[w.w.kind];
    const json& sh = x.at("shape");
    if ((int)sh.size() != d.dims + d.extra) FAIL("%s: a weight %s has %d numbers in its shape", name.c_str(), kind.c_str(), d.dims + d.extra);
    uint64_t n = 1;
    for (size_t i = 0; i < sh.size(); i++) {
      w.w.shape[i] = sh[i].get<int64_t>();
      if (w.w.shape[i] < 1 || w.w.shape[i] > 1 << 24) FAIL("%s: a size of %lld", name.c_str(), (long long)w.w.shape[i]);
      if ((int)i < d.dims && (n *= (uint64_t)w.w.shape[i]) > kLargest / 4) FAIL("%s: too large", name.c_str());
    }
    size_t bytes = 0;
    const size_t at = span(json::array({x.at("at"), n}), size, name, &bytes);
    m->bytes += prepared(k, name, (const float*)(blob + at), (size_t)n, w);
    m->weights.emplace(name, std::move(w));
  }
  from_files(j, *m, blob, size);
  return m;
}

// ---------------- what was written ----------------
void Written::add(size_t a, size_t b) {
  size_t i = 0;
  while (i < is.size() && is[i].second < a) i++;
  size_t j = i;
  while (j < is.size() && is[j].first <= b) { a = std::min(a, is[j].first); b = std::max(b, is[j].second); j++; }
  is.erase(is.begin() + i, is.begin() + j);
  is.insert(is.begin() + i, {a, b});
}
bool Written::covers(size_t a, size_t b) const {
  for (auto& [x, y] : is) if (x <= a && b <= y) return true;
  return a >= b;
}
std::vector<std::pair<size_t, size_t>> Written::missing(size_t a, size_t b) const {
  std::vector<std::pair<size_t, size_t>> m;
  for (auto& [x, y] : is) {
    if (y <= a) continue;
    if (x >= b) break;
    if (x > a) m.push_back({a, x});
    a = std::max(a, y);
  }
  if (a < b) m.push_back({a, b});
  return m;
}

void Buffer::says(size_t from, size_t n, int64_t b) {
  constexpr size_t kMost = 4 << 20;  // (numbers that are places are few)
  if (below.empty()) {
    if (!b || bytes / 4 > kMost) return;
    below.assign(bytes / 4, 0);
  }
  std::fill(below.begin() + from / 4, below.begin() + (from + n + 3) / 4, b);
}
bool Buffer::holds(size_t from, size_t n, int64_t b) const {
  if (below.empty()) return false;
  for (size_t i = from / 4; i < (from + n + 3) / 4; i++) if (!below[i] || std::abs(below[i]) > std::abs(b) || (below[i] < 0 && b > 0)) return false;
  return true;
}

// ---------------- reading a plan ----------------
namespace {
// the bytes of a plan, which nobody has looked through yet
struct In {
  const uint8_t *p, *end;
  uint8_t byte() { if (p == end) FAIL("the plan ends in the middle"); return *p++; }
  uint64_t n(uint64_t most, const char* what) {
    uint64_t v = 0;
    for (int s = 0;; s += 7) {
      const uint8_t b = byte();
      if (s > 63 || (s == 63 && b > 1)) FAIL("the plan has a number too large");
      v |= (uint64_t)(b & 127) << s;
      if (b < 128) break;
    }
    if (v > most) FAIL("the plan has %llu %s", (unsigned long long)v, what);
    return v;
  }
  template <class T> T raw() {
    if ((size_t)(end - p) < sizeof(T)) FAIL("the plan ends in the middle");
    T v;
    memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
};
constexpr uint64_t kMany = 1 << 20;  // things of a kind a plan has at most
enum Tag : uint8_t { tBuffer, tInput, tValue, tOwn, tInt, tFloat, tFrom = 8 };
}  // namespace

Run::Run(const uint8_t* plan, size_t plan_bytes, const Model& m, Session& s, const uint8_t* blob, size_t size) : m_(m), s_(s), blob_(blob), size_(size) {
  const Ops& k = ops();
  In in{plan, plan + plan_bytes};
  if (const int form = in.byte(); form != kPlanAbi) FAIL("a plan of form %d, this engine reads %d: update the backend", form, kPlanAbi);
  words_.resize(in.n(kMany, "words"));
  for (auto& w : words_) {
    const size_t n = in.n(4096, "letters in a word");
    if ((size_t)(in.end - in.p) < n) FAIL("the plan ends in the middle");
    w.s.assign((const char*)in.p, n);
    in.p += n;
  }
  auto word = [&]() -> Word& {
    const uint64_t i = in.n(kMany, "words");
    if (i >= words_.size()) FAIL("a word the plan does not have");
    return words_[i];
  };
  buffers_.resize(in.n(kMany, "buffers"));
  for (size_t i = 0; i < buffers_.size(); i++) {
    const uint64_t v = in.n(kLargest / 4, "values in a buffer");
    if (!v) FAIL("a buffer of no values");
    buffers_[i].bytes = (size_t)v * 4;
  }
  for (uint64_t n = in.n(kMany, "buffers to keep"); n; n--) {
    const uint64_t i = in.n(kMany, "buffers");
    Word& w = word();
    if (i >= buffers_.size() || buffers_[i].keep) FAIL("%s: only a buffer of this run can be kept, and once", w.s.c_str());
    if (w.s.empty() || w.buffer >= 0 || s_.kept.count(w.s) || m_.data.count(w.s) || m_.weights.count(w.s)) FAIL("%s: two things of one name", w.s.c_str());
    w.buffer = (int)i;
    buffers_[i].name = w.s;
    buffers_[i].keep = true;
  }
  for (uint64_t n = in.n(kMany, "things to let go of"); n; n--) {
    gone_.push_back(word().s);
    if (!s_.kept.count(gone_.back())) FAIL("%s: there is no such thing to let go of", gone_.back().c_str());
  }
  inputs_.resize(in.n(kMany, "inputs"));
  for (auto& x : inputs_) {
    const uint64_t at = in.n(kLargest, "bytes before an input"), v = in.n(kLargest / 4, "values in an input");
    if (at % 4 || !v || at > size || v * 4 > size - at) FAIL("an input is not in the data that came with the plan");
    x.at = (size_t)at;
    x.bytes = (size_t)v * 4;
  }
  field_.assign((size_t)k.ops, {});
  const size_t steps = in.n(kMany, "steps");
  groups_.reserve(steps);
  std::vector<int> value;  // of this group by its number: which local, behind `stamp`
  std::vector<int> stamp;
  // a thing a field is given: where it is, and how much there is from there on
  auto thing = [&](uint8_t tag, Group& g, const KoratField& d, const char* op, bool ours, KoratValue& v, Ref& r, int step) {
    const uint64_t i = in.n(kMany, "things");
    r.off = tag & tFrom ? (size_t)in.n(kLargest / 4, "values before a place") * 4 : 0;
    size_t has = 0;
    const char* called = "";
    auto use = [&](Named& b) { if (b.first < 0) b.first = step; b.last = std::max(b.last, step); };
    switch (tag & ~tFrom) {
      case tBuffer:
        if (i >= buffers_.size()) FAIL("%s: a buffer the plan does not have", op);
        r.buffer = (int)i, has = buffers_[i].bytes, use(buffers_[i]);
        break;
      case tInput:
        if (i >= inputs_.size()) FAIL("%s: an input the plan does not have", op);
        r.input = (int)i, has = inputs_[i].bytes, use(inputs_[i]);
        break;
      case tValue: {
        if (r.off) FAIL("%s: a value between ops has no places", op);
        if (i >= value.size()) value.resize(i + 1), stamp.resize(i + 1, 0);
        const bool there = stamp[i] == step + 1;
        if (!there && d.kind != KORAT_OUT) FAIL("%s: %s reads a value nobody made in its group", op, d.name);
        if (there && d.kind == KORAT_OUT) FAIL("%s: %s is made twice in its group", op, d.name);
        if (!there) stamp[i] = step + 1, value[i] = g.locals++;
        r.local = value[i];
        return;
      }
      default: {
        if (i >= words_.size()) FAIL("a word the plan does not have");
        Word& w = words_[i];
        called = w.s.c_str();
        if (d.kind == KORAT_WEIGHT) {
          if (!w.weight) {
            const auto at = m_.weights.find(w.s);
            if (at == m_.weights.end()) FAIL("%s: the model has no weight %s", op, called);
            w.weight = &at->second;
          }
          if ((w.weight->matrix != nullptr) != ours) FAIL("%s: %s is a weight for other ops than this", op, called);
          r.weight = w.weight;
          v.weight = &w.weight->w;
          return;
        }
        if (w.buffer >= 0) { r.buffer = w.buffer, has = buffers_[w.buffer].bytes, use(buffers_[w.buffer]); break; }
        if (!w.data && !w.session) {
          if (const auto c = m_.data.find(w.s); c != m_.data.end()) w.data = &c->second;
          else if (const auto q = s_.kept.find(w.s); q != s_.kept.end()) w.session = &q->second;
          else FAIL("%s: there is no %s", op, called);
        }
        if (w.data) r.data = w.data, has = w.data->size();
        else { r.kept = w.session; has = w.session->bytes; if (d.kind == KORAT_OUT) again_ = false; }
      }
    }
    if (d.kind == KORAT_WEIGHT) FAIL("%s: %s is a weight of the model's", op, d.name);
    if (d.kind == KORAT_TABLE && r.input < 0) FAIL("%s: %s is a table: it comes with the run", op, d.name);
    if (d.kind == KORAT_OUT && (r.input >= 0 || r.data)) FAIL("%s: %s is written into what is not to be changed", op, d.name);
    if (r.off >= has) FAIL("%s: %s%s%s begins behind the end of it", op, d.name, *called ? " in " : "", called);
    v.room = has - r.off;
  };
  uint64_t inside = 0;  // steps to come of the network's step
  for (size_t step = 0; step < steps; step++) {
    const uint64_t head = in.n(kMany * 4 + 3, "ops in a group");
    Group g;
    if ((head & 3) == 3) {
      if (inside) FAIL("a step in a step");
      g.drawn = true;
      inside = head / 4;
      steps_.push_back((int)in.n(8 << 20, "rows in a step"));
      if (inside >= steps - step) FAIL("a step of more than there is");
      groups_.push_back(std::move(g));
      continue;
    }
    if (inside) g.step = (int)steps_.size() - 1, inside--;
    g.drawn = head & 3;
    g.one = head & 2;
    g.items.reserve(head / 4);
    for (uint64_t q = head / 4; q; q--) {
      Word& w = word();
      if (w.op == -2) {
        w.op = -1;
        for (int i = 0; i < k.ops; i++) if (w.s == k.op(i).name) w.op = i;
      }
      if (w.op < 0) FAIL("the kernel library has no op %s", w.s.c_str());
      const KoratOp& o = k.op(w.op);
      Item it;
      it.op = w.op;
      it.v.assign((size_t)o.fields, KoratValue{});
      it.ref.assign((size_t)o.fields, Ref());
      auto& fields = field_[w.op];
      if (fields.empty()) fields.assign(words_.size(), -2);
      for (uint64_t f = in.n((uint64_t)o.fields, "fields for an op that has fewer"); f; f--) {
        Word& name = word();
        int& at = fields[&name - words_.data()];
        if (at == -2) {
          at = -1;
          for (int i = 0; i < o.fields; i++) if (name.s == o.field[i].name) at = i;
        }
        if (at < 0) FAIL("%s has no field %s", o.name, name.s.c_str());
        const KoratField& d = o.field[at];
        KoratValue& v = it.v[at];
        if (v.given) FAIL("%s: %s is given twice", o.name, d.name);
        v.given = 1;
        const uint8_t tag = in.byte();
        const bool number = d.kind == KORAT_INT || d.kind == KORAT_FLOAT;
        if (number != (tag == tInt || tag == tFloat) || (tag & ~tFrom) > tFloat || (number && tag >= tFrom)) FAIL("%s: %s is given something of another kind", o.name, d.name);
        if (tag == tInt) v.number = (double)in.raw<int64_t>();
        else if (tag == tFloat) v.number = in.raw<double>();
        else thing(tag, g, d, o.name, k.ours(w.op), v, it.ref[at], (int)step);
      }
      g.items.push_back(std::move(it));
    }
    g.room.assign((size_t)g.locals, 0);
    if (g.step >= 0 || g.items.size() != 1 || g.locals) g.drawn = true;  // a decode step already has its own scheduler
    stats_.ops += (int)g.items.size();
    // (a step of nothing keeps its number: what buffers live by)
    groups_.push_back(std::move(g));
  }
  struct Read { Ref r; size_t bytes; };
  std::vector<Read> wanted(in.n(kMany, "things to read"));
  std::vector<bool> read(buffers_.size(), false);
  for (auto& w : wanted) {
    const uint8_t tag = in.byte();
    const uint64_t i = in.n(kMany, "things"), from = tag & tFrom ? in.n(kLargest / 4, "values before a place") : 0, v = in.n(kLargest / 4, "values to read");
    size_t has = 0;
    if ((tag & ~tFrom) == tBuffer && i < buffers_.size()) w.r.buffer = (int)i, has = buffers_[i].bytes, read[i] = true;
    else if ((tag & ~tFrom) == tOwn && i < words_.size() && words_[i].buffer >= 0) w.r.buffer = words_[i].buffer, has = buffers_[w.r.buffer].bytes, read[w.r.buffer] = true;
    else if ((tag & ~tFrom) == tOwn && i < words_.size())
      if (const auto q = s_.kept.find(words_[i].s); q != s_.kept.end()) w.r.kept = &q->second, has = q->second.bytes;
    if (!has) FAIL("there is no such buffer to read");
    if (from > has / 4 || v < 1 || v > has / 4 - from) FAIL("what is to be read ends behind its buffer");
    w.r.off = (size_t)from * 4;
    w.bytes = (size_t)v * 4;
  }
  if (in.p != in.end) FAIL("the plan goes on behind its end");
  join(read);
  const int end = (int)groups_.size();
  for (auto& w : wanted) {
    if (w.r.buffer >= 0) buffers_[w.r.buffer].last = end;
    reads_.push_back({w.r, w.bytes});
  }
  // what every group finds made for it, and what goes behind it
  due_.assign(groups_.size(), {});
  for (int came = 0; came < 2; came++) {
    auto& l = came ? inputs_ : buffers_;
    for (size_t i = 0; i < l.size(); i++) {
      if (l[i].first < 0) continue;
      due_[l[i].first].begin.push_back({came == 1, (int)i});
      if (!l[i].keep && l[i].last < end) due_[l[i].last].end.push_back({came == 1, (int)i});
    }
  }
  // Estimate room in execution order, keeping readbacks until fetch. For an automatic region budget for every private edge as if the library
  // had to materialize it. Only edges live at the same op overlap. The actual cuts can depend on a table supplied anew on each replay.
  size_t live = 0;
  auto bytes = [&](bool came, int id) { return scratch_size_class((came ? inputs_ : buffers_)[id].bytes); };
  for (int i = 0; i < end; i++) {
    for (auto [came, id] : due_[i].begin) live += bytes(came, id);
    const auto& g = groups_[i];
    size_t extra = 0;
    stats_.peak = std::max(stats_.peak, live);
    if (!g.drawn && g.locals) for (auto& it : g.items) {
      for (size_t f = 0; f < it.ref.size(); f++)
        if (it.ref[f].local >= 0 && k.op(it.op).field[f].kind == KORAT_OUT) extra += bytes(false, it.ref[f].buffer);
      stats_.peak = std::max(stats_.peak, live + extra);
      for (size_t f = 0; f < it.ref.size(); f++)
        if (it.ref[f].local >= 0 && k.op(it.op).field[f].kind == KORAT_IN) extra -= bytes(false, it.ref[f].buffer);
    }
    for (auto [came, id] : due_[i].end) live -= bytes(came, id);
  }
}

// Find connected regions without assuming that the last field is the only output (Q, K and V are three edges). A kept or shared result may still be written
// by a kernel with several outputs. Only a single writer followed by a single reader, both from byte zero, is offered as a private edge. Checked spans decide
// whether it really can be private. Explicit groups, step scopes and the boundary between tables are fences.
void Run::join(const std::vector<bool>& read) {
  if (std::all_of(groups_.begin(), groups_.end(), [](const Group& g) { return g.drawn; })) return;
  const Ops& k = ops();
  struct Use { int writer = -1, reader = -1, uses = 0, local = -1; bool whole = true; };
  std::vector<Use> use(buffers_.size());
  for (int g = 0; g < (int)groups_.size(); g++)
    for (auto& it : groups_[g].items)
      for (size_t f = 0; f < it.ref.size(); f++) {
        const Ref& r = it.ref[f];
        if (r.buffer < 0) continue;
        Use& u = use[r.buffer];
        if (k.op(it.op).field[f].kind == KORAT_OUT) u.writer = u.writer == -1 ? g : -2;
        else if (!u.uses++) u.reader = g;
        if (r.off) u.whole = false;
      }
  // Bring a unique consumer across a short independent branch. Treat even two slices of the same buffer as dependent. Inputs, weights and model data
  // are immutable. Never move a step, an explicit group or a session access. Keep the current order when the next op is already a possible match.
  auto independent = [&](const Item& a, const Item& b) {
    for (const Ref& x : a.ref) {
      if (x.kept) return false;
      if (x.buffer >= 0) for (const Ref& y : b.ref) if (x.buffer == y.buffer) return false;
    }
    for (const Ref& y : b.ref) if (y.kept) return false;
    return true;
  };
  const int count = (int)groups_.size();
  std::vector<int> position(count, -1);
  std::vector<Group> ordered;
  ordered.reserve(count);
  for (int root = 0; root < count; root++) {
    for (int i = root; i < count && position[i] < 0;) {
      position[i] = (int)ordered.size();
      ordered.push_back(std::move(groups_[i]));
      const Group& from = ordered.back();
      if (from.drawn) break;
      const Item& a = from.items.front();
      int next = count;
      for (const auto& r : a.ref) if (r.buffer >= 0) {
        const Use& u = use[r.buffer];
        if (u.whole && u.writer == i && u.reader > i && u.reader < next && (u.uses == 1 || u.reader == i + 1) &&
            position[u.reader] < 0 && !groups_[u.reader].drawn && k.follows(a.op, groups_[u.reader].items.front().op)) next = u.reader;
      }
      if (next == count || next - root > 8) break;
      const Item& b = groups_[next].items.front();
      bool ok = true;
      for (int j = root + 1; j < next; j++) {
        if (position[j] >= 0) continue;
        const Group& cross = groups_[j];
        if (cross.drawn || k.ours(cross.items.front().op) != k.ours(a.op) || !independent(b, cross.items.front())) { ok = false; break; }
      }
      if (!ok) break;
      i = next;
    }
  }
  groups_ = std::move(ordered);
  for (auto& u : use) {
    if (u.writer >= 0) u.writer = position[u.writer];
    if (u.reader >= 0) u.reader = position[u.reader];
  }
  auto connected = [&](int g) {
    const Item& it = groups_[g].items.front();
    if (!k.follows(groups_[g - 1].items.front().op, it.op)) return false;
    for (auto& r : it.ref) if (r.buffer >= 0) {
      const Use& u = use[r.buffer];
      if (u.whole && u.writer == g - 1 && u.reader == g) return true;
    }
    return false;
  };
  std::vector<Group> to;
  for (int g = 0; g < (int)groups_.size();) {
    int next = g + 1;
    // Bound temporary space for checks on long, untrusted chains. Only automatic regions can be split this way.
    if (!groups_[g].drawn)
      while (next < (int)groups_.size() && next - g < 256 && !groups_[next].drawn && connected(next)) next++;
    Group now = std::move(groups_[g]);
    if (next > g + 1) {
      for (int i = g + 1; i < next; i++) now.items.push_back(std::move(groups_[i].items.front()));
      for (auto& it : now.items) for (auto& r : it.ref) {
        const int b = r.buffer;
        if (b < 0 || read[b] || buffers_[b].keep) continue;
        Use& u = use[b];
        if (!u.whole || u.uses != 1 || u.writer < g || u.writer >= u.reader || u.reader >= next) continue;
        if (u.local < 0) { u.local = now.locals++; now.room.push_back(buffers_[b].bytes); }
        r.local = u.local;
      }
    }
    to.push_back(std::move(now));
    g = next;
  }
  groups_ = std::move(to);
  for (auto* l : {&buffers_, &inputs_}) for (auto& b : *l) b.first = b.last = -1;
  for (int g = 0; g < (int)groups_.size(); g++)
    for (auto& it : groups_[g].items)
      for (auto& r : it.ref) {
        if (r.local >= 0) continue;
        Named* b = r.buffer >= 0 ? &buffers_[r.buffer] : r.input >= 0 ? &inputs_[r.input] : nullptr;
        if (!b) continue;
        if (b->first < 0) b->first = g;
        b->last = g;
      }
}

// ---------------- running it ----------------
void Run::place(Item& it) {
  for (size_t f = 0; f < it.v.size(); f++) {
    const Ref& r = it.ref[f];
    KoratValue& v = it.v[f];
    if (r.local >= 0) { v.at = (void*)(((uintptr_t)r.local + 1) << 40); v.room = r.buffer < 0 ? (size_t)1 << 40 : buffers_[r.buffer].bytes; v.local = r.local + 1; continue; }
    uint8_t* at = nullptr;
    if (r.buffer >= 0) at = made_[r.buffer].mem.as<uint8_t>();
    else if (r.input >= 0) { at = came_at_[r.input]; v.host = (const int32_t*)(blob_ + inputs_[r.input].at + r.off); }
    else if (r.kept) at = r.kept->mem.as<uint8_t>();
    else if (r.data) at = r.data->as<uint8_t>();
    if (at) v.at = at + r.off;
  }
}

void Run::group(Group& g) {
  const Ops& k = ops();
  const int n = (int)g.items.size();
  items_.clear();
  spans_.resize((size_t)n * k.spans);
  touched_.resize((size_t)n);
  struct Temp {
    size_t written = 0, reach = 0;
    int reads = 0, writes = 0;
    bool dense = true, real = false;
    Buffer buffer;
  };
  std::vector<Temp> temp(g.locals);
  std::vector<KoratLife> life(g.locals, {-1, -1, 0});
  for (Item& it : g.items) {
    place(it);
    for (auto& r : it.ref) if (r.local >= 0) {
      auto& x = life[r.local];
      if (x.first < 0) x.first = (int)items_.size();
      x.last = (int)items_.size();
    }
    items_.push_back({it.op, it.v.data()});
  }
  for (int i = 0; i < n; i++) {
    KoratSpan* sp = &spans_[(size_t)i * k.spans];
    char why[256];
    const int m = k.check(items_[i], sp, why, sizeof(why));
    if (m < 0) FAIL("%s", why);
    touched_[i] = m;
    for (int q = 0; q < m; q++) {
      const KoratSpan& s = sp[q];
      const size_t all = (size_t)(s.count - 1) * s.stride + s.bytes;
      const KoratValue& v = items_[i].v[s.field];
      const KoratOp& o = k.op(items_[i].op);
      if (s.count > 1 && (s.stride < s.bytes || (size_t)s.count > v.room / s.stride + 1)) FAIL("%s: %s: rows that are none", o.name, o.field[s.field].name);
      if (all > v.room || s.from > v.room - all) FAIL("%s: %s is %zu values short", o.name, o.field[s.field].name, (s.from + all - v.room + 3) / 4);
      if (const int l = g.items[i].ref[s.field].local; l >= 0) {
        Temp& t = temp[l];
        if (s.below && !g.room[l]) FAIL("%s: %s: places come from a buffer", o.name, o.field[s.field].name);
        if (s.below || s.from || s.count != 1) t.dense = false;
        if (s.write) {
          t.writes++;
          t.written = std::max(t.written, s.from + all);
        } else {
          if (s.from + all > std::max(t.written, g.room[l])) FAIL("%s: %s has %zu values, %zu are read", o.name, o.field[s.field].name, t.written / 4, (s.from + all) / 4);
          if (life[l].first == i || s.from + all > t.written) t.dense = false;
          t.reads++;
          t.reach = std::max(t.reach, s.from + all);
        }
      }
    }
  }
  for (int l = 0; l < g.locals; l++) {
    const Temp& t = temp[l];
    if (t.dense && t.writes == 1 && t.reads == 1) life[l].bytes = t.written;
  }
  k.plan(items_.data(), n, life.data(), cut_, g.one);
  if (g.one && cut_.size() > 1) FAIL("a group of %d ops from %s on is not one kernel of this library", n, k.op(items_[0].op).name);
  for (int c = 0, i = 0; c < (int)cut_.size(); i += cut_[c++]) {
    const int end = i + cut_[c];
    // Bind only the edges that cross this cut. Use the same written-range and index checks as a declared buffer, including zeros in any holes.
    for (int q = i; q < end; q++) {
      Item& it = g.items[q];
      for (size_t f = 0; f < it.ref.size(); f++) if (const int l = it.ref[f].local; l >= 0) {
        KoratValue& v = it.v[f];
        v.local = kernels::inside(life[l], i, end);
        if (v.local) continue;
        Temp& t = temp[l];
        if (!t.real) {
          t.real = true;
          t.buffer.bytes = std::max(t.written, t.reach);
          t.buffer.mem = DBuf(t.buffer.bytes);
        }
        v.at = t.buffer.mem.get();
        v.room = t.buffer.bytes;
      }
    }
    auto touches = [&](bool write, auto&& f) {
      for (int q = i; q < i + cut_[c]; q++)
        for (int e = 0; e < touched_[q]; e++) {
          const KoratSpan& s = spans_[(size_t)q * k.spans + e];
          const Ref& r = g.items[q].ref[s.field];
          if ((s.write != 0) != write) continue;
          if (r.local >= 0 && !temp[r.local].real) continue;
          Buffer* const to = r.local >= 0 ? &temp[r.local].buffer : r.buffer >= 0 ? &made_[r.buffer] : r.kept;
          // (rows of what was written already, whole and between them: a map has 100 000)
          if (to && s.count > 1 && !s.below && to->below.empty() && to->written.covers(r.off + s.from, r.off + s.from + (size_t)(s.count - 1) * s.stride + s.bytes)) continue;
          if (s.below && !write && !to) {  // (numbers that came with the run: looked at)
            const uint8_t* const at = r.input >= 0 ? blob_ + inputs_[r.input].at + r.off + s.from : nullptr;
            for (int64_t p = 0; p < s.count; p++)
              for (size_t b = 0; b < s.bytes; b += 4) {
                int32_t x = -2;
                if (at) memcpy(&x, at + (size_t)p * s.stride + b, 4);
                if (x < (s.below < 0 ? -1 : 0) || x >= std::abs(s.below)) FAIL("%s: %s: %d is no row of %lld", k.op(items_[q].op).name, k.op(items_[q].op).field[s.field].name, x, (long long)std::abs(s.below));
              }
          }
          for (int64_t p = 0; to && p < s.count; p++) f(*to, r.off + s.from + (size_t)p * s.stride, r.off + s.from + (size_t)p * s.stride + s.bytes, s, q);
        }
    };
    touches(false, [&](Buffer& to, size_t from, size_t end, const KoratSpan& s, int q) {
      if (s.below && !to.holds(from, end - from, s.below)) FAIL("%s: %s: places are read from numbers nobody vouches for", k.op(items_[q].op).name, k.op(items_[q].op).field[s.field].name);
      if (to.written.covers(from, end)) return;
      for (auto& [x, y] : to.written.missing(from, end)) {
        (void)hipMemsetAsync(to.mem.as<uint8_t>() + x, 0, y - x, st_main());
        to.written.add(x, y);
      }
    });
    if (k.ours(items_[i].op)) {
      // (it asks for the stream itself where nothing queues it)
      k.launch(&items_[i], cut_[c]);
    } else {
      const size_t need = k.lib.scratch(&items_[i], cut_[c]);
      DBuf h = need ? DBuf(need) : DBuf();
      k.lib.launch(&items_[i], cut_[c], h.get(), st_main());
    }
    touches(true, [](Buffer& to, size_t from, size_t end, const KoratSpan& s, int) { to.written.add(from, end); to.says(from, end - from, s.below); });
    for (int q = i; q < end; q++)
      for (auto& r : g.items[q].ref) if (r.local >= 0 && life[r.local].last == q) temp[r.local].buffer.mem.reset();
    stats_.launches++;
    stats_.fused += cut_[c] > 1;
  }
}

void Run::on(const uint8_t* blob, size_t size) {
  for (auto& x : inputs_) if (x.at > size || x.bytes > size - x.at) FAIL("an input is not in the data that came with the plan");
  blob_ = blob;
  size_ = size;
}
bool Run::keeps() const {
  for (auto& b : buffers_) if (b.keep) return true;
  return !gone_.empty();
}

// What stands in a step queues. rows: with their kind (plan.h)
static void scope(std::optional<rt::SegScope>& step, int rows) {
  const int kind = rows >> 20;
  rows &= (1 << 20) - 1;
  if (!(kind & 3)) step.emplace(true, rows <= kern::kSegMaxRows);
  else if ((kind & 3) == 2 || rows <= std::min(sched::seg_prefill_rows(), kern::kSegMaxRows)) step.emplace(true, false);
  else if (rows <= std::min(sched::seg_prefill_rows(), kern::kSegSkinnyMaxRows)) return (void)step.emplace(true, false, true);
  else return;
  if (kind & 4) rt::seg_general(rows, false);
}

// the small inputs all go in one copy: a step that needs them is not cut by it
static constexpr size_t kSmall = 256 << 10;
size_t Run::large() const {
  size_t n = 0;
  for (auto& x : inputs_) if (x.first >= 0 && x.bytes > kSmall) n += (x.bytes + 63) / 64 * 64;
  return n;
}

bool Run::launch(const std::atomic<bool>& cancel, const std::function<void()>& look, uint8_t* staging) {
  made_ = std::vector<Buffer>(buffers_.size());
  came_ = std::vector<DBuf>(inputs_.size());
  came_at_.assign(inputs_.size(), nullptr);
  stats_.launches = stats_.fused = 0;
  size_t n = 0;
  for (auto& x : inputs_) if (x.first >= 0 && x.bytes <= kSmall) n = (n + 63) / 64 * 64 + x.bytes;
  if (n) {
    // (page-locked, and nobody waits for the copy: it stands in the stream before what reads it. Two runs of one plan are under way at most)
    PinnedBuf& small = small_[turn_++ % 3];
    if (small.size() < n) small = PinnedBuf((n + 4095) / 4096 * 4096);
    uint8_t* const to = (uint8_t*)small.get();
    few_ = DBuf(n);
    n = 0;
    for (size_t i = 0; i < inputs_.size(); i++) {
      const Named& x = inputs_[i];
      if (x.first < 0 || x.bytes > kSmall) continue;
      n = (n + 63) / 64 * 64;
      memcpy(to + n, blob_ + x.at, x.bytes);
      came_at_[i] = few_.as<uint8_t>() + n;
      n += x.bytes;
    }
    HIP_CHECK(hipMemcpyAsync(few_.get(), to, n, hipMemcpyHostToDevice, st_main()));
  }
  const WholePass whole;
  std::optional<rt::SegScope> step;
  int in = -1;
  for (int t = 0; t < (int)groups_.size(); t++) {
    if (cancel) return false;
    if (look && t % 16 == 15) look();
    if (const int s = groups_[t].step; s != in) {
      step.reset();
      if ((in = s) >= 0) scope(step, steps_[s]);
    }
    for (auto& [came, i] : due_[t].begin) {
      if (came && came_at_[i]) continue;
      if (came) { came_[i] = DBuf(inputs_[i].bytes); came_at_[i] = came_[i].as<uint8_t>();
        if (staging) {
          memcpy(staging, blob_ + inputs_[i].at, inputs_[i].bytes);
          HIP_CHECK(hipMemcpyAsync(came_at_[i], staging, inputs_[i].bytes, hipMemcpyHostToDevice, st_main()));
          staging += (inputs_[i].bytes + 63) / 64 * 64;
        } else h2d(came_at_[i], blob_ + inputs_[i].at, inputs_[i].bytes);
      }
      else { made_[i].bytes = buffers_[i].bytes; made_[i].mem = DBuf(made_[i].bytes); }
    }
    group(groups_[t]);
    for (auto& [came, i] : due_[t].end) (came ? came_[i] : made_[i].mem).reset();
  }
  step.reset();
  // (what is read has to have been written: looked at here, while the buffers are there)
  for (auto& [r, bytes] : reads_) {
    const Buffer& x = r.kept ? *r.kept : made_[r.buffer];
    if (!x.mem || !x.written.covers(r.off, r.off + bytes)) FAIL("a buffer is read before anything wrote it");
  }
  return true;
}

size_t Run::results() const {
  size_t n = 0;
  for (auto& r : reads_) n += r.second;
  return n;
}

void Run::fetch(uint8_t* to) {
  for (auto& [r, bytes] : reads_) {
    HIP_CHECK(hipMemcpyAsync(to, (r.kept ? *r.kept : made_[r.buffer]).mem.as<uint8_t>() + r.off, bytes, hipMemcpyDeviceToHost, st_main()));
    to += bytes;
  }
  for (size_t i = 0; i < made_.size(); i++) {
    if (!buffers_[i].keep) continue;
    // (one that nobody has touched yet is there as well: it is zeros when it is read)
    if (!made_[i].mem) made_[i].bytes = buffers_[i].bytes, made_[i].mem = DBuf(made_[i].bytes);
    s_.kept[buffers_[i].name] = std::move(made_[i]);
  }
  // (plans that were made for a loop may mean what goes: they go with it. This one is no such plan)
  if (!gone_.empty()) s_.made.clear();
  for (auto& n : gone_) s_.kept.erase(n);
  made_.clear();
  came_.clear();
  few_.reset();
}

}  // namespace korat::plan
