#include "models/low_linear.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include "core/gguf.h"
#include "core/parallel.h"
#include "device/gpu.h"
#include "runtime/datapath/copy.h"
#include "runtime/runtime.h"
#include "runtime/sched/layout.h"
#include "runtime/seg.h"

namespace korat {

using kern::lb::Fmt;
using kern::lb::Src;

static std::vector<std::string> list(const std::string& s) {
  std::vector<std::string> v;
  for (size_t a = 0; a < s.size();) {
    size_t b = s.find(',', a);
    if (b == std::string::npos) b = s.size();
    v.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return v;
}

bool Hadamard::has(const std::string& name) const { return std::binary_search(names.begin(), names.end(), name); }
const std::vector<float>* Hadamard::sign(int width) const {
  if (signs.empty()) return nullptr;
  auto it = signs.find(width);
  if (it == signs.end()) FAIL("prism.hadamard: no signs for a width of %d", width);
  return &it->second;
}

// (the checks of the official loader, llama-model.cpp load_hparams_hadamard)
Hadamard read_hadamard(const SafeTensors& st) {
  Hadamard h;
  const std::string p = "prism.hadamard.", ver = st.meta(p + "version");
  if (ver.empty()) return h;
  const bool tied = st.meta(p + "tied_output") == "true";
  if ((ver != "1" && ver != "2") || (ver == "2") != tied) FAIL("%s: prism.hadamard.version %s%s", st.path().c_str(), ver.c_str(), tied ? " with a tied output" : "");
  h.block = std::stoi(st.meta(p + "block_size", "0"));
  if (st.meta(p + "transform") != "normalized-sylvester-walsh-hadamard" || st.meta(p + "axis") != "input-last-dimension")
    FAIL("%s: prism.hadamard: transform %s over %s", st.path().c_str(), st.meta(p + "transform").c_str(), st.meta(p + "axis").c_str());
  if (h.block != 512 && h.block != 1024 && h.block != 2048 && h.block != 4096) FAIL("%s: prism.hadamard.block_size %d (512 to 4096 supported)", st.path().c_str(), h.block);
  h.names = list(st.meta(p + "weight_names"));
  if (h.names.empty()) FAIL("%s: prism.hadamard.weight_names is empty", st.path().c_str());
  for (const std::string& n : list(st.meta(p + "inverse_weight_names"))) {
    if (n != "token_embd.weight") FAIL("%s: prism.hadamard: %s holds rotated rows", st.path().c_str(), n.c_str());
    h.table = true;
  }
  if (tied) {
    if (!h.table || st.has("output.weight")) FAIL("%s: prism.hadamard.tied_output without a rotated table, or beside a head", st.path().c_str());
    h.names.push_back("token_embd.weight");
  }
  std::sort(h.names.begin(), h.names.end());
  h.heads_grouped = st.meta(p + "gdn_v_grouped") == "true";
  const std::string mode = st.meta(p + "sign_mode");
  if (mode == "explicit") {
    const std::vector<std::string> w = list(st.meta(p + "sign_widths")), v = list(st.meta(p + "sign_values"));
    size_t at = 0;
    for (const std::string& s : w) {
      const int n = std::stoi(s);
      if (n <= 0 || n % h.block || at + n > v.size() || h.signs.count(n)) FAIL("%s: prism.hadamard.sign_widths: %d", st.path().c_str(), n);
      std::vector<float>& o = h.signs[n];
      for (int i = 0; i < n; i++) {
        const std::string& x = v[at + i];
        if (x != "1" && x != "-1") FAIL("%s: prism.hadamard.sign_values: %s", st.path().c_str(), x.c_str());
        o.push_back(x == "1" ? 1.f : -1.f);
      }
      at += n;
    }
    if (h.signs.empty() || at != v.size()) FAIL("%s: prism.hadamard: %zu signs for widths that add up to %zu", st.path().c_str(), v.size(), at);
  } else if (mode != "identity") {
    FAIL("%s: prism.hadamard.sign_mode %s", st.path().c_str(), mode.c_str());
  }
  return h;
}

// (four values at a time, two stages at a time: the sums of the plain loops, in their order)
void hadamard_rows(float* v, int K, int block) {
  typedef float V4 __attribute__((vector_size(16), aligned(4)));
  const float n = (float)(1.0 / std::sqrt((double)block));
  const int B = block / 4;
  for (int b = 0; b < K; b += block) {
    V4* const x = (V4*)(v + b);
    for (int i = 0; i < B; i++) {
      const V4 a = x[i], c = __builtin_shufflevector(a, a, 0, 0, 2, 2) + __builtin_shufflevector(a, a, 1, 1, 3, 3) * V4{1, -1, 1, -1};
      x[i] = __builtin_shufflevector(c, c, 0, 1, 0, 1) + __builtin_shufflevector(c, c, 2, 3, 2, 3) * V4{1, 1, -1, -1};
    }
    int s = 1;
    for (; s * 4 <= B; s *= 4)
      for (int i = 0; i < B; i += 4 * s)
        for (int j = i; j < i + s; j++) {
          const V4 a = x[j], c = x[j + s], d = x[j + 2 * s], e = x[j + 3 * s], p = a + c, q = a - c, r = d + e, t = d - e;
          x[j] = p + r; x[j + s] = q + t; x[j + 2 * s] = p - r; x[j + 3 * s] = q - t;
        }
    for (; s < B; s *= 2)
      for (int j = 0; j < s; j++) {
        const V4 a = x[j], c = x[j + s];
        x[j] = a + c; x[j + s] = a - c;
      }
    for (int i = 0; i < B; i++) x[i] *= n;
  }
}

static bool src_of(const TInfo& t, Src* s) {
  switch (t.gg) {
    case gguf::Q1_0: *s = Src::Q1; return true;
    case gguf::Q2_0: *s = Src::Q2_64; return true;
    case gguf::PQ2_0: *s = Src::Q2_128; return true;
    case gguf::PTQ1_0: *s = Src::T128; return true;
    case gguf::F16: *s = Src::F16; return true;
    case gguf::BF16: *s = Src::BF16; return true;
  }
  return false;
}
bool low_type(const TInfo& t) {
  Src s;
  return src_of(t, &s) && s != Src::F16 && s != Src::BF16;
}

Linear load_low(const std::vector<LowPart>& parts, const std::vector<int>* row, const std::vector<int>* col, const Hadamard* h) {
  Src t = Src::Q1;
  Linear L;
  size_t bytes = 0;
  for (const LowPart& p : parts) {
    Src s;
    if (p.t->shape.size() != 2 || p.t->gg_row || !src_of(*p.t, &s)) FAIL("%s: no weight of one or two bits", p.t->name.c_str());
    if (!L.N) t = s, L.K = (int)p.t->shape[1];
    if (s != t || p.t->shape[1] != L.K) FAIL("%s: stacked with a weight of another type or width", p.t->name.c_str());
    L.N += (int)p.t->shape[0];
    bytes += p.t->nbytes;
  }
  if (L.K % 512 || L.K > kern::lb::kMaxK || (h && L.K % h->block)) FAIL("%s: %d inputs", parts[0].t->name.c_str(), L.K);
  if (bytes != (size_t)L.N * kern::lb::src_row(t, L.K)) FAIL("%s: %zu bytes for %d rows of %d", parts[0].t->name.c_str(), bytes, L.N, L.K);
  auto low = std::make_shared<LowBit>();
  low->from = gguf::name(parts[0].t->gg);
  DBuf raw(bytes, false);
  size_t at = 0;
  for (const LowPart& p : parts) {
    Uploader::get().copy_file(raw.as<uint8_t>() + at, p.st->file(*p.t), p.st->file_offset(*p.t), p.t->nbytes);
    at += p.t->nbytes;
  }
  Uploader::get().flush();
  int found = 0;
  {
    DBuf f(4);
    HIP_CHECK(hipMemsetAsync(f.get(), 0, 4, st_main()));
    kern::lb::scan(raw.get(), t, L.N, L.K, f.as<int>(), st_main());
    found = download<int>(f.get(), 1)[0];
  }
  if (found & kern::lb::kTwoScales) FAIL("%s: a scale per 64 weights (one per 128 supported)", parts[0].t->name.c_str());
  if (found & kern::lb::kNoCodes) FAIL("%s: weights that are not one scale times -1, 0, 1 a group of 128", parts[0].t->name.c_str());
  low->f = t == Src::Q1 ? Fmt::B1 : found & kern::lb::kHas2 ? Fmt::B2 : (t == Src::F16 || t == Src::BF16) && !(found & kern::lb::kHas0) ? Fmt::B1 : Fmt::T5;
  if (low->f == Fmt::T5 && (L.K < 640 || device::nvidia())) low->f = Fmt::B2;  // (NVIDIA's kernels read ternary weights as two bits, a fifth more bytes than five in one)
  const int N = (L.N + 15) / 16 * 16;
  std::vector<int> rm(N, -1);
  for (int n = 0; n < L.N; n++) rm[n] = row ? row->at(n) : n;
  DBuf dr = upload(rm), dc;
  if (col) dc = upload(*col);
  L.N = N;
  L.w = DBuf((size_t)kern::lb::bytes(low->f, N, L.K), false);
  kern::lb::PackA a;
  a.src = raw.as<uint8_t>(); a.t = t; a.f = low->f; a.N = N; a.K = L.K; a.row = dr.as<int>(); a.col = col ? dc.as<int>() : nullptr; a.out = L.w.as<uint8_t>();
  kern::lb::pack(a, st_main());
  sync();
  if (h) {
    low->had = h->block;
    if (const std::vector<float>* s = h->sign(L.K)) low->sign = upload(*s, false);
  }
  L.wt = kern::lb::kType;
  L.low = std::move(low);
  return L;
}

bool block_fmt(int ggml_type, kern::bq::Fmt* f) {
  using kern::bq::Fmt;
  switch (ggml_type) {
    case gguf::Q4_K: *f = Fmt::K4; return true;
    case gguf::Q5_K: *f = Fmt::K5; return true;
    case gguf::Q6_K: *f = Fmt::K6; return true;
    case gguf::IQ4_XS: *f = Fmt::X4; return true;
    case gguf::Q4_0: *f = Fmt::S4; return true;
    case gguf::Q8_0: *f = Fmt::S8; return true;
    case gguf::IQ2_XXS: *f = Fmt::I2A; return true;
    case gguf::IQ2_XS: *f = Fmt::I2B; return true;
    case gguf::IQ2_S: *f = Fmt::I2S; return true;
    case gguf::IQ3_XXS: *f = Fmt::I3A; return true;
    case gguf::IQ3_S: *f = Fmt::I3S; return true;
    case gguf::IQ1_S: *f = Fmt::I1S; return true;
    case gguf::IQ1_M: *f = Fmt::I1M; return true;
    case gguf::Q3_K: *f = Fmt::K3; return true;
    case gguf::Q2_K: *f = Fmt::K2; return true;
    case gguf::Q2_0: *f = Fmt::S2; return true;
    case gguf::IQ4_NL: *f = Fmt::N4; return true;
    case gguf::Q5_0: *f = Fmt::S5; return true;
    case gguf::NVFP4: *f = Fmt::F4; return true;
    case gguf::Q5_1: *f = Fmt::A5; return true;
    case gguf::Q4_1: *f = Fmt::A4; return true;
    case gguf::MXFP4: *f = Fmt::M4; return true;
    case gguf::TQ2_0: *f = Fmt::T2; return true;
    case gguf::Q1_0: *f = Fmt::B1; return true;
    case gguf::NF4: *f = Fmt::NF; return true;
  }
  const int w = gguf::wider_type(ggml_type);  // (recoded on the way to the card, values unchanged)
  return w >= 0 && block_fmt(w, f);
}
int block_type_of(kern::bq::Fmt f) {
  static const int t[kern::bq::kFmtsAll] = {gguf::Q4_K, gguf::Q5_K, gguf::Q6_K, gguf::IQ4_XS, gguf::Q4_0, gguf::Q8_0, -1, gguf::IQ2_XXS, gguf::IQ2_XS, gguf::IQ2_S, gguf::IQ3_XXS, gguf::IQ3_S, gguf::IQ1_S, gguf::IQ1_M,
                                            gguf::Q3_K, gguf::Q2_K, gguf::Q2_0, gguf::IQ4_NL, gguf::Q5_0, gguf::NVFP4, gguf::Q5_1, gguf::Q4_1, gguf::MXFP4, gguf::TQ2_0, gguf::Q1_0, gguf::NF4, gguf::NF4};
  return t[(int)f];
}
static bool fmt_of(const TInfo& t, kern::bq::Fmt* f) { return block_fmt(t.gg, f); }
bool blocks_gelu(const Linear& lin, const QAct& qa, void* out, int64_t ldo) {
  if (!low_native(lin) || lin.low->parts.size() != 1 || (qa.xt != kern::bq::kType && qa.xt != kern::bq::kType8) || qa.K != lin.K || lin.bias || lin.lora_active()) return false;
  const LowBit::Part& q = lin.low->parts[0];
  kern::bq::ProdA p;
  p.x = (const uint8_t*)qa.x; p.M = qa.M; p.K = lin.K; p.w = (const uint8_t*)lin.wp() + q.off; p.f = q.f; p.N = q.n; p.out = out; p.ldo = ldo; p.swiglu = p.gelu = true;
  p.bits = qa.xt == kern::bq::kType8 ? 8 : 16;
  return rt::seg_bq_prod(p, qa.lazyq ? &*qa.lazyq : nullptr);
}
bool block_type(const TInfo& t) {
  kern::bq::Fmt f;
  return t.dt == DT::OTHER && !t.gg_row && fmt_of(t, &f);
}
size_t block_bytes(const TInfo& t) {
  kern::bq::Fmt f;
  if (t.dt != DT::OTHER || t.gg_row || !fmt_of(t, &f) || t.shape.empty() || t.shape.size() > 2) return 0;
  return (size_t)kern::bq::bytes(f, (t.shape.size() == 2 ? t.shape[0] : 1) + 15, (int)t.shape.back());
}

// a matrix in Q2_K was loaded: the rows of long passes get what its products alone read (ActA::halves; whichever linear makes them, others may read them too)
static std::atomic<bool> g_halves{false};
bool load_blocks(const std::vector<LowPart>& ps, const std::vector<int>* row, bool pairs, int nk, int rep, Linear& L, std::string* why) {
  auto no = [&](const std::string& s) {
    if (why) *why = s;
    return false;
  };
  struct Run { kern::bq::Fmt f; std::vector<size_t> t; int n = 0; };
  std::vector<Run> runs;
  int N = 0, K = 0;
  for (size_t i = 0; i < ps.size(); i++) {
    const TInfo& t = *ps[i].t;
    kern::bq::Fmt f;
    if (!block_type(t) || !fmt_of(t, &f) || t.shape.size() != 2) return no(strf("ggml type %s", t.gg >= 0 ? gguf::name(t.gg) : "none"));
    if (f == kern::bq::Fmt::NF && ps[i].scales && std::all_of(ps[i].scales->begin(), ps[i].scales->end(), [](float a) { return !(__builtin_bit_cast(uint32_t, a) & 0xffff); })) f = kern::bq::Fmt::NB;
    if (!K) K = (int)t.shape[1];
    if (t.shape[1] != K || K % kern::bq::src_block(f) || K < 64 || K > kern::bq::kMaxK) return no(strf("%lld inputs", (long long)t.shape[1]));
    if (runs.empty() || runs.back().f != f) {
      if (N % 16) return no("a format begins inside sixteen rows");
      runs.push_back({f, {}, 0});
    }
    runs.back().t.push_back(i);
    runs.back().n += (int)t.shape[0];
    N += (int)t.shape[0];
  }
  const bool two = pairs && runs.size() == 2;
  if (pairs && (ps.size() != 2 || N % 64 || ps[0].t->shape[0] * 2 != N)) return no("a gate and an up matrix that are no pair");
  auto low = std::make_shared<LowBit>();
  low->two = two;
  std::vector<int> own;  // (two formats: every matrix in its own order, the woven map undone)
  if (two && row) {
    for (int i = 0; i < N; i++) own.push_back(row->at(i % (N / 2) / 16 * 32 + i % 16 + (i < N / 2 ? 0 : 16)));
    row = &own;
  }
  low->nk = nk;
  low->rep = rep;
  size_t bytes = 0;
  int n0 = 0;
  for (const Run& r : runs) {
    const int n = (r.n + 15) / 16 * 16;
    low->parts.push_back({r.f, n0, n, bytes});
    if (r.f == kern::bq::Fmt::K2) g_halves = true;
    bytes += align_up((size_t)kern::bq::bytes(r.f, n, K), 256);
    n0 += n;
    const int gt = ps[r.t[0]].t->gg, wt = gguf::wider_type(gt);
    low->from += (low->from.empty() ? "" : "+") + std::string(gguf::name(gt)) + (wt >= 0 ? strf(" (as %s)", gguf::name(wt)) : "");
  }
  // (each run's rows are its own: a map may only move them inside it)
  std::vector<std::vector<int>> maps;
  int at = 0;
  for (size_t k = 0; k < runs.size(); k++) {
    std::vector<int> m(low->parts[k].n, -1);
    for (int i = 0; i < runs[k].n; i++) {
      m[i] = row ? row->at(at + i) - at : i;
      if (m[i] < 0 || m[i] >= runs[k].n) return no("rows move between formats");
    }
    at += runs[k].n;
    maps.push_back(std::move(m));
  }
  Linear o;
  o.N = n0; o.K = K;
  o.w = DBuf(bytes, false);
  for (size_t k = 0; k < runs.size(); k++) {
    const LowBit::Part& p = low->parts[k];
    const bool nf = kern::bq::nf4(p.f);  // (codes and scales apart)
    const size_t rb = nf ? (size_t)K / 2 : (size_t)kern::bq::src_row(p.f, K);
    DBuf raw(rb * runs[k].n, false);
    size_t to = 0;
    for (size_t i : runs[k].t) {
      const TInfo& t = *ps[i].t;
      if (ps[i].at && gguf::wider_type(t.gg) < 0) {
        const size_t n = (size_t)t.shape[0];
        std::vector<uint8_t> w(n * rb);
        parallel_for((int64_t)n, 0, [&](int64_t r) { memcpy(w.data() + r * rb, ps[i].at + r * ps[i].step, rb); });
        HIP_CHECK(hipMemcpy(raw.as<uint8_t>() + to, w.data(), w.size(), hipMemcpyHostToDevice));
        to += w.size();
        continue;
      }
      if (gguf::wider_type(t.gg) >= 0) {
        const size_t rs = ps[i].at ? ps[i].step : gguf::row_bytes(t.gg, K), n = (size_t)t.shape[0];
        const uint8_t* const src = ps[i].at ? ps[i].at : (const uint8_t*)ps[i].st->data(t);
        std::vector<uint8_t> w(n * rb);
        parallel_for((int64_t)n, 0, [&](int64_t r) { gguf::recode_row(t.gg, src + r * rs, w.data() + r * rb, K); });
        HIP_CHECK(hipMemcpy(raw.as<uint8_t>() + to, w.data(), w.size(), hipMemcpyHostToDevice));
        to += w.size();
        continue;
      }
      if (t.nbytes != (size_t)t.shape[0] * rb) FAIL("%s: %zu bytes for %lld rows of %zu", t.name.c_str(), t.nbytes, (long long)t.shape[0], rb);
      if (t.made >= 0) {  // (another form's codes, put in these blocks as they are read)
        const size_t most = std::max<size_t>(1, (64u << 20) / rb) * rb;
        std::vector<uint8_t> h(std::min(most, t.nbytes));
        for (size_t off = 0; off < t.nbytes; off += h.size()) {
          const size_t n = std::min(h.size(), t.nbytes - off);
          ps[i].st->read_at(t, off, n, h.data());
          Uploader::get().copy(raw.as<uint8_t>() + to + off, h.data(), n);
        }
        Uploader::get().flush();
      } else
        Uploader::get().copy_file(raw.as<uint8_t>() + to, ps[i].st->file(t), ps[i].st->file_offset(t), t.nbytes);
      to += t.nbytes;
    }
    Uploader::get().flush();
    DBuf dr = upload(maps[k]), dg, ds;
    if (nf) {
      std::vector<float> v;
      for (size_t i : runs[k].t) {
        if (!ps[i].scales || ps[i].scales->size() != (size_t)ps[i].t->shape[0] * K / 64) FAIL("%s: NF4 without a scale for 64 values", ps[i].t->name.c_str());
        v.insert(v.end(), ps[i].scales->begin(), ps[i].scales->end());
      }
      if (p.f == kern::bq::Fmt::NF) ds = upload(v);
      else {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); i++) h[i] = (uint16_t)(__builtin_bit_cast(uint32_t, v[i]) >> 16);
        ds = upload(h);
      }
    }
    if (p.f == kern::bq::Fmt::F4) {  // the matrices' own scales, by sixteen rows as they lie in the tiles
      std::vector<float> by_row, g(p.n / 16, 1.f);
      for (size_t i : runs[k].t) by_row.insert(by_row.end(), (size_t)ps[i].t->shape[0], ps[i].gain);
      for (int n = 0; n < p.n; n++) {
        const int r = maps[k][n];
        if (r < 0) continue;
        const int first = maps[k][n / 16 * 16];
        if (first < 0 || by_row[r] != by_row[first]) FAIL("%s: matrices of two scales inside sixteen rows", ps[runs[k].t[0]].t->name.c_str());
        g[n / 16] = by_row[r];
      }
      dg = upload(g, false);
    }
    kern::bq::PackA a;
    a.gain = dg.as<float>();
    a.exps = ds.as<uint8_t>();
    a.src = raw.as<uint8_t>(); a.rb = (int64_t)rb; a.f = p.f; a.N = p.n; a.K = K; a.row = dr.as<int>(); a.out = o.w.as<uint8_t>() + p.off;
    kern::bq::pack(a, st_main());
    sync();
    static const bool check = getenv("KORAT_BQ_CHECK") != nullptr;  // the tiles' values against the file's rows as core/gguf.cpp decodes them
    if (check && !nf) {
      std::vector<uint8_t> tiles((size_t)kern::bq::bytes(p.f, p.n, K));
      HIP_CHECK(hipMemcpy(tiles.data(), a.out, tiles.size(), hipMemcpyDeviceToHost));
      std::vector<std::pair<int, const uint8_t*>> file;  // the run's rows in the file: type, bytes
      for (size_t i : runs[k].t)
        for (int64_t r = 0; r < ps[i].t->shape[0]; r++) file.push_back({ps[i].t->gg, (const uint8_t*)ps[i].st->data(*ps[i].t) + (size_t)r * gguf::row_bytes(ps[i].t->gg, K)});
      std::vector<float> v(K), w(K);
      long bad = 0;
      for (int n = 0; n < p.n; n++) {
        kern::bq::row_values(tiles.data(), p.f, K, n, v.data());
        if (maps[k][n] < 0) std::fill(w.begin(), w.end(), 0.f);
        else gguf::dequant_row(file[maps[k][n]].first, file[maps[k][n]].second, w.data(), K);
        if (p.f == kern::bq::Fmt::F4 && maps[k][n] >= 0) {
          const float g = download<float>(dg.as<float>() + n / 16, 1)[0];
          for (float& x : w) x *= g;
        }
        bad += !std::equal(v.begin(), v.end(), w.begin());  // (by value: a scale of 0 has no sign here)
      }
      LOGI("%s: %s, %d x %d: %ld rows differ from the file's", ps[runs[k].t[0]].t->name.c_str(), gguf::name(ps[runs[k].t[0]].t->gg), p.n, K, bad);
    }
  }
  low->gguf = ps[0].st->is_gguf();
  low->nf4 = std::all_of(low->parts.begin(), low->parts.end(), [](const LowBit::Part& p) { return kern::bq::nf4(p.f); });
  o.wt = kern::lb::kType;
  o.low = std::move(low);
  L = std::move(o);
  return true;
}

std::string low_desc(const Linear& lin, int bits) {
  const LowBit& l = *lin.low;
  if (!l.parts.empty()) return strf("W %s%s / A %d bits, a scale per 128", l.gguf ? "gguf " : "", l.from.c_str(), bits);
  return strf("W gguf %s in %.2f bits%s / A %d bits, a scale per 128", l.from.c_str(), 8.0 * kern::lb::tile_bytes(l.f, lin.K) / 64 / lin.K,
              l.had ? strf(" behind a Hadamard transform of %d", l.had).c_str() : "", bits);
}

void low_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps, const Linear& lin, int bits) {
  LowBit& l = *lin.low;
  if (!l.parts.empty()) {
    if (K != lin.K || (pro != kern::Pro::BF16 && pro != kern::Pro::F32 && pro != kern::Pro::RMSNormW)) FAIL("low_act: prologue %d, rows of %d for %d inputs", (int)pro, K, lin.K);
    bool fl = bits == 16 && (M > kern::bq::kShort || sched::long_pass());  // (long passes)
    for (const LowBit::Part& p : l.parts) fl &= kern::bq::float_ok(p.f);
    if (fl) bits = kern::bq::kFloat;
    const size_t need = (size_t)kern::bq::x_bytes(M, K, bits);
    if (qa.xr.size() < need) qa.xr = DBuf(need);
    qa.x = qa.xr.get(); qa.xt = bits == 8 ? kern::bq::kType8 : bits == 16 ? kern::bq::kType : kern::bq::kTypeF; qa.xl = kern::Layout::Rows; qa.ld = K; qa.M = M; qa.K = K;
    qa.sx = nullptr; qa.xbp = nullptr; qa.ldb = 0;
    kern::bq::ActA a;  // (the blocks' sums always: other linears may read these codes too)
    a.x = x; a.ldx = ldx; a.x32 = pro != kern::Pro::BF16; a.M = M; a.K = K; a.vec = pro == kern::Pro::RMSNormW ? vec : nullptr; a.rms = pro == kern::Pro::RMSNormW; a.eps = eps; a.bits = bits;
    a.nk = l.nk; a.rep = l.rep; a.q = qa.xr.as<uint8_t>(); a.halves = g_halves;
    qa.lazyq.reset();
    if (M == 1 && (rt::seg_scope_open() || few_rows())) qa.lazyq = a;  // (its products make the codes)
    else if (!rt::seg_bq_act(a)) kern::bq::act(a, st_main());
    return;
  }
  if (K != lin.K || (pro != kern::Pro::BF16 && pro != kern::Pro::F32 && pro != kern::Pro::RMSNormW)) FAIL("low_act: prologue %d, rows of %d for %d inputs", (int)pro, K, lin.K);
  const float* v = pro == kern::Pro::RMSNormW ? vec : nullptr;
  if (l.sign && v) {
    DBuf& d = l.vecs[v];
    if (!d) {
      auto a = download<float>(v, K);
      const auto s = download<float>(l.sign.get(), K);
      for (int k = 0; k < K; k++) a[k] *= s[k];
      d = upload(a, false);
      sync();
    }
    v = d.as<float>();
  } else if (l.sign) {
    v = l.sign.as<float>();
  }
  const size_t need = (size_t)kern::lb::x_bytes(M, K, bits);
  if (qa.xr.size() < need) qa.xr = DBuf(need);
  qa.x = qa.xr.get(); qa.xt = bits == 8 ? kern::lb::kType8 : kern::lb::kType; qa.xl = kern::Layout::Rows; qa.ld = K; qa.M = M; qa.K = K;
  qa.sx = nullptr; qa.xbp = nullptr; qa.ldb = 0;
  kern::lb::ActA a;
  a.x = x; a.ldx = ldx; a.x32 = pro != kern::Pro::BF16; a.M = M; a.K = K; a.vec = v; a.rms = pro == kern::Pro::RMSNormW; a.eps = eps; a.had = l.had; a.bits = bits;
  a.q = qa.xr.as<uint8_t>();
  qa.lazy.reset();
  if (M == 1 && rt::seg_scope_open()) qa.lazy = a;
  else if (!rt::seg_low_act(a)) kern::lb::act(a, st_main());
}

// a product: a stage of the open decode segment, or launches; one row's codes with it
static void blocks_prod(const kern::bq::ProdA& p, const QAct& qa) {
  if (rt::seg_bq_prod(p, qa.lazyq ? &*qa.lazyq : nullptr)) return;
  if (qa.lazyq && kern::bq::one(*qa.lazyq, p, st_main())) return;
  if (qa.lazyq) kern::bq::act(*qa.lazyq, st_main());
  qa.lazyq.reset();
  kern::bq::prod(p, st_main());
}
static void low_prod(const kern::lb::ProdA& p, int had, const QAct& qa) {
  if (rt::seg_low_prod(p, had, qa.lazy ? &*qa.lazy : nullptr)) return;
  if (qa.lazy) kern::lb::act(*qa.lazy, st_main());
  qa.lazy.reset();
  kern::lb::prod(p, st_main());
}

bool low_can_first(const Linear& lin) { return low_native(lin) && lin.low->parts.size() <= 1; }
bool low_first(const Linear& lin, const QAct& qa, int n, float* out, int64_t ldo) {
  if (!low_can_first(lin) || n > lin.N || n % kern::bq::kTile || n % kern::lb::kTile || qa.K != lin.K || lin.lora_active()) return false;
  if (lin.low->parts.empty()) {
    if (qa.xt != kern::lb::kType && qa.xt != kern::lb::kType8) return false;
    kern::lb::ProdA p;
    p.x = (const uint8_t*)qa.x; p.M = qa.M; p.w = (const uint8_t*)lin.wp(); p.f = lin.low->f; p.N = n; p.K = lin.K;
    p.out = out; p.ldo = ldo; p.mode = kern::OutMode::StoreF32; p.bits = qa.xt == kern::lb::kType8 ? 8 : 16;
    low_prod(p, lin.low->had, qa);
    return true;
  }
  if (qa.xt != kern::bq::kType && qa.xt != kern::bq::kType8) return false;
  const LowBit::Part& q = lin.low->parts[0];
  kern::bq::ProdA p;
  p.x = (const uint8_t*)qa.x; p.M = qa.M; p.K = lin.K; p.w = (const uint8_t*)lin.wp() + q.off; p.f = q.f; p.N = n;
  p.out = out; p.ldo = ldo; p.mode = kern::OutMode::StoreF32; p.bits = qa.xt == kern::bq::kType8 ? 8 : 16;
  blocks_prod(p, qa);
  return true;
}

static thread_local GluRows* t_glu = nullptr;
GluRows::GluRows(const Linear& gate_up, int M, size_t bytes) : up_(t_glu) {
  if (gate_up.low && gate_up.low->two && M <= kern::kSegSkinnyMaxRows) rows_ = bytes, sums_ = (bytes + 255) / 256 * 256;
  b_ = DBuf(sums_ + (sums_ ? 2 : 1) * bytes);  // (fp32 for bf16)
  t_glu = this;
}
GluRows::~GluRows() { t_glu = up_; }
float* GluRows::sums(const void* out, size_t bytes) {
  for (const GluRows* g = t_glu; g; g = g->up_)
    if (const size_t at = (const uint8_t*)out - g->b_.as<uint8_t>(); g->sums_ && at < g->rows_ && at + bytes <= g->rows_) return (float*)(g->b_.as<uint8_t>() + g->sums_ + 2 * at);
  return nullptr;
}

void low_linear(const Linear& lin, const QAct& qa, void* out, int64_t ldo, kern::OutMode mode, bool swiglu) {
  if (!lin.low->parts.empty()) {  // (a bias: the caller's, Model::lin)
    if ((qa.xt != kern::bq::kType && qa.xt != kern::bq::kType8 && qa.xt != kern::bq::kTypeF) || qa.K != lin.K || lin.lora_active()) FAIL("internal: a linear in a GGUF file's blocks on other activations");
    kern::bq::ProdA p;
    p.x = (const uint8_t*)qa.x; p.M = qa.M; p.K = lin.K; p.ldo = ldo; p.mode = mode; p.swiglu = swiglu; p.bits = qa.xt == kern::bq::kType8 ? 8 : qa.xt == kern::bq::kTypeF ? kern::bq::kFloat : 16;
    if (p.bits == kern::bq::kFloat && !g_halves) for (const LowBit::Part& q : lin.low->parts) if (q.f == kern::bq::Fmt::K2) FAIL("internal: a matrix in Q2_K that load_blocks did not make");
    const int eb = swiglu || mode == kern::OutMode::StoreBF16 ? 2 : 4;
    DBuf gate;  // (a pair of two formats: the gate's sums, then up's product with them)
    float* sums = nullptr;
    if (lin.low->two && swiglu) {
      if (!(sums = GluRows::sums(out, (size_t)qa.M * ldo * 2))) gate = DBuf((size_t)qa.M * ldo * 4), sums = gate.as<float>();
      p.swiglu = false;
    }
    if (lin.low->two && !swiglu) {  // the sums alone, woven as one matrix's (a LoRA is to be added to them)
      const int F = lin.N / 2;
      if (mode != kern::OutMode::StoreF32) FAIL("internal: a pair of two formats, mode %d", (int)mode);
      DBuf t((size_t)qa.M * lin.N * 4);
      for (int h = 0; h < 2; h++) {
        const LowBit::Part& q = lin.low->parts[h];
        p.w = (const uint8_t*)lin.wp() + q.off; p.f = q.f; p.N = q.n; p.ldo = F; p.out = t.as<float>() + (size_t)h * qa.M * F;
        blocks_prod(p, qa);
      }
      for (int h = 0; h < 2; h++)
        for (int m = 0; m < (ldo == lin.N ? 1 : qa.M); m++)
          HIP_CHECK(hipMemcpy2DAsync((float*)out + (size_t)m * ldo + 16 * h, 128, t.as<float>() + ((size_t)h * qa.M + m) * F, 64, 64, (size_t)F / 16 * (ldo == lin.N ? qa.M : 1), hipMemcpyDeviceToDevice, st_main()));
      return;
    }
    for (const LowBit::Part& q : lin.low->parts) {
      p.w = (const uint8_t*)lin.wp() + q.off; p.f = q.f; p.N = q.n; p.out = (uint8_t*)out + (size_t)q.n0 * eb;
      if (sums) {
        const bool up = q.n0 > 0;
        p.out = up ? out : sums; p.gate = up ? sums : nullptr; p.mode = up ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32;
      }
      blocks_prod(p, qa);
    }
    return;
  }
  if ((qa.xt != kern::lb::kType && qa.xt != kern::lb::kType8) || qa.K != lin.K || lin.bias || lin.lora_active()) FAIL("internal: a linear of one or two bits on other activations, or with a bias");
  kern::lb::ProdA p;
  p.x = (const uint8_t*)qa.x; p.M = qa.M; p.w = (const uint8_t*)lin.wp(); p.f = lin.low->f; p.N = lin.N; p.K = lin.K;
  p.out = out; p.ldo = ldo; p.mode = mode; p.swiglu = swiglu; p.bits = qa.xt == kern::lb::kType8 ? 8 : 16;
  low_prod(p, lin.low->had, qa);
}

bool pack_low(Linear& L, const std::shared_ptr<LowBit>& like) {
  if (L.wt != WT::BF16 || !L.w || L.low || L.group || L.has_lora() || L.wld() != L.K || L.wl != kern::Layout::Frag || L.K % 512 || L.K < 640 || L.K > kern::lb::kMaxK || L.N % 16) return false;
  DBuf f(4);
  HIP_CHECK(hipMemsetAsync(f.get(), 0, 4, st_main()));
  kern::lb::scan(L.w.get(), Src::Frag16, L.N, L.K, f.as<int>(), st_main());
  const int found = download<int>(f.get(), 1)[0];
  if (found & (kern::lb::kNoCodes | kern::lb::kTwoScales | kern::lb::kHas2)) {
    LOGI("%d x %d weights that are no scale times -1, 0, 1, kept as bf16", L.N, L.K);
    return false;
  }
  auto low = std::make_shared<LowBit>();
  low->f = !(found & kern::lb::kHas0) ? Fmt::B1 : device::nvidia() ? Fmt::B2 : Fmt::T5;
  low->copies = true;
  if (like && like->f != low->f) return false;
  DBuf w((size_t)kern::lb::bytes(low->f, L.N, L.K), false);
  kern::lb::PackA a;
  a.src = L.w.as<uint8_t>(); a.t = Src::Frag16; a.f = low->f; a.N = L.N; a.K = L.K; a.out = w.as<uint8_t>();
  kern::lb::pack(a, st_main());
  sync();
  L.w = std::move(w);
  L.low = std::move(low);
  return true;
}

bool low_by_copy(const Linear& lin, int M, WT act) {
  // (NVIDIA: never. By count, 5120 x 17408 on a PRO 6000: 526 us from the blocks at 1024 rows and 1050 at 2048; the dense products alone take 615 and 1038, the copy 158 more)
  static const int from = getenv("KORAT_NF4_COPY") ? atoi(getenv("KORAT_NF4_COPY")) : device::nvidia() ? 1 << 30 : 432;  // (9070 XT, 9B, a prompt in ms by blocks / by copies: 100 tokens 29 / 57, 416: 74.2 / 77.0, 448: 80.8 / 78.5, 2700: 441 / 356)
  return lin.low->nf4 && M >= from && low_bits(act) == 16 && lin.K % 128 == 0 && kern::lay_ok(kern::Layout::Frag, (int64_t)lin.K * 2);
}

Linear low_dense(const Linear& L, WT wt) {
  if (!L.wp()) FAIL("linear: weights not resident");
  if (!L.low->parts.empty()) {
    Linear d;
    d.N = L.N; d.K = L.K; d.wt = wt; d.use = L.use;
    d.wl = !device::nvidia() ? kern::Layout::Frag : L.N % 16 ? kern::Layout::Rows : sched::weight_layout(L.use, wt, (int64_t)L.K * 2, wt);
    d.w = DBuf((size_t)kern::lay_bytes(d.wl, L.N, (int64_t)L.K * 2));
    for (size_t k = 0; k < L.low->parts.size(); k++) {
      const LowBit::Part& p = L.low->parts[k];
      kern::bq::UnpackA u;
      u.w = (const uint8_t*)L.wp() + p.off; u.f = p.f; u.N = p.n; u.K = L.K; u.f16 = wt == WT::F16; u.out = d.w.get(); u.ol = d.wl; u.ldo = d.wl == kern::Layout::Step16 ? L.N : L.K;
      u.f0 = L.low->two ? (int)k : p.n0 / 16; u.step = L.low->two ? 2 : 1;  // (a gate's and an up's rows make the pairs)
      kern::bq::unpack(u, st_main());
    }
    return d;
  }
  Linear d;
  d.N = L.N; d.K = L.K; d.wt = WT::BF16; d.wl = kern::Layout::Frag; d.use = L.use;
  d.w = DBuf((size_t)kern::lay_bytes(d.wl, L.N, (int64_t)L.K * 2));
  kern::lb::unpack((const uint8_t*)L.wp(), L.low->f, L.N, L.K, false, d.w.get(), st_main());
  return d;
}

bool low_values(const SafeTensors& st, const std::vector<std::vector<std::vector<LinearSpec>>>& specs) {
  bool any = false;
  for (auto& stack : specs) {
    if (stack.empty()) continue;
    for (const LinearSpec& s : stack[0]) {
      const TInfo* t = st.find(s.names[0] + ".weight");
      if (!t || t->shape.size() != 2 || (t->dt != DT::F16 && t->dt != DT::BF16) || t->shape[1] % 128) return false;
      const uint16_t* v = (const uint16_t*)st.data(*t);
      for (int64_t g = 0; g < std::min<int64_t>(4, t->shape[0]) * t->shape[1] / 128; g++) {
        int d = 0;
        for (int i = 0; i < 128; i++)
          if (const int m = v[g * 128 + i] & 0x7fff) {
            if (d && m != d) return false;
            d = m;
          }
      }
      any = true;
    }
  }
  return any;
}

std::string low_name(const Linear& L) { return strf("W %.2f bits", 8.0 * kern::lb::tile_bytes(L.low->f, L.K) / 64 / L.K); }

}  // namespace korat
