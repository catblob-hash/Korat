#include "models/depth_loop.h"
#include <algorithm>
#include <cstring>
#include "core/common.h"
#include "core/parallel.h"
#include "models/host_rows.h"
#include "runtime/ops.h"
#include "runtime/seg.h"

namespace korat {

void CodeTables::load(const SafeTensors& st, const std::vector<std::string>& names, const Linear* proj) {
  size_t n = 0;
  for (const std::string& s : names) {
    const TInfo& t = st.info(s);
    if (t.shape.size() != 2) FAIL("%s: %s is no table", st.path().c_str(), s.c_str());
    if (proj ? t.shape[1] != proj->K : H && t.shape[1] != H) FAIL("%s: %s has rows of %d", st.path().c_str(), s.c_str(), (int)t.shape[1]);
    if (!proj) H = (int)t.shape[1];
    off.push_back((int)n);
    n += t.shape[0];
  }
  if (proj) H = proj->N;
  rows = DBuf(n * H * 2, false);
  for (size_t i = 0; i < names.size(); i++) {
    const TInfo& t = st.info(names[i]);
    std::vector<uint16_t> b((size_t)t.numel());
    if (t.dt == DT::BF16) {
      st.read(t, b.data());
    } else if (t.dt == DT::F16 || t.dt == DT::F32) {
      const std::vector<float> f = st.to_f32(names[i]);
      for (size_t k = 0; k < f.size(); k++) b[k] = f2bf(f[k]);
    } else {  // (8-bit rows and a GGUF file's blocks, a row at a time)
      HostTable h;
      h.open(st, names[i]);
      if ((size_t)(h.rows * h.cols) != b.size()) FAIL("%s: %s has rows of %d", st.path().c_str(), names[i].c_str(), h.cols);
      parallel_for((size_t)h.rows, 0, [&](size_t r) {
        std::vector<float> v((size_t)h.cols);
        h.row((int64_t)r, v.data());
        for (int k = 0; k < h.cols; k++) b[r * (size_t)h.cols + k] = f2bf(v[(size_t)k]);
      });
    }
    bf16_t* const to = rows.as<bf16_t>() + (size_t)off[i] * H;
    if (!proj) {
      HIP_CHECK(hipMemcpy(to, b.data(), b.size() * 2, hipMemcpyHostToDevice));
      continue;
    }
    const DBuf e = upload(b);
    kern::GemmOut o;
    o.out = to; o.ldo = H;
    linear_any(*proj, e.as<bf16_t>(), proj->K, (int)(b.size() / proj->K), o);
    sync();
  }
  d_off = upload(off, false);
}

size_t DepthLoop::bytes() const {
  size_t n = net_.bytes() + tab_.bytes() + proj_.bytes();
  for (const Linear& h : heads_) n += h.bytes();
  return n;
}

void DepthLoop::load(const SafeTensors& st, const Cfg& c, const StagePrec& prec) {
  *this = DepthLoop();
  c_ = c;
  if (c.codes < 1 || c.given < 0 || c.given > 1 || (c.heads.size() != 1 && (int)c.heads.size() != c.codes) ||
      (c.tables.size() != 1 && (int)c.tables.size() != c.codes + c.given - 1))
    FAIL("%s: a frame of %d codes with %zu tables and %zu heads", st.path().c_str(), c.codes, c.tables.size(), c.heads.size());
  net_.load(st, c.layers, c.net, prec);
  if (!c.proj.empty()) {
    RowPlace any;
    any.dense = true;
    proj_ = load_linear_placed(st, {c.proj}, StagePrec().conv(), true, any);  // (bf16: 2 MB, and every row of the loop comes through it)
    if (proj_.N != c.net.H) FAIL("%s: %s gives rows of %d", st.path().c_str(), c.proj.c_str(), proj_.N);
    tab_.load(st, c.tables, &proj_);
    bias_ = proj_.bias ? std::move(proj_.bias) : upload(std::vector<float>(proj_.N, 0.f), false);  // (a stage of its own: the units know none)
    proj_.bias = DBuf();
  } else {
    tab_.load(st, c.tables);
    if (tab_.H != c.net.H) FAIL("%s: tables of %d for rows of %d", st.path().c_str(), tab_.H, c.net.H);
  }
  for (const std::string& h : c.heads) {
    heads_.push_back(net_.linear_of(st, h));
    if (heads_.back().N < c.V || heads_.back().N % 32) FAIL("%s: %s has %d outputs", st.path().c_str(), h.c_str(), heads_.back().N);
  }
  const int len = c.codes + c.given;
  net_.open(kMaxSeqs, len, kMaxSeqs * ((len + kern::KV_PAGE - 1) / kern::KV_PAGE));
  for (int s = 0; s < kMaxSeqs; s++) net_.take(s, len);
  d_tab_ = upload(net_.table(), false);
  net_.at(d_tab_.as<int>());
}

const DepthLoop::Plan& DepthLoop::plan(int n) const {
  auto it = plans_.find(n);
  if (it != plans_.end()) return it->second;
  Plan& p = plans_[n];
  const int half = c_.net.D / 2, passes = c_.codes, g = c_.given;
  std::vector<uint8_t> h;
  struct At { size_t slot, pos, len, cs; };
  std::vector<At> at;
  auto put = [&](const void* d, size_t b) {
    const size_t o = h.size();
    h.resize((o + b + 63) / 64 * 64);
    memcpy(h.data() + o, d, b);
    return o;
  };
  std::vector<float> row(half * 2);
  for (int k = 0; k < passes; k++) {
    std::vector<int> slot, pos, len;
    std::vector<float> cs;
    for (int r = k ? k + g : 0; r <= k + g; r++)  // (pass 0: rows 0 .. g of every sequence, the states first)
      for (int m = 0; m < n; m++) {
        slot.push_back(m); pos.push_back(r); len.push_back(r + 1);
        net_.rope(r, row.data());
        cs.insert(cs.end(), row.begin(), row.end());
      }
    at.push_back({put(slot.data(), slot.size() * 4), put(pos.data(), pos.size() * 4), put(len.data(), len.size() * 4), put(cs.data(), cs.size() * 4)});
    PlainNet::Rows R;
    R.M = R.nd = (int)slot.size();
    R.max_len = k + g + 1;
    p.pass.push_back(R);
  }
  p.dev = upload(h, false);
  const uint8_t* d = p.dev.as<uint8_t>();
  for (int k = 0; k < passes; k++) {
    PlainNet::Rows& R = p.pass[k];
    R.slot = (const int*)(d + at[k].slot); R.pos = (const int*)(d + at[k].pos); R.len = (const int*)(d + at[k].len); R.cs = (const float*)(d + at[k].cs);
  }
  return p;
}

void DepthLoop::frame(const PlainNet& big, const float* state, int n, int* codes, int64_t ldc, const kern::DrawP* p, const float* u, int64_t ldu) const {
  if (n < 1 || n > kMaxSeqs) FAIL("a frame of %d sequences", n);
  const Plan& P = plan(n);
  const int H = c_.net.H, g = c_.given;
  DBuf x((size_t)n * (1 + g) * H * 4);
  auto rows_of = [&](int col, float* to) {  // the next input rows: those of the codes in column `col`
    kern::SumRows s;
    s.t = tab_.rows.as<bf16_t>(); s.off = tab_.d_off.as<int>() + (tab_.off.size() > 1 ? col : 0);
    s.codes = codes + col; s.ldc = ldc; s.books = 1; s.y = to; s.ldy = H; s.n = n; s.H = H;
    if (!rt::seg_sum_rows(s, 0, n)) kern::sum_rows(s, st_main());
  };
  if (proj_.N) {  // (the bias first, the product added to it)
    kern::SumRows s;
    s.add = bias_.as<float>(); s.y = x.as<float>(); s.ldy = H; s.n = n; s.H = H;
    if (!rt::seg_sum_rows(s, 1, n)) kern::sum_rows(s, st_main());
    big.project(proj_, state, n, x.get(), H, kern::OutMode::AddF32);
  } else {
    if (big.cfg().H != H) FAIL("states of %d for rows of %d", big.cfg().H, H);
    DBuf b((size_t)n * H * 2);
    kern::QuantArgs q;
    q.x = state; q.ldx = H; q.M = n; q.K = H; q.pro = kern::Pro::RMSNormW; q.vec = big.norm(); q.eps = big.cfg().eps; q.group = 0;
    q.xr = b.as<bf16_t>(); q.ldxr = H;
    if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
    if (!rt::seg_rows_f32(b.as<bf16_t>(), n, H, 1, x.as<float>())) kern::bf16_to_f32(b.as<bf16_t>(), x.as<float>(), (int64_t)n * H, st_main());
  }
  if (g) rows_of(0, x.as<float>() + (size_t)n * H);
  for (int k = 0; k < c_.codes; k++) {
    net_.run(x.as<float>(), P.pass[k]);
    const Linear& h = heads_[heads_.size() > 1 ? k : 0];
    DBuf lg((size_t)n * h.N * 4);
    net_.project(h, x.as<float>() + (k ? 0 : (size_t)g * n * H), n, lg.get(), h.N, kern::OutMode::StoreF32);
    kern::DrawArgs d;
    d.logits = lg.as<float>(); d.ldl = h.N; d.n = n; d.V = c_.V; d.p = p; d.u = u + g + k; d.ldu = ldu; d.out = codes + g + k; d.ldo = ldc;
    if (!rt::seg_draw(d, n)) kern::draw_rows(d, st_main());
    if (tap) {
      const auto v = download<float>(lg.get(), (size_t)n * h.N);
      tap(k, v.data(), n, h.N);
    }
    if (k + 1 < c_.codes) rows_of(g + k, x.as<float>());
  }
}

}  // namespace korat
