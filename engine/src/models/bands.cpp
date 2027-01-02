#include "models/bands.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include "core/parallel.h"
#include "runtime/ops.h"

namespace korat {

FMap fmap(int H, int W, int C, int Cp) {
  FMap m;
  m.H = H; m.W = W; m.C = C; m.Cp = Cp;
  m.buf = DBuf((size_t)m.px() * Cp * 2);
  return m;
}

int conv_rows(int H, const Conv& c, int pad, bool up) { return (up ? 2 : 1) * H + 2 * pad - c.k + 1; }
int conv_rows_ready(int H, const Conv& c, int pad, bool up, int have) {
  return have >= H ? conv_rows(H, c, pad, up) : std::max(0, (up ? 2 : 1) * have + pad - c.k + 1);
}

PixelNorm rms_norm(const DBuf& g, int C, int Cp) {
  const float* w = g.as<float>();
  PixelNorm n = [w, C, Cp](const bf16_t* a, int64_t px, bf16_t* y) { kern::vae_norm(a, (int)px, C, Cp, w, true, y, st_main()); };
  n.rms = w;
  return n;
}

void norm_conv_rows(const FMap& x, int xr0, const PixelNorm& norm, const Conv& c, int pad, bool up, int o0, int o1,
                    const bf16_t* resid, bf16_t* out, const RowDup* dup, const float* gamma, bf16_t* nout) {
  if (o1 <= o0) return;
  const int u = up ? 2 : 1;
  const int v0 = o0 - pad, v1 = o1 - 1 - pad + c.k;                      // tap rows [v0, v1) of the (upsampled) map
  const int r0 = std::max(0, v0) / u, r1 = (std::min(u * x.H, v1) + u - 1) / u;  // rows of x under them
  const bf16_t* in = x.p() + (int64_t)(r0 - xr0) * x.row();
  DBuf n;
  if (norm) n = DBuf((size_t)(r1 - r0) * x.row() * 2);
  if (norm && !scratch_dry()) {
    norm(in, (int64_t)(r1 - r0) * x.W, n.as<bf16_t>());
    in = n.as<bf16_t>();
  }
  kern::ConvParams p{};
  p.in = in; p.H = r1 - r0; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = 1; p.pad_t = u * r0 - v0; p.pad_l = pad; p.upsample = up ? 1 : 0;
  p.Ho = o1 - o0; p.Wo = u * x.W + 2 * pad - c.k + 1; p.bias = c.b.as<float>();
  p.resid = resid;
  p.out = out;
  auto dup_row = [&](int r) { return dup->p + (int64_t)(r - dup->row0) * dup->m.row(); };
  const bool in_conv = dup && rt::conv_dup(p, dup_row(r0), dup->m.C, dup->m.Cp, c.cout, dup->ft, dup->fs, true);
  const int64_t onum = (int64_t)p.Ho * p.Wo * p.Cout;
  DBuf raw;
  if (gamma && (!dup || in_conv) && rt::conv_norm(p, gamma, c.cout, out)) {
    p.out = nout;
    gamma = nullptr;
  } else if (gamma && !out) {
    raw = DBuf((size_t)onum * 2);
    p.out = out = raw.as<bf16_t>();
  }
  if (!scratch_dry()) rt::conv2d(p, st_main());
  auto norm_out = [&] { if (gamma && !scratch_dry()) kern::vae_norm(out, (int)(onum / p.Cout), c.cout, c.cout_p, gamma, true, nout, st_main()); };
  if (!dup || in_conv) return norm_out();
  // the shortcut's image: whole source rows, from the one row o0 falls in
  const int fs = dup->fs, c0 = o0 / fs, c1 = (o1 + fs - 1) / fs;
  const int64_t row = (int64_t)p.Wo * p.Cout;
  n.reset();
  DBuf sc((size_t)(c1 - c0) * fs * row * 2);
  if (scratch_dry()) return;
  kern::vae_dupup(dup_row(c0), c1 - c0, dup->m.W, dup->m.C, dup->m.Cp, c.cout, c.cout_p, dup->ft, fs, sc.as<bf16_t>(), st_main());
  kern::add_bf16(out, sc.as<bf16_t>() + (o0 - c0 * fs) * row, out, (o1 - o0) * row, st_main());
  norm_out();
}

// the launch for rows [o0, o1) of conv(x)
static kern::ConvParams rows_of(const FMap& x, const Conv& c, int pad, bool up, int o0, int o1) {
  const int u = up ? 2 : 1, v0 = o0 - pad, v1 = o1 - 1 - pad + c.k;
  const int r0 = std::max(0, v0) / u, r1 = (std::min(u * x.H, v1) + u - 1) / u;
  kern::ConvParams p{};
  p.in = x.p() + (int64_t)r0 * x.row(); p.H = r1 - r0; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = 1; p.pad_t = u * r0 - v0; p.pad_l = pad; p.upsample = up ? 1 : 0;
  p.Ho = o1 - o0; p.Wo = u * x.W + 2 * pad - c.k + 1; p.bias = c.b.as<float>();
  return p;
}
int norm_conv_tiles(const FMap& x, const Conv& c, int pad, bool up, int o0, int o1, bool pro) {
  if (c.cout != c.cout_p) return 0;
  const kern::ConvParams p = rows_of(x, c, pad, up, o0, o1);
  const int n = pro && x.C == x.Cp ? rt::conv_groups(p, true, true) : 0;
  return n ? n : rt::conv_groups(p, false, true);
}
void norm_conv_groups(const FMap& x, const PixelNorm& norm, const float* pro, const Conv& c, int pad, bool up, int o0, int o1, const bf16_t* resid, bf16_t* out, float* sums) {
  if (o1 <= o0) return;
  kern::ConvParams p = rows_of(x, c, pad, up, o0, o1);
  DBuf n;
  if (pro && x.C == x.Cp && rt::conv_groups(p, true, sums != nullptr)) {
    p.pro = pro;
  } else if (norm) {
    n = DBuf((size_t)p.H * x.row() * 2);
    if (!scratch_dry()) norm(p.in, (int64_t)p.H * x.W, n.as<bf16_t>());
    p.in = n.as<bf16_t>();
  }
  p.resid = resid; p.out = out; p.sums = sums;
  if (!scratch_dry()) rt::conv2d(p, st_main());
}

// ---------------- a chain of steps in bands ----------------
RowChain::RowChain(FMap in) {
  Stream s;
  s.m = std::move(in);
  s_.push_back(std::move(s));
}

int RowChain::use(int map) {
  s_[map].need.push_back(0);
  s_[map].last = (int)t_.size();
  return (int)s_[map].need.size() - 1;
}

int RowChain::add(Step t) {
  const FMap& x = s_[t.in].m;
  if (x.Cp != t.c->cin_p) FAIL("vae conv: channel mismatch %d vs %d", x.Cp, t.c->cin_p);
  Stream y;
  y.m.H = conv_rows(x.H, *t.c, t.pad, t.up);
  y.m.W = (t.up ? 2 : 1) * x.W + 2 * t.pad - t.c->k + 1;
  y.m.C = t.c->cout; y.m.Cp = t.c->cout_p;
  if (t.resid >= 0 && (s_[t.resid].m.H != y.m.H || s_[t.resid].m.Cp != y.m.Cp)) FAIL("vae: residual of another shape");
  t.in_n = use(t.in);
  if (t.resid >= 0) t.resid_n = use(t.resid);
  if (t.dup >= 0) t.dup_n = use(t.dup);
  t.out = (int)s_.size();
  s_.push_back(std::move(y));
  t_.push_back(std::move(t));
  return t_.back().out;
}

int RowChain::normed(int x, const float* gamma) {
  for (Step& t : t_) {
    if (t.out != x) continue;
    if (t.gamma) return t.gamma == gamma ? t.nout : -1;
    // the step's launch as norm_conv_rows makes it (as many rows as one launch takes)
    const FMap &in = s_[t.in].m, &m = s_[x].m;
    const bf16_t* any = (const bf16_t*)64;
    kern::ConvParams p{};
    const int u = t.up ? 2 : 1;
    p.H = (int)std::clamp<int64_t>((int64_t(1) << 30) / std::max(in.row(), u * m.row()), 1, in.H);
    p.in = any; p.W = in.W; p.Cin = in.Cp; p.w = t.c->w.as<bf16_t>(); p.wf = t.c->wf.as<bf16_t>(); p.wz = t.c->wz.as<uint16_t>(); p.Cout = t.c->cout_p;
    p.kh = p.kw = t.c->k; p.stride = 1; p.pad_t = p.pad_l = t.pad; p.upsample = t.up; p.Ho = u * p.H; p.Wo = m.W;
    if (t.dup >= 0 && !rt::conv_dup(p, any, s_[t.dup].m.C, s_[t.dup].m.Cp, t.c->cout, t.ft, t.fs, true)) return -1;
    if (!rt::conv_norm(p, gamma, t.c->cout, nullptr)) return -1;
    Stream n;
    n.m.H = m.H; n.m.W = m.W; n.m.C = m.C; n.m.Cp = m.Cp;
    t.gamma = gamma;
    t.nout = (int)s_.size();
    s_.push_back(std::move(n));
    return t.nout;
  }
  return -1;
}

int RowChain::conv(int x, PixelNorm norm, const Conv& c, int pad, bool up, int resid) {
  if (norm.rms)
    if (const int n = normed(x, norm.rms); n >= 0) { x = n; norm = {}; }
  Step t;
  t.in = x; t.norm = std::move(norm); t.c = &c; t.pad = pad; t.up = up; t.resid = resid;
  return add(std::move(t));
}

int RowChain::conv_dup(int x, const Conv& c, int pad, bool up, int d, int ft, int fs) {
  Step t;
  t.in = x; t.c = &c; t.pad = pad; t.up = up; t.dup = d; t.ft = ft; t.fs = fs;
  return add(std::move(t));
}

// room for rows up to `to`, with the rows someone still reads in front
void RowChain::grow(Stream& s, int to) {
  int keep = s.r1;
  for (int n : s.need) keep = std::min(keep, n);
  DBuf b((size_t)(to - keep) * s.m.row() * 2);
  if (keep < s.r1 && !scratch_dry())
    HIP_CHECK(hipMemcpyAsync(b.get(), s.at(keep), (size_t)(s.r1 - keep) * s.m.row() * 2, hipMemcpyDeviceToDevice, st_main()));
  s.m.buf = std::move(b);
  s.b0 = keep;
}

// behind the band's last reader of the map: only the rows a later band reads stay
void RowChain::trim(Stream& s, int step) {
  if (s.last != step) return;
  int keep = s.r1;
  for (int n : s.need) keep = std::min(keep, n);
  if (keep >= s.m.H) { s.m.buf.reset(); s.b0 = s.r1; return; }  // all of it read
  if (&s == &s_[0] || keep == s.b0) return;                      // (map 0 lies whole until its last row is read)
  if (keep >= s.r1) { s.m.buf.reset(); s.b0 = s.r1; return; }
  DBuf b((size_t)(s.r1 - keep) * s.m.row() * 2);
  if (!scratch_dry())
    HIP_CHECK(hipMemcpyAsync(b.get(), s.at(keep), b.size(), hipMemcpyDeviceToDevice, st_main()));
  s.m.buf = std::move(b);
  s.b0 = keep;
}

void RowChain::step(int i) {
  const Step& t = t_[i];
  Stream &x = s_[t.in], &y = s_[t.out];
  const int o0 = y.r1, o1 = conv_rows_ready(x.m.H, *t.c, t.pad, t.up, x.r1);
  if (o1 <= o0) return;
  const bool kept = !y.need.empty() || &y == &s_.back();  // (or only its norm is read)
  if (kept) grow(y, o1);
  Stream* n = t.nout >= 0 ? &s_[t.nout] : nullptr;
  if (n) grow(*n, o1);
  const Stream* d = t.dup >= 0 ? &s_[t.dup] : nullptr;
  if (d && (o1 + t.fs - 1) / t.fs > d->r1) FAIL("vae: shortcut behind its level");
  const RowDup dup{(d ? d : &x)->m, d ? d->m.p() : nullptr, d ? d->b0 : 0, t.ft, t.fs};
  norm_conv_rows(x.m, x.b0, t.norm, *t.c, t.pad, t.up, o0, o1, t.resid >= 0 ? s_[t.resid].at(o0) : nullptr, kept ? y.at(o0) : nullptr, d ? &dup : nullptr,
                 t.gamma, n ? n->at(o0) : nullptr);
  y.r1 = o1;
  if (n) n->r1 = o1;
  const bool end = o1 == y.m.H;
  x.need[t.in_n] = end ? x.m.H : std::max(0, o1 - t.pad) / (t.up ? 2 : 1);
  if (t.resid >= 0) s_[t.resid].need[t.resid_n] = o1;
  if (t.dup >= 0) s_[t.dup].need[t.dup_n] = end ? s_[t.dup].m.H : o1 / t.fs;
  trim(x, i);
  if (t.resid >= 0 && t.resid != t.in) trim(s_[t.resid], i);
  if (t.dup >= 0 && t.dup != t.in && t.dup != t.resid) trim(s_[t.dup], i);
}

void RowChain::run(int band, const Sink& sink) {
  Stream& in = s_[0];
  const int H = in.m.H, nb = band > 0 ? (H + band - 1) / band : 1;
  for (int b = 0; b < nb; b++) {
    in.r1 = (int)((int64_t)H * (b + 1) / nb);  // (even bands: a short last one would leave the card idle)
    const int had = s_.back().r1;
    for (int i = 0; i < (int)t_.size(); i++) step(i);
    Stream& o = s_.back();
    if (sink && o.r1 > had) {
      sink(o.at(had), had, o.r1 - had);
      o.m.buf.reset();
      o.b0 = o.r1;
    }
  }
  if (s_.back().r1 != s_.back().m.H) FAIL("vae: the chain stopped at row %d of %d", s_.back().r1, s_.back().m.H);
}

FMap RowChain::take() { return std::move(s_.back().m); }

// ---------------- rows to the host ----------------
namespace {
// two pinned buffers every decode uses in turn (one GPU job at a time makes pictures; the lock is for the others)
constexpr size_t kOutSlot = 16ull << 20;
std::mutex g_out_mu;
uint8_t* out_slots() {
  static uint8_t* p = [] {
    void* v = nullptr;
    HIP_CHECK(hip_host_malloc(&v, 2 * kOutSlot));
    return (uint8_t*)v;
  }();
  return p;
}
}  // namespace

FMap host_map(int H, int W, int C, const std::function<void(int64_t, uint16_t*)>& fill) {
  FMap x = fmap(H, W, C, pad32(C));
  host_pixels(x.p(), H, W, x.Cp, fill);
  return x;
}
void host_pixels(bf16_t* y, int H, int W, int Cp, const std::function<void(int64_t, uint16_t*)>& fill) {
  const size_t row = (size_t)W * Cp * 2;
  const int per = std::max(1, (int)(kOutSlot / row));
  if (row > kOutSlot) FAIL("vae: a row of %d pixels", W);
  const std::lock_guard<std::mutex> l(g_out_mu);
  hipEvent_t ev[2];
  for (hipEvent_t& e : ev) HIP_CHECK(hipEventCreate(&e));
  for (int r0 = 0, k = 0; r0 < H; r0 += per, k ^= 1) {
    const int n = std::min(per, H - r0);
    uint8_t* p = out_slots() + (size_t)k * kOutSlot;
    HIP_CHECK(hipEventSynchronize(ev[k]));  // (its copy before)
    parallel_ranges(n, 16, [&](int64_t a, int64_t b) {
      memset(p + (size_t)a * row, 0, (size_t)(b - a) * row);
      for (int64_t i = a * W; i < b * W; i++) fill((int64_t)r0 * W + i, (uint16_t*)p + i * Cp);
    });
    HIP_CHECK(hipMemcpyAsync((uint8_t*)y + (size_t)r0 * row, p, (size_t)n * row, hipMemcpyHostToDevice, st_main()));
    HIP_CHECK(hipEventRecord(ev[k], st_main()));
  }
  for (hipEvent_t& e : ev) { HIP_CHECK(hipEventSynchronize(e)); HIP_CHECK(hipEventDestroy(e)); }
}

RowsOut::RowsOut(int W, int Cp, Fn f) : row_((int64_t)W * Cp), f_(std::move(f)) {
  rows_ = (int)(kOutSlot / (size_t)(row_ * 2));
  if (rows_ < 1) FAIL("vae: a row of %d pixels", W);
  g_out_mu.lock();
  for (Slot& s : slot_) HIP_CHECK(hipEventCreate(&s.ev));
}
RowsOut::~RowsOut() {
  // (left by an exception: the copies still under way end before the buffers are another decode's)
  if (slot_[0].n || slot_[1].n) (void)hipStreamSynchronize(st_main());
  for (Slot& s : slot_) (void)hipEventDestroy(s.ev);
  g_out_mu.unlock();
}
void RowsOut::convert(int k) {
  Slot& s = slot_[k];
  if (!s.n) return;
  HIP_CHECK(hipEventSynchronize(s.ev));
  f_((const uint16_t*)(out_slots() + (size_t)k * kOutSlot), s.r0, s.n);
  s.n = 0;
}
void RowsOut::push(const bf16_t* p, int r0, int n) {
  for (int d = 0; d < n; d += rows_) {
    Slot& s = slot_[next_];
    convert(next_);
    s.r0 = r0 + d; s.n = std::min(rows_, n - d);
    HIP_CHECK(hipMemcpyAsync(out_slots() + (size_t)next_ * kOutSlot, p + (int64_t)d * row_, (size_t)s.n * row_ * 2,
                             hipMemcpyDeviceToHost, st_main()));
    HIP_CHECK(hipEventRecord(s.ev, st_main()));
    next_ ^= 1;
  }
  if (slot_[next_].n && slot_[next_ ^ 1].n) convert(next_);  // the one before, while the GPU works on
}
void RowsOut::finish() {
  convert(next_);
  convert(next_ ^ 1);
}

}  // namespace korat
