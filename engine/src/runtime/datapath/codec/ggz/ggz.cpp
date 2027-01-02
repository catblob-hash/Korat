#include "runtime/datapath/codec/ggz/ggz.h"
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include "core/gguf.h"

namespace korat::ggz {
namespace {

std::vector<int> range(int a, int b) {
  std::vector<int> v;
  for (int i = a; i < b; i++) v.push_back(i);
  return v;
}

void par(int threads, size_t n, const std::function<void(size_t, size_t, int)>& f) {
  threads = std::max(1, std::min<int>(threads, (int)std::max<size_t>(1, n)));
  std::vector<std::thread> th;
  for (int k = 0; k < threads; k++) th.emplace_back([&, k] { f(n * k / threads, n * (k + 1) / threads, k); });
  for (auto& t : th) t.join();
}

}  // namespace

Spec spec(int t) {
  using namespace korat::gguf;
  Spec s;
  s.type = t;
  s.blck = info(t).blck;
  s.bsz = info(t).bytes;
  auto add = [&](const char* n, std::vector<int> pos) -> Class& {
    s.cls.push_back(Class{n, std::move(pos), {}, {}, 0});
    return s.cls.back();
  };
  auto every = [](int base, int stride, int n, std::vector<int> offs) {
    std::vector<int> v;
    for (int i = 0; i < n; i++)
      for (int o : offs) v.push_back(base + stride * i + o);
    return v;
  };
  auto fp16 = [&](const char* lo, const char* hi, int at) {
    add(lo, {at});
    add(hi, {at + 1});
  };
  switch (t) {
    case Q8_0: fp16("d.lo", "d.hi", 0); add("q", range(2, 34)); break;
    case Q4_0:
    case IQ4_NL: fp16("d.lo", "d.hi", 0); add("q", range(2, 18)); break;
    case Q4_1: fp16("d.lo", "d.hi", 0); fp16("m.lo", "m.hi", 2); add("q", range(4, 20)); break;
    case Q5_0: fp16("d.lo", "d.hi", 0); add("qh", range(2, 6)); add("q", range(6, 22)); break;
    case Q5_1: fp16("d.lo", "d.hi", 0); fp16("m.lo", "m.hi", 2); add("qh", range(4, 8)); add("q", range(8, 24)); break;
    case MXFP4: add("e", {0}); add("q", range(1, 17)); break;
    case Q2_K:
      add("sc", range(0, 16)); add("q", range(16, 80)); fp16("d.lo", "d.hi", 80); fp16("m.lo", "m.hi", 82);
      break;
    case Q3_K: add("hm", range(0, 32)); add("q", range(32, 96)); add("sc", range(96, 108)); fp16("d.lo", "d.hi", 108); break;
    case Q4_K:
      fp16("d.lo", "d.hi", 0); fp16("m.lo", "m.hi", 2);
      add("sc.a", range(4, 8)); add("sc.b", range(8, 12)); add("sc.c", range(12, 16)); add("q", range(16, 144));
      break;
    case Q5_K:
      fp16("d.lo", "d.hi", 0); fp16("m.lo", "m.hi", 2);
      add("sc.a", range(4, 8)); add("sc.b", range(8, 12)); add("sc.c", range(12, 16));
      add("qh", range(16, 48)); add("q", range(48, 176));
      break;
    case Q6_K: add("ql", range(0, 128)); add("qh", range(128, 192)); add("sc", range(192, 208)); fp16("d.lo", "d.hi", 208); break;
    case IQ2_XXS:
      fp16("d.lo", "d.hi", 0);
      add("idx", every(2, 8, 8, {0, 1, 2, 3})); add("sg", every(2, 8, 8, {4, 5, 6})); add("sgsc", every(2, 8, 8, {7}));
      break;
    case IQ2_XS: {
      fp16("d.lo", "d.hi", 0);
      add("hi", every(3, 2, 32, {0}));  // idx bit 8 + 7 sign bits
      Class& c = add("idx", every(2, 2, 32, {0}));
      for (int l = 0; l < 32; l++) { c.csrc.push_back(3 + 2 * l); c.cshift.push_back(0); }
      c.cmask = 1;
      add("sc", range(66, 74));
    } break;
    case IQ2_S: {
      fp16("d.lo", "d.hi", 0);
      add("qh", range(66, 74));
      Class& c = add("idx", range(2, 34));
      for (int i = 0; i < 32; i++) { c.csrc.push_back(66 + i / 4); c.cshift.push_back(2 * (i % 4)); }
      c.cmask = 3;
      add("sg", range(34, 66)); add("sc", range(74, 82));
    } break;
    case IQ3_XXS:
      fp16("d.lo", "d.hi", 0);
      add("idx", range(2, 66)); add("sg", every(66, 4, 8, {0, 1, 2})); add("sgsc", every(66, 4, 8, {3}));
      break;
    case IQ3_S: {
      fp16("d.lo", "d.hi", 0);
      add("qh", range(66, 74));
      Class& c = add("idx", range(2, 66));
      for (int i = 0; i < 64; i++) { c.csrc.push_back(66 + i / 8); c.cshift.push_back(i % 8); }
      c.cmask = 1;
      add("sg", range(74, 106)); add("sc", range(106, 110));
    } break;
    case IQ1_S:
      fp16("d.lo", "d.hi", 0); add("qs", range(2, 34)); add("qh.lo", every(34, 2, 8, {0})); add("qh.hi", every(34, 2, 8, {1}));
      break;
    case IQ1_M: {
      add("qh", range(32, 48));
      Class& c = add("qs", range(0, 32));
      for (int i = 0; i < 32; i++) { c.csrc.push_back(32 + i / 2); c.cshift.push_back(4 * (i % 2)); }
      c.cmask = 7;
      add("sc.lo", every(48, 2, 4, {0})); add("sc.hi", every(48, 2, 4, {1}));
    } break;
    case IQ4_XS:
      fp16("d.lo", "d.hi", 0); add("sch", {2, 3}); add("scl", range(4, 8)); add("q", range(8, 136));
      break;
    case NVFP4: add("d", range(0, 4)); add("q", range(4, 36)); break;  // 4 UE4M3 sub-block scales, E2M1 pairs
    case TQ1_0: add("qs", range(0, 48)); add("qh", range(48, 52)); fp16("d.lo", "d.hi", 52); break;
    case TQ2_0: add("qs", range(0, 64)); fp16("d.lo", "d.hi", 64); break;
    case Q1_0:
    case Q2_0: fp16("d.lo", "d.hi", 0); add("qs", range(2, 18)); break;
    default:
      if (s.bsz > 0 && s.bsz <= kMaxBsz) add("all", range(0, s.bsz));
      break;
  }
  if (s.bsz > kMaxBsz) s.cls.clear();
  return s;
}

int unit_bytes(int w) {
  return w == 8 ? 72 : 68;  // 17 dwords (8-byte elements: 18, 2-way conflicts); small units leave LDS for 8 waves
}

Spec spec_elem(int w, int ctx_shift, int ctx_mask, int unit) {
  Spec s;
  if (!unit) unit = unit_bytes(w);
  if (w < 1 || w > 8 || unit % w || unit > kMaxBsz) return s;
  s.type = kElemType - w;
  s.blck = unit / w;
  s.bsz = unit;
  static const char* names[8] = {"b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"};
  for (int lane = w - 1; lane >= 0; lane--) {
    Class c;
    c.name = names[lane];
    for (int e = 0; e < s.blck; e++) c.pos.push_back(e * w + lane);
    if (lane == w - 2 && ctx_mask) {
      for (int e = 0; e < s.blck; e++) {
        c.csrc.push_back(e * w + w - 1);
        c.cshift.push_back(ctx_shift);
      }
      c.cmask = ctx_mask;
    }
    s.cls.push_back(std::move(c));
  }
  return s;
}

Spec spec_bytes_prev(int ctx_shift, int ctx_mask, int unit) {
  Spec s;
  if (!unit) unit = unit_bytes(1);
  if (unit % 4 || unit > kMaxBsz) return s;
  s.type = kElemType - 1;
  s.blck = unit;
  s.bsz = unit;
  const int Q = unit / 4;
  Class lead, follow;
  lead.name = "lead";
  follow.name = "prev";
  for (int q = 0; q < 4; q++) lead.pos.push_back(q * Q);
  for (int i = 1; i < Q; i++)
    for (int q = 0; q < 4; q++) {
      follow.pos.push_back(q * Q + i);
      follow.csrc.push_back(q * Q + i - 1);
      follow.cshift.push_back(ctx_shift);
    }
  follow.cmask = ctx_mask;
  s.cls.push_back(std::move(lead));
  s.cls.push_back(std::move(follow));
  return s;
}

double plan_bits(const Plan& p) {
  double b = 0;
  for (auto& c : p.choice) b += c.bits[c.mode];
  return b;
}

namespace {

// frequencies (sum 1 << P, every present symbol >= 1, max (1 << P) - 1) from a histogram
void make_freq(const uint64_t* hist, uint16_t* freq, int P) {
  const int64_t kProbScale = (int64_t)1 << P;
  uint64_t tot = 0;
  int present = 0;
  for (int s = 0; s < 256; s++) { tot += hist[s]; present += hist[s] > 0; freq[s] = 0; }
  if (present == 0) { freq[0] = kProbScale - 1; freq[1] = 1; return; }
  if (present == 1) {
    int s = 0;
    while (!hist[s]) s++;
    freq[s] = kProbScale - 1;
    freq[(s + 1) & 255] = 1;
    return;
  }
  int64_t sum = 0;
  for (int s = 0; s < 256; s++) {
    if (!hist[s]) continue;
    const double f = (double)hist[s] * kProbScale / (double)tot;
    freq[s] = (uint16_t)std::max<int64_t>(1, std::min<int64_t>((int64_t)(f + 0.5), kProbScale - 1));
    sum += freq[s];
  }
  // fix the sum where the cost change per unit is smallest
  while (sum != (int64_t)kProbScale) {
    int best = -1;
    double bc = 1e300;
    for (int s = 0; s < 256; s++) {
      if (!hist[s]) continue;
      if (sum < (int64_t)kProbScale) {
        if (freq[s] >= kProbScale - 1) continue;
        const double c = -(double)hist[s] * std::log2((freq[s] + 1.0) / freq[s]);  // negative = gain
        if (c < bc) { bc = c; best = s; }
      } else {
        if (freq[s] <= 1) continue;
        const double c = (double)hist[s] * std::log2((double)freq[s] / (freq[s] - 1.0));
        if (c < bc) { bc = c; best = s; }
      }
    }
    if (sum < (int64_t)kProbScale) { freq[best]++; sum++; }
    else { freq[best]--; sum--; }
  }
}

double coded_bits(const uint64_t* hist, const uint16_t* freq, int P) {
  double b = 0;
  for (int s = 0; s < 256; s++)
    if (hist[s]) b += (double)hist[s] * (P - std::log2((double)freq[s]));
  return b;
}

}  // namespace

double table_bits(const uint64_t* hist) {
  // stored as u16 freq[256]
  (void)hist;
  return 256 * 16;
}

Plan choose_plan(const Spec& s, const uint8_t* data, size_t nb, double budget, Models* models, int threads,
                 int pbits) {
  const int nc = (int)s.cls.size();
  // histograms: per class, order-0 [256] and context [cmask + 1][256]
  Stats st;
  auto &h0 = st.h0, &hc = st.hc;
  h0.assign(nc, std::vector<uint64_t>(256));
  hc.resize(nc);
  for (int c = 0; c < nc; c++)
    if (s.cls[c].cmask) hc[c].assign((size_t)(s.cls[c].cmask + 1) * 256, 0);
  {
    std::vector<std::vector<std::vector<uint64_t>>> H0(threads), HC(threads);
    par(threads, nb, [&](size_t a, size_t b, int k) {
      auto& h0k = H0[k];
      auto& hck = HC[k];
      h0k = h0;
      hck = hc;
      for (size_t i = a; i < b; i++) {
        const uint8_t* blk = data + i * s.bsz;
        for (int c = 0; c < nc; c++) {
          const Class& C = s.cls[c];
          for (size_t j = 0; j < C.pos.size(); j++) {
            const uint8_t v = blk[C.pos[j]];
            h0k[c][v]++;
            if (C.cmask) hck[c][(size_t)((blk[C.csrc[j]] >> C.cshift[j]) & C.cmask) * 256 + v]++;
          }
        }
      }
    });
    for (auto& H : H0)
      for (int c = 0; c < nc && !H.empty(); c++)
        for (int v = 0; v < 256; v++) h0[c][v] += H[c][v];
    for (auto& H : HC)
      for (int c = 0; c < nc && !H.empty(); c++)
        for (size_t v = 0; v < hc[c].size(); v++) hc[c][v] += H[c][v];
  }
  return choose_plan(s, st, nb, budget, models, pbits);
}

Plan choose_plan(const Spec& s, const Stats& st, size_t nb, double budget, Models* models, int pbits) {
  Plan p;
  p.type = s.type;
  p.blck = s.blck;
  p.bsz = s.bsz;
  const int nc = (int)s.cls.size();
  const auto &h0 = st.h0, &hc = st.hc;
  // cost of each mode at precision P, the modes, the budget; returns the number of models
  auto decide = [&](int P, std::vector<Choice>& choice, bool order0_only) {
    choice.assign(nc, Choice{});
    uint16_t fq[256];
    for (int c = 0; c < nc; c++) {
      Choice& ch = choice[c];
      const Class& C = s.cls[c];
      ch.bits[0] = 8.0 * C.pos.size() * nb;
      make_freq(h0[c].data(), fq, P);
      ch.bits[1] = coded_bits(h0[c].data(), fq, P) + table_bits(h0[c].data());
      ch.bits[2] = 1e300;
      if (C.cmask && !order0_only) {
        ch.bits[2] = 0;
        for (int x = 0; x <= C.cmask; x++) {
          make_freq(&hc[c][(size_t)x * 256], fq, P);
          ch.bits[2] += coded_bits(&hc[c][(size_t)x * 256], fq, P) + table_bits(&hc[c][(size_t)x * 256]);
        }
      }
      ch.mode = 0;
      double best = ch.bits[0] * 0.999;  // code a class only if it saves > 0.1%
      for (int m = 1; m <= 2; m++)
        if (ch.bits[m] < best) { best = ch.bits[m]; ch.mode = m; }
    }
    // budget: coded steps per raw byte; keep the classes with the most bits saved per step
    if (budget > 0) {
      const double max_steps = budget * s.bsz;  // per block
      std::vector<int> ord;
      for (int c = 0; c < nc; c++)
        if (choice[c].mode) ord.push_back(c);
      auto gain = [&](int c) { return (choice[c].bits[0] - choice[c].bits[choice[c].mode]) / s.cls[c].pos.size(); };
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return gain(a) > gain(b); });
      double used = 0;
      for (int c : ord) {
        if (used + s.cls[c].pos.size() <= max_steps + 1e-9) used += s.cls[c].pos.size();
        else choice[c].mode = 0;
      }
    }
    int nm = 0;
    for (int c = 0; c < nc; c++) nm += choice[c].mode == 1 ? 1 : choice[c].mode == 2 ? s.cls[c].cmask + 1 : 0;
    return nm;
  };
  auto total = [](const std::vector<Choice>& ch) {
    double b = 0;
    for (auto& c : ch) b += c.bits[c.mode];
    return b;
  };
  int P = pbits ? pbits : kProbBits;
  decide(P, p.choice, false);
  if (pbits == 0) {
    // the higher precision where its tables fit (context classes may give way to order-0 for it)
    std::vector<Choice> hi;
    int nm = decide(kProbBitsHi, hi, false);
    if (nm > kMaxModelsHi) nm = decide(kProbBitsHi, hi, true);
    if (nm <= kMaxModelsHi && total(hi) < total(p.choice)) {
      p.choice = std::move(hi);
      P = kProbBitsHi;
    }
  }
  // context sources must be decoded before their users: the spec order guarantees it
  models->n = 0;
  models->freq.clear();
  models->pbits = P;
  p.steps.clear();
  for (int c = 0; c < nc; c++) {
    const Class& C = s.cls[c];
    const int mode = p.choice[c].mode;
    const int base = models->n;
    if (mode == 1) {
      models->freq.resize((size_t)(base + 1) * 256);
      make_freq(h0[c].data(), &models->freq[(size_t)base * 256], P);
      models->n++;
    } else if (mode == 2) {
      models->freq.resize((size_t)(base + C.cmask + 1) * 256);
      for (int x = 0; x <= C.cmask; x++) make_freq(&hc[c][(size_t)x * 256], &models->freq[(size_t)(base + x) * 256], P);
      models->n += C.cmask + 1;
    }
    if (models->n > kMaxModels) throw std::runtime_error("ggz: too many models");
    for (size_t j = 0; j < C.pos.size(); j++) {
      Step st;
      st.pos = (uint8_t)C.pos[j];
      st.coded = mode != 0;
      st.model = (uint8_t)base;
      if (mode == 2) {
        st.csrc = (uint8_t)C.csrc[j];
        st.cshift = (uint8_t)C.cshift[j];
        st.cmask = (uint8_t)C.cmask;
      }
      p.steps.push_back(st);
    }
  }
  if ((int)p.steps.size() != s.bsz) throw std::runtime_error("ggz: spec does not cover the block");
  {
    std::vector<int> seen(s.bsz, 0);
    for (auto& st : p.steps) seen[st.pos]++;
    for (int i = 0; i < s.bsz; i++)
      if (seen[i] != 1) throw std::runtime_error("ggz: spec position not covered exactly once");
  }
  p.nmodels = models->n;
  p.ncoded = p.nraw = 0;
  for (auto& st : p.steps) (st.coded ? p.ncoded : p.nraw)++;
  return p;
}

// ---------------- encoder ----------------
namespace {

struct Enc {
  const Plan& p;
  const Models& m;
  std::vector<uint16_t> cum;  // [n][257]
  Enc(const Plan& p_, const Models& m_) : p(p_), m(m_) {
    cum.assign((size_t)m.n * 257, 0);
    for (int k = 0; k < m.n; k++)
      for (int s = 0; s < 256; s++) cum[(size_t)k * 257 + s + 1] = (uint16_t)(cum[(size_t)k * 257 + s] + m.freq[(size_t)k * 256 + s]);
  }
  int model_of(const Step& st, const uint8_t* blk) const {
    return st.model + (st.cmask ? ((blk[st.csrc] >> st.cshift) & st.cmask) : 0);
  }
  // one chunk of nblk blocks -> bytes appended (16-byte padded); layout in ggz.h
  void chunk(const uint8_t* data, int nblk, std::vector<uint8_t>& out) const {
    const int bsz = p.bsz, G = (nblk + kLanes - 1) / kLanes;
    const std::vector<Run> runs = raw_runs(p);
    const Payload py = payload(p, runs, nblk % kLanes == 0);
    const int k = py.k, nr = (int)runs.size();
    const std::vector<int>& lastlen = py.lastlen;
    const std::vector<int>& pay = py.pos;
    (void)nr;
    (void)lastlen;
    const std::vector<int> rp = raw_positions(p);
    std::vector<uint8_t> raw((size_t)nblk * p.nraw - (size_t)(nblk % kLanes == 0) * kLanes * py.kr);
    for (int g = 0; g < G; g++) {
      const int nbg = std::min(kLanes, nblk - g * kLanes), mg = p.nraw - (g == G - 1 ? py.kr : 0);
      uint8_t* rb = raw.data() + (size_t)g * kLanes * p.nraw;
      for (int b = 0; b < nbg; b++)
        for (int r = 0; r < mg; r++) rb[raw_at(nbg, mg, r, b)] = data[(size_t)(g * kLanes + b) * bsz + rp[r]];
    }
    uint32_t x[kStates][kLanes];
    for (int t = 0; t < kStates; t++)
      for (int j = 0; j < kLanes; j++) {
        x[t][j] = 1u << 24;
        for (int i = 3 * t; i < std::min(k, 3 * t + 3); i++)
          x[t][j] |= (uint32_t)data[(size_t)((G - 1) * kLanes + j) * bsz + pay[i]] << (8 * (i - 3 * t));
      }
    // rANS: symbols in reverse decode order; coded step si of a group uses state si % kStates
    std::vector<int> cs;
    for (int i = 0; i < bsz; i++)
      if (p.steps[i].coded) cs.push_back(i);
    std::vector<uint16_t> w;
    for (int g = G - 1; g >= 0; g--)
      for (int si = (int)cs.size() - 1 - (g == G - 1 ? py.kc : 0); si >= 0; si--) {
        const Step& st = p.steps[cs[si]];
        uint32_t* xs = x[si % kStates];
        for (int j = kLanes - 1; j >= 0; j--) {
          const int b = g * kLanes + j;
          if (b >= nblk) continue;
          const uint8_t* blk = data + (size_t)b * bsz;
          const int mo = model_of(st, blk);
          const uint32_t s = blk[st.pos];
          const uint32_t f = m.freq[(size_t)mo * 256 + s], c = cum[(size_t)mo * 257 + s];
          if (!f) throw std::runtime_error("ggz: symbol not in table");
          if (xs[j] >= (f << (32 - m.pbits))) {
            w.push_back((uint16_t)(xs[j] & 0xffff));
            xs[j] >>= 16;
          }
          xs[j] = ((xs[j] / f) << m.pbits) + (xs[j] % f) + c;
        }
      }
    std::reverse(w.begin(), w.end());
    const size_t o = out.size(), wo = words_offset(raw.size());
    out.resize(o + ((wo + w.size() * 2 + 15) & ~(size_t)15), 0);
    uint8_t* q = out.data() + o;
    memcpy(q, x, sizeof x);
    memcpy(q + sizeof x, raw.data(), raw.size());
    memcpy(q + wo, w.data(), w.size() * 2);
  }
};

}  // namespace

void encode(const Plan& p, const Models& m, const uint8_t* data, size_t nb, int L, Code* out, int threads) {
  out->L = L;
  out->nblocks = nb;
  const size_t cb = (size_t)kLanes * L, nch = (nb + cb - 1) / cb;
  std::vector<std::vector<uint8_t>> ch(nch);
  Enc e(p, m);
  std::atomic<size_t> next{0};
  par(threads, (size_t)threads, [&](size_t, size_t, int) {
    for (size_t c; (c = next.fetch_add(1)) < nch;) {
      const size_t b0 = c * cb, n = std::min(cb, nb - b0);
      e.chunk(data + b0 * p.bsz, (int)n, ch[c]);
    }
  });
  out->off.assign(nch + 1, 0);
  for (size_t c = 0; c < nch; c++) out->off[c + 1] = out->off[c] + ch[c].size();
  out->bytes.resize(out->off[nch]);
  for (size_t c = 0; c < nch; c++) memcpy(out->bytes.data() + out->off[c], ch[c].data(), ch[c].size());
}

// ---------------- CPU reference decoder (the GPU algorithm) ----------------
bool decode_chunk(const Plan& p, const Models& m, const uint8_t* q, size_t bytes, int nblk, uint8_t* out) {
  std::vector<uint8_t> sym;
  std::vector<uint32_t> fc;
  make_luts(m, &sym, &fc);
  return decode_chunk(p, sym.data(), fc.data(), q, bytes, nblk, out, m.pbits);
}

bool decode_chunk(const Plan& p, const uint8_t* sym, const uint32_t* fc, const uint8_t* q, size_t bytes, int nblk,
                  uint8_t* out, int pbits) {
  const uint32_t kProbScale = 1u << pbits;
  const int bsz = p.bsz, G = (nblk + kLanes - 1) / kLanes, nraw = p.nraw;
  const std::vector<Run> runs = raw_runs(p);
  const Payload py = payload(p, runs, nblk % kLanes == 0);
  const int k = py.k;
  const std::vector<int>& pay = py.pos;
  const std::vector<int> rp = raw_positions(p);
  uint32_t x[kStates][kLanes];
  memcpy(x, q, sizeof x);
  const size_t rawtot = (size_t)nblk * nraw - (size_t)kLanes * py.kr;
  const size_t wo = words_offset(rawtot);
  if (wo > bytes) return false;
  const uint16_t* w = (const uint16_t*)(q + wo);
  const size_t nw = (bytes - wo) / 2;
  size_t wp = 0;
  std::vector<uint8_t> img((size_t)kLanes * bsz);
  for (int g = 0; g < G; g++) {
    const int nbg = std::min(kLanes, nblk - g * kLanes);
    const uint8_t* rb = q + sizeof x + (size_t)g * kLanes * nraw;
    const int mg = nraw - (g == G - 1 ? py.kr : 0);
    for (int b = 0; b < nbg; b++)
      for (int r = 0; r < mg; r++) img[(size_t)b * bsz + rp[r]] = rb[raw_at(nbg, mg, r, b)];
    int si = 0;
    const int nc = p.ncoded - (g == G - 1 ? py.kc : 0);
    for (const Step& st : p.steps) {
      if (!st.coded) continue;
      if (si >= nc) break;
      uint32_t* xs = x[si++ % kStates];
      bool need[kLanes];
      for (int j = 0; j < kLanes; j++) {
        need[j] = false;
        if (j >= nbg) continue;
        uint8_t* bb = &img[(size_t)j * bsz];
        const int mo = st.model + (st.cmask ? ((bb[st.csrc] >> st.cshift) & st.cmask) : 0);
        const uint32_t slot = xs[j] & (kProbScale - 1);
        const uint32_t s = sym[(size_t)mo * kProbScale + slot], f = fc[(size_t)mo * 256 + s];
        xs[j] = (f & 0xffff) * (xs[j] >> pbits) + slot - (f >> 16);
        bb[st.pos] = (uint8_t)s;
        need[j] = xs[j] < kL;
      }
      for (int j = 0; j < kLanes; j++)
        if (need[j]) {
          if (wp >= nw) return false;
          xs[j] = (xs[j] << 16) | w[wp++];
        }
    }
    if (g == G - 1) {
      for (int j = 0; j < nbg; j++) {
        for (int t = 0; t < kStates; t++)
          if ((x[t][j] >> 24) != 1) return false;
        for (int i = 0; i < k; i++) img[(size_t)j * bsz + pay[i]] = (uint8_t)(x[i / 3][j] >> (8 * (i % 3)));
      }
    }
    memcpy(out + (size_t)g * kLanes * bsz, img.data(), (size_t)nbg * bsz);
  }
  return wp + 8 > nw;  // the chunk ends in < 8 padding words
}

Payload payload(const Plan& p, const std::vector<Run>& runs, bool full) {
  Payload y;
  y.lastlen.resize(runs.size());
  for (size_t r = 0; r < runs.size(); r++) y.lastlen[r] = runs[r].len;
  if (!full) return y;
  y.k = std::min(3 * kStates, p.bsz);
  y.kc = std::min(y.k, p.ncoded);
  y.kr = y.k - y.kc;
  std::vector<int> cpos;
  for (auto& st : p.steps)
    if (st.coded) cpos.push_back(st.pos);
  for (int i = p.ncoded - y.kc; i < p.ncoded; i++) y.pos.push_back(cpos[i]);
  int rem = y.kr;
  for (int r = (int)runs.size() - 1; r >= 0; r--) {
    const int take = std::min(rem, runs[r].len);
    y.lastlen[r] = runs[r].len - take;
    rem -= take;
  }
  for (size_t r = 0; r < runs.size(); r++)
    for (int o = y.lastlen[r]; o < runs[r].len; o++) y.pos.push_back(runs[r].start + o);
  // a decoded step of the last group must not take its context from a payload byte
  int si = 0;
  for (auto& st : p.steps) {
    if (!st.coded) continue;
    if (si++ >= p.ncoded - y.kc) break;
    if (st.cmask)
      for (int q : y.pos)
        if (q == st.csrc) throw std::runtime_error("ggz: context source in the payload");
  }
  return y;
}

void make_luts(const Models& m, std::vector<uint8_t>* sym, std::vector<uint32_t>* fc) {
  const size_t kProbScale = (size_t)1 << m.pbits;
  sym->assign((size_t)m.n * kProbScale, 0);
  fc->assign((size_t)m.n * 256, 0);
  for (int k = 0; k < m.n; k++) {
    uint32_t c = 0;
    for (int s = 0; s < 256; s++) {
      const uint32_t f = m.freq[(size_t)k * 256 + s];
      (*fc)[(size_t)k * 256 + s] = f | (c << 16);
      for (uint32_t i = 0; i < f; i++) (*sym)[(size_t)k * kProbScale + c + i] = (uint8_t)s;
      c += f;
    }
  }
}

TierPlan tier_plan(Tier t) {
  switch (t) {
    case Tier::kVram:
    case Tier::kRamOnDemand: return TierPlan{true, 0, 16};
    case Tier::kRamStream: return TierPlan{false, 0, 16};
    case Tier::kRamStreamBusy: return TierPlan{false, 0.1, 16};
    case Tier::kNvme: return TierPlan{false, 0, 32};
  }
  return TierPlan{};
}

std::vector<int> raw_positions(const Plan& p) {
  std::vector<int> r;
  for (auto& st : p.steps)
    if (!st.coded) r.push_back(st.pos);
  std::sort(r.begin(), r.end());
  return r;
}

std::vector<Run> raw_runs(const Plan& p) {
  std::vector<int> pos;
  for (auto& st : p.steps)
    if (!st.coded) pos.push_back(st.pos);
  std::sort(pos.begin(), pos.end());
  std::vector<Run> r;
  for (int q : pos) {
    if (!r.empty() && r.back().start + r.back().len == q) r.back().len++;
    else r.push_back(Run{q, 1});
  }
  return r;
}

std::vector<HPos> positions(const Spec& s, int* tables) {
  std::vector<HPos> v;
  uint32_t h = 0;
  for (auto& c : s.cls) {
    for (size_t j = 0; j < c.pos.size(); j++) {
      uint32_t at = (uint32_t)c.pos[j];
      if (c.cmask) at |= (uint32_t)c.csrc[j] << 8 | (uint32_t)c.cshift[j] << 16 | (uint32_t)c.cmask << 24;
      v.push_back({at, h});
    }
    h += (uint32_t)c.cmask + 1;
  }
  *tables = (int)h;
  return v;
}

Stats stats(const Spec& s, const uint32_t* h) {
  Stats st;
  for (auto& c : s.cls) {
    const int x = c.cmask + 1;
    std::vector<uint64_t> all(256), each;
    for (int j = 0; j < x * 256; j++) all[(size_t)j & 255] += h[j];
    if (c.cmask) each.assign(h, h + x * 256);
    st.h0.push_back(std::move(all));
    st.hc.push_back(std::move(each));
    h += x * 256;
  }
  return st;
}

GTensor make_gtensor(const Plan& p, uint64_t luts) {
  GTensor t{};
  t.bsz = p.bsz;
  t.nraw = p.nraw;
  t.nmodels = p.nmodels;
  t.ncoded = p.ncoded;
  t.luts = luts;
  int c = 0;
  for (const Step& s : p.steps)
    if (s.coded)
      t.steps[c++] = s.pos | (uint32_t)s.model << 8 | (uint32_t)s.cmask << 12 | (uint32_t)s.cshift << 15 |
                     (uint32_t)s.csrc << 18;
  const std::vector<Run> runs = raw_runs(p);
  const Payload py = payload(p, runs, true);
  t.kc = py.kc;
  t.kr = py.kr;
  const std::vector<int> rp = raw_positions(p);
  for (size_t i = 0; i < rp.size(); i++) t.rpos4[i / 4] |= (uint32_t)rp[i] << (8 * (i % 4));
  for (size_t j = 0; 4 * j + 3 < rp.size(); j++)
    if (rp[4 * j + 1] == rp[4 * j] + 1 && rp[4 * j + 2] == rp[4 * j] + 2 && rp[4 * j + 3] == rp[4 * j] + 3)
      t.cons |= 1ull << j;
  for (size_t i = 0; i < py.pos.size(); i++) t.paypos[i] = (uint8_t)py.pos[i];
  // within a batch of kStates coded steps the decoder reads every context before it writes any symbol
  for (int s = 0; s < p.ncoded; s++) {
    const uint32_t cm = (t.steps[s] >> 12) & 7, src = (t.steps[s] >> 18) & 255;
    if (!cm) continue;
    for (int q = s - s % kStates; q < s; q++)
      if ((t.steps[q] & 255) == src) throw std::runtime_error("ggz: context source in the same step batch");
  }
  return t;
}

std::vector<uint32_t> enc_tables(const Models& m) {
  std::vector<uint32_t> t((size_t)m.n * 256);
  for (int k = 0; k < m.n; k++) {
    uint32_t c = 0;
    for (int s = 0; s < 256; s++) {
      const uint32_t f = m.freq[(size_t)k * 256 + s];
      t[(size_t)k * 256 + s] = f | c << 16;
      c += f;
    }
  }
  return t;
}

size_t chunk_bytes(const Plan& p, int nblk, size_t words) {
  const int kr = nblk % kLanes ? 0 : std::min(3 * kStates, p.bsz) - std::min(std::min(3 * kStates, p.bsz), p.ncoded);
  return (words_offset((size_t)nblk * p.nraw - (size_t)kLanes * kr) + words * 2 + 15) & ~(size_t)15;
}

std::vector<uint32_t> gpu_lut(const Models& m) {
  const size_t kProbScale = (size_t)1 << m.pbits;
  std::vector<uint32_t> l((size_t)m.n * kProbScale, 0);
  for (int k = 0; k < m.n; k++) {
    uint32_t c = 0;
    for (int s = 0; s < 256; s++) {
      const uint32_t f = m.freq[(size_t)k * 256 + s];
      for (uint32_t i = 0; i < f; i++) l[(size_t)k * kProbScale + c + i] = (uint32_t)s | f << 8 | i << 20;
      c += f;
    }
  }
  return l;
}

}  // namespace korat::ggz
