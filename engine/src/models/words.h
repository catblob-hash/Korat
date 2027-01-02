// Words of a prompt with weights, for the DiTs whose picture's rows read the words among their own keys (NegPiP by laksjdjf and hako-mikan, as ComfyUI-ppm has it for MOSS-Image: behaviour only). The
// picture's rows find a word of the weight w with log(max(|w|, 1e-4)) on its scores, all words' less one number so that e^bias is 1 on average over the prompt, and read a word of a negative weight with
// its values times -1. What the words themselves and the reference pictures read stays as it is.
#pragma once
#include <cmath>
#include <functional>
#include <vector>
#include "arch/regions.h"
#include "arch/vision.h"
#include "models/layers.h"
#include "runtime/ops.h"

namespace korat {

struct WordWeights {
  std::vector<float> bias;  // a word each, natural log units; empty: the same for all
  std::vector<int> minus;   // the words that are taken off
  explicit operator bool() const { return !bias.empty() || !minus.empty(); }
  static WordWeights of(const std::vector<float>& w, int L) {
    WordWeights o;
    if (w.empty()) return o;
    if ((int)w.size() != L) FAIL("%zu weights for a prompt of %d tokens", w.size(), L);
    std::vector<double> b(L);
    double mean = 0;
    bool same = true;
    for (int i = 0; i < L; i++) {
      if (!std::isfinite(w[i])) FAIL("a word's weight is no number");
      b[i] = std::log(std::max((double)std::fabs(w[i]), 1e-4));
      mean += std::exp(b[i]) / L;
      same &= b[i] == b[0];
      if (w[i] < 0.f) o.minus.push_back(i);
    }
    if (!same)
      for (double v : b) o.bias.push_back((float)(v - std::log(mean)));
    return o;
  }
};

// Keys of a run of n whose values change their sign, where they lie: in the tiles of the head-dim-128 ring, or as V^T with the keys contiguous
struct KeySigns {
  std::vector<int> keys;
  int n = 0;
  DBuf flips;  // kern::ring_signs'
  explicit operator bool() const { return !keys.empty(); }
  void set(std::vector<int> k, int of) {
    keys = std::move(k), n = of;
    flips.reset();
    if (keys.empty()) return;
    std::vector<uint16_t> f(kern::ring_signs_len(n, true), 0);  // (tiles of 64 keys: enough for those of 32)
    for (int i : keys) f[i] = 0x8000;
    flips = upload(f, false);
  }
  void turn(uint8_t* tiles, int heads, bool q8) const { kern::ring_signs(tiles, kern::ring128_hs(n, q8), heads, n, q8, flips.as<uint16_t>(), st_main()); }
  // vt [rows][ld], this run's first key at column `at`
  void turn(bf16_t* vt, int rows, int64_t ld, int at) const {
    std::vector<uint16_t> s(ld, f2bf(1.f));
    for (int k : keys) s[at + k] = f2bf(-1.f);
    const DBuf d = upload(s);
    kern::scale_channels(vt, 1, rows, (int)ld, d.as<bf16_t>(), vt, st_main());
    sync();
  }
};

// In a pass over rows that hold words and picture: the queries [q0, q1) add bias (a number for each key; 0 outside [lo, hi)) to their scores and find the words of `minus` turned
struct WordRows {
  const DBuf* bias = nullptr;
  const KeySigns* minus = nullptr;
  int q0 = 0, q1 = 0, lo = 0, hi = 0;
  explicit operator bool() const { return (bias && *bias) || (minus && *minus); }
};
// tiles.attend(at) for the queries [from, from + at.Mq): those that read the keys as they are, then the others. out(a, r): the output of query from + r and on; vt: the keys' V^T where they are
// not in tiles; turned: whether the words are turned already, from call to call over the same keys
inline void attend_weighed(const WordRows& s, const RingTiles& in, const kern::AttnArgs& at, int from, bool& turned, const std::function<void(kern::AttnArgs&, int)>& out, bf16_t* vt) {
  RingTiles t;
  t.cur_b = in.cur_b; t.q8 = in.q8; t.item = in.item; t.tiles = in.tiles;
  const int kv = at.heads / at.heads_per_kv, to = from + at.Mq;
  auto turn = [&] {
    if (in.ring >= 0) s.minus->turn(in.tiles, kv, at.qk8);
    else s.minus->turn(vt, kv * at.d, at.a_vds, 0);
    turned = !turned;
  };
  auto part = [&](int q0, int q1, bool own) {
    q0 = std::max(q0, from), q1 = std::min(q1, to);
    if (q0 >= q1) return;
    if (s.minus && *s.minus && turned != own) turn();
    kern::AttnArgs a = at;
    const int r = q0 - from;
    a.Mq = q1 - q0;
    if (at.qk8) a.q8 += (size_t)r * at.q_ts, a.sq += (size_t)r * at.heads, a.q = (const bf16_t*)a.q8;
    else a.q += (size_t)r * at.q_ts;
    out(a, r);
    if (own && s.bias && *s.bias) a.kbias = s.bias->as<float>(), a.kb_lo = s.lo, a.kb_hi = s.hi;
    t.ring = in.ring >= 0 ? std::max(0, rt::attention_ring_produced(a)) : -1;  // (each by a plan for its own rows)
    t.attend(a, 0);
  };
  part(from, s.q0, false);
  part(s.q1, to, false);
  part(s.q0, s.q1, true);
}

}  // namespace korat
