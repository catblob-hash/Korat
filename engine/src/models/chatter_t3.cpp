// Chatterbox's T3, see chatter_t3.h.
#include "models/chatter_t3.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include "arch/style1d.h"
#include "core/parallel.h"
#include "models/chatter_files.h"
#include "models/speech_lora.h"
#include "runtime/ops.h"
#include "runtime/seg.h"

namespace korat {

namespace {
constexpr int kTextStart = 255, kTextStop = 0;
// y [n][O] = x [n][I] w^T + b, w [O][I]
std::vector<float> matmul(const std::vector<float>& x, int I, const std::vector<float>& w, const std::vector<float>& b) {
  const int n = (int)(x.size() / I), O = (int)(w.size() / I);
  std::vector<float> y((size_t)n * O);
  parallel_for(n, 0, [&](int64_t r) {
    const float* a = &x[(size_t)r * I];
    for (int o = 0; o < O; o++) {
      const float* k = &w[(size_t)o * I];
      float s[16] = {};
      for (int i = 0; i + 16 <= I; i += 16)
        for (int j = 0; j < 16; j++) s[j] += a[i + j] * k[i + j];
      double t = b.empty() ? 0.0 : b[o];
      for (float v : s) t += v;
      for (int i = I / 16 * 16; i < I; i++) t += (double)a[i] * k[i];
      y[(size_t)r * O + o] = (float)t;
    }
  });
  return y;
}
// X.weight on the host with what LoRAs add to it
std::vector<float> matrix(const SafeTensors& st, const std::string& x) {
  std::vector<float> w = st.to_f32(x + ".weight");
  const std::vector<SafeTensors::Adapter>* adds = st.adapters(x);
  if (!adds) return w;
  const auto& sh = st.info(x + ".weight").shape;
  const int N = (int)sh.at(0), K = (int)sh.at(1);
  std::vector<double> d(w.begin(), w.end());
  for (const SafeTensors::Adapter& l : *adds) {
    const std::vector<float> a = l.from->to_f32(l.a), b = l.from->to_f32(l.b);
    const int R = (int)(a.size() / K);
    parallel_for(N, 0, [&](int64_t n) {
      for (int r = 0; r < R; r++) {
        const double f = (double)l.scale * b[(size_t)n * R + r];
        for (int k = 0; k < K; k++) d[(size_t)n * K + k] += f * a[(size_t)r * K + k];
      }
    });
  }
  for (size_t i = 0; i < w.size(); i++) w[i] = (float)d[i];
  return w;
}
}  // namespace

bool ChatterT3::is_t3(const SafeTensors& st) { return st.has("speech_emb.weight") && st.has("speech_head.weight") && st.has("cond_enc.spkr_enc.weight") && st.has("text_emb.weight"); }

size_t ChatterT3::bytes() const { return net_.bytes() + head_.bytes(); }

void ChatterT3::load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras, const std::string& beside) {
  *this = ChatterT3();
  SafeTensors st(path);
  chatter_names(st, beside);
  if (!is_t3(st)) FAIL("%s is not Chatterbox's T3", path.c_str());
  const bool gpt = st.has("tfmr.h.0.ln_1.weight");
  // (GPT-2's matrices lie the other way round)
  add_speech_loras(st, loras, {""}, {}, gpt ? [](const std::string& l) { return l.rfind("tfmr.h.", 0) == 0; } : std::function<bool(const std::string&)>());
  const auto &ts = st.info("text_emb.weight").shape, &ss = st.info("speech_emb.weight").shape;
  text_n_ = (int)ts[0]; H_ = (int)ts[1]; V_ = (int)ss[0];
  kind_ = gpt ? Kind::Turbo : text_n_ > 1000 ? Kind::Multilingual : Kind::English;
  if (V_ < kSpeech + 2) FAIL("%s: a speech vocabulary of %d", path.c_str(), V_);
  PlainNet::Cfg c;
  c.H = H_;
  c.D = 64;
  c.heads = c.kv_heads = H_ / 64;
  c.eps = 1e-5f;
  if (gpt) {
    c.gpt2 = true;
    while (st.has(strf("tfmr.h.%d.ln_1.weight", c.layers))) c.layers++;
    c.ffn = (int)st.info("tfmr.h.0.mlp.c_fc.weight").shape[1];
    net_.load(st, "tfmr.", c, prec);
  } else {
    c.qk_norm = false;
    while (st.has(strf("tfmr.layers.%d.input_layernorm.weight", c.layers))) c.layers++;
    c.ffn = (int)st.info("tfmr.layers.0.mlp.gate_proj.weight").shape[0];
    // Llama 3's positions: slow turns stretched by 8, those between 8192 and 2048 rows a turn by a part of it
    for (int i = 0; i < 32; i++) {
      const double f = 1.0 / std::pow(500000.0, (double)(2 * i) / 64.0), turn = 2 * 3.14159265358979323846 / f, lo = 8192.0, hi = 2048.0;
      double g = f;
      if (turn > lo) g = f / 8.0;
      else if (turn >= hi) {
        const double s = (lo / turn - 1.0) / 3.0;
        g = (1 - s) * f / 8.0 + s * f;
      }
      c.inv_freq.push_back((float)g);
    }
    net_.load(st, "tfmr.", c, prec);
  }
  if (H_ % 64) FAIL("%s: rows of %d values", path.c_str(), H_);
  {
    // (a row a speech token; rows of zeros behind them, since the products of more than 8 rows want a multiple of 8 of them, in tiles of 32)
    const auto& sh = st.info("speech_head.weight").shape;
    const std::vector<float> w = matrix(st, "speech_head");
    const int N = ((int)sh.at(0) + 31) / 32 * 32;
    std::vector<uint16_t> rows((size_t)N * H_, 0);
    for (size_t i = 0; i < w.size(); i++) rows[i] = f2bf(w[i]);
    head_ = net_.of_rows(rows.data(), N, H_);
  }
  if (st.has("speech_head.bias")) head_b_ = load_vec_f32(st, "speech_head.bias");
  text_ = st.to_f32("text_emb.weight");
  speech_ = st.to_f32("speech_emb.weight");
  spk_w_ = matrix(st, "cond_enc.spkr_enc");
  spk_b_ = st.to_f32("cond_enc.spkr_enc.bias");
  if (!gpt) {
    text_pos_ = st.to_f32("text_pos_emb.emb.weight");
    speech_pos_ = st.to_f32("speech_pos_emb.emb.weight");
    emo_ = matrix(st, "cond_enc.emotion_adv_fc");
    const std::string p = "cond_enc.perceiver.", a = p + "attn.";
    per_.query = st.to_f32(p + "pre_attention_query");
    per_.n = (int)(per_.query.size() / H_);
    per_.nw = st.to_f32(a + "norm.weight"); per_.nb = st.to_f32(a + "norm.bias");
    per_.qw = matrix(st, a + "to_q"); per_.qb = st.to_f32(a + "to_q.bias");
    per_.kw = matrix(st, a + "to_k"); per_.kb = st.to_f32(a + "to_k.bias");
    per_.vw = matrix(st, a + "to_v"); per_.vb = st.to_f32(a + "to_v.bias");
    per_.ow = matrix(st, a + "proj_out"); per_.ob = st.to_f32(a + "proj_out.bias");
  } else {
    // (the positions of a GPT-2, one table for all rows)
    text_pos_ = st.to_f32("tfmr.wpe.weight");
  }
  desc_ = strf("T3 %d layers of %d, %s", c.layers, H_, prec_desc(head_, prec).c_str());
}

std::vector<float> ChatterT3::perceive(std::vector<float> h) const {
  const int H = H_, heads = 4, d = H / heads;
  auto norm = [&](const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t r = 0; r < x.size() / H; r++) {
      double m = 0, v = 0;
      for (int i = 0; i < H; i++) m += x[r * H + i];
      m /= H;
      for (int i = 0; i < H; i++) v += (x[r * H + i] - m) * (x[r * H + i] - m);
      const double s = 1 / std::sqrt(v / H + 1e-5);
      for (int i = 0; i < H; i++) y[r * H + i] = (float)((x[r * H + i] - m) * s * per_.nw[i] + per_.nb[i]);
    }
    return y;
  };
  // x + W_o attention(norm x, norm k): the queries over the voice's rows, then over themselves
  auto block = [&](const std::vector<float>& x, const std::vector<float>& on) {
    const std::vector<float> q = matmul(norm(x), H, per_.qw, per_.qb), kn = norm(on), k = matmul(kn, H, per_.kw, per_.kb), v = matmul(kn, H, per_.vw, per_.vb);
    const int M = (int)(q.size() / H), N = (int)(k.size() / H);
    std::vector<float> o((size_t)M * H);
    const double scale = 1 / std::sqrt((double)d);
    parallel_for(M, 0, [&](int64_t m) {
      std::vector<double> s(N);
      for (int e = 0; e < heads; e++) {
        double top = -1e300, sum = 0;
        for (int n = 0; n < N; n++) {
          double t = 0;
          for (int i = 0; i < d; i++) t += (double)q[(size_t)m * H + e * d + i] * k[(size_t)n * H + e * d + i];
          s[n] = t * scale;
          top = std::max(top, s[n]);
        }
        for (double& t : s) sum += t = std::exp(t - top);
        for (int i = 0; i < d; i++) {
          double t = 0;
          for (int n = 0; n < N; n++) t += s[n] * v[(size_t)n * H + e * d + i];
          o[(size_t)m * H + e * d + i] = (float)(t / sum);
        }
      }
    });
    std::vector<float> y = matmul(o, H, per_.ow, per_.ob);
    for (size_t i = 0; i < y.size(); i++) y[i] += x[i];
    return y;
  };
  const std::vector<float> a = block(per_.query, h);
  return block(a, a);
}

std::vector<float> ChatterT3::prompt(const Request& q, bool uncond) const {
  const int H = H_;
  if (!q.voice || (q.voice->rows.empty() ? q.voice->speaker.size() * H != spk_w_.size() : q.voice->rows.size() % H || q.voice->rows.size() < (size_t)2 * H)) FAIL("Chatterbox speaks in the voice of a recording: %zu values of a speaker, %zu expected", q.voice ? q.voice->speaker.size() : 0, spk_w_.size() / H);
  const bool gpt = kind_ == Kind::Turbo;
  // (rows a file has ready: the voice's vector and its tokens' are among them, the feeling's comes behind them as asked)
  const std::vector<float>& ready = q.voice->rows;
  std::vector<float> out = ready.empty() ? matmul(q.voice->speaker, (int)q.voice->speaker.size(), spk_w_, spk_b_) : std::vector<float>(ready.begin(), ready.end() - (gpt ? 0 : H));
  auto add = [&](const std::vector<float>& table, int id, const std::vector<float>* pos, int at, bool zero = false) {
    if (id < 0 || (size_t)(id + 1) * H > table.size()) FAIL("token %d of a table of %zu", id, table.size() / H);
    if (pos && (size_t)(at + 1) * H > pos->size()) FAIL("Chatterbox has %zu places for a text, this one has more", pos->size() / H);
    for (int i = 0; i < H; i++) out.push_back((zero ? 0.f : table[(size_t)id * H + i]) + (pos ? (*pos)[(size_t)at * H + i] : 0.f));
  };
  if (gpt) {
    for (int t : q.voice->tokens) add(speech_, t, nullptr, 0);
    for (int t : q.text) add(text_, t, nullptr, 0);
    add(speech_, kSpeech, nullptr, 0);
  } else {
    if (!q.voice->tokens.empty()) {
      const std::vector<int>& key = q.voice->tokens;
      auto it = std::find_if(seen_.begin(), seen_.end(), [&](auto& s) { return s.first == key; });
      if (it == seen_.end()) {
        std::vector<float> rows;
        std::swap(rows, out);
        for (size_t t = 0; t < key.size(); t++) add(speech_, key[t], &speech_pos_, (int)t);
        std::swap(rows, out);
        if (seen_.size() > 7) seen_.erase(seen_.begin());
        seen_.emplace_back(key, perceive(std::move(rows)));
        it = seen_.end() - 1;
      }
      out.insert(out.end(), it->second.begin(), it->second.end());
    }
    for (int i = 0; i < H; i++) out.push_back(q.exaggeration * emo_[i]);
    // (without the text its places are still there)
    add(text_, kTextStart, &text_pos_, 0, uncond);
    for (size_t t = 0; t < q.text.size(); t++) add(text_, q.text[t], &text_pos_, (int)t + 1, uncond);
    add(text_, kTextStop, &text_pos_, (int)q.text.size() + 1, uncond);
    // the start of speech stands there twice, as officially
    add(speech_, kSpeech, &speech_pos_, 0);
    add(speech_, kSpeech, &speech_pos_, 0);
  }
  if (gpt)
    for (size_t r = 0; r < out.size() / H; r++) {
      if ((r + 1) * H > text_pos_.size()) FAIL("Chatterbox Turbo has %zu places, this text and voice take more", text_pos_.size() / H);
      for (int i = 0; i < H; i++) out[r * H + i] += text_pos_[r * H + i];
    }
  return out;
}

int ChatterT3::draw(Kind kind, const Request& r, const float* cond, const float* uncond, int V, const std::vector<uint8_t>& seen, float u) {
  std::vector<float> l(cond, cond + V);
  if (uncond) for (int i = 0; i < V; i++) l[i] = cond[i] + r.guidance * (cond[i] - uncond[i]);
  const float inf = std::numeric_limits<float>::infinity();
  auto penalty = [&] {
    if (r.repetition != 1.f) for (int i = 0; i < V; i++) if (seen[i]) l[i] = l[i] < 0 ? l[i] * r.repetition : l[i] / r.repetition;
  };
  auto warm = [&] { if (r.temperature != 1.f) for (float& v : l) v /= r.temperature; };
  std::vector<double> p(V);
  auto soft = [&] {
    const float top = *std::max_element(l.begin(), l.end());
    double s = 0;
    for (int i = 0; i < V; i++) s += p[i] = l[i] == -inf ? 0.0 : std::exp((double)l[i] - top);
    for (double& v : p) v /= s;
  };
  std::vector<int> order;
  auto top_p = [&] {  // the least likely ones that together have no more than 1 - top_p go; the most likely stays
    if (r.top_p >= 1.f) return;
    soft();
    order.resize(V);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[a] < l[b]; });
    double s = 0;
    for (int i = 0; i + 1 < V && (s += p[order[i]]) <= 1.0 - (double)r.top_p; i++) l[order[i]] = -inf;
  };
  if (!(r.temperature > 0.f)) {  // the largest
    if (kind != Kind::Turbo) penalty();
    return (int)(std::max_element(l.begin(), l.end()) - l.begin());
  }
  if (kind == Kind::Turbo) {
    warm();
    if (r.top_k > 0 && r.top_k < V) {
      std::vector<float> s(l);
      std::nth_element(s.begin(), s.begin() + r.top_k - 1, s.end(), std::greater<float>());
      for (float& v : l) if (v < s[r.top_k - 1]) v = -inf;
    }
    top_p();
    penalty();
  } else {
    penalty();
    warm();
    if (r.min_p > 0.f) {
      soft();
      const double top = *std::max_element(p.begin(), p.end());
      for (int i = 0; i < V; i++) if (p[i] < (double)r.min_p * top) l[i] = -inf;
    }
    top_p();
  }
  soft();
  double s = 0;
  int last = 0;
  for (int i = 0; i < V; i++) {
    if (p[i] <= 0) continue;
    last = i;
    if ((s += p[i]) > (double)u) return i;
  }
  return last;
}

void ChatterT3::generate(const std::vector<Request>& q, int side, const More& more) {
  const int H = H_, P = kern::KV_PAGE, V = V_;
  const bool gpt = kind_ == Kind::Turbo;
  stats = Stats();
  // a request is one sequence, or two with guidance: rows of a step stand by the sequence, the one without the text behind the one with it
  auto two = [&](const Request& r) { return !gpt && r.guidance != 0.f; };
  side = std::max(1, std::min(side, kern::kSegMaxRows / 2));
  struct Live {
    int k = 0, slot[2] = {-1, -1}, len = 0, tokens = 0, last = 0;
    std::vector<uint8_t> seen;
    std::mt19937_64 rng;
  };
  int cap = 0;
  int64_t pages = 0;
  std::vector<std::vector<float>> rows[2];
  for (auto& v : rows) v.resize(q.size());
  for (size_t k = 0; k < q.size(); k++) {
    rows[0][k] = prompt(q[k], false);
    if (two(q[k])) rows[1][k] = prompt(q[k], true);
    if (tap) { tap((int)k, "prompt", rows[0][k].data(), rows[0][k].size()); if (two(q[k])) tap((int)k, "prompt", rows[1][k].data(), rows[1][k].size()); }
    const int n = (int)(rows[0][k].size() / H) + q[k].most + 2;
    if (gpt && (size_t)n * H > text_pos_.size()) FAIL("Chatterbox Turbo has %zu places, this text and voice take more", text_pos_.size() / H);
    if (!gpt && (size_t)(q[k].most + 2) * H > speech_pos_.size()) FAIL("Chatterbox has %zu places for speech tokens", speech_pos_.size() / H);
    cap = std::max(cap, n);
    if ((int)k < side) pages += 2 * ((n - q[k].most + 260 + P - 1) / P);
  }
  net_.open(2 * side, cap, (int)pages);
  std::vector<int> free_slots(2 * side);
  std::iota(free_slots.rbegin(), free_slots.rend(), 0);
  std::vector<Live> live;
  std::vector<uint8_t> h;
  auto put = [&](const void* d, size_t b) {
    const size_t o = h.size();
    h.resize((o + b + 63) / 64 * 64);
    memcpy(h.data() + o, d, b);
    return o;
  };
  const int half = 32;
  size_t next = 0;
  // logits of `n` rows behind the last norm, in the order of the live sequences
  auto score = [&](float* x, int n) {
    DBuf lg((size_t)n * head_.N * 4);
    net_.project(head_, x, n, lg.get(), head_.N, kern::OutMode::StoreF32);
    return lg;
  };
  // ... on the host, without the rows of zeros
  auto fetch = [&](const DBuf& lg, size_t n) {
    std::vector<float> l = download<float>(lg.get(), n * head_.N);
    for (size_t i = 1; i < n; i++) memmove(&l[i * V], &l[i * head_.N], (size_t)V * 4);
    l.resize(n * V);
    return l;
  };
  const std::vector<float> hb = head_b_ ? download<float>(head_b_.get(), V) : std::vector<float>();
  // the next token of every live sequence out of its rows of logits; those that end leave
  auto choose = [&](std::vector<float>& l, size_t from) {
    if (!hb.empty()) for (size_t i = 0; i < l.size(); i++) l[i] += hb[i % V];
    std::vector<size_t> at;
    size_t r = 0;
    for (size_t m = from; m < live.size(); m++) {
      const int n = two(q[live[m].k]) ? 2 : 1;
      if (tap) tap(live[m].k, "logits", &l[r * V], (size_t)n * V);
      at.push_back(r);
      r += n;
    }
    std::vector<int> got(live.size() - from);
    parallel_for((int64_t)got.size(), 0, [&](int64_t i) {
      Live& a = live[from + i];
      const Request& w = q[a.k];
      const float u = w.numbers ? (*w.numbers)[a.tokens % w.numbers->size()] : (float)(a.rng() >> 40) * 0x1p-24f;
      const float* c = &l[at[i] * V];
      got[i] = draw(kind_, w, c, two(w) ? c + V : nullptr, V, a.seen, u);
    });
    for (size_t i = got.size(); i-- > 0;) {
      Live& a = live[from + i];
      const int t = got[i];
      bool on = t != kSpeech + 1;
      a.last = t;
      if (gpt && a.tokens == 0) std::fill(a.seen.begin(), a.seen.end(), 0);  // (the start counts for the first token only)
      a.seen[t] = 1;
      a.tokens++;
      if (on) { stats.tokens++; on = more(a.k, t) && a.tokens < q[a.k].most; }
      if (on) continue;
      for (int s : a.slot) if (s >= 0) { net_.drop(s); free_slots.push_back(s); }
      live.erase(live.begin() + (from + i));
    }
  };
  while (next < q.size() || !live.empty()) {
    // ---- prompts that join: together, as many as there is room for
    if (next < q.size() && (int)live.size() < side) {
      Timer t;
      const size_t first = live.size();
      std::vector<float> x, cs;
      std::vector<int> slot, pos, last;
      PlainNet::Rows R;
      for (; next < q.size() && (int)live.size() < side && (slot.empty() || slot.size() < 4096); next++) {
        Live a;
        a.k = (int)next;
        a.rng.seed(q[next].seed);
        a.seen.assign(V, 0);
        a.seen[kSpeech] = 1;
        a.len = (int)(rows[0][next].size() / H);
        for (int e = 0; e < (two(q[next]) ? 2 : 1); e++) {
          const int s = a.slot[e] = free_slots.back();
          free_slots.pop_back();
          net_.take(s, a.len);
          R.pre.push_back({s, (int)slot.size(), a.len, 0});
          x.insert(x.end(), rows[e][next].begin(), rows[e][next].end());
          for (int i = 0; i < a.len; i++) {
            cs.resize(cs.size() + 2 * half);
            net_.rope(i, &cs[cs.size() - 2 * half]);
            slot.push_back(s); pos.push_back(i);
          }
          last.push_back((int)slot.size() - 1);
          rows[e][next] = std::vector<float>();
        }
        stats.prompt += a.len;
        live.push_back(std::move(a));
      }
      DBuf dx = upload(x);
      h.clear();
      const size_t o1 = put(slot.data(), slot.size() * 4), o2 = put(pos.data(), pos.size() * 4), o3 = put(cs.data(), cs.size() * 4), o4 = put(net_.table().data(), net_.table().size() * 4);
      const DBuf dv = upload(h);
      const uint8_t* d = dv.as<uint8_t>();
      net_.at((const int*)(d + o4));
      R.M = (int)slot.size(); R.slot = (const int*)(d + o1); R.pos = (const int*)(d + o2); R.cs = (const float*)(d + o3);
      net_.run(dx.as<float>(), R);
      DBuf y((size_t)last.size() * H * 4);
      for (size_t i = 0; i < last.size(); i++) HIP_CHECK(hipMemcpyAsync(y.as<float>() + i * H, dx.as<float>() + (size_t)last[i] * H, (size_t)H * 4, hipMemcpyDeviceToDevice, st_main()));
      const DBuf lg = score(y.as<float>(), (int)last.size());
      std::vector<float> l = fetch(lg, last.size());
      choose(l, first);
      stats.prompt_ms += t.ms();
      continue;
    }
    // ---- a step
    Timer t;
    std::vector<float> x, cs;
    std::vector<int> slot, pos, len;
    int longest = 0;
    for (Live& a : live) {
      const float* e = &speech_[(size_t)a.last * H];
      const float* p = gpt ? &text_pos_[(size_t)a.len * H] : &speech_pos_[(size_t)a.tokens * H];
      a.len++;
      longest = std::max(longest, a.len);
      for (int s : a.slot) {
        if (s < 0) continue;
        net_.take(s, a.len);
        for (int i = 0; i < H; i++) x.push_back(e[i] + p[i]);
        cs.resize(cs.size() + 2 * half);
        net_.rope(a.len - 1, &cs[cs.size() - 2 * half]);
        slot.push_back(s); pos.push_back(a.len - 1); len.push_back(a.len);
      }
    }
    const int n = (int)slot.size();
    h.clear();
    const size_t ox = put(x.data(), x.size() * 4), o1 = put(slot.data(), slot.size() * 4), o2 = put(pos.data(), pos.size() * 4), ol = put(len.data(), len.size() * 4), o3 = put(cs.data(), cs.size() * 4),
                 o4 = put(net_.table().data(), net_.table().size() * 4);
    const DBuf dv = upload(h);
    uint8_t* d = dv.as<uint8_t>();
    net_.at((const int*)(d + o4));
    PlainNet::Rows R;
    R.M = R.nd = n; R.max_len = longest;
    R.slot = (const int*)(d + o1); R.pos = (const int*)(d + o2); R.len = (const int*)(d + ol); R.cs = (const float*)(d + o3);
    DBuf lg;
    {
      rt::SegScope seg(true, n <= kern::kSegMaxRows);
      net_.run((float*)(d + ox), R);
      lg = score((float*)(d + ox), n);
    }
    std::vector<float> l = fetch(lg, (size_t)n);
    stats.steps++;
    choose(l, 0);
    stats.steps_ms += t.ms();
  }
  net_.open(1, P, 1);  // (the pages go back)
}

}  // namespace korat
