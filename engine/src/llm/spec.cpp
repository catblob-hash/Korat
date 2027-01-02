// Runs: passes whose rows are several tokens of one sequence, each with the bits a step of its own would give it (Item::run), and the way back to any of them
// (Model::accept). Speculative decoding: the sampled token and guesses at those behind it go through the model in one pass, the sampler reads the rows one after the
// other as it would have read the steps, and the first guess that is not what it sampled ends the run. What comes out is what comes out without guesses, token for token,
// sampled ones too: the same logits, the same draws in the same order.
//
// The rows run on a step's kernels, whose sums do not depend on the number of rows (up to 8 rows: from 9 on the small bf16 linears take the general GEMM's); decode
// attention splits its keys as the step of one row would (AttnDecA::seqs). What a step writes and a refused guess must not leave behind:
//   K / V rows              lie behind the sequence's length and are written again
//   QSA's index keys        likewise; the raw keys of the last 16 positions are kept, so that a group whose end was refused can be made again (kern::QSA_TAIL)
//   Gated DeltaNet's states a run leaves them as they were before it and keeps its rows' projections; the next pass reads the state once, takes the accepted rows
//                           into it, writes it, and goes on with its own rows in registers (gdn_rows)
//   the n-gram layer's      the rows its convolution reads: shifted in at the start of the next pass (ple_settle); its token context is set by `accept`
// A pass that is no run, and a saved prefix, need the states as they are: `settle`.
#include <algorithm>
#include "llm/model.h"
#include "llm/rows.h"
#include "llm/spec.h"
#include "runtime/llm_ops.h"
#include "runtime/runtime.h"
#include "models/low_linear.h"
#include "runtime/sched/common.h"
#include "runtime/sched/peak.h"
#include "runtime/seg.h"

namespace korat::llm {

SpecOpts parse_spec(const std::string& s) {
  SpecOpts o;
  const size_t c = s.find(':');
  const std::string kind = s.substr(0, c);
  if (kind == "mtp" || s == "auto") o.kind = SpecOpts::Mtp, o.any = s == "auto";  // (a file without the layer runs without)
  else if (kind == "dflash") o.kind = SpecOpts::Block;
  else if (kind != "off") FAIL("--spec %s: auto, off, mtp, dflash, mtp:<tokens a pass> or dflash:<tokens a pass>", s.c_str());
  if (c != std::string::npos) o.k = atoi(s.c_str() + c + 1);
  if (o.k < 0 || o.k >= kRunRows) FAIL("--spec %s: 1 to %d tokens a pass", s.c_str(), kRunRows - 1);
  return o;
}

int SpecPlan::room(int seqs) const {
  if (o_.kind == SpecOpts::Off || seqs < 1) return 0;
  return std::max(0, std::min({rows_ / seqs - 1, top_, o_.k ? o_.k : top_}));
}
void Habit::token(int t) {
  for (int i = 0; i < 2; i++) near[i] += ((t < 65536 << i) - near[i]) * 0.01;
}
int SpecPlan::reach(const std::vector<Habit*>& seqs) const {  // (Latin letters and code: 98 % below 64 k; Chinese: 98 % below 128 k)
  for (int i = 0; i < 2; i++)
    if (std::all_of(seqs.begin(), seqs.end(), [&](const Habit* h) { return h->near[i] >= 0.96; })) return 65536 << i;
  return 0;
}
void SpecPlan::Cell::add(double x, int64_t round) {
  if (++seen == 2) n = 0;  // (the first loaded its code)
  int o = n < kLast ? n++ : (int)(std::min_element(at, at + kLast) - at);
  ms[o] = x, at[o] = round;
  std::vector<double> v;
  for (int i = 0; i < n; i++)
    if (at[i] > round - 64) v.push_back(ms[i]);
  std::nth_element(v.begin(), v.begin() + (v.size() - 1) / 2, v.end());
  est = v[(v.size() - 1) / 2];
}
double SpecPlan::cost(const Pace& t, int k) const {
  if (t.by[k].n) return t.by[k].est;
  int a = k, b = k;
  while (a >= 0 && !t.by[a].n) a--;
  while (b < kRunRows && !t.by[b].n) b++;
  if (a < 0 && b == kRunRows) return -1;
  if (a >= 0 && b < kRunRows) return t.by[a].est + (t.by[b].est - t.by[a].est) * (k - a) / (b - a);
  constexpr double kGuess = 0.12;  // (of a step's time, till it is known)
  if (a < 0) return t.by[b].est / (1 + kGuess * (b - k));
  int c = a - 1;
  while (c >= 0 && !t.by[c].n) c--;
  const double slope = c >= 0 ? std::max(0.02 * t.by[a].est, (t.by[a].est - t.by[c].est) / (a - c)) : kGuess * t.by[a].est;
  return t.by[a].est + slope * (k - a);
}
bool SpecPlan::pays(const Pace& t, int k, const std::vector<Habit*>& seqs) const {
  const double now = cost(t, k);
  if (now < 0 || t.tokens <= 0) return k < most_;
  const double token = t.ms / t.tokens;
  std::vector<double> c(chain_.begin(), chain_.begin() + seqs.size());
  double hope = 0;
  for (int j = k + 1; j <= most_; j++) {  // (a step may cost more than the next ones: rows come in blocks)
    for (size_t i = 0; i < c.size(); i++) hope += c[i] *= seqs[i]->hold;
    if (hope * token > cost(t, j) - now) return true;
  }
  return false;
}
int SpecPlan::most(const std::vector<Habit*>& seqs) {
  const int n = (int)seqs.size();
  chain_.assign(n, 1.0);
  p_.assign(n, {});
  forced_ = -1;
  most_ = room(n);
  if (o_.k || !most_) return most_;
  Pace& t = t_[n];
  t.rounds++;
  if (t.rounds <= 4) forced_ = t.rounds & 1 ? std::min(3, most_) : most_ > 1 ? 1 : 0;  // (two counts to begin with, each twice)
  else if (t.rounds % 16 == 0) {  // the count nobody looked at for the longest time
    int64_t old = INT64_MAX;
    for (int k = 0; k <= most_; k++) {
      const Cell& c = t.by[k];
      const int64_t at = c.n ? *std::max_element(c.at, c.at + c.n) : 0;
      if (at < old) old = at, forced_ = k;
    }
  }
  if (forced_ >= 0) return forced_;
  return pays(t, 0, seqs) ? most_ : 0;
}
bool SpecPlan::more(const std::vector<Habit*>& seqs, const std::vector<float>& p) {
  const int n = (int)seqs.size();
  for (int i = 0; i < n; i++) {
    p_[i].push_back(p[i]);
    chain_[i] *= sure_[std::clamp((int)(p[i] * 10), 0, 9)];
  }
  const int k = (int)p_[0].size();
  return forced_ >= 0 ? k < forced_ : pays(t_[chain_.size()], k, seqs);
}
void SpecPlan::round(int seqs, int k, double ms, int tokens) {
  if (seqs < 1 || seqs > kern::kSegMaxRows || k < 0 || k >= kRunRows) return;
  Pace& t = t_[seqs];
  Cell& c = t.by[k];
  c.add(ms, t.rounds);
  if (c.seen == 1) return;
  t.ms = 0.95 * t.ms + std::min(ms, 3 * c.est);
  t.tokens = 0.95 * t.tokens + tokens;
}
void SpecPlan::held(Habit& h, int seq, int offered, int took) {
  offered_ += offered;
  took_ += took;
  for (int i = 0; i < offered && i <= took; i++) {
    h.hold += ((i < took) - h.hold) * 0.05;
    if (seq < (int)p_.size() && i < (int)p_[seq].size()) {
      double& s = sure_[std::clamp((int)(p_[seq][i] * 10), 0, 9)];
      s += ((i < took) - s) * 0.02;
    }
  }
}
std::string SpecPlan::str() const {
  std::string s = strf("%lld of %lld guesses held", (long long)took_, (long long)offered_);
  for (int q = 1; q <= kern::kSegMaxRows; q++) {
    std::string l;
    for (int k = 0; k < kRunRows; k++)
      if (const Cell& c = t_[q].by[k]; c.n) l += strf(" %d: %.2f (%lld)", k, c.est, (long long)c.seen);
    if (!l.empty()) s += strf("; %d sequences, ms by guesses (rounds)%s", q, l.c_str());
  }
  return s;
}

void Model::run_begin(const std::vector<Item>& items) {
  if (c_.chonk.on) return;  // (its runs: Model::chonk_rows)
  const bool owe = owes(items);
  std::vector<int> due;  // states the pass reads otherwise than such a step does
  for (const Item& it : items)
    if (!owe && it.slot >= 0 && it.slot < (int)slots_.size() && slots_[it.slot].used && slots_[it.slot].owed) due.push_back(it.slot);
  settle_owed(due);
  for (const Item& it : items) {
    if (it.slot < 0 || it.slot >= (int)slots_.size() || !slots_[it.slot].used) continue;  // (forward_impl says so)
    if (it.run && (c_.plain() || c_.gemma() || c_.wide.on || c_.ssm.on)) FAIL("%s: no runs of several tokens", c_.model_type.c_str());
    if (it.run && (it.tokens.empty() || (int)it.tokens.size() > most_run())) FAIL("a run of %zu tokens", it.tokens.size());
    if (!it.run && !(owe && !slots_[it.slot].pend.log)) settle(it.slot);  // (what the states are owed the step's kernels know of)
  }
  if (mtp_) mtp_begin(items);
  if (draft_) draft_begin(items);
}

// one step of a layer on states that lie anywhere
void Model::gdn_one(const Layer& L, const bf16_t* mixed, const bf16_t* ab, float* conv, float* rec, bf16_t* out) {
  const int nv = c_.lin_nv, C = c_.conv_dim(), VD = c_.value_dim();
  if (!d_zero_.size()) d_zero_ = DBuf(256, false), d_zero_.zero();
  DBuf scr(kern::gdn_decode_scratch(1, c_.lin_nk, nv, c_.lin_dk, c_.lin_dv));
  kern::GdnDecA g;
  g.mixed = mixed; g.ldm = C + VD;
  g.ab = ab; g.ldab = 2 * nv;
  g.z = mixed + C; g.ldz = C + VD;
  g.conv_w = L.conv_w.as<float>(); g.A_log = L.A_log.as<float>(); g.dt_bias = L.dt_bias.as<float>();
  g.norm_w = L.gnorm.as<float>();
  g.conv_state = conv; g.conv_stride = int64_t(3) * C;
  g.rec_state = rec; g.rec_stride = (int64_t)nv * c_.lin_dk * c_.lin_dv;
  g.slot = d_zero_.as<int>(); g.slot0 = 0;
  g.M = 1; g.nk = c_.lin_nk; g.nv = nv; g.dk = c_.lin_dk; g.dv = c_.lin_dv; g.eps = c_.eps;
  g.gate_sigmoid = c_.gdn_gate_sigmoid;
  g.scratch = scr.as<float>();
  g.out = out; g.ldo = VD;
  g.sync = d_gdn_sync_.as<int>();
  rt::gdn_decode(g, st_main());
}

// slot s's states take the pending rows p; then n rows more, whose outputs are wanted and which leave the states alone
void Model::gdn_rows(const Layer& L, const bf16_t* mixed, const bf16_t* ab, int n, bf16_t* out, int s, const Pend& p, int M) {
  const int nv = c_.lin_nv, C = c_.conv_dim(), VD = c_.value_dim(), S = (int)slots_.size();
  const size_t cb = c_.conv_bytes(), rb = c_.rec_bytes();
  float* const conv = conv_.as<float>() + ((int64_t)L.lin_idx * S + s) * 3 * C;
  float* const rec = rec_.as<float>() + ((int64_t)L.lin_idx * S + s) * nv * c_.lin_dk * c_.lin_dv;
  const int np = p.log ? p.n : 0;
  const bf16_t* const pm = np ? p.log->mz.at(L.lin_idx).as<bf16_t>() + (int64_t)p.r0 * (C + VD) : nullptr;
  const bf16_t* const pa = np ? p.log->mz.at(L.lin_idx).as<bf16_t>() + (int64_t)p.log->M * (C + VD) + (int64_t)p.r0 * 2 * nv : nullptr;
  {
    kern::GdnRunA g;
    g.mixed = mixed; g.ab = ab; g.n = n; g.pend_mixed = pm; g.pend_ab = pa; g.np = np;
    g.conv_w = L.conv_w.as<float>(); g.A_log = L.A_log.as<float>(); g.dt_bias = L.dt_bias.as<float>(); g.norm_w = L.gnorm.as<float>();
    g.conv_state = conv; g.rec_state = rec;
    g.nk = c_.lin_nk; g.nv = nv; g.eps = c_.eps; g.gate_sigmoid = c_.gdn_gate_sigmoid;
    g.out = out;
    g.M = M;
    if (!run_sync_) run_sync_ = DBuf((size_t)c_.n_linear() * S * c_.lin_nk * 4, false), run_sync_.zero();
    g.sync = run_sync_.as<int>() + ((int64_t)L.lin_idx * S + s) * c_.lin_nk;
    if (rt::seg_scope_open() ? rt::seg_gdn_run(g) : [&] {  // (beside a prompt's rows no segment is open: a launch of its own)
          rt::SegScope seg(true, false);
          return rt::seg_gdn_run(g);
        }()) return;
  }
  if (run_out_.size() < (size_t)VD * 2) run_out_ = DBuf((size_t)VD * 2, false);
  for (int i = 0; i < np; i++) gdn_one(L, pm + (int64_t)i * (C + VD), pa + (int64_t)i * 2 * nv, conv, rec, run_out_.as<bf16_t>());
  if (!n) return;
  if (!run_conv_.size()) run_conv_ = DBuf(cb, false), run_rec_ = DBuf(rb, false);
  HIP_CHECK(hipMemcpyAsync(run_conv_.get(), conv, cb, hipMemcpyDeviceToDevice, st_main()));
  HIP_CHECK(hipMemcpyAsync(run_rec_.get(), rec, rb, hipMemcpyDeviceToDevice, st_main()));
  for (int i = 0; i < n; i++) gdn_one(L, mixed + (int64_t)i * (C + VD), ab + (int64_t)i * 2 * nv, run_conv_.as<float>(), run_rec_.as<float>(), out + (int64_t)i * VD);
}

void Model::ple_settle(Ple& P, int s) {
  Pend& p = slots_[s].pend;
  if (!p.log || !p.n) return;
  size_t k = 0;  // which of the n-gram layers
  for (auto& L : layers_) {
    if (L.ple.get() == &P) break;
    k += L.ple != nullptr;
  }
  kern::PleA a;
  a.S = c_.hc; a.H = c_.hidden; a.M = p.n;
  a.state = P.state.as<float>(); a.state_stride = (int64_t)3 * c_.ngram * c_.hc * c_.hidden;
  a.dil = c_.ngram;
  a.gvn = p.log->gvn.at(k).as<float>();
  const int one[3] = {s, p.r0, p.n};
  const DBuf d = upload(std::vector<int>(one, one + 3));
  kern::ple_state(a, d.as<int>(), d.as<int>() + 1, d.as<int>() + 2, 1, st_main());
}

// ---------------- states owed their updates (kern::GdnDecA::owe) ----------------
size_t Model::owe_bytes(int P) const { return (size_t)c_.n_linear() * slots_.size() * c_.lin_nv * kern::gdn_owe_kb(P) * 1024; }

// P: of P steps P - 1 only read the states. A head's traffic a step is 64 KB read, 64 / P written, P / 2 of owed updates read: least at P 11, 1.5% more at 8, 3% at 6, 8% at 4, 23% at 2.
// What it takes of the VRAM, 768 KB x (P + 2) a sequence of Qwen3.5-9B, stays under the cap of a decode step's scratch (peaks.inc llm_x)
void Model::owe_begin() {
  static const int env = getenv("KORAT_SEG_OWE") ? atoi(getenv("KORAT_SEG_OWE")) : -1;  // (A/B: P; 0, 1: off)
  owe_p_ = 0;
  if (!sched::free_rounding(sched::Free::Decode) || !c_.n_linear() || c_.chonk.on || c_.ssm.on || c_.wide.on || c_.transformer() || c_.frames.on || c_.lin_dk != 128 || c_.lin_dv != 128) return;
  // (weights in a GGUF file's blocks: builds for 16-bit activations. Of one or two bits: none, and a step cut in two loses more)
  for (auto& L : layers_)
    for (const Linear* x : {&L.qkvz, &L.ab, &L.o, &L.gate_up, &L.down, &L.qkv})
      if (x->low && (x->low->parts.empty() || act(o_.dense, *x) != WT::BF16)) return;
  if (!rt::seg_enabled() || !kern::seg_owe_ok(c_.lin_nk, c_.lin_nv)) return;
  const size_t cap = (size_t)sched::peak_line("llm_x") << 20;
  int P = env >= 0 ? std::min(env, kern::kGdnOwe) : kern::kGdnOwe;
  while (P > 1 && cap && env < 0 && owe_bytes(P) > cap) P--;
  if (P < kern::kGdnOweMin) return;
  owe_ = DBuf(owe_bytes(P), false);
  owe_p_ = P;
}

bool Model::owes(const std::vector<Item>& items) const {
  if (!owe_p_ || !sched::free_rounding(sched::Free::Decode) || loop_ || trial_ || taps || items.empty() || items.size() > (size_t)kern::kSegSkinnyMaxRows) return false;
  // (models with experts: few sequences gain nothing, Qwen4 with int8 weights, eight layers in the VRAM: 1.010 of the kept step at one row, 1.00 at 4)
  if (c_.moe() && items.size() < 8) return false;
  for (const Item& it : items)
    if (it.run || it.tokens.size() != 1) return false;
  return true;
}

void Model::settle_owed(const std::vector<int>& slots) {
  const uint64_t at = (uint64_t)(uintptr_t)owe_.get();
  for (size_t i = 0; i < slots.size(); i += kern::kSegSkinnyMaxRows) {  // (rows a stage takes)
    std::vector<uint32_t> w = {(uint32_t)at, (uint32_t)(at >> 32)};
    for (size_t k = i; k < std::min(slots.size(), i + kern::kSegSkinnyMaxRows); k++)
      if (Slot& sl = slots_.at(slots[k]); sl.owed) w.push_back((uint32_t)slots[k] | (uint32_t)sl.owed << 16 | 3u << 24), sl.owed = 0;
    if (w.size() == 2) continue;
    const DBuf d = upload(w);
    rt::SegScope seg(true, false);
    for (int l = 0; l < main_layers(); l++) {
      const Layer& L = layers_[l];
      if (!L.linear) continue;
      kern::GdnDecA g;
      owe_args(L, g, d.get());
      g.M = (int)w.size() - 2;
      g.owe_only = true;
      if (!rt::seg_gdn(g)) FAIL("internal: a state's owed updates");
    }
  }
}

void Model::settle(int s) {
  settle_owed({s});
  Pend& p = slots_[s].pend;
  if (p.log && p.n) {
    {
      rt::SegScope seg(true, false);
      for (auto& L : layers_)
        if (L.linear) gdn_rows(L, nullptr, nullptr, 0, nullptr, s, p, 2);
    }
    for (auto& L : layers_)
      if (L.ple) ple_settle(*L.ple, s);
  }
  p = Pend();
}

void Model::accept(int s, int n) {
  if (c_.chonk.on) return chonk_accept(s, n);
  Slot& sl = slots_.at(s);
  Pend& p = sl.pend;
  if (!p.log || n < 1 || n > p.all) FAIL("accept %d of %d rows", n, p.log ? p.all : 0);
  sl.len -= p.n - n;
  if (win_.window) win_slide(sl, sl.len);
  if (mtp_) {  // (its rows wait in the order of the tokens, the run's last)
    const int first = (int)sl.wait.size() - p.n;
    sl.wait.resize(first + n);
    sl.wait.back().next = kNoToken;
    sl.last = sl.wait.back();
  }
  if (draft_) sl.dwait.resize(sl.dwait.size() - (p.n - n));
  p.n = n;
  size_t k = 0;
  for (auto& L : layers_)
    if (L.ple) {
      NgramTable::Ctx c = p.ctx.at(k++);
      for (int i = 0; i < n; i++) c.c2 = c.c1, c.c1 = plain_id(p.tok[i]);
      L.ple->ctx[s] = c;
    }
}

// pages for the first `len` tokens of slot s, beyond what it holds
void Model::ensure_pages(int s, int len) {
  const int more = len - slots_[s].len;
  if (more > 0) take_pages(s, more);
}

}  // namespace korat::llm
