#include "llm/draft.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/parallel.h"
#include "runtime/ops.h"
#include "runtime/seg.h"

namespace korat::llm {

namespace {
constexpr int kTopMost = 1024;
// rows [r0, r0 + n) of columns [k0, k0 + K) of a stored matrix, as bf16; zeros behind its last row
std::vector<uint16_t> block(const SafeTensors& st, const std::string& name, int64_t r0, int64_t n, int64_t k0, int64_t K) {
  const TInfo& t = st.info(name);
  if (t.shape.size() != 2 || (t.dt != DT::BF16 && t.dt != DT::F32 && t.dt != DT::F16) || k0 + K > t.shape[1]) FAIL("%s: a matrix of another form", name.c_str());
  const uint8_t* const p = st.data(t);
  std::vector<uint16_t> v((size_t)(n * K), 0);
  parallel_ranges(std::min(n, t.shape[0] - r0), 256, [&](int64_t a, int64_t b) {
    for (int64_t r = a; r < b; r++)
      for (int64_t k = 0; k < K; k++) {
        const size_t at = (size_t)((r0 + r) * t.shape[1] + k0 + k);
        v[(size_t)(r * K + k)] = t.dt == DT::BF16 ? ((const uint16_t*)p)[at] : t.dt == DT::F32 ? f2bf(((const float*)p)[at]) : f2bf((float)((const _Float16*)p)[at]);
      }
  });
  return v;
}
}  // namespace

void Drafter::load(const std::string& dir, Model& m, const Model::Run& run) {
  m_ = &m;
  dir_ = dir;
  run_ = run;
  std::ifstream f(std::filesystem::u8path(dir + "/config.json"));
  if (!f) FAIL("cannot open %s/config.json", dir.c_str());
  const nlohmann::json j = nlohmann::json::parse(f);
  st_ = std::make_shared<SafeTensors>(dir + "/model.safetensors");
  const SafeTensors& st = *st_;
  PlainNet::Cfg c;
  c.H = j.at("hidden_size");
  c.layers = j.at("num_hidden_layers");
  c.heads = j.at("num_attention_heads");
  c.kv_heads = j.at("num_key_value_heads");
  c.D = j.at("head_dim");
  c.ffn = j.at("intermediate_size");
  c.eps = j.value("rms_norm_eps", 1e-6f);
  c.theta = j.contains("rope_parameters") ? j["rope_parameters"].value("rope_theta", 1e7) : 1e7;
  c.feeds = true;
  mask_ = j.at("mask_token_id");
  const Config& mc = m.cfg();
  const int rank = j.value("markov_rank", 256), H = c.H;
  if (H != mc.hidden || j.value("block_size", kBlock) != kBlock) FAIL("%s: a drafter of another model (rows of %d, blocks of %d)", dir.c_str(), H, j.value("block_size", kBlock));
  // the visits it was made for; the makers name them by how often the planner's middle runs
  const std::string depth = std::to_string(mc.loop.times);
  if (mc.loop.on() && j.contains("target_layer_ids_by_depth") && j["target_layer_ids_by_depth"].contains(depth)) taps_.at = j["target_layer_ids_by_depth"][depth].get<std::vector<int>>();
  else taps_.at = j.at("target_layer_ids").get<std::vector<int>>();
  const int visits = mc.loop.on() ? (int)mc.visits().size() : mc.layers;
  if (st.info("fc.weight").shape != std::vector<int64_t>{H, (int64_t)H * (int64_t)taps_.at.size()} || taps_.at.back() >= visits) FAIL("%s: reads %zu layers of %d", dir.c_str(), taps_.at.size(), visits);
  const StagePrec prec{WT::BF16, WT::BF16};
  net_.load(st, "", c, prec);
  net_.open(1, m.max_ctx() + kv_page() + kBlock, 16);
  bytes_ = net_.bytes();
  taps_.n = H;
  taps_.w.clear();
  const auto own = [&](const std::vector<uint16_t>& h, int N, int K) {
    Linear L = linear_of_rows(h.data(), false, N, K, prec.conv(WT::BF16));
    L.use = sched::WeightUse::Llm;
    if (pack12_ok(L) && m.pack(L, false)) {}
    bytes_ += L.bytes();
    return L;
  };
  for (size_t i = 0; i < taps_.at.size(); i++) taps_.w.push_back(own(block(st, "fc.weight", 0, H, (int64_t)i * H, H), H, H));
  int r0 = 0, n = 0;
  const Linear& head = m.run_head(run_, r0, n);
  run_a_ = run_.lo - r0;
  w2_ = own(block(st, "markov_head.markov_w2.weight", r0, head.N, 0, rank), head.N, rank);
  const TInfo& w1 = st.info("markov_head.markov_w1.weight");
  if (w1.dt != DT::BF16 || w1.shape != std::vector<int64_t>{mc.vocab, rank}) FAIL("%s: markov_w1 of another form", dir.c_str());
  w1_ = (const uint16_t*)st.data(w1);
  rows1_ = w1.shape[0];
  hn_ = st.to_f32("hidden_norm.weight");
  if ((int)hn_.size() != H) FAIL("%s: hidden_norm of %zu", dir.c_str(), hn_.size());
  hnorm_ = upload(hn_, false);
  // the numbers of every position: cos and sin, their places, how many keys a guess sees
  const int cap = net_.cap(), half = c.D / 2;
  std::vector<float> cs((size_t)cap * half * 2);
  parallel_ranges(cap, 256, [&](int64_t a, int64_t b) { for (int64_t p = a; p < b; p++) net_.rope((int)p, &cs[(size_t)p * half * 2]); });
  cs_ = upload(cs, false);
  std::vector<int> id(cap), eight((size_t)cap * kBlock);
  for (int p = 0; p < cap; p++) {
    id[p] = p;
    std::fill_n(&eight[(size_t)p * kBlock], kBlock, p + 1);
  }
  ident_ = upload(id, false);
  eight_ = upload(eight, false);
  zero_ = DBuf((size_t)cap * 4, false);
  zero_.zero();
  in_ = DBuf((size_t)kBlock * H * 2, false);
  x_ = DBuf((size_t)kBlock * H * 4, false);
  lg_ = DBuf((size_t)kBlock * head.N * 4, false);
  wrow_ = DBuf((size_t)rank * 2, false);
  tv_ = DBuf((size_t)kTopMost * 4, false);
  ti_ = DBuf((size_t)kTopMost * 4, false);
  std::vector<uint16_t> rows((size_t)kBlock * H);
  for (int i = 0; i < kBlock; i++) first_row(mask_, &rows[(size_t)i * H]);
  h2d(in_.get(), rows.data(), rows.size() * 2);
  pages_ = 0;
  len_ = 0;
  sync();
  LOGI("drafter %s: %d layers on visits %d .. %d, %.2f GiB", dir.c_str(), c.layers, taps_.at.front(), taps_.at.back(), bytes_ / 1073741824.0);
}

// norm(embedding of t) as bf16
void Drafter::first_row(int t, uint16_t* to) const {
  const int H = net_.cfg().H;
  std::vector<bf16_t> e(H);
  m_->token_row(t, e.data());
  double s = 0;
  std::vector<float> v(H);
  for (int k = 0; k < H; k++) v[k] = bf2f(((const uint16_t*)e.data())[k]), s += (double)v[k] * v[k];
  const float r = (float)(1.0 / std::sqrt(s / H + (double)net_.cfg().eps));
  for (int k = 0; k < H; k++) to[k] = f2bf(v[k] * r * hn_[k]);
}

void Drafter::grow(int len) {
  net_.take(0, len);
  const int held = (len + kern::KV_PAGE - 1) / kern::KV_PAGE;
  if (held <= pages_ && table_.size()) return;
  pages_ = held;
  table_ = upload(net_.table(), false);
}

void Drafter::reset() {
  if (!net_.loaded()) return;
  net_.drop(0);
  len_ = pages_ = 0;
  table_ = DBuf();
}

void Drafter::feed(int n) {
  if (n < 1 || n > taps_.rows) FAIL("%d rows for the drafter of a pass of %d", n, taps_.rows);
  const int H = net_.cfg().H;
  grow(len_ + n);
  net_.at(table_.as<int>());
  const rt::SegScope seg(n <= kern::kSegMaxRows, false);
  DBuf h((size_t)n * H * 2), x((size_t)n * H * 4);
  kern::QuantArgs q;
  q.x = taps_.out.get(); q.ldx = H; q.M = n; q.K = H; q.pro = kern::Pro::RMSNormW; q.vec = hnorm_.as<float>(); q.eps = net_.cfg().eps; q.group = 0; q.xr = h.as<bf16_t>(); q.ldxr = H;
  if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
  if (!rt::seg_rows_f32(h.as<bf16_t>(), n, H, 1, x.as<float>())) kern::bf16_to_f32(h.as<bf16_t>(), x.as<float>(), (int64_t)n * H, st_main());
  PlainNet::Rows r;
  r.M = n;
  r.slot = zero_.as<int>();
  r.pos = ident_.as<int>() + len_;
  r.cs = cs_.as<float>() + (size_t)len_ * net_.cfg().D;
  net_.feed(x.as<float>(), r);
  len_ += n;
}

std::vector<int> Drafter::draft(int next, int n, int K, const std::function<int(int, Model::RunCand&)>& pick) {
  const int H = net_.cfg().H, rank = w2_.K;
  if (n < 1 || n > kBlock || K < 1 || K > kTopMost || len_ < 1) FAIL("%d guesses", n);
  int r0 = 0, nr = 0;
  const Linear& head = m_->run_head(run_, r0, nr);
  const int64_t ld = head.N;
  grow(len_ + kBlock);
  net_.at(table_.as<int>());
  std::vector<uint16_t> row(H);
  first_row(next, row.data());
  h2d(in_.get(), row.data(), (size_t)H * 2);
  std::vector<int> out;
  int before = next;
  for (int i = 0; i < n; i++) {
    if (before < 0 || before >= rows1_) FAIL("token %d", before);
    h2d(wrow_.get(), w1_ + (size_t)before * rank, (size_t)rank * 2);
    const int V = run_a_ + run_.n;
    {
      const rt::SegScope seg(true, false);
      if (!i) {
        if (!rt::seg_rows_f32(in_.as<bf16_t>(), n, H, 1, x_.as<float>())) kern::bf16_to_f32(in_.as<bf16_t>(), x_.as<float>(), (int64_t)n * H, st_main());
        PlainNet::Rows r;
        r.M = r.nd = n;
        r.max_len = len_ + 1;
        r.slot = zero_.as<int>();
        r.pos = ident_.as<int>() + len_;
        r.len = eight_.as<int>() + (size_t)len_ * kBlock;
        r.cs = cs_.as<float>() + (size_t)len_ * net_.cfg().D;
        net_.run(x_.as<float>(), r);
        QAct qa;
        quant_act(qa, x_.get(), H, n, H, kern::Pro::RMSNormW, net_.norm(), net_.cfg().eps, head, m_->act(m_->o_.head, head));
        m_->lin(head, qa, n, lg_.get(), ld, kern::OutMode::StoreF32);
      }
      float* const l = lg_.as<float>() + i * ld;
      QAct qw;
      qw.x = wrow_.get(); qw.ld = rank; qw.M = 1; qw.K = rank;
      m_->lin(w2_, qw, 1, l, ld, kern::OutMode::AddF32);
      if (!rt::seg_topk(l, ld, 1, V, K, tv_.as<float>(), ti_.as<int>(), i ? 1 : n)) {
        const size_t b = kern::topk_scratch_bytes(1, V);
        DBuf ts(b ? b : 4);
        kern::topk_rows(l, ld, 1, V, K, tv_.as<float>(), ti_.as<int>(), b ? ts.get() : nullptr, st_main());
      }
    }
    Model::RunCand c;
    c.val = download<float>(tv_.get(), K);
    c.idx = download<int>(ti_.get(), K);
    for (int& t : c.idx) t -= run_a_;
    const int t = pick(i, c);
    if (t < 0) break;
    out.push_back(before = t);
  }
  return out;
}

std::vector<float> Drafter::last_logits(int n) {
  int r0 = 0, nr = 0;
  const int64_t ld = m_->run_head(run_, r0, nr).N;
  const std::vector<float> v = download<float>(lg_.get(), (size_t)n * ld);
  std::vector<float> o;
  for (int i = 0; i < n; i++) o.insert(o.end(), v.begin() + i * ld + run_a_, v.begin() + i * ld + run_a_ + run_.n);
  return o;
}

}  // namespace korat::llm
