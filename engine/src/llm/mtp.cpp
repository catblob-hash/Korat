
// row at position p and the token at p + 1 a guess at the token at p + 2, and from its own row and that guess the next one. Its answer changes how many tokens a pass
// brings, never which (spec.cpp).
//
//   Qwen3.5, Next   x = fc [rms(e) | rms(norm(r))]: e the token's embedding, r the model's residual, norm its final norm; one layer of full attention with its MLP or
//                   experts; its own final norm; the model's head. What the next guess reads as `r`: this layer's residual under this layer's norm
//   Qwen4           x_s = fc_embedding rms(e) + fc_hidden rms(r)_s for each stream s: r the four streams in front of the last mixer, normed as one row; one layer of
//                   sparse attention and experts without an n-gram part; a mixer of its own; the model's head. Of a GGUF file the two matrices are one
//
// It is the last of the model's layers (Config::mtp): its weights are placed, streamed and its experts cached with the others', and its K / V lie in the same pages
// at the same positions. Every position needs its keys there: those of a prompt's chunk are made behind the chunk in the same pass (without the attention and the MLP,
// which nobody reads); a row whose next token is not known yet waits (Slot::wait) for the next guess, or, where nobody guesses, for a few more like it.
#include <algorithm>
#include <filesystem>
#include "llm/model.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "llm/moe.h"
#include "llm/rows.h"
#include "runtime/llm_ops.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::llm {

// the layer in a file of its own beside a GGUF model, as unsloth's repositories have it: `mtp-*.gguf`, or MTP/mtp-*.gguf, of the same architecture and width
static std::string layer_beside(const SafeTensors& m) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const std::string arch = m.meta("general.architecture"), width = m.meta(arch + ".embedding_length");
  const fs::path at = fs::path(m.path()).parent_path();
  std::vector<std::string> all;
  for (const fs::path& d : {at.empty() ? fs::path(".") : at, at / "MTP"})
    for (auto& e : fs::directory_iterator(d, ec))
      if (const fs::path f = pak::model_name(e.path().string()); f.filename().string().compare(0, 4, "mtp-") == 0 && f.extension() == ".gguf") all.push_back(f.string());
  std::sort(all.begin(), all.end());
  for (const std::string& f : all) {
    try {
      const SafeTensors s(f);
      if (s.meta("general.architecture") == arch && s.meta(arch + ".embedding_length") == width) return f;
    } catch (const std::exception& e) {
      LOGW("%s", e.what());
    }
  }
  return "";
}

void Model::mtp_names() {
  if (c_.transformer() || c_.wide.on || c_.ssm.on) return;
  if (!o_.mtp_file.empty() && !src_->add(o_.mtp_file, "mtp.")) FAIL("%s: no next-token layer", o_.mtp_file.c_str());
  auto count = [&] {
    int n = 0;
    for (const std::string& s : src_->names())
      if (s.compare(0, 11, "mtp.layers.") == 0) n = std::max(n, atoi(s.c_str() + 11) + 1);
    return n;
  };
  int n = count();
  if (!n && src_->gguf() && o_.mtp_file.empty())
    if (const std::string f = layer_beside(*src_->gguf()); !f.empty() && src_->add(f, "mtp.") && (n = count())) LOGI("next-token layer: %s", f.c_str());
  if (!n) {
    LOGI("the file has no next-token layer");
    return;
  }
  if (n > 1) LOGW("%d next-token layers: the first is used", n);
  const std::string to = strf("layers.%d.", c_.layers);
  src_->rename([&](const std::string& s) {
    if (s.compare(0, to.size(), to) == 0) return "left.out." + s;  // (KORAT_LLM_LAYERS: the model's own layer of that number)
    return s.compare(0, 13, "mtp.layers.0.") == 0 ? to + s.substr(13) : s;
  });
  c_.mtp = 1;
  c_.layers++;
  c_.linear.push_back(false);
}

void Model::load_mtp() {
  mtp_ = std::make_unique<Mtp>();
  Mtp& T = *mtp_;
  const WConv dc = o_.dense.conv(WT::BF16);
  const float one = gg_ ? 0.f : 1.f;
  RowPlace place;
  place.use = sched::WeightUse::Llm;
  const int H = c_.hidden;
  if (src_->has("mtp.fc.weight")) {
    T.fc = lin_of({"mtp.fc"}, dc, place);
  } else {  // (a matrix each: side by side)
    const std::vector<float> a = host_f32(*src_, "mtp.fc_embedding.weight"), b = host_f32(*src_, "mtp.fc_hidden.weight");
    if (a.size() != (size_t)H * H || b.size() != a.size()) FAIL("mtp.fc_embedding, mtp.fc_hidden: %zu and %zu values for a width of %d", a.size(), b.size(), H);
    std::vector<uint16_t> w((size_t)H * 2 * H);
    for (int r = 0; r < H; r++)
      for (int k = 0; k < H; k++) w[((size_t)r * 2) * H + k] = f2bf(a[(size_t)r * H + k]), w[((size_t)r * 2 + 1) * H + k] = f2bf(b[(size_t)r * H + k]);
    WConv c = dc;
    c.file = false;
    T.fc = linear_of_rows(w.data(), false, H, 2 * H, c);
  }
  if (T.fc.N != H || T.fc.K != 2 * H) FAIL("mtp.fc: %d x %d", T.fc.N, T.fc.K);
  T.ne = load_vec(*src_, "mtp.pre_fc_norm_embedding.weight", one);
  T.nh = load_vec(*src_, "mtp.pre_fc_norm_hidden.weight", one);
  if (c_.qwen4()) T.mixer = load_hc("mtp.hyper_connection_mixer.", false);
  else T.norm = load_vec(*src_, "mtp.norm.weight", one);
  LOGI("next-token layer: %s", c_.moe() ? "attention and experts" : "attention and MLP");
}

// rms rows as bf16, a stage where a segment is open
static void rms_rows(const float* x, int M, int K, const float* w, float eps, bf16_t* y) {
  kern::QuantArgs q;
  q.x = x; q.ldx = K; q.M = M; q.K = K; q.pro = kern::Pro::RMSNormW; q.vec = w; q.eps = eps; q.group = 0;
  q.xr = y; q.ldxr = K;
  if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
}

// x [M][width] from the embeddings of the tokens (rows of R's; idx: which of them, null: in order) and the rows h
void Model::mtp_in(const Rows& R, const int* idx, const float* h, bool own, int M, float* x) {
  const int H = c_.hidden, S = c_.hc ? c_.hc : 1, W = c_.width();
  const Mtp& T = *mtp_;
  DBuf e, pair((size_t)M * (S + 1) * H * 2), both((size_t)M * S * 2 * H * 2);
  const float* er = nullptr;
  if (gg_) {
    er = R.rows32 ? R.rows32.as<float>() : R.d_emb.as<float>();
    if (idx) {
      e = DBuf((size_t)M * H * 4);
      kern::gather_rows_d(er, e.get(), idx, M, (int64_t)H * 4, st_main());
      er = e.as<float>();
    }
  } else {
    e = DBuf((size_t)M * H * 4);
    er = e.as<float>();
    const bf16_t* t = R.d_emb.as<bf16_t>();
    DBuf g(idx ? (size_t)M * H * 2 : 0);
    if (idx) kern::gather_rows_d(t, g.get(), idx, M, (int64_t)H * 2, st_main()), t = g.as<bf16_t>();
    if (!rt::seg_rows_f32(t, M, H, 1, e.as<float>())) rt::bf16_rows_to_f32(t, M, H, 1, e.as<float>(), st_main());
  }
  rms_rows(er, M, H, T.ne.as<float>(), c_.eps, pair.as<bf16_t>());
  bf16_t* const hr = pair.as<bf16_t>() + (int64_t)M * H;
  if (c_.qwen4()) {
    rms_rows(h, M, W, T.nh.as<float>(), c_.eps, hr);
  } else {
    DBuf n1((size_t)M * H * 2), n2((size_t)M * H * 4);
    rms_rows(h, M, H, (own ? T.norm : final_norm_).as<float>(), c_.eps, n1.as<bf16_t>());
    if (!rt::seg_rows_f32(n1.as<bf16_t>(), M, H, 1, n2.as<float>())) rt::bf16_rows_to_f32(n1.as<bf16_t>(), M, H, 1, n2.as<float>(), st_main());
    rms_rows(n2.as<float>(), M, H, T.nh.as<float>(), c_.eps, hr);
  }
  std::vector<int> at((size_t)M * S * 2);
  for (int m = 0; m < M; m++)
    for (int s = 0; s < S; s++) at[((size_t)m * S + s) * 2] = m, at[((size_t)m * S + s) * 2 + 1] = M + m * S + s;
  const DBuf d = upload(at);
  if (!rt::seg_gather_rows(pair.get(), M * (S + 1), both.get(), d.as<int>(), M * S * 2, (int64_t)H * 2))
    kern::gather_rows_d(pair.get(), both.get(), d.as<int>(), M * S * 2, (int64_t)H * 2, st_main());
  QAct qa;
  quant_act(qa, both.get(), 2 * H, M * S, 2 * H, kern::Pro::BF16, nullptr, 0.f, T.fc, act(o_.dense, T.fc));
  lin(T.fc, qa, M * S, x, H, kern::OutMode::StoreF32);
}

bool Model::mtp_layer(DBuf& x, const Rows& R, bool keys_only, DBuf& fin) {
  const int l = main_layers(), M = R.M, H = c_.hidden, S = c_.hc;
  Layer& L = layers_[l];
  hold(l, 0);
  keys_only_ = keys_only;
  if (c_.qwen4()) {
    DBuf mixed((size_t)M * H * 4), ot((size_t)M * H * 4), inj((size_t)M * S * 4);
    hc_in(L.ahc, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), nullptr);
    mixer(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), kern::OutMode::StoreF32, R);
    if (!keys_only) {
      hc_in(L.mhc, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), ot.as<float>());
      ffn(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), R, true);
      hc_in(mtp_->mixer, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), ot.as<float>());
      fin = std::move(mixed);
    }
  } else {
    mixer(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln1.as<float>(), x.as<float>(), kern::OutMode::AddF32, R);
    if (!keys_only) ffn(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln2.as<float>(), x.as<float>(), R);
  }
  keys_only_ = false;
  let_go(l);
  prof("mtp");
  return !keys_only;
}

void Model::mtp_next(Rows& R, const std::vector<Item>& items, const std::vector<int>& item_r0) {
  std::vector<int> at(R.M);
  for (int m = 0; m < R.M; m++) at[m] = m;  // (a row whose next token is not known: any token, its keys are made again once it is)
  for (size_t i = 0; i < items.size(); i++) {
    const int n = (int)items[i].tokens.size(), r0 = item_r0[i];
    for (int k = 0; k + 1 < n; k++) at[r0 + k] = r0 + k + 1;
    if (items[i].next == kNoToken) continue;
    at[r0 + n - 1] = R.M + R.next++;
    R.tok.push_back(items[i].next);
  }
  R.put(R.d_next, at);
}

void Model::mtp_begin(const std::vector<Item>& items) {
  std::vector<int> now;
  for (const Item& it : items) {
    if (it.slot < 0 || it.slot >= (int)slots_.size() || it.tokens.empty()) continue;
    std::vector<Wait>& w = slots_[it.slot].wait;
    if (w.empty()) continue;
    if (w.back().next == kNoToken) w.back().next = it.tokens[0];
    if ((it.tokens.size() > 1 && !it.run) || (int)w.size() + (int)it.tokens.size() > kRunOwing) now.push_back(it.slot);
  }
  if (!now.empty()) mtp_read(now, 0, nullptr, nullptr);
}

std::vector<Model::Cand> Model::mtp_read(const std::vector<int>& slots, int best, DBuf* out, std::vector<int>* last, int reach) {
  const size_t rb = (size_t)c_.width() * 4;
  std::vector<Item> items;
  MtpPass p;
  p.keys_only = !best;
  p.reach = reach;
  // the rows in one piece: those of one buffer in one launch
  std::map<DBuf*, std::vector<std::pair<int, int>>> from;
  int M = 0;
  for (int s : slots) {
    Slot& sl = slots_[s];
    Item it;
    it.slot = s;
    it.run = true;
    it.logits = best ? 1 : 0;
    p.at.push_back(sl.len - (int)sl.wait.size());
    for (const Wait& w : sl.wait) {
      if (w.next == kNoToken) FAIL("internal: a row waits for its token");
      it.tokens.push_back(w.next);
      from[w.x.get()].push_back({w.row, M++});
    }
    if (last) last->push_back(M - 1);
    items.push_back(std::move(it));
  }
  DBuf h((size_t)M * rb);
  for (auto& [b, rows] : from) {
    size_t i = 0;
    while (i < rows.size()) {  // (runs of rows that lie one behind the other on both sides)
      size_t n = 1;
      while (i + n < rows.size() && rows[i + n].first == rows[i].first + (int)n && rows[i + n].second == rows[i].second + (int)n) n++;
      HIP_CHECK(hipMemcpyAsync(h.as<uint8_t>() + rows[i].second * rb, b->as<uint8_t>() + rows[i].first * rb, n * rb, hipMemcpyDeviceToDevice, st_main()));
      i += n;
    }
  }
  p.h = h.as<float>();
  std::vector<Cand> c;
  forward_impl(items, std::max(1, best), &c, nullptr, &p);
  if (out) *out = std::move(p.out);
  for (int s : slots) slots_[s].wait.clear();
  return c;
}

void Model::mtp_after(const std::vector<Item>& items, const std::vector<int>& item_r0, const Rows& R, const std::shared_ptr<DBuf>& x) {
  const int W = c_.width();
  if (R.next || !R.pre.empty()) {
    rt::SegScope seg(false);
    DBuf in((size_t)R.M * W * 4), none;
    mtp_in(R, R.d_next.as<int>(), x->as<float>(), false, R.M, in.as<float>());
    mtp_layer(in, R, true, none);
  }
  const bool copy = R.M > 64;  // (a long pass: its rows' memory for one of them)
  for (size_t i = 0; i < items.size(); i++) {
    const Item& it = items[i];
    Slot& sl = slots_[it.slot];
    const int n = (int)it.tokens.size(), r0 = item_r0[i];
    const bool pre = n > 1 && !it.run;
    if (copy) {
      auto one = std::make_shared<DBuf>((size_t)W * 4);
      HIP_CHECK(hipMemcpyAsync(one->get(), x->as<float>() + (int64_t)(r0 + n - 1) * W, (size_t)W * 4, hipMemcpyDeviceToDevice, st_main()));
      sl.last = {one, 0, kNoToken};
    } else {
      sl.last = {x, r0 + n - 1, kNoToken};
    }
    if (pre) {
      if (it.next == kNoToken) sl.wait.push_back(sl.last);
      continue;
    }
    for (int k = 0; k < n; k++) sl.wait.push_back(k + 1 < n ? Wait{x, r0 + k, it.tokens[k + 1]} : sl.last);
  }
}

std::vector<std::vector<int>> Model::guess(const std::vector<Guess>& g, int k, int reach, const More& more) {
  if (c_.chonk.on) return chonk_guess(g, k, more);
  std::vector<std::vector<int>> out(g.size());
  if (draft_ && k > 0 && !g.empty()) return draft_guess(g, k, reach, more);
  if (!mtp_ || k < 1 || g.empty()) return out;
  std::vector<int> slots, last;
  for (const Guess& q : g) {
    Slot& sl = slots_.at(q.slot);
    if (sl.wait.empty()) FAIL("internal: no row to guess from");
    if (sl.wait.back().next == kNoToken) sl.wait.back().next = q.token;
    slots.push_back(q.slot);
  }
  DBuf rows;
  const int K = more ? 8 : 1;
  std::vector<float> sure(g.size());
  std::vector<Cand> c = mtp_read(slots, K, &rows, &last, reach);
  const size_t rb = (size_t)c_.width() * 4;
  for (int j = 0;; j++) {
    for (size_t i = 0; i < g.size(); i++) {  // (they come by their numbers: the first of the largest)
      const std::vector<float>& v = c[i].val;
      const size_t b = std::max_element(v.begin(), v.end()) - v.begin();
      out[i].push_back(c[i].idx.at(b));
      double s = 0;
      for (float x : v) s += std::exp((double)x - v[b]);
      sure[i] = (float)(1 / s);
    }
    if ((more && !more(sure)) || j + 1 == k) return out;
    MtpPass p;
    p.own = true;
    p.reach = reach;
    std::vector<Item> items;
    const DBuf d = upload(last);
    DBuf h(g.size() * rb);
    kern::gather_rows_d(rows.get(), h.get(), d.as<int>(), (int)g.size(), (int64_t)rb, st_main());
    for (size_t i = 0; i < g.size(); i++) {
      Item it;
      it.slot = g[i].slot;
      it.tokens = {out[i].back()};
      items.push_back(it);
      p.at.push_back(slots_[g[i].slot].len + j);
      last[i] = (int)i;
    }
    p.h = h.as<float>();
    c.clear();
    forward_impl(items, K, &c, nullptr, &p);
    rows = std::move(p.out);
  }
}

}  // namespace korat::llm
