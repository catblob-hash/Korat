// Fish Audio Drama 3 in the language-model engine: its configuration, the audio decoder's weights, a pass whose rows are frames (drama.h).
#include "llm/drama.h"
#include "runtime/datapath/codec/pak/pak.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "arch/frame.h"
#include "arch/llm_dims.h"
#include "core/common.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "llm/gguf_model.h"
#include "llm/rows.h"
#include "models/low_linear.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"
#include "runtime/seg.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {
// columns of a row of codes on the card: the frame's own codes 2 .. 9, the ten of the frame behind it, that one's token
constexpr int kCols = 20, kNext = kBooks - 2, kTok = kCols - 1;
constexpr int kUs = 2 + kBooks;  // numbers a row: the first code's, its second draw's, codes 1 .. 9 (from 3 on)
// row r of a tower's [q | gate | k | v], pairs (2 i, 2 i + 1) turned, as this engine's kernels read them: [q, gate] a head, then k, v; pairs (i, i + turn / 2)
int turned(int d, int turn) { return d >= turn ? d : d / 2 + (d & 1) * (turn / 2); }
}  // namespace

bool is_drama(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
    const SafeTensors st(path);
    return st.meta("audiocpp.model_spec.family") == "fish_drama3" || st.meta("general.architecture") == "drama3" || st.meta("general.architecture") == "fish_drama3" || drama_pair(st);
  }
  if (path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0 && pak::there(path) && !fs::is_directory(fs::u8path(path), ec) && !SafeTensors(path).meta("drama3_config").empty()) return true;
  const fs::path p = fs::u8path(path), dir = fs::is_directory(p, ec) ? p : p.parent_path();
  std::ifstream f(dir / "config.json");
  if (!f) return false;
  const json j = json::parse(f, nullptr, false);
  return j.is_object() && j.contains("model_type") && j["model_type"] == "fish_omni";
}

void load_frames(const json& top, const std::string& path, Config& c) {
  const json& a = top.at("audio_decoder_config");
  auto want = [&](const char* k, const json& v) {
    if (a.contains(k) && a[k] != v) FAIL("%s: audio_decoder_config.%s = %s", path.c_str(), k, a[k].dump().c_str());
  };
  want("decoder_type", "codebook_mtp_shared");
  want("rotary_interleaved", true);
  want("attention_output_gate", true);
  want("layernorm_zero_centered_gamma", true);
  want("use_moe", false);
  want("mtp_use_swa", false);
  want("attention_qkv_bias", false);
  want("attention_o_bias", false);
  if (top.contains("audio_encoder_config") && !top["audio_encoder_config"].is_null()) FAIL("%s: a model with an audio encoder", path.c_str());
  Config::Frames& f = c.frames;
  f.on = true;
  f.V = a.at("vocab_size"); f.shared = a.at("shared_enrichment_layers"); f.fed = a.value("vq_backbone_codebooks", 1); f.ffn = a.at("intermediate_size");
  f.eps = a.value("norm_eps", 1e-6); f.theta = a.value("rope_base", 1e7);
  f.first = top.at("semantic_start_token_id"); f.end = top.at("eos_token_id");
  f.line = f.first + f.V + 1 < c.vocab ? f.first + f.V + 1 : -1;  // <|audio_separator|>, two behind the last <|semantic:..|>
  if (a.at("num_codebooks") != kBooks || f.V != 4096 || f.fed < 0 || f.fed > 1 || f.shared < 1) FAIL("%s: an audio decoder of %s books of %d", path.c_str(), a["num_codebooks"].dump().c_str(), f.V);
  if (a.at("dim") != c.hidden || a.at("n_head") != c.heads || a.at("n_local_heads") != c.kv_heads || a.at("head_dim") != c.head_dim || (int)(c.head_dim * a.value("rotary_percent", 0.25)) != c.rot_dim)
    FAIL("%s: an audio decoder of another shape than the language model's attention", path.c_str());
  if (top.at("semantic_end_token_id") != f.first + f.V - 1) FAIL("%s: the semantic tokens are not %d", path.c_str(), f.V);
}

void DrawWay::draws(kern::DrawF& m, kern::DrawF& again, kern::DrawF& c, bool lines) const {
  using D = kern::DrawF;
  const bool strict = kind != Omni;
  m = D();
  m.it = temperature > 0.f ? 1.f / std::max(temperature, 1e-5f) : 0.f;
  m.top_k = std::max(top_k, 0);
  m.rest = top_p < 1.f ? 1.f - top_p : 0.f;
  m.how = D::kWhole | (strict ? D::kStrict : 0);
  m.extra = lines ? 3 : 1;
  c = m;
  c.extra = 0;
  c.how |= D::kStrict;
  if (code_top_k > 0) c.top_k = c.top_k ? std::min(c.top_k, code_top_k) : code_top_k;
  if (any()) c.legal = 1024;
  m.eps = epsilon;
  again = m;
  again.eps = 0.f;
  again.it = kind == Reference ? 0.f : 1.f;
  again.top_k = 30;
  again.rest = 1.f - 0.95f;
}

// ---------------- the audio decoder ----------------
struct Model::Tower {
  std::vector<Layer> layers;             // attention, feed-forward and their norms
  std::vector<DBuf> en, hn, fn;          // norms of the code's row, of the layer below's output, of its own
  std::vector<Linear> eh, heads;         // [H][2 H]; heads: of the layers behind the shared ones
  DBuf tab, off;                         // bf16 rows: the tables of codes 2 .. 9, the layers', each with a row of zeros behind (no frame); where they begin, by layer
  const uint16_t* host = nullptr;        // rows of codes 1 .. as the file has them, or
  std::vector<uint16_t> rows;            // ... converted
  int host0 = 0;                         // first row of code 1's
  std::vector<float> freq;
  size_t bytes = 0;
};

int Model::tower_layers() const { return c_.frames.on ? c_.frames.shared + kBooks - 1 : 0; }

// rows [r0, r0 + n) of a matrix of any type as bf16
void Model::rows16(const std::string& name, int64_t r0, int64_t n, uint16_t* out) const {
  const TInfo& t = src_->info(name);
  if (t.gg >= 0 && t.dt == DT::OTHER) return gguf_rows16(*src_, name, r0, n, false, out);
  const int64_t K = t.shape.back();
  const uint8_t* const d = src_->file(name).data(t);
  if (r0 < 0 || r0 + n > t.shape[0]) FAIL("%s: rows %lld to %lld", name.c_str(), (long long)r0, (long long)(r0 + n));
  if (t.dt == DT::BF16) memcpy(out, d + r0 * K * 2, (size_t)(n * K) * 2);
  else if (t.dt == DT::F32 || t.dt == DT::F16)
    for (int64_t i = 0; i < n * K; i++) out[i] = f2bf(t.dt == DT::F32 ? ((const float*)d)[r0 * K + i] : (float)((const _Float16*)d)[r0 * K + i]);
  else FAIL("%s: a table of a type that is not read", name.c_str());
}

// the head's rows a frame's first code needs: the 4096 semantic tokens, the end, a line's end
Linear Model::frame_head() {
  Config::Frames& f = c_.frames;
  const int H = c_.hidden, N = f.V + kern::kFragRows;
  std::vector<uint16_t> w((size_t)N * H, 0);
  const std::string n = "lm_head.weight";
  const int64_t have = src_->info(n).shape[0];
  uint16_t* const end = &w[(size_t)f.V * H];
  if (have == c_.vocab) {
    rows16(n, f.first, f.V, w.data());
    rows16(n, f.end, 1, end);
    if (f.line >= 0) rows16(n, f.line, 1, end + H);
  } else if (have == f.V + 3) {  // (ComfyUI's: the end, the sounds, a line's end, "<|endofturn|>")
    rows16(n, 0, 1, end);
    rows16(n, 1, f.V, w.data());
    rows16(n, f.V + 1, 1, end + H);
  } else if (have == f.V + 1) {  // (files that keep these alone: the end first)
    rows16(n, 0, 1, end);
    rows16(n, 1, f.V, w.data());
    if (src_->has("line_head.weight")) rows16("line_head.weight", 0, 1, end + H);
    else f.line = -1;
  } else {
    FAIL("%s: %lld rows for a vocabulary of %d", n.c_str(), (long long)have, c_.vocab);
  }
  return linear_of_rows(w.data(), false, N, H, o_.head.conv(WT::BF16));
}

Linear Model::heads_of(const std::vector<std::string>& parts, const std::shared_ptr<std::vector<int>>& to, const WConv& conv) {
  std::vector<int> from(to->size());
  for (size_t r = 0; r < from.size(); r++) from[(*to)[r]] = (int)r;
  src_->stacks[parts[0]] = std::move(from);  // (for a GGUF file's block formats)
  RowPlace p;
  p.use = sched::WeightUse::Llm;
  p.map = to;
  return lin_of(parts, conv, p);
}

void Model::load_tower() {
  tower_ = std::make_shared<Tower>();
  Tower& T = *tower_;
  const Config::Frames& f = c_.frames;
  const int H = c_.hidden, D = c_.head_dim, nq = c_.heads * D, nkv = c_.kv_heads * D, V = f.V;
  const WConv dc = o_.dense.conv(WT::BF16);
  const float one = gg_ && !as_published_ ? 0.f : 1.f;
  auto place = [](RowPlace::Kind k = RowPlace::Keep) {
    RowPlace p;
    p.kind = k;
    p.use = sched::WeightUse::Llm;
    return p;
  };
  auto map = std::make_shared<std::vector<int>>();
  for (int r = 0; r < nq; r++) map->push_back(r / D * 2 * D + turned(r % D, c_.rot_dim));
  for (int r = 0; r < nq; r++) map->push_back(r / D * 2 * D + D + r % D);
  for (int r = 0; r < nkv; r++) map->push_back(2 * nq + r / D * D + turned(r % D, c_.rot_dim));
  for (int r = 0; r < nkv; r++) map->push_back(2 * nq + nkv + r);
  auto qk = [&](const std::string& n) {
    const std::vector<float> v = host_f32(*src_, n);
    if ((int)v.size() != D) FAIL("%s: %zu values", n.c_str(), v.size());
    std::vector<float> o(D);
    for (int d = 0; d < D; d++) o[turned(d, c_.rot_dim)] = v[d] + one;
    return upload(o, false);
  };
  const int nt = tower_layers(), na = n_once_ * c_.wide.loops;
  std::vector<std::string> tables;
  for (int l = 0; l < nt; l++) {
    const bool sh = l < f.shared;
    const std::string p = sh ? strf("audio_decoder_mtp_shared.layers.%d.", l) : strf("audio_decoder_mtp.layers.%d.", l - f.shared), t = p + "transformer_layer.", a = t + "attention.", m = t + "feed_forward.";
    T.layers.emplace_back();
    Layer& L = T.layers.back();
    L.qkv = heads_of(src_->has(a + "wqkv.weight") ? std::vector<std::string>{a + "wqkv"} : std::vector<std::string>{a + "wq", a + "wg", a + "wk", a + "wv"}, map, dc);
    L.o = lin_of({a + "wo"}, dc, place());
    L.gate_up = lin_of({m + "w1", m + "w3"}, dc, place(RowPlace::Swiglu));
    L.down = lin_of({m + "w2"}, dc, place());
    L.qn = qk(a + "q_norm.weight");
    L.kn = qk(a + "k_norm.weight");
    L.ln1 = load_vec(*src_, t + "attention_norm.weight", one);
    L.ln2 = load_vec(*src_, t + "ffn_norm.weight", one);
    L.attn_idx = na + l;
    T.en.push_back(load_vec(*src_, p + "enorm.weight", one));
    T.hn.push_back(load_vec(*src_, p + "hnorm.weight", one));
    T.fn.push_back(load_vec(*src_, p + "final_layernorm.weight", one));
    T.eh.push_back(lin_of({p + "eh_proj"}, dc, place()));
    if (L.qkv.N != 2 * (nq + nkv) || L.o.K != nq || L.gate_up.N != 2 * f.ffn || L.down.K != f.ffn || T.eh.back().K != 2 * H) FAIL("%s: weights that do not fit the configuration", p.c_str());
    if (!sh) T.heads.push_back(lin_of({strf("audio_decoder_mtp.heads.%d", l - f.shared)}, dc, place()));
    pack(L.qkv, false);
    pack(L.o, false);
    pack(L.gate_up, true);
    pack(L.down, false);
    pack(T.eh.back(), false);
    for (Linear* x : {&L.qkv, &L.o, &L.gate_up, &L.down, &T.eh.back()}) T.bytes += x->bytes();
    if (!sh) pack(T.heads.back(), false), T.bytes += T.heads.back().bytes();
    tables.push_back(p + (sh ? "semantic_embedding.weight" : "codebook_embedding.weight"));
  }
  // the tables: codes 2 .. 9 of a row's own frame (all in the first layer), then a layer each
  const std::string all = "audio_decoder.codebook_embeddings.weight";
  const TInfo& ti = src_->info(all);
  const int book0 = ti.shape[0] == (int64_t)kBooks * V ? 0 : ti.shape[0] == (int64_t)(kBooks - 1) * V ? 1 : -1;  // (code 0's rows are never read: some files leave them out)
  if (book0 < 0 || ti.shape[1] != H) FAIL("%s: shape", all.c_str());
  const int nb = kBooks - 1 - f.fed;
  const size_t rows = (size_t)(nb + nt) * (V + 1);
  T.tab = DBuf(rows * H * 2, false);
  std::vector<uint16_t> b((size_t)(V + 1) * H);
  for (int i = 0; i < nb + nt; i++) {
    if (i < nb) rows16(all, (int64_t)(1 + f.fed + i - book0) * V, V, b.data());
    else rows16(tables[i - nb], 0, V, b.data());
    std::fill(b.end() - H, b.end(), (uint16_t)0);
    HIP_CHECK(hipMemcpy(T.tab.as<bf16_t>() + (size_t)i * (V + 1) * H, b.data(), b.size() * 2, hipMemcpyHostToDevice));
  }
  std::vector<int> off;
  for (int i = 0; i < nb + nt; i++) off.push_back(i * (V + 1));
  T.off = upload(off, false);
  T.host0 = (1 - book0) * V;
  if (ti.dt == DT::BF16) {
    T.host = (const uint16_t*)src_->file(all).data(ti) + (size_t)T.host0 * H;
  } else {
    T.rows.resize((size_t)V * H);
    rows16(all, T.host0, V, T.rows.data());
    T.host = T.rows.data();
  }
  for (int i = 0; i < c_.rot_dim / 2; i++) T.freq.push_back(std::pow((float)f.theta, -(float)(2 * i) / (float)c_.rot_dim));
  T.bytes += T.tab.size();
  sync();
  LOGI("audio decoder: %d layers, %.2f GB (%.0f MB tables), head of %d rows", nt, T.bytes / 1e9, T.tab.size() / 1e6, lm_head_.N);
}

int Model::frame_column(int tok) const {
  const Config::Frames& f = c_.frames;
  return tok >= f.first && tok < f.first + f.V ? tok - f.first : tok == f.end ? f.V : tok == f.line && f.line >= 0 ? f.V + 1 : -1;
}
int Model::frame_token(int col) const {
  const Config::Frames& f = c_.frames;
  return col < f.V ? f.first + col : col == f.V ? f.end : f.line;
}

// A pass's rows: what each of them is, what stands behind it, which of them draw
struct Model::FramePass {
  const std::vector<FrameItem>* items = nullptr;
  std::vector<const int*> row;           // [M]
  std::vector<int> at, item;             // rows that draw, their items
  Rows::View codes, main, again, code, window, u, d_at, d_to, cs;
  bool any = false;
  std::vector<int> out;                  // [items][kRow]
};

// the input row: a frame's is (its token's + its code 1's) / sqrt 2, each step rounded to bf16 as the makers' code does it
void Model::frame_embed(int m, bf16_t* e) const {
  const int* r = frames_->row[m];
  const int H = c_.hidden, t = r[0];
  if (t < 0 || t >= c_.vocab) FAIL("token %d out of range", t);
  uint16_t* const o = (uint16_t*)e;
  if (emb_dt_ == DT::BF16 && emb_gg_ < 0 && !gg_) memcpy(o, emb_ + (size_t)t * H * 2, (size_t)H * 2);
  else rows16("embed_tokens.weight", t, 1, o);
  const int c = frame_column(t);
  if (c < 0 || c >= c_.frames.V || !c_.frames.fed) return;
  if (r[2] < 0 || r[2] >= c_.frames.V) FAIL("code %d out of range", r[2]);
  const uint16_t* const k = tower_->host + (size_t)r[2] * H;
  const float s = 1.4142135623730951f;
  for (int i = 0; i < H; i++) o[i] = f2bf(bf2f(f2bf(bf2f(o[i]) + bf2f(k[i]))) / s);
}

void Model::frame_rows(Rows& R, const std::vector<int>& item_r0) {
  FramePass& P = *frames_;
  const std::vector<FrameItem>& items = *P.items;
  const int V = c_.frames.V, M = R.M;
  P.row.assign(M, nullptr);
  std::vector<int> codes((size_t)M * kCols, V);
  std::vector<int> order(items.size());
  for (size_t i = 0; i < items.size(); i++) order[i] = (int)i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return item_r0[a] < item_r0[b]; });
  auto check = [&](int v) {
    if (v < 0 || v >= V) FAIL("code %d out of range", v);
    return v;
  };
  for (int i : order) {
    const FrameItem& it = items[i];
    const int n = (int)it.rows.size() / kRow;
    for (int k = 0; k < n; k++) {
      const int m = item_r0[i] + k;
      const int* const r = &it.rows[(size_t)k * kRow];
      P.row[m] = r;
      int* const c = &codes[(size_t)m * kCols];
      const int own = frame_column(r[0]);
      if (own >= 0 && own < V)
        for (int b = 0; b < kNext; b++) c[b] = check(r[1 + kBooks - kNext + b]);
      const int* const nx = k + 1 < n ? r + kRow : it.next.empty() ? nullptr : it.next.data();
      if (!nx) continue;
      const int to = frame_column(nx[0]);
      if (to < 0 || to >= V) continue;
      c[kNext] = to;
      for (int b = 1; b < kBooks; b++) c[kNext + b] = check(nx[1 + b]);
    }
    if (it.next.empty()) {
      P.at.push_back(item_r0[i] + n - 1);
      P.item.push_back(i);
      P.any |= it.way->any();
    }
  }
  R.put(P.codes, codes);
  const int n = (int)P.at.size();
  if (n) {
    std::vector<kern::DrawF> main(n), again(n), code(n);
    std::vector<int> win, to;
    std::vector<float> u;
    for (int k = 0; k < n; k++) {
      const FrameItem& it = items[P.item[k]];
      it.way->draws(main[k], again[k], code[k], it.lines && c_.frames.line >= 0);
      win.insert(win.end(), it.window, it.window + kern::kWindow);
      u.insert(u.end(), it.u, it.u + kUs);
    }
    if (P.any)  // (one rule for all rows of a launch: the end of a row that is not to be drawn again is in no window)
      for (int k = 0; k < n; k++)
        if (!items[P.item[k]].way->any())
          for (int j = 0; j < kern::kWindow; j++)
            if (win[(size_t)k * kern::kWindow + j] >= V) win[(size_t)k * kern::kWindow + j] = -1;
    for (int b = 0; b < kBooks; b++)
      for (int k = 0; k < n; k++) to.push_back(P.at[k] * kCols + kNext + b);
    R.put(P.main, main); R.put(P.again, again); R.put(P.code, code); R.put(P.window, win); R.put(P.u, u); R.put(P.d_at, P.at); R.put(P.d_to, to);
  }
  const int half = c_.rot_dim / 2;
  float* cs = R.room<float>(P.cs, (size_t)M * half * 2);
  for (int m = 0; m < M; m++)
    for (int i = 0; i < half; i++) {
      const float a = (float)R.pos[m] * tower_->freq[i];
      cs[((size_t)m * half + i) * 2] = (float)std::cos((double)a);
      cs[((size_t)m * half + i) * 2 + 1] = (float)std::sin((double)a);
    }
}

// The decoder over the pass's rows, x: what the language model's layers left of them
void Model::tower_pass(const float* x, Rows& R) {
  Tower& T = *tower_;
  FramePass& P = *frames_;
  const int M = R.M, H = c_.hidden, V = c_.frames.V, n = (int)P.at.size(), nt = (int)T.layers.size(), F = c_.frames.ffn;
  bool same = n == M;  // every row draws, in order: a step
  for (int k = 0; k < n; k++) same &= P.at[k] == k;
  int* const codes = P.codes.as<int>();
  DBuf dr(same || !n ? 0 : (size_t)n * kCols * 4);  // [kCols][n]: what those rows drew
  auto draw = [&](const float* rows, const DBuf& norm, const Linear& head, const StagePrec& prec, int b) {  // code b of the rows' next frames
    DBuf xl(same ? 0 : (size_t)n * H * 4), lg((size_t)n * head.N * 4);
    std::optional<rt::SegScope> own;
    if (!same) {
      kern::gather_rows_d(rows, xl.get(), P.d_at.as<int>(), n, (int64_t)H * 4, st_main());
      own.emplace(n <= kern::kSegMaxRows, false);
    }
    QAct qa;
    quant_act(qa, same ? rows : xl.as<float>(), H, n, H, kern::Pro::RMSNormW, norm.as<float>(), c_.eps, head, act(prec, head));
    lin(head, qa, n, lg.get(), head.N, kern::OutMode::StoreF32);
    kern::DrawFrameA d;
    d.logits = lg.as<float>(); d.ldl = head.N; d.n = n; d.V = V; d.ldu = kUs;
    int* const to = same ? codes : dr.as<int>();
    const int64_t col = same ? 1 : n;  // from a column to the next
    d.ldo = same ? kCols : 1;
    if (!b) {
      d.p = P.main.as<kern::DrawF>(); d.again = P.again.as<kern::DrawF>(); d.window = P.window.as<int>(); d.any = P.any; d.u = P.u.as<float>();
      d.out = to + kTok * col; d.code = to + kNext * col;
    } else {
      d.p = P.code.as<kern::DrawF>(); d.u = P.u.as<float>() + 1 + b; d.out = to + (kNext + b) * col; d.follow = to + kNext * col;
    }
    if (!rt::seg_draw_frame(d, n)) kern::draw_frame(d, st_main());
    own.reset();
    if (tower_tap) {
      const auto v = download<float>(lg.get(), (size_t)n * head.N);
      tower_tap("logits", v.data(), n, head.N);
    }
    if (!same) kern::scatter_i32_d(codes, P.d_to.as<int>() + (size_t)b * n, dr.as<int>() + (size_t)(kNext + b) * n, n, st_main());
  };
  if (tower_tap) {
    std::vector<float> r;  // which rows these are: sequence, place, token, whether it draws
    for (int m = 0; m < M; m++)
      for (int v : {R.slot[m], (int)R.pos[m], P.row[m][0], (int)std::count(P.at.begin(), P.at.end(), m)}) r.push_back((float)v);
    tower_tap("rows", r.data(), M, 4);
    const auto v = download<float>(x, (size_t)M * H);
    tower_tap("hidden", v.data(), M, H);
  }
  if (n) draw(x, final_norm_, lm_head_, o_.head, 0);
  std::swap(R.cs, P.cs);
  DBuf xs[2] = {DBuf((size_t)M * H * 4), DBuf((size_t)M * H * 4)};
  const int nb = kBooks - 1 - c_.frames.fed;
  for (int l = 0; l < nt; l++) {
    const Layer& L = T.layers[l];
    const bool sh = l < c_.frames.shared;
    float* const y = xs[l & 1].as<float>();
    DBuf in((size_t)M * 2 * H * 2);
    kern::JoinA j;
    j.t = T.tab.as<bf16_t>(); j.off = T.off.as<int>() + (l ? nb + l : 0); j.ldc = kCols; j.books = l ? 1 : nb + 1;
    j.codes = codes + (l ? kNext + (sh ? 0 : l - c_.frames.shared) : kNext - nb);
    j.en = T.en[l].as<float>(); j.x = x; j.ldx = H; j.xn = (l ? T.fn[l - 1] : final_norm_).as<float>(); j.hn = T.hn[l].as<float>(); j.eps = c_.eps;
    j.M = M; j.H = H; j.y = in.as<bf16_t>(); j.ldy = 2 * H;
    if (!rt::seg_join(j)) kern::join_rows(j, st_main());
    QAct qe;
    quant_act(qe, in.get(), 2 * H, M, 2 * H, kern::Pro::BF16, nullptr, 0.f, T.eh[l], act(o_.dense, T.eh[l]));
    lin(T.eh[l], qe, M, y, H, kern::OutMode::StoreF32);
    if (tower_tap) {
      const auto v = download<float>(y, (size_t)M * H);
      tower_tap("mixed", v.data(), M, H);
    }
    mixer(L, l, y, kern::Pro::RMSNormW, L.ln1.as<float>(), y, kern::OutMode::AddF32, R);
    QAct qa;
    quant_act(qa, y, H, M, H, kern::Pro::RMSNormW, L.ln2.as<float>(), c_.eps, L.gate_up, act(o_.dense, L.gate_up));
    const kern::Layout hl = act_in_layout(L.down, act(o_.dense, L.down), WT::BF16, false, &L.gate_up, M);
    const GluRows h(L.gate_up, M, (size_t)kern::lay_bytes(hl, M, (int64_t)F * 2));
    lin_swiglu(L.gate_up, qa, M, h.as<bf16_t>(), F, hl);
    QAct qd;
    quant_act(qd, h.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, L.down, act(o_.dense, L.down), false, hl);
    lin(L.down, qd, M, y, H, kern::OutMode::AddF32);
    prof("tower");
    if (tower_tap) {
      const auto v = download<float>(y, (size_t)M * H);
      tower_tap("layer", v.data(), M, H);
    }
    if (n && !sh) draw(y, T.fn[l], T.heads[l - c_.frames.shared], o_.dense, l - c_.frames.shared + 1);
    x = y;
  }
  std::swap(R.cs, P.cs);
  P.out.assign(P.items->size() * kRow, -1);
  if (!n) return sync();
  const std::vector<int> got = same ? download<int>(codes, (size_t)M * kCols) : download<int>(dr.as<int>(), (size_t)n * kCols);
  for (int k = 0; k < n; k++) {
    int* const o = &P.out[(size_t)P.item[k] * kRow];
    auto at = [&](int c) { return same ? got[(size_t)k * kCols + c] : got[(size_t)c * n + k]; };
    o[0] = frame_token(at(kTok));
    for (int b = 0; b < kBooks; b++) o[1 + b] = at(kNext + b) < V ? at(kNext + b) : 0;
  }
  prof("draws");
}

std::vector<int> Model::forward_frames(const std::vector<FrameItem>& items) {
  if (!tower_) FAIL("%s writes no audio frames", c_.model_type.c_str());
  FramePass P;
  P.items = &items;
  std::vector<Item> it(items.size());
  for (size_t i = 0; i < items.size(); i++) {
    const FrameItem& f = items[i];
    if (f.rows.empty() || f.rows.size() % kRow || (!f.next.empty() && f.next.size() != kRow) || (f.next.empty() && !f.way)) FAIL("a pass of frames: %zu numbers, %zu behind them", f.rows.size(), f.next.size());
    it[i].slot = f.slot;
    it[i].logits = 0;
    for (size_t r = 0; r < f.rows.size(); r += kRow) it[i].tokens.push_back(f.rows[r]);
  }
  frames_ = &P;
  struct Off { Model* m; ~Off() { m->frames_ = nullptr; } } off{this};
  forward_impl(it, 0, nullptr);
  return std::move(P.out);
}

}  // namespace korat::llm
