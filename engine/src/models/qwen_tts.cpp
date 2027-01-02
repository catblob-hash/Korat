#include "models/qwen_tts.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include "core/common.h"
#include "core/gguf_speech.h"
#include "models/qwen_files.h"
#include "runtime/ops.h"
#include "runtime/seg.h"

namespace korat {

using json = nlohmann::json;

bool QwenTts::is_talker(const SafeTensors& st) {
  return st.has("talker.model.codec_embedding.weight") && st.has("talker.code_predictor.model.norm.weight") && st.has("talker.codec_head.weight");
}

static PlainNet::Cfg net_cfg(const json& j) {
  PlainNet::Cfg c;
  c.H = j.at("hidden_size"); c.layers = j.at("num_hidden_layers"); c.heads = j.at("num_attention_heads"); c.kv_heads = j.at("num_key_value_heads");
  c.D = j.contains("head_dim") && !j["head_dim"].is_null() ? j["head_dim"].get<int>() : c.H / c.heads;
  c.ffn = j.at("intermediate_size"); c.eps = j.value("rms_norm_eps", 1e-6f); c.theta = j.value("rope_theta", 1e6);
  if (j.value("attention_bias", false)) FAIL("Qwen3-TTS: attention biases are not supported");
  if (const std::string a = j.value("hidden_act", std::string("silu")); a != "silu") FAIL("Qwen3-TTS: activation %s", a.c_str());
  if (j.contains("rope_scaling") && j["rope_scaling"].is_object())  // (three equal positions a row: plain RoPE)
    if (const std::string r = j["rope_scaling"].value("rope_type", std::string("default")); r != "default") FAIL("Qwen3-TTS: RoPE scaling %s", r.c_str());
  return c;
}

void QwenTts::load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras, const std::string& beside) {
  unload();
  Timer t;
  const auto own = std::make_shared<SafeTensors>(path);
  st_ = own;
  qwen_names(*own, beside);
  const SafeTensors& st = *st_;
  if (!is_talker(st)) FAIL("%s is not Qwen3-TTS", path.c_str());
  add_speech_loras(*own, loras, {"", "talker.", "talker.model."});
  json j = gguf::qwen_tts_config(st);
  if (j.is_null()) {
    const auto cp = std::filesystem::u8path(path).parent_path() / "config.json";
    std::ifstream f(cp);
    if (!f) FAIL("Qwen3-TTS needs the config.json of its folder: %s is not there", cp.u8string().c_str());
    j = json::parse(f);
  }
  const json &k = j.at("talker_config"), &d = k.at("code_predictor_config");
  Ids& i = ids_;
  i.im_start = j.value("im_start_token_id", i.im_start); i.tts_pad = j.value("tts_pad_token_id", i.tts_pad);
  i.tts_bos = j.value("tts_bos_token_id", i.tts_bos); i.tts_eos = j.value("tts_eos_token_id", i.tts_eos);
  i.pad = k.value("codec_pad_id", i.pad); i.bos = k.value("codec_bos_id", i.bos); i.eos = k.value("codec_eos_token_id", i.eos);
  i.think = k.value("codec_think_id", i.think); i.nothink = k.value("codec_nothink_id", i.nothink);
  i.think_bos = k.value("codec_think_bos_id", i.think_bos); i.think_eos = k.value("codec_think_eos_id", i.think_eos);
  books_ = k.at("num_code_groups");
  V0_ = k.at("vocab_size").get<int>() - 1024;  // (the last 1024 are no sounds: they are never drawn but for the end)
  const std::string m = "talker.model.", c = "talker.code_predictor.";
  talker_.load(st, m, net_cfg(k), prec);
  head_ = talker_.linear_of(st, "talker.codec_head");
  RowPlace any;
  any.dense = true;
  if (st.has("talker.text_projection.linear_fc1.weight")) {
    fc1_ = load_linear_placed(st, {"talker.text_projection.linear_fc1"}, StagePrec().conv(), true, any);
    fc2_ = load_linear_placed(st, {"talker.text_projection.linear_fc2"}, StagePrec().conv(), true, any);
  }
  text_.open(st, "talker.model.text_embedding.weight");
  std::vector<std::string> tabs = {m + "codec_embedding.weight"};
  DepthLoop::Cfg l;
  l.net = net_cfg(d);
  l.layers = c + "model.";
  l.codes = books_ - 1;
  l.V = d.at("vocab_size");
  for (int b = 0; b + 1 < books_; b++) {
    tabs.push_back(strf("%smodel.codec_embedding.%d.weight", c.c_str(), b));
    l.heads.push_back(strf("%slm_head.%d", c.c_str(), b));
  }
  l.tables.assign(tabs.begin(), tabs.end() - 1);
  if (st.has(c + "small_to_mtp_projection.weight")) l.proj = c + "small_to_mtp_projection";
  if (l.V != V0_) FAIL("%s: %d first codes, %d others", path.c_str(), V0_, l.V);
  tables_.load(st, tabs);
  for (const std::string& n : tabs) {
    const std::vector<float> v = st.to_f32(n);
    std::vector<uint16_t> b(v.size());
    for (size_t q = 0; q < v.size(); q++) b[q] = f2bf(v[q]);
    host_.push_back(std::move(b));
  }
  loop_.load(st, l, prec);
  sync();
  desc_ = strf("Qwen3-TTS %d layers of %d + %d of %d, %s", talker_.cfg().layers, talker_.cfg().H, l.net.layers, l.net.H, prec_desc(head_, prec).c_str());
  LOGI("%s: %.0f MB in %.2f s", desc_.c_str(), bytes() / 1e6, t.ms() / 1000);
}

size_t QwenTts::bytes() const { return talker_.bytes() + loop_.bytes() + tables_.bytes() + head_.bytes() + fc1_.bytes() + fc2_.bytes(); }

// ---------------- the prompt ----------------
std::vector<float> QwenTts::text_rows(const std::vector<int>& ids) const {
  const int W = text_.cols, H = width(), n = (int)ids.size();
  if (!n) return {};
  std::vector<float> e(W);
  if (!fc1_.N) {
    if (W != H) FAIL("text rows of %d for a talker of %d", W, H);
    std::vector<float> all((size_t)n * H);
    for (int r = 0; r < n; r++) {
      if (ids[r] < 0 || ids[r] >= text_.rows) FAIL("text token %d is not in the table", ids[r]);
      text_.row(ids[r], &all[(size_t)r * H]);
    }
    return all;
  }
  std::vector<uint16_t> x((size_t)n * W);
  for (int r = 0; r < n; r++) {
    if (ids[r] < 0 || ids[r] >= text_.rows) FAIL("text token %d is not in the table", ids[r]);
    text_.row(ids[r], e.data());
    for (int k = 0; k < W; k++) x[(size_t)r * W + k] = f2bf(e[k]);
  }
  DBuf d = upload(x), h((size_t)n * fc1_.N * 2), y((size_t)n * fc2_.N * 4);
  kern::GemmOut o;
  o.out = h.get(); o.ldo = fc1_.N; o.act = kern::Act::Silu;
  linear_any(fc1_, d.as<bf16_t>(), W, n, o);
  kern::GemmOut o2;
  o2.out = y.get(); o2.ldo = fc2_.N; o2.mode = kern::OutMode::StoreF32;
  linear_any(fc2_, h.as<bf16_t>(), fc1_.N, n, o2);
  if (fc2_.N != H) FAIL("text rows of %d for a talker of %d", fc2_.N, H);
  return download<float>(y.get(), (size_t)n * H);
}

void QwenTts::code_row(int t, int code, float* to) const {
  const int H = width();
  if (code < 0 || (size_t)(code + 1) * H > host_[t].size()) FAIL("code %d is not in table %d", code, t);
  const uint16_t* r = &host_[t][(size_t)code * H];
  for (int k = 0; k < H; k++) to[k] += bf2f(r[k]);
}

std::vector<float> QwenTts::prompt(const Request& q, std::vector<float>* later) const {
  const int H = width();
  if (q.text.size() < 4) FAIL("nothing to say");
  const bool ctx = q.voice && q.voice->T > 0;
  if (ctx && q.words.empty()) FAIL("the codes of a recording come with its words");
  // text rows: the instruction | the role | pad, begin, end | the words (the recording's, then the text's)
  std::vector<int> ids = q.instruct;
  ids.insert(ids.end(), q.text.begin(), q.text.begin() + 3);
  const size_t sp = ids.size();
  for (int t : {ids_.tts_pad, ids_.tts_bos, ids_.tts_eos}) ids.push_back(t);
  if (ctx) ids.insert(ids.end(), q.words.begin(), q.words.end());
  ids.insert(ids.end(), q.text.begin() + 3, q.text.end());
  const std::vector<float> rows = text_rows(ids);
  const float *pad = &rows[sp * H], *bos = pad + H, *eos = bos + H, *say = eos + H;
  const size_t words = ids.size() - sp - 3;  // rows of `say`, the end behind them
  std::vector<float> out(rows.begin(), rows.begin() + sp * H);
  auto row = [&](const float* text) -> float* {
    out.insert(out.end(), text, text + H);
    return &out[out.size() - H];
  };
  auto text = [&](size_t i) { return i < words ? say + i * H : eos; };
  // the head of the codes: the language or that none is said, the voice
  std::vector<int> head = q.language < 0 ? std::vector<int>{ids_.nothink, ids_.think_bos, ids_.think_eos} : std::vector<int>{ids_.think, ids_.think_bos, q.language, ids_.think_eos};
  for (int c : head) code_row(0, c, row(pad));
  if (q.voice && !q.voice->speaker.empty()) {
    if ((int)q.voice->speaker.size() != H) FAIL("a voice of %zu values for a talker of %d", q.voice->speaker.size(), H);
    float* r = row(pad);
    for (int k = 0; k < H; k++) r[k] += q.voice->speaker[k];
  } else if (!q.mix.empty()) {
    std::vector<float> v(H, 0.f), one(H);
    for (auto& [id, w] : q.mix) {
      std::fill(one.begin(), one.end(), 0.f);
      code_row(0, id, one.data());
      for (int k = 0; k < H; k++) v[k] += w * one[k];
    }
    float* r = row(pad);
    for (int k = 0; k < H; k++) r[k] += v[k];
  } else if (q.speaker >= 0) {
    code_row(0, q.speaker, row(pad));
  }
  code_row(0, ids_.pad, row(bos));
  later->clear();
  // the sound begins: its first row is the codec's begin, then the recording's frames
  const int C = 1 + (ctx ? q.voice->T : 0);
  auto sound = [&](int i, float* r) {
    if (!i) return code_row(0, ids_.bos, r);
    for (int b = 0; b < books_; b++) code_row(b, q.voice->codes[(size_t)(i - 1) * books_ + b], r);
  };
  if (q.text_first) {
    for (size_t i = 0; i <= words; i++) code_row(0, ids_.pad, row(text(i)));
    for (int i = 0; i < C; i++) sound(i, row(pad));
    later->assign(pad, pad + H);
  } else {
    for (int i = 0; i < C; i++) sound(i, row((size_t)i <= words ? text(i) : pad));
    for (size_t i = C; i <= words; i++) later->insert(later->end(), text(i), text(i) + H);
    if (later->empty()) later->assign(pad, pad + H);
  }
  later->insert(later->end(), pad, pad + H);  // (behind the text: always the pad row)
  return out;
}

// ---------------- frames ----------------
void QwenTts::generate(const std::vector<Request>& q, int side, const Frame& more, const std::function<void(int k)>& over) {
  const int H = width(), P = kern::KV_PAGE, G = books_;
  side = std::max(1, std::min({side, (int)q.size(), DepthLoop::kMaxSeqs}));
  stats = Stats();
  struct Live {
    int k = 0, slot = 0, len = 0, frames = 0;
    int row0 = 0, rows = 0;  // its later text rows in `text`
    std::mt19937_64 rng;
  };
  // the prompts, all at once: their text rows are one small batch of the MLP each
  struct Wait { int k; std::vector<float> rows; int n; int row0, later; };
  std::deque<Wait> wait;
  std::vector<float> later;
  int cap = 0;
  int64_t pages = 0;
  for (int k = 0; k < (int)q.size(); k++) {
    Wait w;
    std::vector<float> l;
    w.k = k;
    w.rows = prompt(q[k], &l);
    w.n = (int)(w.rows.size() / H);
    w.row0 = (int)(later.size() / H);
    w.later = (int)(l.size() / H);
    later.insert(later.end(), l.begin(), l.end());
    if (tap) tap("prompt", w.rows.data(), w.rows.size()), tap("later", l.data(), l.size());
    cap = std::max(cap, w.n + q[k].max_frames);
    wait.push_back(std::move(w));
  }
  const DBuf text = upload(later, false);
  // (a page holds 5 seconds of a sequence; the pool grows when speech is longer than half a minute each)
  // KORAT_TTS_ROOM: the frames a sequence has room for at first (tests)
  static const int room = getenv("KORAT_TTS_ROOM") ? atoi(getenv("KORAT_TTS_ROOM")) : 400;
  for (int k = 0; k < side; k++) pages += (wait[k].n + room + P - 1) / P;
  talker_.open(side, cap, (int)pages);
  const int words = (V0_ + 1023) / 1024 * 32;
  DBuf x((size_t)side * H * 4, false), seen((size_t)side * words * 4, false), codes((size_t)side * G * 4, false);
  const int V = head_.N;
  std::vector<Live> live;
  std::vector<int> free_slots;
  for (int s = side - 1; s >= 0; s--) free_slots.push_back(s);
  std::vector<uint8_t> h;  // a launch's small inputs, one copy
  auto put = [&](const void* d, size_t b) {
    const size_t o = h.size();
    h.resize((o + b + 63) / 64 * 64);
    memcpy(h.data() + o, d, b);
    return o;
  };
  const int half = talker_.cfg().D / 2;
  // the prompts that join go through together, up to kPass rows a pass
  constexpr int kPass = 2048;
  auto admit = [&] {
    Timer t;
    const size_t first = live.size();
    std::vector<Wait> in;
    for (; !wait.empty() && (int)live.size() < side; wait.pop_front()) {
      in.push_back(std::move(wait.front()));
      const Wait& w = in.back();
      Live a;
      a.k = w.k; a.slot = free_slots.back(); a.row0 = w.row0; a.rows = w.later; a.len = w.n;
      free_slots.pop_back();
      a.rng.seed(q[w.k].seed);
      talker_.take(a.slot, w.n);
      stats.prompt += w.n;
      HIP_CHECK(hipMemsetAsync(seen.as<uint32_t>() + live.size() * words, 0, (size_t)words * 4, st_main()));
      live.push_back(std::move(a));
    }
    struct Run { size_t m; int r0, n; };
    std::vector<Run> runs;
    int M = 0;
    auto pass = [&] {
      std::vector<int> slot, pos;
      std::vector<float> cs((size_t)M * half * 2);
      PlainNet::Rows R;
      DBuf y((size_t)M * H * 4);
      for (const Run& r : runs) {
        const int at = (int)slot.size(), sl = live[first + r.m].slot;
        R.pre.push_back({sl, at, r.n, r.r0});
        HIP_CHECK(hipMemcpyAsync(y.as<float>() + (size_t)at * H, in[r.m].rows.data() + (size_t)r.r0 * H, (size_t)r.n * H * 4, hipMemcpyHostToDevice, st_main()));
        for (int i = 0; i < r.n; i++) {
          talker_.rope(r.r0 + i, &cs[(size_t)(at + i) * half * 2]);
          slot.push_back(sl); pos.push_back(r.r0 + i);
        }
      }
      h.clear();
      const size_t o1 = put(slot.data(), slot.size() * 4), o2 = put(pos.data(), pos.size() * 4), o3 = put(cs.data(), cs.size() * 4), o4 = put(talker_.table().data(), talker_.table().size() * 4);
      const DBuf dv = upload(h);
      const uint8_t* d = dv.as<uint8_t>();
      talker_.at((const int*)(d + o4));
      R.M = M; R.slot = (const int*)(d + o1); R.pos = (const int*)(d + o2); R.cs = (const float*)(d + o3);
      talker_.run(y.as<float>(), R);
      for (size_t k = 0; k < runs.size(); k++)
        if (runs[k].r0 + runs[k].n == in[runs[k].m].n)
          HIP_CHECK(hipMemcpyAsync(x.as<float>() + (first + runs[k].m) * H, y.as<float>() + (size_t)(R.pre[k].r0 + runs[k].n - 1) * H, (size_t)H * 4, hipMemcpyDeviceToDevice, st_main()));
      sync();
      runs.clear();
      M = 0;
    };
    for (size_t m = 0; m < in.size(); m++)
      for (int r0 = 0; r0 < in[m].n;) {  // (no run of a single row: that would be a decode row)
        int n = std::min(kPass - M, in[m].n - r0);
        if (in[m].n - r0 - n == 1) n--;
        if (n < 2) {
          pass();
          continue;
        }
        runs.push_back({m, r0, n});
        M += n;
        r0 += n;
      }
    if (M) pass();
    stats.prompt_ms += t.ms();
  };
  std::vector<int> got;
  while (!wait.empty() || !live.empty()) {
    if (!wait.empty() && (int)live.size() < side) admit();
    Timer t;
    const int n = (int)live.size();
    if (tap) {
      const auto v = download<float>(x.get(), (size_t)n * H);
      tap("state", v.data(), v.size());
    }
    // ---- one frame
    std::vector<kern::DrawP> p0(n), p1(n);
    std::vector<float> u((size_t)n * G), cs((size_t)n * half * 2);
    std::vector<int> add(n), slot(n), pos(n), len(n);
    int longest = 0;
    for (int m = 0; m < n; m++) {
      Live& a = live[m];
      const Request& r = q[a.k];
      p0[m] = r.first; p1[m] = r.rest;
      p0[m].extra = a.frames < 2 ? -1 : ids_.eos;
      p1[m].extra = -1;
      for (int b = 0; b < G; b++) u[(size_t)m * G + b] = (float)(a.rng() >> 40) * 0x1p-24f;
      add[m] = a.row0 + std::min(a.frames, a.rows - 1);
      slot[m] = a.slot; pos[m] = a.len; len[m] = a.len + 1;
      longest = std::max(longest, len[m]);
      talker_.take(a.slot, a.len + 1);
      talker_.rope(a.len, &cs[(size_t)m * half * 2]);
    }
    h.clear();
    const size_t o0 = put(p0.data(), p0.size() * sizeof(kern::DrawP)), o1 = put(p1.data(), p1.size() * sizeof(kern::DrawP)), ou = put(u.data(), u.size() * 4),
                 oa = put(add.data(), add.size() * 4), os = put(slot.data(), slot.size() * 4), op = put(pos.data(), pos.size() * 4), ol = put(len.data(), len.size() * 4),
                 oc = put(cs.data(), cs.size() * 4), ot = put(talker_.table().data(), talker_.table().size() * 4);
    const DBuf dev = upload(h);
    const uint8_t* d = dev.as<uint8_t>();
    DBuf lg((size_t)n * V * 4);
    {
      rt::SegScope seg(true, n <= kern::kSegMaxRows);
      talker_.project(head_, x.as<float>(), n, lg.get(), V, kern::OutMode::StoreF32);
      kern::DrawArgs w;
      w.logits = lg.as<float>(); w.ldl = V; w.n = n; w.V = V0_; w.p = (const kern::DrawP*)(d + o0); w.u = (const float*)(d + ou); w.ldu = G;
      w.seen = seen.as<uint32_t>(); w.lds = words; w.out = codes.as<int>(); w.ldo = G;
      if (!rt::seg_draw(w, n)) kern::draw_rows(w, st_main());
      if (tap) {
        const auto v = download<float>(lg.get(), (size_t)n * V);
        tap("numbers", u.data(), u.size());
        tap("logits", v.data(), v.size());
        loop_.tap = [&](int, const float* l, int m, int N) { tap("logits", l, (size_t)m * N); };
      } else {
        loop_.tap = nullptr;
      }
      loop_.frame(talker_, x.as<float>(), n, codes.as<int>(), G, (const kern::DrawP*)(d + o1), (const float*)(d + ou), G);
      kern::SumRows s;
      s.t = tables_.rows.as<bf16_t>(); s.off = tables_.d_off.as<int>(); s.codes = codes.as<int>(); s.ldc = G; s.books = G;
      s.add = text.as<float>(); s.addi = (const int*)(d + oa); s.y = x.as<float>(); s.ldy = H; s.n = n; s.H = H;
      if (!rt::seg_sum_rows(s, (int)(later.size() / H), n)) kern::sum_rows(s, st_main());
      talker_.at((const int*)(d + ot));
      PlainNet::Rows R;
      R.M = R.nd = n; R.max_len = longest;
      R.slot = (const int*)(d + os); R.pos = (const int*)(d + op); R.len = (const int*)(d + ol); R.cs = (const float*)(d + oc);
      talker_.run(x.as<float>(), R);
    }
    got = download<int>(codes.get(), (size_t)n * G);
    stats.launches++;
    stats.frames_ms += t.ms();
    // ---- who goes on
    for (int m = n - 1; m >= 0; m--) {
      Live& a = live[m];
      const int* c = &got[(size_t)m * G];
      a.len++;
      bool on = c[0] != ids_.eos;
      if (on) {
        a.frames++;
        stats.frames++;
        on = more(a.k, c) && a.frames < q[a.k].max_frames;
      }
      if (on) continue;
      if (over) over(a.k);
      talker_.drop(a.slot);
      free_slots.push_back(a.slot);
      const int e = (int)live.size() - 1;  // the last one takes its place
      if (m != e) {
        HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)m * H, x.as<float>() + (size_t)e * H, (size_t)H * 4, hipMemcpyDeviceToDevice, st_main()));
        HIP_CHECK(hipMemcpyAsync(seen.as<uint32_t>() + (size_t)m * words, seen.as<uint32_t>() + (size_t)e * words, (size_t)words * 4, hipMemcpyDeviceToDevice, st_main()));
        live[m] = std::move(live[e]);
      }
      live.pop_back();
    }
  }
  talker_.open(1, P, 1);  // (the pages go back)
}

}  // namespace korat
