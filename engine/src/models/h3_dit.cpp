#include "models/h3_dit.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>
#include <nlohmann/json.hpp>

namespace korat {

namespace {
constexpr int ADA = 6 * H3DiT::D * 3;  // 96768 block AdaLN outputs: [3 tags][6][D]
constexpr float EPS = 1e-5f;

void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16);
  linear(lin, qa, o);
}

// head-dim order of q / k rows: new dim n holds old dim perm(n) (see h3_dit.h)
int head_perm(int n) {
  if (n < 48) return n;
  if (n < 64) return 96 + (n - 48);
  if (n < 112) return 48 + (n - 64);
  return n;
}

DBuf upload_perm_norm(const std::vector<float>& w) {
  std::vector<float> p(128);
  for (int n = 0; n < 128; n++) p[n] = w[head_perm(n)];
  return upload(p, false);
}

const std::vector<double> kDefaultPdd = {1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724,
                                         0.23200887441635132, 0.0};

// per-op GPU time of the blocks (KORAT_PROFILE=1; serialises every op, so totals run slower than unprofiled)
struct Prof {
  bool on = getenv("KORAT_PROFILE") != nullptr;
  std::map<std::string, double> ms;
  hipEvent_t a = nullptr, b = nullptr;
  const char* cur = "";
  void begin(const char* name) {
    if (!on) return;
    if (!a) { (void)hipEventCreate(&a); (void)hipEventCreate(&b); }
    (void)hipEventRecord(a, st_main());
    cur = name;
  }
  void end() {
    if (!on) return;
    (void)hipEventRecord(b, st_main());
    (void)hipEventSynchronize(b);
    float t = 0;
    (void)hipEventElapsedTime(&t, a, b);
    ms[cur] += t;
  }
  void report(const char* what) {
    if (!on) return;
    double tot = 0;
    for (auto& kv : ms) tot += kv.second;
    std::string s;
    for (auto& kv : ms) s += strf(" %s=%.1f", kv.first.c_str(), kv.second);
    LOGI("profile %s: total %.1f ms:%s", what, tot, s.c_str());
    ms.clear();
  }
};
Prof g_prof;
}  // namespace

std::vector<double> h3_axis(int dim, int patch, double sqrt_area) {
  const double ratio = dim / sqrt_area, left = (1.0 - ratio) / 2.0;
  const int n = dim / patch;
  const double step = ((left + ratio) - left) / n;  // numpy linspace(endpoint=False): arange(n) * step + start
  std::vector<double> v(n);
  for (int i = 0; i < n; i++) v[i] = ((double)i * step + left) * 32.0;
  return v;
}

std::vector<double> h3_frame_grid(int lat_h, int lat_w) {
  const double sa = std::sqrt((double)lat_h * lat_w);
  auto hy = h3_axis(lat_h, 2, sa), wx = h3_axis(lat_w, 2, sa);
  std::vector<double> g;
  g.reserve(hy.size() * wx.size() * 2);
  for (double y : hy)
    for (double x : wx) { g.push_back(y); g.push_back(x); }
  return g;
}

std::vector<float> H3DiT::rope_table(const std::vector<double>& pos3) const {
  const size_t M = pos3.size() / 3;
  std::vector<float> cs(M * 64 * 2);
  for (size_t m = 0; m < M; m++) {
    for (int p = 0; p < 64; p++) {
      float c = 1.f, s = 0.f;
      if (p < 48) {  // fp32 angle as the official rope (position.float() * inv_freq)
        const float a = (float)pos3[m * 3 + p / 16] * inv_freq_[p % 16];
        c = (float)std::cos((double)a);
        s = (float)std::sin((double)a);
      }
      cs[(m * 64 + p) * 2] = c;
      cs[(m * 64 + p) * 2 + 1] = s;
    }
  }
  return cs;
}

std::vector<int> H3DiT::qkv_perm(bool interleaved) const {
  std::vector<int> idx(3 * INNER);
  for (int r = 0; r < 3 * INNER; r++) {
    const int part = r / INNER, h = (r % INNER) / HD, d = r % HD;
    const int dold = part < 2 ? head_perm(d) : d;
    idx[r] = interleaved ? h * 3 * HD + part * HD + dold : part * INNER + h * HD + dold;
  }
  return idx;
}

// ---------------- load ----------------
void H3DiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  st_ = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *st_;
  std::string P;
  bool found = false;
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "video_patch_proj.weight") && st.has(std::string(p) + "condition_proj.weight")) {
      P = p;
      found = true;
      break;
    }
  if (!found) FAIL("%s does not look like a MiniMax H3 transformer", path.c_str());
  P_prefix_ = P;
  const auto& md = st.metadata();
  official_ = st.has(P + "pdd_heads.video_out.weight");
  bool inter = official_ || (md.count("repo_id") && md.at("repo_id").rfind("MiniMaxAI/", 0) == 0);
  if (const char* e = getenv("KORAT_H3_QKV")) inter = !strcmp(e, "interleaved");
  L_ = 0;
  while (st.has(P + strf("blocks.%d.norm1.weight", L_))) L_++;
  if (L_ == 0) FAIL("%s: no H3 blocks", path.c_str());
  {
    std::vector<float> inv;
    if (st.has(P + "rope.inv_freq")) inv = st.to_f32(P + "rope.inv_freq");
    for (int i = 0; i < 16; i++) inv_freq_[i] = inv.size() == 16 ? inv[i] : (float)(1.0 / std::pow(10000.0, i / 16.0));
  }
  // fp32 patch projections
  vin_w = st.upload_f32(P + "video_patch_proj.weight");
  vin_b = st.upload_f32(P + "video_patch_proj.bias");
  if ((int)st.info(P + "video_patch_proj.weight").shape[1] != VIN) FAIL("%s: unexpected video patch size", path.c_str());
  if (st.has(P + "audio_patch_proj.weight")) {
    ain_w = st.upload_f32(P + "audio_patch_proj.weight");
    ain_b = st.upload_f32(P + "audio_patch_proj.bias");
  }
  // output heads -> full fp32 heads [P][rows][D]
  auto heads = [&](const std::string& name, int rows, DBuf& w, DBuf& b, bool offsets) {
    std::vector<float> hw = st.to_f32(name + ".weight"), hb = st.to_f32(name + ".bias");
    const int n = (int)(hb.size() / rows);
    if (n < 1 || (size_t)n * rows != hb.size() || hw.size() != hb.size() * D) FAIL("%s: unexpected head shape", name.c_str());
    if (offsets)
      for (int i = 1; i < n; i++) {
        for (size_t k = 0; k < (size_t)rows * D; k++) hw[(size_t)i * rows * D + k] += hw[k];
        for (int k = 0; k < rows; k++) hb[(size_t)i * rows + k] += hb[k];
      }
    w = upload(hw, false);
    b = upload(hb, false);
    return n;
  };
  if (official_) {
    P_ = heads(P + "pdd_heads.video_out", VIN, vhead_w, vhead_b, false);
    if (st.has(P + "pdd_heads.audio_out.weight")) heads(P + "pdd_heads.audio_out", AIN, ahead_w, ahead_b, false);
  } else {
    P_ = heads(P + "final_layer.video_out", VIN, vhead_w, vhead_b, true);
    if (st.has(P + "final_layer.audio_out.weight")) {
      const int pa = heads(P + "final_layer.audio_out", AIN, ahead_w, ahead_b, true);
      if (pa != P_) FAIL("%s: %d video heads but %d audio heads", path.c_str(), P_, pa);
    }
  }
  pdd_sigmas_.clear();
  if (P_ > 1) {
    pdd_sigmas_ = kDefaultPdd;
    if (md.count("config")) {
      try {
        auto j = nlohmann::json::parse(md.at("config"));
        if (j.contains("transformer") && j["transformer"].contains("pdd_sigmas"))
          pdd_sigmas_ = j["transformer"]["pdd_sigmas"].get<std::vector<double>>();
      } catch (...) {}
    }
    if ((int)pdd_sigmas_.size() != P_ + 1) FAIL("%s: %d PDD heads but %zu grid sigmas", path.c_str(), P_, pdd_sigmas_.size());
  }
  // norms (folded into the modulation)
  n1h_.clear(); n2h_.clear();
  for (int l = 0; l < L_; l++) {
    auto a = st.to_f32(P + strf("blocks.%d.norm1.weight", l)), c = st.to_f32(P + strf("blocks.%d.norm2.weight", l));
    n1h_.insert(n1h_.end(), a.begin(), a.end());
    n2h_.insert(n2h_.end(), c.begin(), c.end());
  }
  fwh_ = st.to_f32(P + "final_layer.norm.weight");
  // AdaLN: rank-R time curve (ComfyUI "pruned") or official time embedder + full projections
  curve_ = st.has(P + "adaln_t_table");
  if (curve_) {
    table_ = st.to_f32(P + "adaln_t_table");
    const TInfo& ti = st.info(P + "adaln_t_table");
    G_ = (int)ti.shape[0];
    R_ = (int)ti.shape[1];
    aw_.clear(); ab_.clear();
    for (int l = 0; l < L_; l++) {
      const std::string b = P + strf("blocks.%d.adaln_proj.linear.", l);
      auto w = st.to_f32(b + "weight"), bb = st.to_f32(b + "bias");
      if (w.size() != (size_t)ADA * R_ || bb.size() != (size_t)ADA) FAIL("%s: unexpected AdaLN curve shape", path.c_str());
      aw_.insert(aw_.end(), w.begin(), w.end());
      ab_.insert(ab_.end(), bb.begin(), bb.end());
    }
    fw_ = st.to_f32(P + "final_layer.adaln_proj.linear.weight");
    fb_ = st.to_f32(P + "final_layer.adaln_proj.linear.bias");
  }

  RowPlace qkv_place, swiglu, pad;
  qkv_place = place_gather(qkv_perm(inter));
  swiglu.kind = RowPlace::Swiglu;  // fc1 = [gate; value]
  pad.pad = true;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("blocks.%d.", i);
    return {{{b + "attn.qkv_proj"}, false, qkv_place},
            {{b + "attn.out_proj"}, false, {}},
            {{b + "mlp.fc1"}, false, swiglu},
            {{b + "mlp.fc2"}, false, pad}};
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::vector<size_t> per = block_bytes(st, P + "blocks.", L_, conv, "adaln_proj");  // device bytes of each block
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  // + 1.5 GB when streaming: right after a large unload (the 12 GB text encoder) ROCm hands memory back lazily, and
  // the planned free space came up ~3 GB short in practice
  fit.margin = 1536ull << 20;
  fit.what = "H3 DiT";
  blocks.resize(L_);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      lins.push_back({&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down});
    }
    stack_.begin(std::make_shared<LinearBlockSource>(st_, conv, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  // Every block's reads are queued at once (they don't depend on each other) and land in their final layout,
  // re-ordered by the copy engine: resident blocks in VRAM, streamed ones in their pinned host images (pinned on a
  // background thread) or, short of RAM, nothing but their metadata (read from the model file on use).
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("blocks.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      if (B.qkv.N != 3 * INNER || B.qkv.K != D) FAIL("%s: unexpected qkv shape", path.c_str());
      B.qn = upload_perm_norm(st.to_f32(b + "attn.q_norm.weight"));
      B.kn = upload_perm_norm(st.to_f32(b + "attn.k_norm.weight"));
      if (i == 0) F_ = B.gate_up.N / 2;
      if (getenv("KORAT_H3_MEMLOG") && i % 10 == 0) {
        sync();
        size_t f = 0, tt = 0;
        (void)hipMemGetInfo(&f, &tt);
        LOGI("H3 load block %d: hip free %.2f GiB, engine free %.2f GiB", i, f / 1073741824.0, device_free_mem() / 1073741824.0);
      }
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = vin_w.size() + vin_b.size() + ain_w.size() + vhead_w.size() + ahead_w.size();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  if (!curve_) {  // official AdaLN: precompute the fixed grid (MiniMax-H3-Image) once
    std::vector<float> ts;
    for (int i = 0; i + 1 < (int)pdd_sigmas_.size(); i++) ts.push_back((float)(1.0 - pdd_sigmas_[i]));
    if (!ts.empty()) {
      ts.push_back(0.999f);
      compute_mods_full(ts);
    }
  }
  const Linear& g = blocks[0].gate_up;
  LOGI("H3 DiT loaded from %s: %d blocks %s%s, %s qkv, AdaLN %s, %d head(s)%s, %.2f GiB on GPU, %d/%d blocks streamed, "
       "%.0f ms",
       path.c_str(), L_, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", inter ? "interleaved" : "stacked",
       curve_ ? strf("curve %dx%d", G_, R_).c_str() : "full", P_, ain_w ? " + audio" : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), L_, t.ms());
}

std::string H3DiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  const WT a = act_for(g.wt, act_);
  return strf("W %s%s / A %s%s / attn %s, %d/%d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(a), a == WT::F16 ? " (fc2 bf16)" : "", attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}

void H3DiT::unload() {
  stack_.clear();
  blocks.clear();
  mods_.clear();
  cond_proj = Linear();
  vin_w.reset(); vin_b.reset(); ain_w.reset(); ain_b.reset();
  vhead_w.reset(); vhead_b.reset(); ahead_w.reset(); ahead_b.reset();
  n1h_.clear(); n2h_.clear(); fwh_.clear();
  table_.clear(); aw_.clear(); ab_.clear(); fw_.clear(); fb_.clear();
  pdd_sigmas_.clear();
  st_.reset();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
  P_ = 1;
}

void H3DiT::acquire(int l) { stack_.acquire(l); }

void H3DiT::release(int l) { stack_.release(l); }

// ---------------- modulation ----------------
void H3DiT::fold_mods(const std::vector<float>& raw, const std::vector<float>& fin, ModT& m) {
  // raw block rows: [L][tag][6][D] in the official order shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
  std::vector<float> o((size_t)L_ * ADA);
  for (int l = 0; l < L_; l++)
    for (int g = 0; g < 3; g++) {
      const float* r = raw.data() + (size_t)l * ADA + (size_t)g * 6 * D;
      float* y = o.data() + ((size_t)l * 3 + g) * 6 * D;
      const float* n1 = n1h_.data() + (size_t)l * D;
      const float* n2 = n2h_.data() + (size_t)l * D;
      for (int k = 0; k < D; k++) {
        y[k] = n1[k] * (1.f + r[D + k]);
        y[D + k] = r[k];
        y[2 * D + k] = r[2 * D + k];
        y[3 * D + k] = n2[k] * (1.f + r[4 * D + k]);
        y[4 * D + k] = r[3 * D + k];
        y[5 * D + k] = r[5 * D + k];
      }
    }
  m.blk = upload(o, false);
  std::vector<float> f(2 * D);
  for (int k = 0; k < D; k++) {  // final: [shift; scale]
    f[k] = fwh_[k] * (1.f + fin[D + k]);
    f[D + k] = fin[k];
  }
  m.fin = upload(f, false);
}

void H3DiT::compute_mods_curve(float t, ModT& m) {
  // ComfyUI: pos = clamp(t, 0, 1) * (G - 1), lerp of the two table rows, fp32 projection without SiLU
  const float pos = std::min(1.f, std::max(0.f, t)) * (float)(G_ - 1);
  const int i0 = std::min((int)std::floor(pos), G_ - 2);
  const float fr = pos - (float)i0;
  std::vector<float> e(R_);
  for (int r = 0; r < R_; r++) {
    const float a = table_[(size_t)i0 * R_ + r], b = table_[(size_t)(i0 + 1) * R_ + r];
    e[r] = a + fr * (b - a);
  }
  std::vector<float> raw((size_t)L_ * ADA), fin(2 * D);
  for (size_t j = 0; j < raw.size(); j++) {
    const float* w = aw_.data() + j * R_;
    double s = ab_[j];
    for (int r = 0; r < R_; r++) s += (double)w[r] * e[r];
    raw[j] = (float)s;
  }
  for (int j = 0; j < 2 * D; j++) {
    double s = fb_[j];
    for (int r = 0; r < R_; r++) s += (double)fw_[(size_t)j * R_ + r] * e[r];
    fin[j] = (float)s;
  }
  fold_mods(raw, fin, m);
}

void H3DiT::compute_mods_full(const std::vector<float>& ts) {
  Timer tm;
  const SafeTensors& st = *st_;
  const std::string& P = P_prefix_;
  const int nt = (int)ts.size();
  // time embedder (fp32): sinusoid cos | sin of t in [0, 1], 10000^(-i/128); proj_in, SiLU, proj_out; then SiLU
  auto w1 = st.to_f32(P + "time_embedder.proj_in.weight"), b1 = st.to_f32(P + "time_embedder.proj_in.bias");
  auto w2 = st.to_f32(P + "time_embedder.proj_out.weight"), b2 = st.to_f32(P + "time_embedder.proj_out.bias");
  const int Fq = 256, Hh = (int)b1.size(), E = (int)b2.size();
  std::vector<uint16_t> xin((size_t)nt * E);
  for (int i = 0; i < nt; i++) {
    std::vector<float> emb(Fq), h(Hh);
    for (int k = 0; k < Fq / 2; k++) {
      const float fr = std::exp(-std::log(10000.f) * (float)k / (float)(Fq / 2));
      const float a = ts[i] * fr;
      emb[k] = std::cos(a);
      emb[Fq / 2 + k] = std::sin(a);
    }
    for (int j = 0; j < Hh; j++) {
      double s = b1[j];
      for (int k = 0; k < Fq; k++) s += (double)w1[(size_t)j * Fq + k] * emb[k];
      const float v = (float)s;
      h[j] = v / (1.f + std::exp(-v));
    }
    for (int j = 0; j < E; j++) {
      double s = b2[j];
      for (int k = 0; k < Hh; k++) s += (double)w2[(size_t)j * Hh + k] * h[k];
      const float v = (float)s;
      xin[(size_t)i * E + j] = f2bf(v / (1.f + std::exp(-v)));  // SiLU in fp32, cast to the bf16 projection
    }
  }
  DBuf dx = upload(xin);
  std::vector<std::vector<float>> raw(nt, std::vector<float>((size_t)L_ * ADA)), fin(nt, std::vector<float>(2 * D));
  auto run = [&](const std::string& name, int N, std::vector<std::vector<float>>& dst, size_t off) {
    Linear a = load_linear(st, name, WConv{WT::BF16});
    if (a.N != N || a.K != E) FAIL("%s: unexpected AdaLN shape", name.c_str());
    DBuf o((size_t)nt * N * 4);
    kern::GemmOut go;
    go.out = o.get(); go.ldo = N; go.mode = kern::OutMode::StoreF32;
    small_fwd(a, dx.as<bf16_t>(), E, nt, go);
    auto h = download<float>(o.get(), (size_t)nt * N);
    for (int i = 0; i < nt; i++) std::copy(h.begin() + (size_t)i * N, h.begin() + (size_t)(i + 1) * N, dst[i].begin() + off);
  };
  for (int l = 0; l < L_; l++) run(P + strf("blocks.%d.adaln_proj.linear", l), ADA, raw, (size_t)l * ADA);
  run(P + "final_layer.adaln_proj.linear", 2 * D, fin, 0);
  for (int i = 0; i < nt; i++) fold_mods(raw[i], fin[i], mods_[ts[i]]);
  LOGI("H3 DiT: AdaLN of %d timestep(s) precomputed from the full projections in %.0f ms", nt, tm.ms());
}

void H3DiT::ensure_mods(const std::vector<float>& ts) {
  std::vector<float> miss;
  for (float t : ts)
    if (!mods_.count(t) && std::find(miss.begin(), miss.end(), t) == miss.end()) miss.push_back(t);
  if (miss.empty()) return;
  if (curve_) {
    if (mods_.size() + miss.size() > 24) {  // keep the cache small (19 MB per timestep)
      const std::set<float> keep(ts.begin(), ts.end());
      for (auto it = mods_.begin(); it != mods_.end();) it = keep.count(it->first) ? std::next(it) : mods_.erase(it);
    }
    for (float t : miss) compute_mods_curve(t, mods_[t]);
  } else {
    LOGW("H3 DiT: %zu timestep(s) outside the precomputed AdaLN table, reading the full projections", miss.size());
    compute_mods_full(miss);
  }
}

// ---------------- text ----------------
void H3DiT::load_tblock(int i, TBlock& B) {
  const SafeTensors& st = *st_;
  const std::string b = P_prefix_ + strf("token_refiner.blocks.%d.", i);
  const WConv keep{WT::BF16};
  RowPlace qkv_place;
  if (official_) {  // interleaved per head -> stacked (no RoPE in the refiner: head dims stay)
    std::vector<int> idx(3 * INNER);
    for (int r = 0; r < 3 * INNER; r++) idx[r] = ((r % INNER) / HD) * 3 * HD + (r / INNER) * HD + r % HD;
    qkv_place = place_gather(idx);
  }
  B.qkv = load_linear_placed(st, {b + "attn.qkv_proj"}, keep, false, qkv_place);
  B.out = load_linear(st, b + "attn.out_proj", keep, false);
  B.gate_up = load_linear_swiglu_fused(st, b + "mlp.fc1", keep);
  B.down = load_linear(st, b + "mlp.fc2", keep, false);
  B.n1 = load_vec_f32(st, b + "norm1.weight");
  B.n2 = load_vec_f32(st, b + "norm2.weight");
  B.qn = load_vec_f32(st, b + "attn.q_norm.weight");
  B.kn = load_vec_f32(st, b + "attn.k_norm.weight");
}

void H3DiT::refine(DBuf& t, int L) {
  QAct qa;
  const int lpad = (L + 63) / 64 * 64;
  DBuf qkv((size_t)L * 3 * INNER * 2), q((size_t)L * INNER * 2), k((size_t)L * INNER * 2), vr((size_t)L * INNER * 2),
      vt((size_t)INNER * lpad * 2), o((size_t)L * INNER * 2), h((size_t)L * F_ * 2);
  vt.zero();
  for (int i = 0; st_->has(P_prefix_ + strf("token_refiner.blocks.%d.norm1.weight", i)); i++) {
    TBlock B;
    load_tblock(i, B);
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n1.as<float>(), EPS, B.qkv, WT::BF16);
    kern::GemmOut go;
    go.out = qkv.get(); go.ldo = 3 * INNER; go.mode = kern::OutMode::StoreBF16;
    linear(B.qkv, qa, go);
    kern::QKVArgs qk;
    qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * INNER; qk.M = L; qk.Hq = H; qk.Hk = H; qk.D = HD;
    qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = EPS; qk.cs = nullptr; qk.rope_half = 1;
    qk.q = q.as<bf16_t>(); qk.ldq = INNER; qk.k = k.as<bf16_t>(); qk.ldk = INNER; qk.v = vr.as<bf16_t>(); qk.ldv = INNER;
    kern::qkv_norm_rope(qk, st_main());
    kern::transpose_bf16(vr.as<bf16_t>(), L, INNER, INNER, vt.as<bf16_t>(), lpad, st_main());
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = INNER; at.q_hs = HD;
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = INNER; at.a_hs = HD; at.lenA = L;
    at.a_vhs = (int64_t)HD * lpad; at.a_vds = lpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = INNER; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    at.v_trans = true;
    at.o = o.as<bf16_t>(); at.o_ts = INNER; at.o_hs = HD;
    at.Mq = L; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    rt::attention(at, st_main());
    quant_act(qa, o.get(), INNER, L, INNER, kern::Pro::BF16, nullptr, 0.f, B.out, WT::BF16);
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear(B.out, qa, go);
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), EPS, B.gate_up, WT::BF16);
    linear_glu(B.gate_up, qa, h.get(), F_, false, kern::Glu::Silu);
    quant_act(qa, h.get(), F_, L, F_, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16);
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    linear(B.down, qa, go);
    sync();
  }
}

void H3DiT::prepare_text(const float* txt, int L, DBuf& out) {
  if (!loaded_) FAIL("H3 DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  if (!cond_proj.w) cond_proj = load_linear(*st_, P_prefix_ + "condition_proj", WConv{WT::BF16});
  if (cond_proj.K != TXT) FAIL("H3 condition_proj expects %d inputs", cond_proj.K);
  DBuf tb((size_t)L * TXT * 2);
  kern::f32_to_bf16(txt, tb.as<bf16_t>(), (int64_t)L * TXT, st_main());
  out = DBuf((size_t)L * D * 4, false);
  kern::GemmOut o;
  o.out = out.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(cond_proj, tb.as<bf16_t>(), TXT, L, o);
  refine(out, L);
  DBuf fw = load_vec_f32(*st_, P_prefix_ + "token_refiner.final_norm.weight");
  kern::rmsnorm_ab_f32(out.as<float>(), D, L, D, fw.as<float>(), nullptr, EPS, out.as<float>(), D, st_main());
  sync();
}

// ---------------- blocks ----------------
void H3DiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, int l0, int l1) {
  if (l1 < 0) l1 = L_;
  QAct qa;
  const int F = F_;
  const int64_t hld = act_ld(blocks[0].down, WT::BF16);
  const int mpad = (M + 63) / 64 * 64;
  const bool a8 = attn8_;
  const int FCH = std::min(M, 8192);
  DBuf q((size_t)M * INNER * 2), o((size_t)M * INNER * 2), h((size_t)FCH * hld * 2);
  DBuf kt((size_t)M * INNER * (a8 ? 1 : 2)), vt((size_t)INNER * mpad * 2), sq, skt;
  if (a8) { sq = DBuf((size_t)M * H * 4); skt = DBuf((size_t)M * H * 4); }
  vt.zero();
  auto mp = [&](const Seg& s, int l, int k) { return s.m->blk.as<float>() + (((size_t)l * 3 + s.tag) * 6 + k) * D; };
  // KORAT_H3_A16="a-b,c": blocks kept on bf16 activations when the requested activation type is 8-bit
  static const std::vector<bool> a16 = [this] {
    std::vector<bool> v(L_, false);
    if (const char* e = getenv("KORAT_H3_A16")) {
      std::string s = e;
      size_t i = 0;
      while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        const size_t d = tok.find('-');
        const int a = atoi(tok.c_str()), b = d == std::string::npos ? a : atoi(tok.c_str() + d + 1);
        for (int k = std::max(0, a); k <= std::min(L_ - 1, b); k++) v[k] = true;
        i = j + 1;
      }
    }
    return v;
  }();
  const WT act_main = act_;
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    const WT act_ = (a16[l] && kern::dt_quantized(act_main)) ? WT::BF16 : act_main;  // shadows the member
    // fp16 activations stop at the FFN output: the SwiGLU hidden state of MiniMax-H3-Image reaches the fp16 limit
    // (2048^2: block 39 saturates at 65504, blocks 36 / 43-49 near 30000), while the qkv / out / fc1 inputs stay
    // below ~430 (rotated). fc2 therefore runs on bf16 activations.
    const WT act_dn = act_ == WT::F16 ? WT::BF16 : act_;
    g_prof.begin("n1");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, mp(s, l, 0), mp(s, l, 1), EPS, B.qkv, act_);
    g_prof.end();
    kern::QKVEpi qe;
    qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = EPS; qe.cs = cs;
    if (a8) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = kt.as<int8_t>(); qe.sk = skt.as<float>(); }
    else { qe.q = q.as<bf16_t>(); qe.k = kt.as<bf16_t>(); }
    qe.ldq = INNER; qe.ldk = INNER;
    qe.vt = vt.as<bf16_t>(); qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
    g_prof.begin("qkv");
    linear_qkv(B.qkv, qa, qe);
    g_prof.end();
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = INNER; at.q_hs = HD;
    at.v_trans = true;
    at.ka = kt.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = INNER; at.a_hs = HD; at.lenA = M;
    at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = INNER; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    if (a8) {
      at.qk8 = true; at.q8 = q.as<int8_t>(); at.sq = sq.as<float>(); at.kv_heads = H;
      at.ka8 = kt.as<int8_t>(); at.ska = skt.as<float>(); at.kb8 = at.ka8; at.skb = at.ska;
    }
    at.o = o.as<bf16_t>(); at.o_ts = INNER; at.o_hs = HD;
    at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    g_prof.begin("attn");
    rt::attention(at, st_main());
    g_prof.end();
    g_prof.begin("oq");
    quant_act(qa, o.get(), INNER, M, INNER, kern::Pro::BF16, nullptr, 0.f, B.out, act_);
    g_prof.end();
    kern::GemmOut go;
    g_prof.begin("out");
    for (auto& s : segs) {
      go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
      go.gate = mp(s, l, 2);
      linear_rows(B.out, qa, s.r0, s.n, go);
    }
    g_prof.end();
    // FFN in row chunks: the [rows, 14336] hidden state of a 38k-row video sequence would take > 1 GB
    const bool h16 = act_for(B.down.wt, act_dn) == WT::F16;
    for (int c0 = 0; c0 < M; c0 += FCH) {
      const int cn = std::min(FCH, M - c0);
      g_prof.begin("n2");
      for (auto& s : segs) {
        const int a = std::max(s.r0, c0), b = std::min(s.r0 + s.n, c0 + cn);
        if (a < b)
          quant_act_seg(qa, x.as<float>() + (size_t)c0 * D, D, cn, D, a - c0, b - a, kern::Pro::RMSNormAB, mp(s, l, 3), mp(s, l, 4),
                        EPS, B.gate_up, act_);
      }
      g_prof.end();
      g_prof.begin("fc1");
      linear_glu(B.gate_up, qa, h.get(), hld, h16, kern::Glu::Silu);
      g_prof.end();
      g_prof.begin("hq");
      quant_act(qa, h.get(), hld, cn, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_dn);
      g_prof.end();
      g_prof.begin("fc2");
      for (auto& s : segs) {
        const int a = std::max(s.r0, c0), b = std::min(s.r0 + s.n, c0 + cn);
        if (a >= b) continue;
        go.out = x.as<float>() + (size_t)a * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        go.gate = mp(s, l, 5);
        linear_rows(B.down, qa, a - c0, b - a, go);
      }
      g_prof.end();
    }
    release(l);
    static const char* dd = getenv("KORAT_DUMP_DIR");
    if (dd && (l < 2 || l % 10 == 9 || l == L_ - 1)) {
      auto hx = download<float>(x.get(), (size_t)M * D);
      FILE* fp = fopen(strf("%s/h3_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void H3DiT::forward(const H3Packed& p, int head, float* v_video, float* v_audio) {
  if (!loaded_) FAIL("H3 DiT not loaded");
  if (head < 0 || head >= P_) FAIL("H3 DiT: output head %d of %d", head, P_);
  int M = p.L;
  std::vector<float> ts = {p.t_text};
  for (auto& s : p.segs) {
    if (s.kind == 1 && !ain_w) FAIL("this H3 checkpoint has no audio stream");
    M += s.n;
    ts.push_back(s.t);
  }
  ensure_mods(ts);
  DBuf x((size_t)M * D * 4);
  if (p.L > 0) HIP_CHECK(hipMemcpyAsync(x.get(), p.txt, (size_t)p.L * D * 4, hipMemcpyDeviceToDevice, st_main()));
  std::vector<Seg> segs;
  {  // text rows: one segment per run of equal tags
    const ModT* m = &mods_.at(p.t_text);
    int r0 = 0;
    for (int i = 1; i <= p.L; i++) {
      const int tg0 = p.txt_tags.empty() ? 1 : p.txt_tags[r0];
      if (i == p.L || (p.txt_tags.empty() ? 1 : p.txt_tags[i]) != tg0) {
        segs.push_back({r0, i - r0, tg0, m});
        r0 = i;
      }
    }
  }
  int row = p.L;
  for (auto& s : p.segs) {
    const bool au = s.kind == 1;
    kern::gemm_f32(s.rows, au ? AIN : VIN, (au ? ain_w : vin_w).as<float>(), au ? AIN : VIN, (au ? ain_b : vin_b).as<float>(),
                   x.as<float>() + (size_t)row * D, D, s.n, D, au ? AIN : VIN, false, st_main());
    segs.push_back({row, s.n, au ? 2 : 0, &mods_.at(s.t)});
    row += s.n;
  }
  if (p.cache && p.cache->enabled()) {
    // decision rows: the target image / video latents (else the first target segment)
    int t0 = p.L, T = 0, r = p.L;
    for (auto& s : p.segs) {
      if (s.target && (T == 0 || s.kind == 0)) { t0 = r; T = s.n; if (s.kind == 0) break; }
      r += s.n;
    }
    std::vector<CacheRows> cr = {{p.cache, 0, 0, M, t0, T}};
    run_cached(x, D, L_, cr, [&](int l0, int l1, const std::vector<int>*) { run_blocks(x, M, segs, p.cs, l0, l1); });
  } else {
    run_blocks(x, M, segs, p.cs);
  }
  g_prof.report(strf("H3 forward M=%d", M).c_str());
  // modulated final norm + fp32 head of the target rows
  row = p.L;
  size_t ov = 0, oa = 0;
  for (auto& s : p.segs) {
    if (s.target) {
      const bool au = s.kind == 1;
      const ModT& m = mods_.at(s.t);
      DBuf y((size_t)s.n * D * 4);
      kern::rmsnorm_ab_f32(x.as<float>() + (size_t)row * D, D, s.n, D, m.fin.as<float>(), m.fin.as<float>() + D, EPS,
                           y.as<float>(), D, st_main());
      const int N = au ? AIN : VIN;
      const DBuf& hw = au ? ahead_w : vhead_w;
      const DBuf& hb = au ? ahead_b : vhead_b;
      float* out = au ? v_audio + oa : v_video + ov;
      kern::gemm_f32(y.as<float>(), D, hw.as<float>() + (size_t)head * N * D, D, hb.as<float>() + (size_t)head * N, out, N,
                     s.n, N, D, false, st_main());
      (au ? oa : ov) += (size_t)s.n * N;
    }
    row += s.n;
  }
}

}  // namespace korat
