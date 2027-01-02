#include "models/image_dit.h"
#include "arch/ernie.h"
#include "runtime/datapath/shape.h"
#include "runtime/ops.h"
#include "runtime/sched/gemm.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace korat {

std::string key_prefix(const SafeTensors& st, const std::string& key) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "model."})
    if (st.has(p + key)) return p;
  return "?";
}

std::vector<float> time_sinusoid(double t, int dim, bool cos_first, double max_period) {
  const int half = dim / 2;
  std::vector<float> e(dim);
  const float lg = (float)-log(max_period);
  for (int i = 0; i < half; i++) {
    const float g = (float)t * expf(lg * (float)i / (float)half);
    e[cos_first ? i : half + i] = cosf(g);
    e[cos_first ? half + i : i] = sinf(g);
  }
  return e;
}

RopeAxes::RopeAxes(std::vector<int> d, double th) : dims(std::move(d)), theta(th) {
  for (size_t a = 0; a < dims.size(); a++)
    for (int i = 0; i < dims[a] / 2; i++) {
      om.push_back(1.0 / pow(theta, (double)(2 * i) / dims[a]));
      axis.push_back((int)a);
    }
}
void RopeAxes::row(const double* pos, float* cs) const {
  constexpr int P = ImageDiT::HD / 2;
  for (int p = 0; p < P; p++) {
    const double a = p < (int)om.size() ? pos[axis[p]] * om[p] : 0.0;
    cs[2 * p] = (float)cos(a);
    cs[2 * p + 1] = (float)sin(a);
  }
}

// ---------------- the model ----------------
void ImageDiT::unload() {
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
  lora_.unload();
}
int ImageDiT::streamed_blocks() const {
  int n = 0;
  for (auto* s : const_cast<ImageDiT*>(this)->stacks()) n += s->n_streamed();
  return n;
}
std::string ImageDiT::mode_desc() const {
  if (!loaded_) return "";
  return strf("W %s / A %s / attn %s, %d of %d blocks streamed", kern::dt_name(weight_type()), act_.ran(weight_type()).c_str(),
              attn8_ ? "int8" : "bf16", streamed_blocks(), layers());
}

// ---------------- small things ----------------
void ImageDiT::small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  if (!lin.lora_active()) {
    linear_any(lin, x, ldx, M, o);
    return;
  }
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, true);
  DBuf s;
  const GemmExtra ex = lora_extra(lin, qa.xbp, qa.ldb, M, s);
  linear_rows(lin, qa, 0, M, o, ex);
}
void ImageDiT::embed(const Linear& lin, const float* x, int n, float* out) {
  DBuf b((size_t)n * lin.K * 2);
  kern::f32_to_bf16(x, b.as<bf16_t>(), (int64_t)n * lin.K, st_main());
  kern::GemmOut o;
  o.out = out; o.ldo = lin.N; o.mode = kern::OutMode::StoreF32;
  small_fwd(lin, b.as<bf16_t>(), lin.K, n, o);
}
void ImageDiT::negate(Linear& lin) {
  if (lin.wt == WT::GG) lin = as_16bit(lin);
  // (number by number, so however the rows lie)
  if (lin.wt == WT::BF16 || lin.wt == WT::F16) {
    std::vector<uint16_t> w = download<uint16_t>(lin.w.get(), lin.w.size() / 2);
    for (uint16_t& v : w) v ^= 0x8000;
    h2d(lin.w.get(), w.data(), w.size() * 2);
  } else if (lin.wt == WT::FP8 || lin.wt == WT::I8) {  // (one-file checkpoints have the small layers in 8 bits too)
    std::vector<uint8_t> w = download<uint8_t>(lin.w.get(), lin.w.size());
    for (uint8_t& v : w) {
      if (lin.wt == WT::I8 && v == 0x80) FAIL("negate: a code of -128");
      v = lin.wt == WT::FP8 ? v ^ 0x80 : (uint8_t)-(int8_t)v;
    }
    h2d(lin.w.get(), w.data(), w.size());
  } else {
    FAIL("negate: a %s linear", kern::dt_name(lin.wt));
  }
  if (!lin.bias) return;
  std::vector<float> b = download<float>(lin.bias.get(), lin.bias.size() / 4);
  for (float& v : b) v = -v;
  h2d(lin.bias.get(), b.data(), b.size() * 4);
}
void ImageDiT::as_frags(Linear& lin) {
  const size_t rb = (size_t)lin.K * 2;
  if (lin.wt != WT::BF16 || lin.wl != kern::Layout::Rows || lin.ldw || !lin.w || rb % 128 || !sched::gemm_use_asm()) return;
  DBuf f((size_t)kern::lay_bytes(kern::Layout::Frag, lin.N, (int64_t)rb), false);
  datapath::shape_device(f.get(), kern::Layout::Frag, lin.w.get(), lin.N, rb, nullptr, st_main());
  sync();
  lin.w = std::move(f);
  lin.wl = kern::Layout::Frag;
}
void ImageDiT::copy_rows(void* dst, const void* src, size_t bytes) {
  if (bytes) HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, st_main()));
}
bool ImageDiT::dumps() {
  static const bool on = getenv("KORAT_DUMP_DIR") && !(getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0"));
  return on;
}
void ImageDiT::dump(const std::string& name, const void* x, size_t n) const {
  if (!dumps()) return;
  const std::vector<float> h = download<float>(x, n);
  const std::string p = strf("%s/%s_%s.f32", getenv("KORAT_DUMP_DIR"), family(), name.c_str());
  FILE* fp = fopen(p.c_str(), "wb");
  if (!fp) FAIL("cannot write %s", p.c_str());
  fwrite(h.data(), 4, n, fp);
  fclose(fp);
}

// ---------------- attention ----------------
void ImageDiT::attend(Work& w, int M, const Heads& hd, const std::vector<QkvRows>& qs, const float* cs, const DBuf& o, int64_t ldo,
                      kern::Layout fo, Gap gap) {
  const int H = hd.H(), HK = hd.HK(), DQ = H * HD, DK = HK * HD, mpad = (M + 63) / 64 * 64;
  Work::fit(w.q, (size_t)M * DQ * (attn8_ ? 1 : 2));
  if (attn8_) Work::fit(w.sq, (size_t)M * H * 4);
  kern::AttnArgs at;
  at.q = w.q.as<bf16_t>(); at.q_ts = DQ; at.q_hs = HD;
  at.v_trans = true;
  at.a_ts = DK; at.a_hs = HD; at.lenA = gap.to ? gap.at : M; at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
  at.b_ts = DK; at.b_hs = HD; at.lenB = gap.to ? M - gap.to : 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  if (attn8_) { at.qk8 = true; at.q8 = w.q.as<int8_t>(); at.sq = w.sq.as<float>(); at.kv_heads = HK; }
  attn_out(at, o, ldo, HD, 0, fo);
  at.Mq = M; at.heads = H; at.heads_per_kv = H / HK; at.d = HD; at.scale = 1.f / sqrtf((float)hd.width);
  const std::vector<RowRun> calls{{0, M, false}};
  bool split = false;
  if (hd.two_angles) {  // (only the hand-written projection has them: whether it takes every one, with ring tiles or without)
    kern::QKVEpi t;
    float* const some = w.q.as<float>();
    t.H = H; t.Hk = HK == H ? 0 : HK; t.qw = t.kw = some; t.eps = hd.eps; t.cs = cs; t.rope_il = 4; t.ldq = DQ; t.ldk = DK; t.vt_hs = at.a_vhs; t.vt_ds = mpad;
    if (attn8_) t.q8 = t.k8 = (int8_t*)some, t.sq = t.sk = some;
    else t.q = t.k = (bf16_t*)some;
    t.vt = (bf16_t*)some;
    for (auto& r : qs) split = split || r.r0 || r.n != M || !qkv_asm_takes(*r.lin, *r.qa, t, r.ex ? *r.ex : GemmExtra{});
  }
  if (split) return attend_split(w, M, hd, qs, cs, at, gap);
  if (w.words && gap.to) FAIL("words with weights and a gap between the keys");
  bool ok = true;  // (an odd number of heads without the assembly projection: k and v in their plain form, linear_qkv_rows)
  for (auto& r : qs) ok = ok && !((H % 2 || HK % 2) && (r.lin->wl != kern::Layout::Frag || !sched::gemm_use_asm()));
  for (auto& r : qs) ok = ok && r.r0 % 8 == 0 && qkv_gemm_fuses(*r.lin, *r.qa, r.n, r.ex ? *r.ex : GemmExtra{});
  RingTiles tiles;
  if (gap.to) {
    if (gap.to % 64) FAIL("attention: a gap up to row %d", gap.to);
    kern::AttnArgs whole = at;
    whole.lenA = M; whole.lenB = 0;
    tiles.plan(whole, calls, ok);
  } else {
    tiles.plan(at, calls, ok);
  }
  kern::QKVEpi qe;
  qe.H = H; qe.Hk = HK == H ? 0 : HK; qe.eps = hd.eps * (float)hd.width / HD; qe.cs = cs; qe.rope_il = hd.two_angles ? 4 : 1;
  if (attn8_) { qe.q8 = w.q.as<int8_t>(); qe.sq = w.sq.as<float>(); }
  else qe.q = w.q.as<bf16_t>();
  qe.ldq = DQ; qe.ldk = DK; qe.vt_hs = at.a_vhs; qe.vt_ds = mpad;
  if (tiles.ring < 0) {
    Work::fit(w.kt, (size_t)M * DK * (attn8_ ? 1 : 2));
    Work::fit(w.vt, (size_t)DK * mpad * 2);
    w.vt.zero();
    at.ka = w.kt.as<bf16_t>(); at.va = w.vt.as<bf16_t>(); at.kb = at.ka + (size_t)gap.to * DK; at.vb = at.va + gap.to;
    qe.vt = w.vt.as<bf16_t>();
    if (attn8_) {
      Work::fit(w.sk, (size_t)M * HK * 4);
      at.ka8 = w.kt.as<int8_t>(); at.ska = w.sk.as<float>(); at.kb8 = at.ka8 + (size_t)gap.to * DK; at.skb = at.ska + (size_t)gap.to * HK;
      qe.k8 = w.kt.as<int8_t>(); qe.sk = w.sk.as<float>();
    } else {
      qe.k = w.kt.as<bf16_t>();
    }
  }
  tiles.route(qe, calls);
  bool lora = false;
  for (auto& r : qs) lora = lora || (r.ex && *r.ex);
  if (lora) {
    for (auto& r : qs) {
      kern::QKVEpi e = qe;
      e.qw = r.qn->as<float>(); e.kw = r.kn->as<float>();
      linear_qkv_rows(*r.lin, *r.qa, r.r0, r.n, e, r.ex ? *r.ex : GemmExtra{});
    }
  } else {
    std::vector<RowSet> sets;
    for (auto& r : qs) sets.push_back({r.lin, r.qa, r.r0, r.n, nullptr, r.qn->as<float>(), r.kn->as<float>()});
    linear_qkv_sets(std::move(sets), qe);
  }
  if (gap.to && tiles.ring >= 0) {
    const int64_t hs = kern::ring128_hs(M, attn8_);
    kern::attention_ring2(at, {tiles.tiles, hs}, {tiles.tiles + (size_t)(gap.to / kern::ring128_bk(attn8_)) * kern::ring128_tbt(attn8_), hs}, tiles.ring, st_main());
    return;
  }
  if (w.words) {
    bool turned = false;
    return attend_weighed(*w.words, tiles, at, 0, turned, [&](kern::AttnArgs& a, int r) { attn_out(a, o, ldo, HD, r, fo); }, w.vt.as<bf16_t>());
  }
  tiles.attend(at, 0);
}

void ImageDiT::attend_split(Work& w, int M, const Heads& hd, const std::vector<QkvRows>& qs, const float* cs, kern::AttnArgs at, Gap gap) {
  const int H = hd.H(), HK = hd.HK(), DQ = H * HD, DK = HK * HD, N = DQ + 2 * DK, mpad = (M + 63) / 64 * 64;
  DBuf p((size_t)M * N * 2), v((size_t)M * DK * 2);
  Work::fit(w.kt, (size_t)M * DK * (attn8_ ? 1 : 2));
  Work::fit(w.vt, (size_t)DK * mpad * 2);
  if (attn8_) Work::fit(w.sk, (size_t)M * HK * 4);
  w.vt.zero();
  for (auto& r : qs) {
    const size_t o = (size_t)r.r0;
    kern::GemmOut go;
    go.out = p.as<bf16_t>() + o * N; go.ldo = N; go.mode = kern::OutMode::StoreBF16;
    linear_rows(*r.lin, *r.qa, r.r0, r.n, go, r.ex ? *r.ex : GemmExtra{}, !(r.ex && *r.ex));
    kern::QKVArgs k;
    k.qkv = p.as<bf16_t>() + o * N; k.ld = N; k.M = r.n; k.Hq = H; k.Hk = HK; k.D = HD;
    k.qw = r.qn->as<float>(); k.kw = r.kn->as<float>(); k.eps = hd.eps * (float)hd.width / HD; k.cs = cs + o * HD; k.rope_half = 0;
    k.ldq = DQ; k.ldk = DK; k.v = v.as<bf16_t>() + o * DK; k.ldv = DK;
    if (attn8_) {
      k.q8 = w.q.as<int8_t>() + o * DQ; k.sq = w.sq.as<float>() + o * H; k.k8 = w.kt.as<int8_t>() + o * DK; k.sk = w.sk.as<float>() + o * HK;
    } else {
      k.q = w.q.as<bf16_t>() + o * DQ; k.k = w.kt.as<bf16_t>() + o * DK;
    }
    if (hd.two_angles) kern::two_angles(k, st_main());
    else kern::qkv_norm_rope(k, st_main());
  }
  kern::transpose_bf16(v.as<bf16_t>(), M, DK, DK, w.vt.as<bf16_t>(), mpad, st_main());
  at.ka = w.kt.as<bf16_t>(); at.va = w.vt.as<bf16_t>(); at.kb = at.ka + (size_t)gap.to * DK; at.vb = at.va + gap.to;
  if (attn8_) { at.ka8 = w.kt.as<int8_t>(); at.ska = w.sk.as<float>(); at.kb8 = at.ka8 + (size_t)gap.to * DK; at.skb = at.ska + (size_t)gap.to * HK; }
  RingTiles().attend(at, 0);
}

// ---------------- LoRA ----------------
std::unique_ptr<LoraRun> ImageDiT::uniform_run(const std::vector<float>& st, int rows) {
  if (st.empty() || rows <= 0) return nullptr;
  auto r = std::make_unique<LoraRun>();
  r->add(0, rows, st);
  r->upload_all();
  return r;
}
std::string ImageDiT::lora_module(std::string k) const { return k; }
LoraNames ImageDiT::lora_names() const {
  return {[this](const SafeTensors&) { return [this](std::string k) { return lora_module(std::move(k)); }; },
          [this](const SafeTensors& ckpt, const std::string& m) { return lora_at(ckpt, m); }, nullptr, true};
}
bool ImageDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, lora_names(), loras, dynamic); }

void ImageDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  if (lora_.is(loras, dynamic)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("%s: other LoRAs in its weights, reloading %s", title(), path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r, 0);
  }
  for (Linear* l : lora_linears()) l->loras.clear();
  if (const auto st = lora_.small_change(path_, lora_names(), loras, dynamic)) load_small(*st);
  mods_changed();
  Timer tm;
  LoraHooks on;
  on.place = [this](const std::string& m, LoraTarget& t) { return lora_target(m, t); };
  const LoraDone done = lora_.apply(path_, lora_names(), loras, dynamic, on);
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
}

}  // namespace korat
