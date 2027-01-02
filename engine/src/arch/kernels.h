

#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "arch/layout.h"

typedef uint16_t bf16_t;

namespace kern {

enum class Act : int { None = 0, GeluTanh = 1, GeluErf = 2, Silu = 3, Relu = 4, Relu2 = 5 };
enum class OutMode : int {
  StoreBF16 = 0,
  StoreF32 = 1,
  AddBF16 = 2,
  AddF32 = 3,
  ResidGateF32 = 4,
  ResidBF16 = 5,
  StoreF16 = 6,
  AddF16 = 7
};

struct GemmOut {
  void* out = nullptr;
  int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  const float* bias = nullptr;
  const float* gate = nullptr;
  Act act = Act::None;
  const float* post = nullptr;

  Layout ol = Layout::Rows;
  int or0 = 0;
  const float* gate1 = nullptr;
};

enum class DT : int { BF16 = 0, F16 = 1, I8 = 2, FP8 = 3, I4 = 4, NVF4 = 5, MXF4 = 6, FP8B = 7, GG = 8, NF4 = 9 };

struct LrBlocks {
  static constexpr int kMax = 4;
  int n = 0;
  int n1[kMax] = {}, c0[kMax] = {}, r[kMax] = {};
};
struct GemmA {
  const void* x; int64_t ldx; DT xt; const float* sx;
  const void* w; int64_t ldw; DT wt; const float* sw;
  int M, N, K;

  const bf16_t* lx = nullptr; const bf16_t* lw = nullptr; int lr = 0;
  const uint8_t* wsc = nullptr; int64_t ldsc = 0;
  Layout wl = Layout::Rows;

  Layout xl = Layout::Rows;
  int xr0 = 0;
  int ldlx = 0, ldlw = 0;
  LrBlocks lrb;

  int r1 = 0;
  const void* w1 = nullptr;
  const float* sw1 = nullptr;
};

constexpr int GEMM_WG_WAVES = 12;

struct EvenGroups { uint32_t rows, full, groups; int64_t busiest; };
constexpr EvenGroups even_groups(int64_t units, int rows, int wgps) {
  const int64_t cus = 2 * (wgps ? wgps : 32), rounds = (units + cus * rows - 1) / (cus * rows), g = rounds * cus, n = (units + g - 1) / g;
  const int64_t full = units - g * (n - 1), most = (n - 1) * rounds + (full + cus - 1) / cus;
  if (n == 1 || rows * rounds <= most) {
    const int64_t r = n == 1 ? 1 : rows, all = (units + r - 1) / r;
    return {(uint32_t)r, (uint32_t)all, (uint32_t)all, r * rounds};
  }
  return {(uint32_t)n, (uint32_t)full, (uint32_t)g, most};
}

struct GemmPlan {
  int cfg = 0;
  bool sb = false;
  int group = 8;

  bool as = false;

  bool direct = false;

  int nwv = 0;

  int cs = 0;

  int shape = 0;

  int pieces = 0;

  int conv = 0;

  bool free = false;
};

inline bool gemm_post_fused(const GemmA& a, const GemmOut& o) {
  return o.post && a.lr == 0 && a.M > 128 && a.N > 128 && a.K > 256;
}
void gemm(const GemmA& a, const GemmOut& o, const GemmPlan& p, hipStream_t st);

struct GemmProb {
  const void* x; const void* w; const float* sw; void* out;
  int M, t0;
  const uint8_t* wsc = nullptr;
  const int* xrow = nullptr;
  const int* orow = nullptr;
  const float* sx = nullptr;
};

int gemm_grouped_tiles(int M, int N, int cfg);
void gemm_grouped(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o,
                  const GemmPlan& p, hipStream_t st);

enum class Glu : int { Silu = 0, Situ = 1, SiluBf16 = 2, Gelu = 3, GeluErf = 4 };

void gemm_glu(const GemmA& a, void* out, int64_t ldo, bool out_f16, Glu kind, const GemmPlan& p, hipStream_t st,
              const float* bias = nullptr, Layout ol = Layout::Rows, int or0 = 0);

struct QKVEpi {
  int H = 0;
  int Hk = 0;

  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  int rope_il = 0;

  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  int8_t* q8 = nullptr; float* sq = nullptr;
  int8_t* k8 = nullptr; float* sk = nullptr;
  bf16_t* vt = nullptr; int64_t vt_hs = 0, vt_ds = 0;
  bf16_t* rest = nullptr; int64_t ld_rest = 0;

  int hd = 128;
  uint8_t* tiles = nullptr; int nt = 0;

  int ring_T = 0, ring_S = 0, ring_r0 = 0;
  int64_t ring_item = 0;
  int ring_n = 0;

  float* ss = nullptr;
  bool q_only = false;

  bool wh = false;
  const float* qw1 = nullptr; const float* kw1 = nullptr;

  const float* qb = nullptr; const float* kb = nullptr;
  bool f16 = false;
};
void gemm_qkv(const GemmA& a, const float* bias, const QKVEpi& e, const GemmPlan& p, hipStream_t st);
constexpr bool dt_fp4(DT t) { return t == DT::NVF4 || t == DT::MXF4; }
constexpr int dt_bits(DT t) {
  return t == DT::BF16 || t == DT::F16 ? 16 : (t == DT::I4 || t == DT::NF4 || dt_fp4(t) ? 4 : 8);
}
constexpr bool dt_quantized(DT t) { return t == DT::I8 || t == DT::FP8 || t == DT::I4 || t == DT::NF4 || dt_fp4(t); }
constexpr int dt_block(DT t) { return t == DT::NVF4 ? 16 : (t == DT::MXF4 ? 32 : 0); }

bool fp4_pack_scales(DT wt, const uint8_t* sc, int N, int K, int64_t lds, uint8_t* out, float* sw);
const char* dt_name(DT t);

struct ConvParams {
  const bf16_t* in; int H, W, Cin;
  const bf16_t* w;
  const bf16_t* wf = nullptr;

  const uint16_t* wz = nullptr;
  int Cout;
  int kh, kw, stride, pad_t, pad_l;
  int upsample;
  int Ho, Wo;
  const float* bias;
  const bf16_t* resid;
  bf16_t* out;

  int frames = 1;
  const bf16_t* more[2] = {};

  int rC = 0;
  bool rup = false;

  const float* gamma = nullptr;
  bf16_t* raw = nullptr;
  int gC = 0;

  const float* pro = nullptr;
  float* sums = nullptr;

  int fn = 0;
  float fn_p = 0.f;

  int ds = 0, crop = 0;

  bool one = false;

  bool mirror = false;
};

void conv_gemm(const ConvParams& p, const GemmPlan& pl, hipStream_t st);

constexpr bool conv_frag_cfg(int cfg) { return cfg != 5 && cfg != 6 && cfg != 8; }
void conv2d_ref(const ConvParams& p, hipStream_t st);

enum class Pro : int {
  BF16 = 0,
  F32 = 1,
  LayerNormMod = 2,
  RMSNormW = 3,
  ZCRMSNorm = 4,
  F16 = 5,
  RMSNormAB = 6,
  LayerNormAB = 7,
  ResidRMSNormW = 8

};
constexpr int RESID_K = 4608;
struct QuantArgs {
  const void* x; int64_t ldx;
  int M, K;
  Pro pro = Pro::BF16;
  const float* vec = nullptr;
  const float* vec2 = nullptr;
  float eps = 1e-6f;
  int group = 256;
  void* q = nullptr; int64_t ldq = 0;
  DT qt = DT::I8;
  float* sq = nullptr;
  bf16_t* xo = nullptr; int64_t ldxo = 0;
  bf16_t* xr = nullptr; int64_t ldxr = 0;
  bool xr_f16 = false;

  int qblk = 0;
  float* hs = nullptr;

  const float* ry = nullptr; int64_t ldry = 0; const float* rg = nullptr; float reps = 0.f;

  bool wave_rows = false;

  Layout ol = Layout::Rows;
  int or0 = 0;

  bool turn = false;

  Layout il = Layout::Rows;

  int64_t held = 0;
};
bool quant_turn_ok(const QuantArgs& a);
bool quant_place_ok(int K, int group);
void quant_rows(const QuantArgs& a, hipStream_t st);

void quant_rows(const QuantArgs* a, int n, hipStream_t st);
bool resid_quant_ok(int K);

void quant_weight_rows(const bf16_t* w, int N, int K, int group, DT qt, void* q, float* s, hipStream_t st,
                       Layout wl = Layout::Rows);

void f16_to_bf16(uint16_t* x, int64_t n, hipStream_t st);

void decode_grouped_int(const uint8_t* packed, int64_t ldp, const float* s_rel, const float* codebook, int N, int K, int gs,
                        int bits, int8_t* q, hipStream_t st);

void nf4_dequant(const uint8_t* w, int64_t ldwb, const float* absmax, int bs, int N, int K, bool f16, void* y, int64_t ldy,
                 hipStream_t st);

void gather_rows(const void* src, void* dst, const int* idx, int rows, int64_t rb, hipStream_t st);

void lora_merge(void* w, DT wt, int64_t ldw, int N, int K, const float* B, const float* A, int R, hipStream_t st,
                Layout wl = Layout::Rows);

struct AttnArgs {
  const bf16_t* q; int64_t q_ts, q_hs;
  const bf16_t* ka; const bf16_t* va; int64_t a_ts, a_hs; int lenA;
  const bf16_t* kb; const bf16_t* vb; int64_t b_ts, b_hs; int lenB;
  bf16_t* o; int64_t o_ts, o_hs;
  int Mq, heads, heads_per_kv, d;
  float scale;
  const int* kv_lo = nullptr;
  const int* kv_hi = nullptr;

  const int* kv_lo2 = nullptr;
  const int* kv_hi2 = nullptr;

  bool v_trans = false;
  int64_t a_vhs = 0, a_vds = 0, b_vhs = 0, b_vds = 0;

  bool qk8 = false;
  const int8_t* q8 = nullptr; const float* sq = nullptr;
  const int8_t* ka8 = nullptr; const float* ska = nullptr;
  const int8_t* kb8 = nullptr; const float* skb = nullptr;
  int kv_heads = 0;

  const float* kbias = nullptr;
  int kb_lo = 0, kb_hi = 1 << 30;

  Layout ol = Layout::Rows;
  int or0 = 0;
  bool f16 = false;
  bool o_f16 = false;

  const bf16_t* gate = nullptr; int64_t g_ts = 0, g_hs = 0;

  const float* q_ss = nullptr; int q_ldss = 0; float q_eps = 0;

  const bf16_t* hgate = nullptr; int hg_ts = 0;

  int rb_lo = 0, rb_hi = 0; float rbias = 0;

  const float* btab = nullptr;

  const float* rel = nullptr; int64_t rel_ld = 0; int rel0 = 0;
};

constexpr float kNoKey = -300.f;
inline std::vector<float> attn_bias_table(const std::vector<float>& b, bool q8) {
  const size_t BK = q8 ? 64 : 32, nt = (b.size() + BK - 1) / BK;
  std::vector<float> t(nt * 2 + nt * BK, 0.f);
  std::copy(b.begin(), b.end(), t.begin() + nt * 2);
  for (size_t i = 0; i < nt; i++) {
    const size_t e = std::min(b.size(), (i + 1) * BK);
    bool same = true;
    for (size_t j = i * BK; j < e; j++) same &= b[j] == b[i * BK];
    const uint32_t mixed = same ? 0u : ~0u;
    if (same) t[i * 2] = b[i * BK];
    memcpy(&t[i * 2 + 1], &mixed, 4);
  }
  return t;
}

void attention(const AttnArgs& a, int cfg, hipStream_t st);

constexpr int RING128_TWO = 0, RING128_ONE = 1, RING128_NV = 2;
constexpr int RING64_QT = 3;

constexpr int ring_plan(int variant, int nw, int var, int wgps = 0) { return variant | nw << 8 | var << 16 | (wgps > 127 ? 127 : wgps) << 24; }
constexpr int ring_plan_wgps(int p) { return p >> 24 & 0x7f; }
constexpr int ring_plan_variant(int p) { return p & 0xff; }
constexpr int ring_plan_nw(int p) { return p >> 8 & 0xff; }
constexpr int ring_plan_var(int p) { return p >> 16 & 0xff; }

constexpr int RING_FREE = 0x80;
constexpr int ring_plan_free(int p) { return p < 0 ? p : (p & ~(0xff << 16)) | RING_FREE << 16; }
constexpr bool ring_nw_ok(int nw) { return nw == 0 || nw == 1 || nw == 2 || nw == 4 || nw == 8; }
constexpr bool ring128_nw_ok(int variant, int nw) { return nw >= 0 && nw <= (variant == RING128_ONE ? 16 : 10); }

struct RingGroups { int nw, full, rest, groups, kh, pad; };
constexpr RingGroups ring128_groups(int64_t uph, int heads, int cap, int cus) {
  const int64_t units = uph * heads, round = (int64_t)cap * cus, g = (units + round - 1) / round * cus, slots = g * cap;
  if (cap > 2 && (slots - units) * 200 <= units)
    for (int k = 1; k < heads; k++) {
      const int64_t pad = (round - k * uph % round) % round, n = units + (heads - 1) / k * pad;
      if (pad > cap) continue;
      if (pad && n <= slots) return {cap, (int)g, cap, (int)((n + cap - 1) / cap), k, (int)pad};
      break;
    }
  const int64_t nw = ((units + g - 1) / g + 1) / 2 * 2;
  if (nw <= 2 || nw > cap) {
    const int64_t w = cap < 2 ? cap : nw > cap ? cap : 2, n = (units + w - 1) / w;
    return {(int)w, (int)n, (int)w, (int)n, 0, 0};
  }
  const int64_t rest = nw - 2, over = units - g * rest, full = over > 0 ? (over + 1) / 2 : 0, left = units - full * nw;
  return {(int)nw, (int)full, (int)rest, (int)(full + (left > 0 ? (left + rest - 1) / rest : 0)), 0, 0};
}
bool attention_ring_ok(const AttnArgs& a);
int attention_ring_variants(bool qk8, int d = 128);
size_t attention_ring_scratch(const AttnArgs& a);
void attention_ring(const AttnArgs& a, void* scratch, int variant, hipStream_t st, bool tile = true);
void attention_ring64(const AttnArgs& a, int plan, hipStream_t st);

bool attention_enc_ok(const AttnArgs& a);
int attention_enc_variants(int d);
void attention_enc(const AttnArgs& a, int plan, hipStream_t st);

void attention_ring_tile(const AttnArgs& a, void* scratch, bool k, bool v, hipStream_t st);

constexpr int RING256_BK = 32, RING256_TBT = 32768;
constexpr int ring256_k_off(int kr, int c8) { return ((kr / 16) * 16 + c8 / 2) * 512 + ((kr & 15) + (c8 & 1) * 16) * 16; }

constexpr int ring128_bk(bool q8) { return q8 ? 64 : 32; }
constexpr int ring128_kb(bool) { return 8192; }
constexpr int ring128_tbt(bool q8) { return q8 ? 8192 + 16384 + 256 : 16384; }
constexpr int ring128_k_off(int kr, int c8) { return ((kr >> 4) * 8 + (c8 >> 1)) * 512 + ((kr & 15) + (c8 & 1) * 16) * 16; }
constexpr int ring128_k8_off(int kr, int j) {
  return ((kr >> 4) * 4 + (j >> 2)) * 512 + ((kr & 15) + ((j >> 1) & 1) * 16) * 16 + (j & 1) * 8;
}
constexpr int ring128_v_off(int d, int kc) {
  return 8192 + ((kc >> 4) * 8 + (d >> 4)) * 512 + ((d & 15) + ((kc & 15) >> 3) * 16) * 16;
}
constexpr int ring128_s_off(int kr) { return 8192 + 16384 + kr * 4; }

struct RingKV {
  const uint8_t* t = nullptr;
  int64_t hs = 0;
};

constexpr int64_t ring128_hs(int n, bool q8) { return (int64_t)((n + ring128_bk(q8) - 1) / ring128_bk(q8)) * ring128_tbt(q8); }

void attention_ring2(const AttnArgs& a, const RingKV& ta, const RingKV& tb, int plan, hipStream_t st);

bool attention_ring_build_ok(const AttnArgs& a, int variant, int var);

void attention_ring_tile_seg(const AttnArgs& a, bool seg_b, void* out, int64_t hs, hipStream_t st);

struct QKVArgs {
  const bf16_t* qkv = nullptr; int64_t ld = 0;
  int M = 0, Hq = 0, Hk = 0, D = 0;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  int rope_half = 0;
  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  bf16_t* v = nullptr; int64_t ldv = 0;

  int8_t* q8 = nullptr; float* sq = nullptr;
  int8_t* k8 = nullptr; float* sk = nullptr;
  const float* qb = nullptr; const float* kb = nullptr;
};
void qkv_norm_rope(const QKVArgs& a, hipStream_t st);

void layernorm(const void* x, bool x_bf16, int64_t ldx, int M, int K, const float* w, const float* b, float eps,
               bf16_t* y, int64_t ldy, hipStream_t st);

struct QKNormArgs {
  const bf16_t* q_in = nullptr; int64_t ldq_in = 0, q_hs_in = 0;
  const bf16_t* k_in = nullptr; int64_t ldk_in = 0;
  int M = 0, Hq = 0, Hk = 0, D = 0, rot = 0;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;

  uint8_t* k_tiles = nullptr; int k_nt = 0;
};
void qk_norm_rope(const QKNormArgs& a, hipStream_t st);

void sigmoid_gate(bf16_t* o, int64_t ldo, const bf16_t* g, int64_t ldg, int64_t ghs, int M, int H, int D, hipStream_t st);

int active_wgps(hipStream_t st);

namespace vidu {

void norm_mod(const bf16_t* x, int64_t ldx, int M, int K, const float* w, const bf16_t* mod, float eps, bf16_t* y, int64_t ldy,
              hipStream_t st, bool wbf16 = false);

void resid_gate(bf16_t* x, int64_t ldx, const bf16_t* y, int64_t ldy, int M, int K, const bf16_t* g, float eps, hipStream_t st);

void swiglu(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st, bool il = false);

struct HeadRope {
  const bf16_t* x = nullptr; int64_t ts = 0, hs = 0;
  int M = 0, H = 0, D = 128;
  const float* nw = nullptr; float eps = 1e-6f;
  const float* cos = nullptr; const float* sin = nullptr; int64_t tab_ts = 0;
  int axes = 3, rw = 0;
  const bf16_t* scos = nullptr; const bf16_t* ssin = nullptr;
  const bf16_t* add = nullptr; int64_t add_ts = 0;
  bf16_t* y = nullptr; int64_t yts = 0, yhs = 0;
  bf16_t* raw = nullptr; int64_t rts = 0, rhs = 0;
  bool wbf16 = false;
  bool fused = false;
  bool f32norm = false;
};
void head_rope(const HeadRope& a, hipStream_t st);

void quant_smooth(const bf16_t* x, int64_t ldx, int M, const int* tok, const int* ex, const float* inv, int K, int Kp, int8_t* q,
                  float* s, hipStream_t st);
void gemm_w4a8(const int8_t* q, const float* rs, int M, const uint8_t* w, const uint8_t* gs, const float* cs, int64_t wst, int64_t gst,
               int64_t cst, int N, int Kp, const int4* tiles, int ntiles, bf16_t* out, int64_t ldo, hipStream_t st);
void gelu(const bf16_t* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st);

void route(const float* logits, const float* bias, int M, int E, int k, float* wts, int* idx, hipStream_t st);

void moe_combine(const bf16_t* v, const int* rev, const float* wts, int M, int k, int N, bf16_t* out, int64_t ldo, hipStream_t st);

void euler(float* x, const float* v, int64_t n, float dt, bool bf16_upd, hipStream_t st);
void round_bf16(float* x, int64_t n, hipStream_t st);

void ref_affine(const bf16_t* x, int64_t ldx, int M, int K, const float* mod, int64_t mod_ts, int first1, const bf16_t* res, int64_t ldr,
                bf16_t* y, int64_t ldy, hipStream_t st);

void conv_wt(const float* w, int Cout, int Cin, int kt, float* wk, hipStream_t st);
void conv_f32(const float* x, int T, int H, int W, int Cin, const float* wk, const float* bias, int Cout, int kt, float* y,
              hipStream_t st);
void group_norm_f32(const float* x, int64_t P, int C, int G, const float* w, const float* b, float eps, const float* res, bool silu,
                    float* stats, float* y, hipStream_t st);
void pixel_shuffle2(const float* x, int F, int H, int W, int C, float* y, hipStream_t st);
void bilinear2_add(const float* x, int F, int H, int W, int C, float* y, hipStream_t st);

void copy_heads(const bf16_t* s, int64_t sts, int64_t shs, int M, int H, int D, bf16_t* d, int64_t dts, int64_t dhs, hipStream_t st);

struct Conv1d {
  const float* x = nullptr;
  int64_t L = 0, ldx = 0;
  int Cin = 0;
  const float* w = nullptr;
  const float* b = nullptr;
  int Cout = 0, groups = 1, kw = 1, stride = 1, pad = 0, dil = 1;
  int64_t Lout = 0, ldy = 0;
  int round_bf16 = 0, add = 0;
  float* y = nullptr;
};
void conv1d(const Conv1d& a, hipStream_t st);
void snake(const float* x, int64_t L, int C, const float* alpha, float* y, hipStream_t st);

void chan_norm(const float* x, int64_t L, int C, const float* w, const float* b, float eps, bool gelu, float* y, hipStream_t st);
void gelu_f32(float* x, int64_t n, hipStream_t st);

void rope_hf(bf16_t* x, int64_t ts, int M, int H, int D, const bf16_t* cos, const bf16_t* sin, hipStream_t st);

void gelu_tanh_mul(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st);

void ref_mix(float* x, const float* nz, int64_t n, hipStream_t st);
void ref_step(float* x, const float* v, int64_t n, hipStream_t st);
}

struct DeltaArgs {
  const bf16_t* mixed = nullptr; int64_t ldm = 0;
  const bf16_t* ab = nullptr; int64_t ldab = 0;
  const bf16_t* z = nullptr; int64_t ldz = 0;
  const float* conv_w = nullptr;
  float* conv_state = nullptr;
  const float* A_log = nullptr; const float* dt_bias = nullptr;
  const float* A = nullptr;

  bool v_tiled = false;
  const float* norm_w = nullptr;
  float* state = nullptr;
  float* q = nullptr; float* k = nullptr; float* v = nullptr;
  float* qk = nullptr;
  float* gates = nullptr;
  float* o = nullptr;

  float* pre = nullptr;
  float* ring = nullptr;
  bf16_t* out = nullptr; int64_t ldo = 0;

  Layout ol = Layout::Rows;
  int or0 = 0;
  int M = 0, nk = 0, nv = 0, dk = 0, dv = 0;
  float eps = 1e-6f;
  bool gate_sigmoid = false;
  bool chunked = false;
  bool fp16 = false;
  bool free = false;
};
void delta_rule(const DeltaArgs& a, hipStream_t st);

bool delta_chunka_ok(const DeltaArgs& a);
void delta_chunka(const DeltaArgs& f, hipStream_t st);

bool delta_pre_ok(const DeltaArgs& a);
bool delta_pre_shape_ok(const DeltaArgs& a);
void delta_pre(const DeltaArgs& a, hipStream_t st);
void delta_post(const DeltaArgs& a, hipStream_t st);
inline int64_t delta_rows(int64_t M) { return (M + 15) / 16 * 16; }
constexpr int kDeltaPreF = 576;
inline size_t delta_pre_bytes(int64_t M, int nv) { return (size_t)(delta_rows(M) / 16) * nv * kDeltaPreF * 4; }

bool delta_fused(const DeltaArgs& a);
void delta_loop(const DeltaArgs& f, hipStream_t st);
inline size_t delta_ring_bytes(int nv) { return (size_t)nv << 17; }

bool delta_free_ok(const DeltaArgs& a);
void delta_free(const DeltaArgs& a, hipStream_t st);
inline size_t delta_met_bytes(int nk) { return (size_t)nk * 8; }

void glu_split(const bf16_t* hid, int64_t ldh, const bf16_t* gate, int64_t ldg, bf16_t* y, int64_t ldy, int M, int F, Glu kind,
               hipStream_t st);

void group_norm(const bf16_t* x, int64_t P, int C, int Cp, int G, const float* w, const float* b, float eps, bool silu_act,
                bf16_t* y, float* scratch, hipStream_t st);
size_t group_norm_scratch(int64_t P, int C);

void group_norm_stats(const bf16_t* x, int64_t P, int C, int Cp, int G, const float* w, const float* b, float eps, float* scratch,
                      hipStream_t st);
void group_norm_apply(const bf16_t* x, int64_t n, int64_t P, int C, int Cp, bool silu_act, bf16_t* y, const float* scratch, hipStream_t st);

void softmax_bias_rows(const float* x, int M, int N, int64_t ld, float scale, const float* bias, bf16_t* y, int64_t ldy,
                       hipStream_t st);

void vae_norm(const bf16_t* x, int P, int C, int Cp, const float* gamma, bool silu_act, bf16_t* y, hipStream_t st);

struct VaeStack {
  const bf16_t* src[12];
  int T = 0, stride = 1, taps = 3;
  int64_t P = 0;
  int Cp = 0;
  bf16_t* out = nullptr;
};
void vae_stack(const VaeStack& a, hipStream_t st);

void vae_avgdown_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                   hipStream_t st);
void vae_dupup_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, int drop,
                 bf16_t* y, hipStream_t st);
void vae_avgdown(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                 hipStream_t st);
void vae_dupup(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
               hipStream_t st);

struct VaeFlashPlan {
  int nqb = 8;
};
bool vae_flash_ok(int D);
bool vae_flash_plan_ok(int D, const VaeFlashPlan& p);
void vae_flash_attn(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt, int64_t ldv, int P, int D, float scale,
                    bf16_t* o, int64_t ldo, const VaeFlashPlan& plan, hipStream_t st);

void add_bf16(const bf16_t* a, const bf16_t* b, bf16_t* y, int64_t n, hipStream_t st);
void softmax_rows(const float* x, int M, int N, int64_t ld, float scale, bf16_t* y, int64_t ldy, hipStream_t st);
void transpose_bf16(const bf16_t* x, int R, int C, int64_t ldx, bf16_t* y, int64_t ldy, hipStream_t st);

void rows_to_frag_bf16(const bf16_t* x, int R, int C, int64_t ldx, bf16_t* y, int Rp, hipStream_t st);
void f32_to_bf16(const float* x, bf16_t* y, int64_t n, hipStream_t st);
void bf16_to_f16(const bf16_t* x, uint16_t* y, int64_t n, hipStream_t st);
void bf16_to_f32(const bf16_t* x, float* y, int64_t n, hipStream_t st);
void scatter_add_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st);
void scatter_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st);
void axpby(const float* x, float a, float* y, float b, int64_t n, hipStream_t st);

void cache_diff(const float* x, float* r, const bf16_t* prev, int64_t n, float* part, int nb, hipStream_t st);

void lora_scale(bf16_t* lx, int M, int R, int64_t row0, const int* row_seg, const int* rank_slot, const float* seg_scale,
                int nslots, hipStream_t st);

struct GemmF32 {
  const float* x = nullptr; int64_t ldx = 0;
  const float* w = nullptr; int64_t ldw = 0;
  const float* bias = nullptr;
  float* out = nullptr; int64_t ldo = 0;
  int M = 0, N = 0, K = 0;
  const float* add = nullptr;
  bool relu = false;
  bool tiles = false;
};
void gemm_f32_ex(const GemmF32& a, hipStream_t st);
inline void gemm_f32(const float* x, int64_t ldx, const float* w, int64_t ldw, const float* bias, float* out, int64_t ldo, int M, int N, int K,
                     bool accumulate, hipStream_t st) {
  gemm_f32_ex({x, ldx, w, ldw, bias, out, ldo, M, N, K, accumulate ? out : nullptr}, st);
}

void rmsnorm_ab_f32(const float* x, int64_t ldx, int M, int K, const float* a, const float* b, float eps, float* y, int64_t ldy,
                    hipStream_t st);

void resid_rms_gate(float* x, int64_t ldx, const float* y, int64_t ldy, int M, int K, const float* g, float eps, hipStream_t st);

void taps_interleave(const float* src, int rows, int T, int H, float* dst, bool round_bf16, hipStream_t st);

void swiglu_interleaved(const bf16_t* x, int M, int F, bf16_t* y, hipStream_t st);

void layer_mix(const float* x, int R, int J, int D, const float* w, float* y, hipStream_t st);

void add_row_vec(float* x, int64_t ldx, int M, int N, const float* v, hipStream_t st);

void ksr_prep(const float* src, int Wp, int top, int left, int tile, const int* yi, const float* yw, const int* xi,
              const float* xw, bf16_t* out, hipStream_t st);
void ksr_lat(const bf16_t* m, int Cp, int64_t px, int zc, float sf, float* z, hipStream_t st);
void ksr_x0(const float* z, const float* v, int64_t px, int zc, float t, float sf, int Cp, bf16_t* out, hipStream_t st);
void ksr_blend(const bf16_t* o, int Cp, int tile, const float* wy, const float* wx, int oy, int ox, int OW, float* acc,
               float* wsum, hipStream_t st);
void ksr_final(const float* acc, const float* wsum, int OW, int FW, int FH, uint8_t* out, hipStream_t st);
void ksr_patchify(const float* l, int h, int w, bf16_t* tb, hipStream_t st);
void ksr_unpatchify(const float* hv, int h, int w, float* v, hipStream_t st);

struct H3Frames {
  const float* own = nullptr; const float* up = nullptr; const float* left = nullptr;
  int ct = 1, th = 16, tw = 16, pt = 1;
  int ey = 0, ex = 0;
  int y0 = 0, x0 = 0, ny = 0, nx = 0;
  int H = 0, W = 0;
  int f0 = 0, nf = 1, f1 = 0, nov = 0;
  const float* prev = nullptr; float* next = nullptr;
  bool trunc = false;
  uint8_t* rgb = nullptr;
};
void h3_frames(const H3Frames& a, hipStream_t st);

void h3_frames_u8(const float* x, int n, int H, int W, uint8_t* rgb, hipStream_t st);

void vae_rgb(const bf16_t* x, int T, int H, int W, int Cp, int up, void* out, bool f32, hipStream_t st);

struct H3AConv {
  const float* x = nullptr; int64_t xbs = 0; int Lin = 0, Cin = 0;
  const float* w = nullptr; const float* bias = nullptr; int Cout = 0, taps = 1, dil = 1, in_off = 0;
  float* y = nullptr; int64_t ybs = 0, ldy = 0; int N = 0, ostride = 1, out_off = 0;
  const float* resid = nullptr;
  int B = 1;
};
void h3a_conv(const H3AConv& p, hipStream_t st);
struct H3AFilter { float up[12], down[12]; };

void h3a_act(const float* x, float* y, int B, int C, int L, const float* ab, const H3AFilter& f, hipStream_t st);

void h3a_acc(float* s, const float* r, int64_t n, float div, hipStream_t st);

void h3a_post(const float* x, int B, int C, int L, const float* w, int k, float* out, hipStream_t st);

}
