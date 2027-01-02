

#pragma once
#include <vector>
#include "arch/kernels.h"

namespace kern {

struct GemvA {
  const void* x = nullptr; int64_t ldx = 0; DT xt = DT::BF16; const float* sx = nullptr;
  const void* w = nullptr; int64_t ldw = 0; DT wt = DT::BF16; const float* sw = nullptr;
  int M = 0, N = 0, K = 0;
  void* out = nullptr; int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  bool swiglu = false;
  Layout wl = Layout::Rows;
  uint8_t glu = 0;

};
bool gemv_supported(DT xt, DT wt, int M, int K);
void gemv(const GemvA& a, hipStream_t st);

constexpr int kSkinnyMaxM = 64;

bool skinny_supported(DT xt, DT wt, int M, int N, int K, bool swiglu);
void gemm_skinny(const GemvA& a, hipStream_t st, int shape = 0);

struct MoeSkEntry {
  const void* w;
  const float* sw;
  int n;
  int row[kSkinnyMaxM];
  int out[kSkinnyMaxM];
};
bool moe_skinny_supported(DT wt, int N, int K, DT xt = DT::BF16);
void moe_skinny(const MoeSkEntry* e, int ne, int max_rows, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu,
                void* out, int64_t ldo, OutMode mode, hipStream_t st, DT xt = DT::BF16, const float* sx = nullptr,
                Layout wl = Layout::Rows);

struct MoeFreeEnt {
  const void* w;
  const float* sw;
  uint32_t n, at;
};
constexpr int kFp8Blocks = 64;
struct MoeFreeA {
  const MoeFreeEnt* ents = nullptr; int ne = 0;
  const uint32_t *rows = nullptr, *outs = nullptr;
  const void* x = nullptr; int64_t ldx = 0; DT xt = DT::BF16; const float* sx = nullptr;
  DT wt = DT::I4; int gs = 0; Layout wl = Layout::Rows;
  int fmt = -1;
  bool capped = false;
  int N = 0, K = 0;
  bool swiglu = false; OutMode mode = OutMode::StoreF32;
  void* out = nullptr; int64_t ldo = 0;
  int c0 = 0, cols = 0;
};
bool moe_free_ok(const MoeFreeA& a);
bool moe_blocks_ok(int fmt);
void moe_free(const MoeFreeA& a, hipStream_t st);

struct MoeLayerA {
  const MoeFreeEnt *gu = nullptr, *dn = nullptr; int ne = 0;
  const uint32_t *rows = nullptr, *slots = nullptr, *pairs = nullptr;
  const void* x = nullptr; int64_t ldx = 0; DT xt = DT::BF16; const float* sx = nullptr;
  bf16_t* h = nullptr;
  const void* hq = nullptr; const float* hs = nullptr;
  float* y = nullptr;
  int M = 0, k = 0, H = 0, I = 0;
  DT wt = DT::I4; int gs = 0; Layout wl = Layout::Rows;
  int fg = -1, fd = -1;
  bool capped = false;
  const float* w = nullptr;
  const float *src = nullptr, *g = nullptr; int64_t lds = 0, ldg = 0;
  float* out = nullptr; int64_t ldo = 0; bool init = false;
  int ring = 2, rows1 = 32;
  const uint32_t* list = nullptr; int groups = 0;
  int parts = 3;
  uint32_t* cnt = nullptr;
};
constexpr int moe_layer_counters(int ne, int H) { return ne + 2 * (H / 256); }

std::vector<uint32_t> moe_layer_list(int ne, int M, int H, int I, int ring, int rows1, int lag, int parts = 3, int follow = -1);
bool moe_layer_ok(const MoeLayerA& a);
void moe_layer(const MoeLayerA& a, hipStream_t st);

constexpr int KV_PAGE = 64;

#ifdef KORAT_NVIDIA

constexpr int KV_V_STEP = 1;
constexpr int kv_k_at(int j, int d) { return j * 256 + d; }
constexpr int kv_v_at(int j, int d) { return j * 256 + d; }
#else
constexpr int KV_V_STEP = 8;
constexpr int kv_k_at(int j, int d) { return ((j >> 4) * 16 + (d >> 4)) * 256 + ((j & 15) + ((d >> 3) & 1) * 16) * 8 + (d & 7); }
constexpr int kv_v_at(int j, int d) { return ((j >> 4) * 16 + (d >> 4)) * 256 + ((d & 15) + ((j >> 3) & 1) * 16) * 8 + (j & 7); }
#endif
enum class KvFmt : uint8_t { BF16, I4, NV4 };
struct KvPages {
  bf16_t* k = nullptr; bf16_t* v = nullptr;
  const int* ptab = nullptr; int maxp = 0;
  int kv_heads = 0;
  KvFmt fmt = KvFmt::BF16;
};

void kv_gather(const KvPages& kv, int slot, int len, bf16_t* k, bf16_t* v, hipStream_t st);

void scatter_i32(int* dst, const int* idx, const int* val, int n, hipStream_t st);

struct AttnPreA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv; int slot = 0;
  int start = 0, n = 0, heads = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;

  Layout ol = Layout::Rows;
  int or0 = 0;
  bool turn = false;

  const bf16_t* gate = nullptr; int64_t ldg = 0, ghs = 0;

  int kernel = 0;

  const uint32_t* tl_head = nullptr; const void* tl = nullptr; uint32_t tl_stride = 0; int tl_heads = 1;
};

struct RingTilesA {
  const int* idx = nullptr; int64_t ild = 0; const int* cnt = nullptr; int rs = 0;
  KvPages kv; int slot = 0, n = 0, start = 0;
  uint32_t* head = nullptr; void* tl = nullptr; uint32_t tl_stride = 0;
  int heads = 1;
};
constexpr int ring_tile_blocks(int n, int heads) { return (n + 16 / heads - 1) / (16 / heads); }

inline uint32_t ring_tile_stride(int len, int64_t ild, int heads) {
  const int64_t all = (len + 7) / 8, most = 16 / heads * ((ild + 3) / 4);
  return (uint32_t)(((all < most ? all : most) + 3) / 4 * 64);
}
void ring_tiles(const RingTilesA& a, hipStream_t st);

struct AttnPrePlan {
  int kernel = 4;
  int hb = 2, qb = 1;
  bool shift = false;
  bool free = false;
};
bool attn_prefill_supported(int heads, int kv_heads, int head_dim);
void attn_prefill(const AttnPreA& a, const AttnPrePlan& p, hipStream_t st);

constexpr int ATTN_RING_NW = 10;
bool attn_prefill_ring_ok(const AttnPreA& a);
void attn_prefill_ring(const AttnPreA& a, int nw, hipStream_t st, bool free = false);

struct AttnDecA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv;
  const int* slot = nullptr; const int* len = nullptr;
  int items = 0, heads = 0, kv_heads = 0, max_len = 0;
  int seqs = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  float* scratch = nullptr;

  const int* kv_idx = nullptr; int64_t kv_ld = 0;
  const int* qrow = nullptr;

  int* sync = nullptr;

  const bf16_t* gate = nullptr; int64_t ldg = 0, ghs = 0;
};

struct AttnDecPlan {
  bool w = false, idx = false;
  int ns = 1, ppw = 1;
};

inline bool attn_decode_w_ok(const AttnDecA& a) {
  return !a.kv_idx && a.kv.kv_heads > 0 && a.kv.kv_heads == a.kv_heads && a.heads % a.kv.kv_heads == 0 &&
         a.heads / a.kv.kv_heads <= 16;
}

size_t attn_decode_scratch(int items, int heads, int ns);
void attn_decode(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st);

bool attn_decode_idx_ok(const AttnDecA& a, int ns);
void attn_decode_idx(const AttnDecA& a, int ns, int ppw, hipStream_t st);

void attn_decode_w(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st);

struct QKVCacheA {
  const bf16_t* qkv = nullptr; int64_t ld = 0;
  int M = 0, heads = 0, kv_heads = 0, D = 256, rot = 64;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  const int* slot = nullptr; const int* pos = nullptr;
  bf16_t* q_out = nullptr; int64_t ldq = 0;
  KvPages kv;
  int run = -1;
};
void qkv_cache(const QKVCacheA& a, hipStream_t st);

struct GdnDecA {
  const bf16_t* mixed = nullptr; int64_t ldm = 0;
  const bf16_t* ab = nullptr; int64_t ldab = 0;
  const bf16_t* z = nullptr; int64_t ldz = 0;
  const float* conv_w = nullptr; const float* A_log = nullptr; const float* dt_bias = nullptr; const float* norm_w = nullptr;
  float* conv_state = nullptr; int64_t conv_stride = 0;
  float* rec_state = nullptr; int64_t rec_stride = 0;
  const int* slot = nullptr;
  int slot0 = -1;
  int M = 0, nk = 0, nv = 0, dk = 128, dv = 128;
  float eps = 1e-6f;
  bool gate_sigmoid = false;
  bool bq = false;
  bool low = false;
  float* scratch = nullptr;
  bf16_t* out = nullptr; int64_t ldo = 0;

  int* sync = nullptr;

  const void* owe = nullptr;
  uint32_t owe_at = 0;
  int owe_p = 0;
  bool owe_stream = false;
  bool owe_only = false;
};
constexpr int kGdnOweMin = 4, kGdnOwe = 8;
constexpr int gdn_owe_kb(int P) { return P + 2; }
bool seg_owe_ok(int nk, int nv);
size_t gdn_decode_scratch(int M, int nk, int nv, int dk, int dv);

struct GdnRunA {
  const bf16_t* mixed = nullptr; const bf16_t* ab = nullptr;
  int n = 0;
  const bf16_t* pend_mixed = nullptr; const bf16_t* pend_ab = nullptr;
  int np = 0;
  int M = 0;
  int* sync = nullptr;
  const float* conv_w = nullptr; const float* A_log = nullptr; const float* dt_bias = nullptr; const float* norm_w = nullptr;
  float* conv_state = nullptr;
  float* rec_state = nullptr;
  int nk = 0, nv = 0;
  float eps = 1e-6f;
  bool gate_sigmoid = false;
  bf16_t* out = nullptr;
};

void gdn_decode(const GdnDecA& a, bool fused, hipStream_t st);

constexpr int kSegMaxStages = 1536;
constexpr int kSegDescBytes = 128;
constexpr int kSegMaxK = 20480;
constexpr bool seg_both(int K) { return 128 + (int64_t)K * 4 <= 65536; }
constexpr int kSegMaxRows = 16;

constexpr int kSegSkinnyMaxRows = 64;

constexpr int kSegBarShort = 72;
constexpr int kSegBarBytes = 8192;
constexpr int kSegStamps = 1 + 3 * kSegMaxStages;
constexpr int kSegProHcNorm = 100, kSegProHcAct = 101;
constexpr int kSegProCodes = 102;
constexpr int kSegProHcNormB = 103;
struct SegEw {
  int op = -1;
  const void* a = nullptr;
  void* b = nullptr;
  const void* c = nullptr;
  const void* d = nullptr;
  void* o = nullptr;

  int M = 0, H = 0, k = 0, ldg = 0;
  bool flag = false;
};
constexpr int kSegLow = 1 << 20;
struct SegX {
  int op = -1;

  const void* p[10] = {};
  uint32_t i[5] = {};
  uint32_t w29 = 0, w31 = 0;
  int un = 0;

  int per = 1;
  uint32_t wb = 0;
  int lds = 0;
  bool claim = false;
  uint32_t have = 0;
  uint64_t cls = 0;
};
struct SegStage {
  GemvA g;
  int pro = -1;
  int group = 0;
  const void* px = nullptr;
  int pK = 0;
  const float* vec = nullptr; float eps = 0.f;
  bf16_t* xr = nullptr;
  bf16_t* xo = nullptr;
  bool xo_lds = false;

  void* xq = nullptr;
  float* xs = nullptr;
  bool bar = true;
  int row = 0;
  bool gdn = false;
  GdnDecA d;
  bool run = false;
  GdnRunA r;

  int mrows = 0;
  int lm = 0;
  bool sk = false;
  bool sq = false;
  int pd = -1;

  int na = -1;
  bool free = false;

  bool nostream = false;
  int cl = -1;

  int su = -1;

  const MoeSkEntry* ents = nullptr;
  int ne = 0;

  const struct MoeEntry* gents = nullptr;
  QuantArgs q;
  SegEw ew;
  SegX x;
};

bool seg_x_rows_f32(SegX& x, const bf16_t* src, int M, int N, int rep, float* y);
bool seg_x_gather(SegX& x, const void* src, void* dst, const int* idx, int n, int64_t rb);
bool seg_x_qkv(SegX& x, const QKVCacheA& a);

bool seg_x_attn(SegX& x, const AttnDecA& a, int ns, int ppw);
bool seg_x_attn_merge(SegX& x, const AttnDecA& a, int ns);

bool seg_x_topk(SegX x[3], const float* src, int64_t ldx, int R, int V, int K, float* val, int* idx, void* scratch, int J);
size_t seg_topk_scratch(int R);

namespace lb { struct ActA; struct ProdA; }
bool seg_x_low_act(SegX& x, const lb::ActA& a);
bool seg_x_low_prod(SegX& x, const lb::ProdA& p, int had);
bool seg_x_low_one(SegX& x, const lb::ActA& a, const lb::ProdA& p);

namespace bq { struct ActA; struct ProdA; }
bool seg_x_bq_act(SegX& x, const bq::ActA& a);
bool seg_x_bq_prod(SegX& x, const bq::ProdA& p);
bool seg_x_bq_one(SegX& x, const bq::ActA& a, const bq::ProdA& p);
struct SegPlan {
  int compute = 0, stream = 0;

  int win_chunks = 0;
  int warm = 32;

  int na_sat = 0;
  int pd[4] = {};
  int gpd[4] = {};
  int mpd[4] = {};
  int cl = 0;
  int skcl = 0;
  int su[4] = {};
  const struct SegKernel* kernel = nullptr;
  unsigned long long* trace = nullptr;
  int trace_n = 0;
};

struct SegFeat { uint64_t have = 0; uint32_t gd4 = 0, gd8 = 0, kd2 = 0, kd4 = 0, md2 = 0, kf1 = 0, kf4 = 0; };

struct SegKernel { const char* name; SegFeat feat; int insns; int id; void* fn; };
bool seg_has(uint64_t have);

SegFeat seg_need(const SegStage* st, int n, const SegPlan& p);

uint64_t seg_kinds(const SegStage* st, int n);

const SegKernel* seg_kernel_pick(const SegFeat& need);
const SegKernel* seg_kernel_named(const char* name);

const SegKernel* seg_kernel_load(const char* co, const SegFeat& feat);
bool seg_gemv_ok(const GemvA& a);

uint64_t seg_class(const SegStage& S);
int seg_pd_values(const SegStage& S);
bool seg_can_claim(const SegStage& S);

int seg_su_values(const SegStage& S);
bool seg_bq_split(const SegStage& S, int compute);
int seg_units(const SegStage& S, int* per);

bool seg_gemm16_ok(const GemvA& a);
bool seg_skinny_ok(const GemvA& a);
bool seg_quant_ok(const QuantArgs& q);
bool seg_gdn_run_ok(const GdnRunA& a);
bool seg_gdn_ok(const GdnDecA& a);

struct HcFusedA;
bool seg_hc_ok(const HcFusedA& f);

bool seg_hc_norm_ok(const float* x, int M, int S, int H, const float* w, float eps);
bool seg_hc_act_ok(const float* d, int64_t ldd, int M, int R, int S, bool inj);
bool seg_hc_mix_ok(int M, int S, int H);
size_t seg_hc_scratch(const HcFusedA& f);
GemvA seg_hc_gemv(const HcFusedA& f, bool up, const void* x, void* out);
bool seg_inject_ok(int M, int S, int H);
bool seg_combine_ok(int M, int k, int H);
bool seg_route_ok(int M, int E, int k);

bool seg_general_ok(int M, int k, int H);
bool seg_kinds_general(uint64_t kinds);
bool seg_pow2(int H);

bool seg_moe_skinny_ok(const GemvA& g, int ne);

bool seg_moe_gemv_ok(const GemvA& g, int ne);

int seg_lds(const SegStage* st, int n, const SegPlan* p = nullptr);
int seg_resident(int lds_bytes, int wgps);

constexpr int kSegInline = 24;
struct SegTable { int n = 0; uint32_t total = 0, arrivals = 0; int lds = 0; const void* inl = nullptr; };
SegTable seg_build(const SegStage* st, int n, const SegPlan& p, void* tab);
void seg_launch(const void* tab, const SegTable& t, const SegPlan& p, unsigned* bar, int* err, unsigned& base, unsigned seq,
                hipStream_t s);

void seg_run(const SegStage* st, int n, const SegPlan& p, unsigned* bar, int* err, unsigned& base, unsigned seq,
             hipStream_t s);

void moe_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w, hipStream_t st);

void bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y, int max_wg, hipStream_t st);

void moe_combine(const float* src, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo, hipStream_t st);

void add_sigmoid_scaled(const float* src, int64_t lds, const float* g, int64_t ldg, int M, int N, float* out, int64_t ldo,
                        hipStream_t st);

struct MoeEntry {
  const void* w;
  const float* sw;
  int n;
  int row[8];
  int out[8];
};
bool moe_gemv_supported(DT xt, DT wt, int K);
void moe_gemv(const MoeEntry* e, int ne, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu, void* out, int64_t ldo,
              OutMode mode, hipStream_t st, int gs = 0, DT xt = DT::BF16, const float* sx = nullptr,
              Layout wl = Layout::Rows);

void quant_rows_g4(const bf16_t* w, int N, int K, int gs, uint8_t* q, float* s, hipStream_t st, bool search = true);

void dequant_rows_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out, int max_wg, hipStream_t st);

void moe_combine2(const float* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st);

void moe_combine2(const bf16_t* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st);

struct MoeSumA {
  const void* y = nullptr; bool y16 = false;
  const float* yb = nullptr; const uint8_t* sel = nullptr;
  const float* w = nullptr;
  int M = 0, k = 0, H = 0;
  const float* src = nullptr; const float* g = nullptr; int64_t ldg = 0;
  float* out = nullptr; int64_t ldo = 0;
  bool init = false;
};
bool moe_sum_ok(const MoeSumA& a);
void moe_sum(const MoeSumA& a, hipStream_t st);

void gather_bf16(const bf16_t* src, int64_t lds, const int* idx, int n, int K, bf16_t* dst, int64_t ldd, hipStream_t st);

void hc_norm(const float* x, int M, int S, int H, const float* w, float eps, bf16_t* nb, float* rs, hipStream_t st);

void hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj, hipStream_t st);

void hc_mix(const float* x, const float* u, const float* rs, const float* w, int M, int S, int H, float* mixed, hipStream_t st);

void hc_inject(float* x, const float* o, const float* inj, int M, int S, int H, hipStream_t st);

struct HcInA {
  float* x = nullptr; int M = 0, S = 0, H = 0;
  const float* o = nullptr; const float* inj = nullptr;
  const float* w = nullptr; float eps = 0.f;
  int grp = 0;
  bf16_t* q = nullptr; int64_t ldq = 0; float* rs = nullptr;
};
bool hc_in_ok(int M, int S, int H, int grp);
void hc_in(const HcInA& a, hipStream_t st, int waves = 0);

struct HcUpA {
  const void* a = nullptr; const void* w = nullptr; DT wt = DT::I8; const float* sw = nullptr;
  const float* sa = nullptr;
  const float* x = nullptr; const float* rs = nullptr; const float* wn = nullptr;
  int M = 0, S = 0, H = 0, R = 0;
  float* mixed = nullptr;
  int64_t held = 0;

  const bf16_t* d = nullptr; int64_t ldd = 0; int grp = 0; float* inj = nullptr;
};
bool hc_up_ok(DT wt, int M, int S, int H, int R);

bool hc_up_has(DT at, DT wt, int M, int S, int H, int R, bool act = false, int grp = 0);
void hc_up(const HcUpA& a, hipStream_t st, int waves = 0);

struct HcDnA {
  float* x = nullptr; int M = 0, S = 0, H = 0;
  const float* o = nullptr; const float* inj = nullptr;
  const float* w = nullptr; float eps = 0.f; int grp = 0; float* rs = nullptr;
  const void* d = nullptr; DT wt = DT::I8; const float* sw = nullptr; int R = 0; bool gates = false;
  float* part = nullptr;
};
constexpr int64_t hc_part_bytes(int M) { return (int64_t)M * 4 * 272 * 4; }
bool hc_dn_ok(DT wt, int M, int S, int H, int R, int grp);
void hc_dn(const HcDnA& a, hipStream_t st);
void hc_ac(const float* part, int M, int grp, bf16_t* a, float* inj, hipStream_t st);

struct PleA {
  float* x = nullptr; int M = 0, S = 0, H = 0;
  const float* key = nullptr; const float* value = nullptr;
  const float* wk = nullptr; const float* wq = nullptr; const float* wc = nullptr;
  const float* conv_w = nullptr;
  float* state = nullptr; int64_t state_stride = 0;
  const int* slot = nullptr; const int* r0 = nullptr;
  float eps = 1e-6f; int dil = 3;
  float* gv = nullptr; float* gvn = nullptr;
};
void ple_gate(const PleA& a, hipStream_t st);
void ple_conv(const PleA& a, hipStream_t st);

void ple_state(const PleA& a, const int* seg_slot, const int* seg_r0, const int* seg_n, int nseg, hipStream_t st);

bool ple_one(const PleA& a, hipStream_t st);

constexpr int QSA_TAIL = 16;
struct QsaKeyA {
  const bf16_t* qk = nullptr; int64_t ldqk = 0;
  int nh = 4, D = 128, rot = 64;
  const float* kw = nullptr; float eps = 1e-6f;
  const float* cs = nullptr;
  float* kc = nullptr; int64_t kc_stride = 0;
  float* tail = nullptr; int64_t tail_stride = 0;

  const int* g_slot = nullptr; const int* g_idx = nullptr; const int* g_start = nullptr; const int* g_r0 = nullptr;
  int ng = 0;

  const int* t_row = nullptr; const int* t_slot = nullptr; const int* t_pos = nullptr;
  int nt = 0;
};
void qsa_keys(const QsaKeyA& a, hipStream_t st);

struct QsaSelA {
  const bf16_t* qk = nullptr; int64_t ldqk = 0;
  int nh = 4, D = 128, rot = 64;
  const float* qw = nullptr; float eps = 1e-6f;
  const float* cs = nullptr;
  const float* kc = nullptr; int64_t kc_stride = 0;
  const int* row = nullptr; const int* slot = nullptr; const int* pos = nullptr;
  int R = 0, max_groups = 0, budget_groups = 512;
  float* qn = nullptr;
  float* scores = nullptr;
  int* idx = nullptr; int64_t idx_ld = 0; int* cnt = nullptr;
};

void qsa_select(const QsaSelA& a, hipStream_t st, bool block = false);
namespace hip {
void ple_gate(const PleA& a, hipStream_t st);
void ple_conv(const PleA& a, hipStream_t st);
void ple_state(const PleA& a, const int* seg_slot, const int* seg_r0, const int* seg_n, int nseg, hipStream_t st);
void qsa_keys(const QsaKeyA& a, hipStream_t st);
void qsa_select(const QsaSelA& a, hipStream_t st);
}

struct HcFusedA {
  const float* x = nullptr; int M = 0, S = 0, H = 0;
  const float* wn = nullptr; float eps = 1e-6f;
  const void* wd = nullptr; DT wtd = DT::BF16; const float* swd = nullptr; int Nd = 0;
  const void* wu = nullptr; DT wtu = DT::BF16; const float* swu = nullptr; int R = 0;
  float* d = nullptr; float* rs = nullptr; float* mixed = nullptr; float* inj = nullptr;
  Layout wld = Layout::Rows, wlu = Layout::Rows;
};
bool hc_fused_supported(DT wtd, DT wtu, int M, int S, int H, int R);
void hc_down(const HcFusedA& a, hipStream_t st);
void hc_up_mix(const HcFusedA& a, hipStream_t st);

void logit_mask(float* x, int V, const uint32_t* mask, hipStream_t st);
void logit_penalties(float* x, int64_t ldx, const int* row, const int* tok, const float* a, const float* b, const float* c,
                     int n, hipStream_t st);
namespace hip {
void logit_mask(float* x, int V, const uint32_t* mask, hipStream_t st);
void logit_penalties(float* x, int64_t ldx, const int* row, const int* tok, const float* a, const float* b, const float* c,
                     int n, hipStream_t st);
}

size_t topk_scratch_bytes(int R, int V);
void topk_rows(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, void* scratch, hipStream_t st);
void topk_rows_ref(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, hipStream_t st);

namespace hip {
void gemm_skinny(const GemvA& a, hipStream_t st, int shape);
void moe_gemv(const MoeEntry* e, int ne, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu, void* out, int64_t ldo, OutMode mode, hipStream_t st, int gs, DT xt, const float* sx, Layout wl);
void moe_skinny(const MoeSkEntry* e, int ne, int max_rows, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu, void* out, int64_t ldo, OutMode mode, hipStream_t st, DT xt,
                const float* sx, Layout wl);
void qkv_cache(const QKVCacheA& a, hipStream_t st);
void moe_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w, hipStream_t st);
void bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y, int max_wg, hipStream_t st);
void add_sigmoid_scaled(const float* src, int64_t lds, const float* g, int64_t ldg, int M, int N, float* out, int64_t ldo, hipStream_t st);
void moe_combine2(const float* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo, hipStream_t st);
void moe_combine2(const bf16_t* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo, hipStream_t st);
}

}
