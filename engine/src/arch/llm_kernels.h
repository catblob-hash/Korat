// Kernels of the LLM engine (src/llm): decode-time GEMV for every weight format, batched decode attention and
// Gated DeltaNet steps over many sequences, K/V cache writes, MoE routing / gather GEMV, Qwen4 hyper-connections.
#pragma once
#include "arch/kernels.h"

namespace kern {

// ---- GEMV for decode (M <= 8 activation rows): out[m, n] = sum_k x[m, k] w[n, k] ----
// x: BF16 / F16 rows (16-bit compute), or I8 / FP8 rows with per-row scale sx (W8A8 with I8 / FP8 weights; W4A8).
// w: BF16, F16 (with F16 x),
// I8, FP8 or I4 (signed nibbles, even column in the low nibble) with per-row scale sw. Modes: StoreBF16, StoreF32,
// AddF32; swiglu: rows grouped [16 gate | 16 up] per 16 outputs, out[m, f] = silu(gate) * up stored bf16 (N/2 cols).
struct GemvA {
  const void* x = nullptr; int64_t ldx = 0; DT xt = DT::BF16; const float* sx = nullptr;
  const void* w = nullptr; int64_t ldw = 0; DT wt = DT::BF16; const float* sw = nullptr;
  int M = 0, N = 0, K = 0;
  void* out = nullptr; int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  bool swiglu = false;
};
bool gemv_supported(DT xt, DT wt, int M, int K);
void gemv(const GemvA& a, hipStream_t st);
// Linears of batched decode steps (M up to kSkinnyMaxM rows; llm_skinny.hip): weights streamed once by WMMA waves that
// split K (fixed-order reduction). Same types, output modes and SwiGLU row layout as gemv; N % 32 == 0.
constexpr int kSkinnyMaxM = 64;
// shape (runtime/sched/gemm.h skinny_shape): 0 = all rows x 32 columns a block, 1 / 2 = blocks of 32 / 16 rows (17-32
// rows: 16), 3 = 64 columns a block (N % 64 == 0); every shape gives the same bits
bool skinny_supported(DT xt, DT wt, int M, int N, int K, bool swiglu);
void gemm_skinny(const GemvA& a, hipStream_t st, int shape = 0);

// ---- persistent decode segments (llm_seg.hip) ----
// A run of one-row GEMVs (bf16 activations, no split K) as one launch: grid barrier between stages; a stage may
// first compute its activation row (the k_quant row: norm / Hadamard rotation) per workgroup into LDS, workgroup 0
// also writing the global copies (xr, xo) k_quant would have written; streamer workgroups read the coming stages'
// weights into L2 / MALL just ahead of the compute front. Same bits as the separate k_quant / k_gemv launches.
constexpr int kSegMaxStages = 12;
constexpr int kSegMaxK = 16384;  // prologue row length (bf16 in LDS)
struct SegStage {
  GemvA g;                              // seg_gemv_ok(g)
  int pro = -1;                         // -1: x = g.x; else the prologue's Pro (BF16, F32, RMSNormW) and:
  int group = 0;                        //   Hadamard group (0, 16, 64, 256)
  const void* px = nullptr; int64_t pldx = 0;  //   input row
  int pK = 0;                           //   row length (== g.K)
  const float* vec = nullptr; float eps = 0.f;
  bf16_t* xr = nullptr;                 //   rotated row (global copy, workgroup 0)
  bf16_t* xo = nullptr;                 //   normalised row before rotation (optional, workgroup 0)
  // set by seg_run
  int mode = 0, units = 0, c0 = 0, nc = 0;
  int64_t unitb = 0, wbytes = 0;
};
struct SegPlan {
  int compute = 0, stream = 0;  // workgroups (all compute workgroups must be resident at once: seg_resident)
  int win_chunks = 0;           // streamer window ahead of the compute sweep, in 32 KB chunks
  int lds = 0;                  // dynamic LDS bytes (2 x the longest prologue row)
  unsigned long long* trace = nullptr;  // KORAT_SEG_TRACE: compute x (1 + 3 kSegMaxStages) wall-clock stamps
};
bool seg_gemv_ok(const GemvA& a);
bool seg_quant_ok(const QuantArgs& q);
void seg_row_test(const QuantArgs& a, hipStream_t s);  // test-seg: the segment prologue of row 0 (xr, xo)
int seg_resident(int lds_bytes, int wgps);  // workgroups of k_seg resident at once with this dynamic LDS
// bar: >= 512 bytes of device memory, zeroed once (barrier counter + progress word); err: device-visible int set to 1
// if a barrier wait timed out; base: barrier arrivals so far (updated); seq: launch number
void seg_run(SegStage* st, int n, const SegPlan& p, unsigned* bar, int* err, unsigned& base, unsigned seq,
             hipStream_t s);
// MoE: one expert's routed rows (n <= kSkinnyMaxM) per entry, activation rows x[row[i]] -> output rows out[i];
// weights [N][K] (SwiGLU: rows [16 gate | 16 up] per 32 as moe_gemv), per-row scales for quantised weights. Every
// entry of a launch runs max_rows' row tiles (group entries by size). Activations: bf16 with bf16 / int8 / fp8
// weights, or quantised codes with per-row scales sx[row[i]] as moe_gemv (int8 x int8 | int4, fp8 x fp8 | int4,
// int4 x int4; int4 weights widened to the activation type in registers).
struct MoeSkEntry {
  const void* w;
  const float* sw;
  int n;
  int row[kSkinnyMaxM];
  int out[kSkinnyMaxM];
};
bool moe_skinny_supported(DT wt, int N, int K, DT xt = DT::BF16);
void moe_skinny(const MoeSkEntry* e, int ne, int max_rows, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu,
                void* out, int64_t ldo, OutMode mode, hipStream_t st, DT xt = DT::BF16, const float* sx = nullptr);

// ---- paged K / V cache (head dim 256) ----
// The cache of one attention layer is a pool of pages of KV_PAGE tokens. Page p of the K pool holds kv_heads blocks of
// KV_PAGE x 256 bf16, block (p, h) at (p * kv_heads + h) * KV_PAGE * 256; the V pool likewise.
// Sequence position j of slot s lives in page ptab[s * maxp + j / KV_PAGE] at offset j % KV_PAGE.
// Inside a block the elements are fragment-tiled: 64 WMMA operand fragments of 16 keys x 16 dims (512 B each),
// fragment f = (key / 16) * 16 + dim / 16 at f * 256 elements, each in the 16x16x16 A-operand lane order (lane l at
// l * 8: K lane l holds key l % 16, dims (l / 16) * 8 .. + 7 of the fragment, so S^T = K Q^T; V lane l holds dim
// l % 16, keys (l / 16) * 8 .. + 7, so O^T = V^T P^T). Every operand fragment is one contiguous 512-byte read, so the
// prefill attention streams K and V^T from memory with no LDS staging (llm_attn.hip, k_attn_ring), and any 8
// consecutive dims of one key (K) or 8 consecutive keys of one dim (V, 8-aligned) are 16 contiguous bytes.
constexpr int KV_PAGE = 64;
// element offset inside a block of K[key j][dim d] and of V[key j][dim d] (j < KV_PAGE, d < 256)
constexpr int kv_k_at(int j, int d) { return ((j >> 4) * 16 + (d >> 4)) * 256 + ((j & 15) + ((d >> 3) & 1) * 16) * 8 + (d & 7); }
constexpr int kv_v_at(int j, int d) { return ((j >> 4) * 16 + (d >> 4)) * 256 + ((d & 15) + ((j >> 3) & 1) * 16) * 8 + (j & 7); }
struct KvPages {
  bf16_t* k = nullptr; bf16_t* v = nullptr;  // this layer's pools
  const int* ptab = nullptr; int maxp = 0;  // device page table [slots][maxp]
  int kv_heads = 0;
};
// contiguous token-major copies [len][kv_heads][256] of a slot's first len positions (K and V)
void kv_gather(const KvPages& kv, int slot, int len, bf16_t* k, bf16_t* v, hipStream_t st);
// dst[idx[i]] = val[i]
void scatter_i32(int* dst, const int* idx, const int* val, int n, hipStream_t st);

// ---- prefill attention over the paged cache (causal, GQA, head dim 256) ----
// The rows of one sequence's chunk, q [n][heads * 256] bf16 (normed, roped; row stride ldq) at positions start ..
// start + n - 1, attend to the slot's keys 0 .. their own position (the chunk's K / V already in the cache).
// out [n][heads * 256] bf16 (row stride ldo).
struct AttnPreA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv; int slot = 0;
  int start = 0, n = 0, heads = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  // optional output gate (Qwen3.5 gated attention): out = bf16(bf16(o) * sigmoid(gate[row * ldg + h * ghs + d])), the
  // bits of a separate sigmoid_gate pass over the stored output, without the extra launch
  const bf16_t* gate = nullptr; int64_t ldg = 0, ghs = 0;
  // kernel: 0 the runtime's choice (runtime/sched attn_pre_plan), 4 ring, 3 pre3, 1 v1 (tests). Ring and pre3 give the
  // same bits; v1 sums S over the head dim in another order.
  int kernel = 0;
};
// Launch plan (runtime/sched attn_pre_plan): kernel 4 ring, 3 pre3, 1 v1; hb query heads of one kv head x qb groups of
// 16 queries per workgroup (ring: 1x1, 2x1, 4x1; pre3: 8x2, 4x4, 2x8 shifted or not, 3x4 unshifted; v1: hb 4 / 3 / 2,
// qb 1); shift: pre3's phase shift. Every shape of one kernel gives the same bits.
struct AttnPrePlan {
  int kernel = 4;
  int hb = 2, qb = 1;
  bool shift = false;
};
bool attn_prefill_supported(int heads, int kv_heads, int head_dim);
void attn_prefill(const AttnPreA& a, const AttnPrePlan& p, hipStream_t st);

// ---- decode attention (one query row per item; GQA, head dim 256) ----
// Keys of item i: positions j < len[i] of slot[i] in the paged cache. q [items][heads * 256] bf16 (normed, roped),
// out bf16 same layout. Scratch from attn_decode_scratch.
struct AttnDecA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv;
  const int* slot = nullptr; const int* len = nullptr;  // device [items]
  int items = 0, heads = 0, kv_heads = 0, max_len = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  float* scratch = nullptr;
  // sparse (QSA): keys of item i are the cache positions kv_idx[i * kv_ld + j], j < len[i] (len = list length)
  const int* kv_idx = nullptr; int64_t kv_ld = 0;
  const int* qrow = nullptr;  // optional: query / output row of each item (default: the item index)
  // optional: [items x kv_heads] counters, zero, left zero: the WMMA decode kernel merges its splits itself (the last
  // workgroup of an (item, kv head) to finish, same arithmetic as k_attn_dec_comb, one launch instead of two)
  int* sync = nullptr;
  // optional output gate as AttnPreA::gate (row = the output row: qrow[i] or i); applied by every merge path
  const bf16_t* gate = nullptr; int64_t ldg = 0, ghs = 0;
};
// Launch plan (runtime/sched attn_dec_plan): w = the WMMA kernel over whole cache pages (llm_attn.hip; ns splits per
// (item, kv head) of ppw pages each, ns <= 256), else the per-key kernel (ns splits of 64 keys, ns <= 64). The split
// count sets the merge order, so it changes rounding: the runtime keeps it independent of the GPU.
struct AttnDecPlan {
  bool w = false;
  int ns = 1, ppw = 1;
};
// the WMMA kernel applies: no kv_idx lists, whole GQA groups of at most 16 heads, the cache's kv heads
inline bool attn_decode_w_ok(const AttnDecA& a) {
  return !a.kv_idx && a.kv.kv_heads > 0 && a.kv.kv_heads == a.kv_heads && a.heads % a.kv.kv_heads == 0 &&
         a.heads / a.kv.kv_heads <= 16;
}
// scratch for ns splits (the largest ns any plan of the call's shape may take)
size_t attn_decode_scratch(int items, int heads, int ns);
void attn_decode(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st);
// (llm_attn.hip) the WMMA kernel's partials of plan p
void attn_decode_w(const AttnDecA& a, const AttnDecPlan& p, hipStream_t st);

// ---- fused per-head RMSNorm + partial rotate-half RoPE of q / k and K / V cache writes ----
// rows of [q0 g0 q1 g1 ... (heads x 2D) | k (kvh D) | v (kvh D)] (Qwen3.5 gated attention, q interleaved with its
// output gate); q -> q_out [M][heads D]; k, v -> the paged cache at (slot[m], pos[m]). cs [M][rot/2] (cos, sin).
struct QKVCacheA {
  const bf16_t* qkv = nullptr; int64_t ld = 0;
  int M = 0, heads = 0, kv_heads = 0, D = 256, rot = 64;
  const float* qw = nullptr; const float* kw = nullptr;  // norm weights (1 + w folded in)
  float eps = 1e-6f;
  const float* cs = nullptr;
  const int* slot = nullptr; const int* pos = nullptr;
  bf16_t* q_out = nullptr; int64_t ldq = 0;
  KvPages kv;
};
void qkv_cache(const QKVCacheA& a, hipStream_t st);

// ---- Gated DeltaNet decode step for many sequences (one token each) ----
// mixed [M][conv_dim] (in_proj_qkv), ab [M][2 nv] (a then b), z [M][nv dv]; per item state: conv [slot][3][C] and
// rec [slot][nv][dk][dv] fp32 (strides in floats). out [M][nv dv] bf16 = gated RMSNorm(o) (silu or sigmoid gate).
struct GdnDecA {
  const bf16_t* mixed = nullptr; int64_t ldm = 0;
  const bf16_t* ab = nullptr; int64_t ldab = 0;
  const bf16_t* z = nullptr; int64_t ldz = 0;
  const float* conv_w = nullptr; const float* A_log = nullptr; const float* dt_bias = nullptr; const float* norm_w = nullptr;
  float* conv_state = nullptr; int64_t conv_stride = 0;
  float* rec_state = nullptr; int64_t rec_stride = 0;
  const int* slot = nullptr;
  int M = 0, nk = 0, nv = 0, dk = 128, dv = 128;
  float eps = 1e-6f;
  bool gate_sigmoid = false;
  float* scratch = nullptr;  // gdn_decode_scratch floats
  bf16_t* out = nullptr; int64_t ldo = 0;
  // counters, zero, left zero: [M][nv] then [M][nk] (fused paths); see gdn_decode
  int* sync = nullptr;
};
size_t gdn_decode_scratch(int M, int nk, int nv, int dk, int dv);
// path (runtime/sched gdn_dec_path), same bits on every path:
//   0: k_gdn_prep (conv, L2 norm, gates) + k_gdn_scan (one 512-thread workgroup per value head)
//   1 / 2 / 3: one launch, k_gdn_dec_f: blocks of 32 / 64 / 128 columns of a value head, each also computing its key
//      head's conv / norm, its v channels and gates; the last block of a head applies the gated RMSNorm, the last of
//      a key head writes its conv state back; needs sync [M][nv + nk]
void gdn_decode(const GdnDecA& a, int path, hipStream_t st);

// ---- MoE routing: softmax over E experts (fp32), top-k, optional renormalisation ----
// logits [M][E] fp32 -> idx [M][k] int, w [M][k] fp32 (k <= 16)
void moe_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w, hipStream_t st);

// ---- misc ----
// y[m, n] = (float) x[m, n] for bf16 rows, replicated `rep` times along the row (Qwen4 hyper-connection streams)
// (grid-stride: at most max_wg workgroups, runtime/sched fill_workgroups; any count gives the same values)
void bf16_rows_to_f32(const bf16_t* x, int M, int N, int rep, float* y, int max_wg, hipStream_t st);
// out[m, n] += sum_j w[m, j] * src[(m * k + j) * lds + n]   (fixed order: deterministic)
void moe_combine(const float* src, int64_t lds, const float* w, int M, int k, int N, float* out, int64_t ldo, hipStream_t st);
// out[m, n] += sigmoid(g[m * ldg]) * src[m, n]
void add_sigmoid_scaled(const float* src, int64_t lds, const float* g, int64_t ldg, int M, int N, float* out, int64_t ldo,
                        hipStream_t st);

// ---- MoE grouped GEMV: one entry = one expert's weights applied to up to 8 rows ----
// x rows are row[i] of x (ldx elements, type xt); results go to out row out[i]. Same modes as gemv (swiglu: [16 gate |
// 16 up] row groups, N/2 bf16 outputs). Weights w [N][K] (row stride K) in wt with per-row scales sw.
// Activations (moe_gemv_supported): bf16 with bf16 / int8 / fp8 / int4 (gs 64: group scales) weights; quantised
// codes (kern::quant_rows) with per-row scales sx[row[i]]: int8 x int8 | int4, fp8 x fp8 | int4, int4 x int4.
struct MoeEntry {
  const void* w;
  const float* sw;
  int n;
  int row[8];
  int out[8];
};
bool moe_gemv_supported(DT xt, DT wt, int K);
void moe_gemv(const MoeEntry* e, int ne, const void* x, int64_t ldx, DT wt, int N, int K, bool swiglu, void* out, int64_t ldo,
              OutMode mode, hipStream_t st, int gs = 0, DT xt = DT::BF16, const float* sx = nullptr);
// int4 with one fp32 scale per (row, group of gs columns): sw [N][K / gs] (gs = 64; group-wise LLM int4)
// q = clamp(round(w / s), -8, 7) with s searched per group for the least squared error (search = false: s = amax / 7),
// nibbles packed two per byte (even column low)
void quant_rows_g4(const bf16_t* w, int N, int K, int gs, uint8_t* q, float* s, hipStream_t st, bool search = true);
// (grid-stride, at most max_wg workgroups as bf16_rows_to_f32)
void dequant_rows_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out, int max_wg, hipStream_t st);
// out[m, n] += sum_j w[m, j] * (sel[m * k + j] ? b : a)[(m * k + j) * lds + n]
void moe_combine2(const float* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st);
// the same with the GPU experts' rows a in bf16 (opt-in, sched::lossy().moe_bf16; N and lds even); sel = nullptr: all
// rows from a
void moe_combine2(const bf16_t* a, const float* b, const uint8_t* sel, int64_t lds, const float* w, int M, int k, int N,
                  float* out, int64_t ldo, hipStream_t st);
// dst[i] = src[idx[i]] rows of bf16 (row length K, strides lds / ldd)
void gather_bf16(const bf16_t* src, int64_t lds, const int* idx, int n, int K, bf16_t* dst, int64_t ldd, hipStream_t st);
// out[idx[i]] += w[i] * y[i] (fp32 rows of length N)
void scatter_add_w(const float* y, int64_t ldy, const int* idx, const float* w, int n, int N, float* out, int64_t ldo,
                   hipStream_t st);

// ---- Qwen4 gated hyper-connections (S residual streams of H, fp32 [M][S*H]) ----
// nb = bf16(RMSNorm per stream * w) (w = 1 + weight), rs [M][S] = the per-stream rsqrt factors
void hc_norm(const float* x, int M, int S, int H, const float* w, float eps, bf16_t* nb, float* rs, hipStream_t st);
// d [M][ldd] = [mix-down (R) | inject (S)] projections: a = bf16(silu(d / S)) [M][R], inj = 2 sigmoid(d[R + s] / S)
// (inj may be null)
void hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj, hipStream_t st);
// mixed[m][h] = mean_s sigmoid(u[m][sH + h]) * x[m][sH + h] * rs[m][s] * w[sH + h]
void hc_mix(const float* x, const float* u, const float* rs, const float* w, int M, int S, int H, float* mixed, hipStream_t st);
// x[m][sH + h] += o[m][h] * inj[m][s]
void hc_inject(float* x, const float* o, const float* inj, int M, int S, int H, hipStream_t st);

// ---- Qwen4 per-layer n-gram embedding injection (PLE) ----
struct PleA {
  float* x = nullptr; int M = 0, S = 0, H = 0;           // residual streams (updated)
  const float* key = nullptr; const float* value = nullptr;  // [M][S*H], [M][H]
  const float* wk = nullptr; const float* wq = nullptr; const float* wc = nullptr;  // norm weights (1 + w) [S*H]
  const float* conv_w = nullptr;                          // [S*H][4]
  float* state = nullptr; int64_t state_stride = 0;          // per slot [3 * dil][S*H]
  const int* slot = nullptr; const int* r0 = nullptr;     // per row: slot, first row of its segment
  float eps = 1e-6f; int dil = 3;
  float* gv = nullptr; float* gvn = nullptr;              // scratch [M][S*H]
};
void ple_gate(const PleA& a, hipStream_t st);
void ple_conv(const PleA& a, hipStream_t st);
// shift each segment's rows into its slot's conv state (after ple_conv)
void ple_state(const PleA& a, const int* seg_slot, const int* seg_r0, const int* seg_n, int nseg, hipStream_t st);

// ---- Qwen4 QSA indexer (sparse attention over 4-token compressed key blocks) ----
// index_qk_proj rows [M][(nh + 1) * D] bf16 (nh query heads, one key head; D = 128). Compressed keys per slot
// kc [slot][groups][D] fp32 = RoPE(RMSNorm(mean of the group's 4 raw keys) (1 + kw), at the group's first position);
// tail [slot][4][D] fp32 = raw keys of the current incomplete group.
struct QsaKeyA {
  const bf16_t* qk = nullptr; int64_t ldqk = 0;
  int nh = 4, D = 128, rot = 64;
  const float* kw = nullptr; float eps = 1e-6f;
  const float* inv_freq = nullptr;  // [rot / 2]
  float* kc = nullptr; int64_t kc_stride = 0;
  float* tail = nullptr; int64_t tail_stride = 0;
  // groups completed in this pass: slot, group, position and row of the chunk's first token
  const int* g_slot = nullptr; const int* g_idx = nullptr; const int* g_start = nullptr; const int* g_r0 = nullptr;
  int ng = 0;
  // rows written to the tail: row, slot, position
  const int* t_row = nullptr; const int* t_slot = nullptr; const int* t_pos = nullptr;
  int nt = 0;
};
void qsa_keys(const QsaKeyA& a, hipStream_t st);
// queries of rows that need selection: qn [R][nh][D] fp32 = RoPE(RMSNorm(q) (1 + qw)) at pos; then scores
// s[r][g] = sum_h relu(qn_h . kc[g]) / sqrt(D) for g < ng_row[r], and the selected cache positions per row
// (top `budget_groups` groups, ties to the lower index, expanded to 4 tokens, + the incomplete group's tokens):
// idx [R][idx_ld], cnt [R]
struct QsaSelA {
  const bf16_t* qk = nullptr; int64_t ldqk = 0;
  int nh = 4, D = 128, rot = 64;
  const float* qw = nullptr; float eps = 1e-6f;
  const float* inv_freq = nullptr;
  const float* kc = nullptr; int64_t kc_stride = 0;
  const int* row = nullptr; const int* slot = nullptr; const int* pos = nullptr;  // per selected row
  int R = 0, max_groups = 0, budget_groups = 512;
  float* qn = nullptr;       // scratch [R][nh][D]
  float* scores = nullptr;   // scratch [R][max_groups]
  int* idx = nullptr; int64_t idx_ld = 0; int* cnt = nullptr;
};
void qsa_select(const QsaSelA& a, hipStream_t st);

// ---- fused decode-time hyper-connection (M <= 8, 16-bit activations; bit-identical to hc_norm + GEMVs + hc_act +
// hc_mix): hc_down: d = di(bf16(RMSNorm_s(x) * wn)) and rs; hc_up_mix: mixed = mean_s sigmoid(up(bf16(silu(d / S))))
// * x * rs * wn, inj = 2 sigmoid(d[R + s] / S) (when inj != null)
struct HcFusedA {
  const float* x = nullptr; int M = 0, S = 0, H = 0;
  const float* wn = nullptr; float eps = 1e-6f;
  const void* wd = nullptr; DT wtd = DT::BF16; const float* swd = nullptr; int Nd = 0;  // di [Nd][S*H]
  const void* wu = nullptr; DT wtu = DT::BF16; const float* swu = nullptr; int R = 0;   // up [S*H][R]
  float* d = nullptr; float* rs = nullptr; float* mixed = nullptr; float* inj = nullptr;
};
bool hc_fused_supported(DT wtd, DT wtu, int M, int S, int H, int R);
void hc_down(const HcFusedA& a, hipStream_t st);
void hc_up_mix(const HcFusedA& a, hipStream_t st);

// ---- sampling support: per-token logit penalties and per-row top-K (K <= 1024) ----
// x[row][tok] = (x > 0 ? x * a : x * b) + c for each listed (row, tok)
void logit_penalties(float* x, int64_t ldx, const int* row, const int* tok, const float* a, const float* b, const float* c,
                     int n, hipStream_t st);
// the K largest of each row (ties to the lower index), in index order: val [R][K], idx [R][K]. scratch:
// topk_scratch_bytes(R, V) bytes (0 -> the one-block kernel; also used when the scratch is null)
size_t topk_scratch_bytes(int R, int V);
void topk_rows(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, void* scratch, hipStream_t st);
void topk_rows_ref(const float* x, int64_t ldx, int R, int V, int K, float* val, int* idx, hipStream_t st);  // one block per row

}  // namespace kern
