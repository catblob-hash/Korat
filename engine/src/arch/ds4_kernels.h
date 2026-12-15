// Kernels of the DeepSeek-V4.1 engine (src/ds4). Numerics follow the official inference code (inference/model.py,
// kernel.py): activations into FP8 / FP4 linears are fake-quantised to FP8 E4M3 with a power-of-two scale per 32
// elements (act_quant), weights are FP8 E4M3 with an E8M0 scale per 32x32 block or MXFP4 (E2M1 + E8M0 per 32 along
// K). Every product of those operands is exact in fp32, so the GEMVs below accumulate exact products in fp32 (only
// the summation order differs from the official per-32 promotion) and round the result to bf16 where the reference
// does.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

typedef uint16_t bf16_t;

namespace kern::ds4 {

// weight formats
enum class WF : int {
  FP8B = 0,   // e4m3 [N][K] + e8m0 scale [ceil(N/32)][K/32]
  FP4 = 1,    // e2m1 codes [N][K/2] (low nibble = even k) + e8m0 scale [N][K/32]
  BF16 = 2,   // bf16 [N][K]
};
struct W {
  const uint8_t* w = nullptr;
  const uint8_t* s = nullptr;
  WF f = WF::BF16;
  int N = 0, K = 0;
  int64_t ldw = 0;  // bytes per weight row (0 = packed)
  int64_t lds = 0;  // bytes per scale row (0 = packed)
};

// y[m][n] = sum_k x[m][k] W[n][k] for M <= 8 rows. x bf16 (row stride ldx elements) or fp32 (x_f32). Output bf16
// (rounded) or fp32, stored or added (add_f32). xgrp > 0: block-diagonal weights, row n reads the x segment
// (n / xgrp) * K .. + K (wo_a: 8 groups of 1024 rows over 4096 inputs each).
struct GemvA {
  const bf16_t* x = nullptr; const float* xf = nullptr; int64_t ldx = 0;
  W w;
  int M = 0;
  int xgrp = 0;
  bf16_t* ob = nullptr; float* of = nullptr; int64_t ldo = 0;
  bool add = false;  // of[m][n] += y
  bool qx = false;   // x is raw bf16: apply act_quant (block 32, ue8m0) on the fly (M = 1, FP8B only)
};
void gemv(const GemvA& a, hipStream_t st);
bool gemv_qx_ok(const W& w, int M, int xgrp);  // the fused act_quant path applies
// up to 8 independent GEMVs of the same shape and format (one expert each) in one launch; same numerics as gemv
// (bf16 x, no fused act_quant)
struct GemvBatch {
  GemvA a[8];
  int n = 0;
};
void gemv_batch(const GemvBatch& b, hipStream_t st);

// MXFP4 row-major e8m0 scales sc [N][nb] -> the kern::gemm MXF4 layout: wsc [nb][N] = s - ref[n] + 127 with
// ref[n] = max_b s - 13, sw[n] = 2^(ref[n] - 127). Rows spanning more than 27 binades set *bad = 1.
void mxf4_pack(const uint8_t* sc, int N, int nb, uint8_t* wsc, float* sw, int* bad, hipStream_t st);
// FP8 block-scaled / FP4 weights -> bf16 [N][K] (exact), for prefill GEMMs through kern::gemm_bf16
void dequant_bf16(const W& w, bf16_t* out, hipStream_t st);
// descriptors of n equally strided kern::gemm_grouped problems built on the device (no host staging): problem i
// reads x + i xs, w + i ws, block scales wsc + i wscs (bytes; wsc may be null), writes out + i os, M rows,
// workgroups from i * tiles
void grouped_probs(void* probs, int n, const void* x, int64_t xs, const void* w, int64_t ws, const uint8_t* wsc, int64_t wscs,
                   void* out, int64_t os, int M, int tiles, hipStream_t st);

// act_quant(block 32, ue8m0): y = bf16(e4m3(clamp(x / s, +-448)) * s), s = 2^ceil(log2(max(amax, 1e-4) / 448)).
// y may alias x. x fp32 (xf) or bf16.
void act_quant(const bf16_t* x, const float* xf, int64_t ldx, int M, int K, bf16_t* y, int64_t ldy, hipStream_t st);
// fp4_act_quant in place (fake quantisation): block 32 with an E8M0 scale (indexer q / k) or block 16 with an E4M3
// scale (compressed KV)
void fp4_quant(bf16_t* x, int64_t ldx, int M, int K, bool e4m3_block16, hipStream_t st);

// y = bf16(rms(x) * w) per row (x bf16, w fp32 [K])
void rmsnorm(const bf16_t* x, int64_t ldx, int M, int K, const float* w, float eps, bf16_t* y, int64_t ldy, hipStream_t st);

// ---- hyper-connections (4 copies of the residual stream h [M][4][D] bf16) ----
// partial dot products of hc_mixes: part[m][s][0..23] = sum over K slice s of xf * fn[j], part[m][s][24] = sum xf^2
// (xf = h flattened [4D] as fp32), then hc_finish: mixes = dot * rsqrt(mean + eps) -> sinkhorn -> pre [M][4],
// post [M][4], comb [M][4][4] (comb[j][k], j = input copy, k = output copy)
int hc_mix_slices(int D);
void hc_mix_partial(const bf16_t* h, int M, int D, const float* fn, float* part, hipStream_t st);
void hc_finish(const float* part, int M, int D, int slices, const float* scale, const float* base, float eps,
               float hc_eps, int iters, float* pre, float* post, float* comb, hipStream_t st);
// x[m] = bf16(rms(bf16(sum_j pre[m][j] h[m][j])) * w)
void hc_pre_norm(const bf16_t* h, const float* pre, int M, int D, const float* w, float eps, bf16_t* x, hipStream_t st);
// x[m] = bf16(sum_j pre[m][j] h[m][j]) (no norm)
void hc_pre(const bf16_t* h, const float* pre, int M, int D, bf16_t* x, hipStream_t st);
// h[m][k] = bf16(post[m][k] y[m] + sum_j comb[m][j][k] h[m][j]) (in place), y bf16 [M][D]
void hc_post(bf16_t* h, const bf16_t* y, const float* post, const float* comb, int M, int D, hipStream_t st);
// h[m][j] = emb[m] for j < 4
void hc_expand(const bf16_t* emb, int M, int D, bf16_t* h, hipStream_t st);

// ---- RoPE on the last 64 dims (adjacent pairs) of rows [M][H][Dh] bf16, position pos0 + m * pstride (or pos[m]),
// frequencies freq[32] (fp32, YaRN applied); inverse = conjugate rotation ----
void rope(bf16_t* x, int64_t ldx, int M, int H, int Dh, const float* freq, int pos0, int pstride, const int* pos,
          bool inverse, hipStream_t st);

// ---- window KV: rows kv [M][512] bf16 (normed, roped, fake fp8) -> ring[(pos0 + m) % R] ----
void ring_write(const bf16_t* kv, int M, int D, bf16_t* ring, int R, int pos0, hipStream_t st);

// ---- CSA sparse attention (K = V, one 512-d row per key) ----
// query m at position pos0 + m attends to window positions max(0, p - win + 1) .. p (ring rows p % R) and to the
// compressed rows comp[cidx[m][j]] for j < nc with cidx >= 0. Softmax over all of them plus a per-head sink, one
// pass in fp32, P rounded to bf16 for the value product (as the official kernel).
struct AttnA {
  const bf16_t* q = nullptr;        // [M][H][D]
  const bf16_t* ring = nullptr; int R = 0, win = 128;
  const bf16_t* comp = nullptr;     // [C][D]
  const int* cidx = nullptr; int nc = 0; int64_t ldc = 0;  // [M][ldc]
  const float* sink = nullptr;      // [H]
  int M = 0, H = 64, D = 512, pos0 = 0;
  // official kernel blocking (kernel.py sparse_attn: online softmax over 64-slot blocks of the index list): queries
  // before pf_len were in the prompt's prefill call (window slots 0.., compressed from slot min(pf_len, win)), later
  // ones are decode steps (window = the ring oldest first, filled slots at the end; compressed from slot win)
  int pf_len = 0;
  float scale = 0.f;
  const float* rope_inv = nullptr;  // non-null: inverse RoPE of the output's last 64 dims (freq[32]) at its position
  bf16_t* out = nullptr;            // [M][H][D]
  float* scratch = nullptr;         // attn_scratch floats
  // sparse_attn: 0 = per-lane fp32 chains (k_sparse_attn); 1 = WMMA: same softmax blocking and roundings, the dot
  // products and row sums in another fp32 order
  int mma = 0;
};
size_t attn_scratch(int M, int H, int D, int win, int nc);
void sparse_attn(const AttnA& a, hipStream_t st);

// ---- compressor (ratio 2): pooled[g] = sum_r kv[2g + r] softmax_r(score[2g + r]) per channel, latent =
// bf16(rms(bf16(pooled)) * w). rows of group g: row 2g - base of (kv, sc) [rows][D] fp32 where base = first
// position held; the caller passes the groups to complete (g0 .. g0 + ng - 1).
void compress_pool(const float* kv, const float* sc, int64_t ld, int first_pos, int g0, int ng, int D, const float* w,
                   float eps, bf16_t* latent, hipStream_t st);

// ---- indexer ----
// score[m][j] for j < ncomp (row stride lds): bf16(sum_h bf16(relu(bf16(q[m][h] . k[j])) * wt[m][h])), -inf where
// j >= vis[m] = (pos0 + m + 1) / ratio or the candidate block mask says no (cand [M][ldcand] bytes per block of 8).
struct IdxScoreA {
  const bf16_t* q = nullptr;   // [M][32][128] fake fp4
  const bf16_t* k = nullptr;   // [ncomp][128] fake fp4
  const bf16_t* wt = nullptr;  // [M][32] (weights_proj * scale, bf16)
  int M = 0, H = 32, D = 128, ncomp = 0, ratio = 1, pos0 = 0;
  const uint8_t* cand = nullptr; int64_t ldcand = 0;
  float* score = nullptr; int64_t lds = 0;
  // decode fusion: q is raw (before rope + fp4_quant: both applied on load, as the separate kernels), wt raw (times
  // wt_scale, rounded to bf16 on load)
  const float* qfreq = nullptr;
  float wt_scale = 0.f;
};
void index_score(const IdxScoreA& a, hipStream_t st);
// per row: indices of the min(k, finite) largest scores (ties to the lower index), ascending, -1 padded to ldi (k <= ldi)
void topk_sorted(const float* score, int64_t lds, int M, int n, int k, int* idx, int64_t ldi, hipStream_t st);
// candidate blocks: blk = max over blocks of `bs` scores, the block holding position vis-1 pinned in, top `nb` blocks
// with a finite score -> cand [M][ldcand] (1 = keep)
void candidate_blocks(const float* score, int64_t lds, int M, int n, int ratio, int pos0, int bs, int nb, uint8_t* cand,
                      int64_t ldcand, float* scratch, hipStream_t st);

// ---- engram ----
// rows [M][24] row ids -> e [M][24 * 256] bf16 = bf16(fp8 row * e8m0 scale) from host-gathered raw rows
// (rw [M*24][256] e4m3, rs [M*24][8] e8m0)
void engram_dequant(const uint8_t* rw, const uint8_t* rs, int nrows, bf16_t* e, hipStream_t st);
// h[m][j] = bf16(h + sigmoid(signed_sqrt(dot)) * value), kv [M][5 * D] bf16 (4 keys then the value), w = qw * kw
void engram_gate(bf16_t* h, const bf16_t* kv, const float* w, int M, int D, float eps, hipStream_t st);

// ---- MoE ----
// logits fp32 [M][E] -> s = sqrt(softplus(logits)); idx = top-k of s + bias; w = s[idx] / (sum + 1e-20) * scale
void moe_route(const float* logits, const float* bias, int M, int E, int k, float scale, int* idx, float* w,
               hipStream_t st);
// h = bf16(wt * silu(min(g, lim)) * clamp(u, +-lim)) then act_quant -> xq [M][F]; gu = [M][2F] (gate | up) bf16
// (or separate pointers); wt per row (nullptr = 1)
void swiglu_quant(const bf16_t* g, const bf16_t* u, int64_t ldgu, int M, int F, float lim, const float* wt,
                  bf16_t* xq, int64_t ldx, hipStream_t st);
// the same over up to 8 row segments [a, a + n) (rows and routing weights wt indexed absolutely)
struct RowSegs {
  int a[8], n[8];
  int cnt = 0;
};
void swiglu_quant_segs(const bf16_t* g, const bf16_t* u, int64_t ldgu, const RowSegs& sg, int F, float lim, const float* wt,
                       bf16_t* xq, int64_t ldx, hipStream_t st);
// y[t][c] += sum_j float(eo[pidx[t * k + j]][c]) for j = 0..k-1 in order (deterministic expert combine)
void moe_combine(const bf16_t* eo, int64_t lde, const int* pidx, int T, int k, int N, float* y, int64_t ldy, hipStream_t st);
// y[m] += float(src[m]) for bf16 rows (row map: dst row of src row i = rows[i], or i)
void add_bf16_f32(const bf16_t* src, int64_t lds, const int* rows, int n, int N, float* y, int64_t ldy, hipStream_t st);
void f32_to_bf16_rows(const float* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st);
void gather_rows_bf16(const bf16_t* src, int64_t lds, const int* rows, int n, int N, bf16_t* dst, int64_t ldd,
                      hipStream_t st);

// x = bf16(x * s)
void scale_bf16(bf16_t* x, int64_t n, float s, hipStream_t st);

// ---- sampling ----
void argmax_rows(const float* x, int64_t ldx, int M, int V, int* out, hipStream_t st);

// =====================================================================================================================
// One-token decode (arch/ds4_dec.hip): few, fused launches. Every launch costs ~4 us of GPU time on its own here, so a
// layer runs as ~12 kernels instead of ~40. The rounding points are those of the separate kernels above.
// =====================================================================================================================

// ---- grouped M = 1 GEMV: up to 8 matrices of one weight format (BF16 STORE segments may join an FP8B group) ----
// Per row the same arithmetic as gemv() (lane l takes 16-byte chunks l, l + 32, ..., fp32 chain per lane, wave sum),
// so the rows per wave, the chunks in flight and non-temporal loads (GemvPlan) never change a bit.
enum GEpi : int {
  GE_STORE = 0,   // ob[n] = bf16(y[n]) or of[n] = y[n]
  GE_SWIGLU = 1,  // rows [0, N/2) gate, [N/2, N) up: ob[j] = bf16(wt * silu(min(g, lim)) * clamp(u, +-lim)) of the
                  // bf16-rounded g, u (swiglu_quant without the act_quant: the consumer applies it with qx)
  GE_ROPE = 2,    // as STORE, then rows 448..511 of every 512-row head rotated (rope) at pos
};
struct GSeg {
  W w;                        // w.f = the group's format, or BF16 in an FP8B group (plain x, GE_STORE)
  const bf16_t* x = nullptr;  // [K], or [N / xgrp][K] with xgrp
  int xgrp = 0;
  bool qx = false;            // act_quant x on the fly (FP8B / FP4; once per workgroup, into LDS)
  int epi = GE_STORE;
  bf16_t* ob = nullptr;
  float* of = nullptr;
  float wt = 1.f, lim = 0.f;  // GE_SWIGLU
  int pos = 0;                // GE_ROPE
  const float* freq = nullptr;
  int wg0 = 0;                // (set by gemv_group)
};
enum GTail : int { GT_NONE = 0, GT_ATTN_IN = 1, GT_ROUTE = 2, GT_QUANT = 3 };
// run by the group's last workgroup once every output is written:
// GT_QUANT: act_quant in place of every GE_SWIGLU segment's output (N / 2, a multiple of 32) by that segment's last
//           workgroup (counter[segment]): the consumer reads it without qx (one quantisation instead of one per
//           consumer workgroup)
// GT_ATTN_IN: qr = rmsnorm(qa) * qnorm; kv = act_quant(rope(rmsnorm(kv) * kvnorm)) -> kv and ring_row
struct TailAttnIn {
  const bf16_t* qa = nullptr;
  const float* qnorm = nullptr;
  bf16_t* qr = nullptr;
  int qdim = 0;
  bf16_t* kv = nullptr;
  const float* kvnorm = nullptr;
  const float* freq = nullptr;
  int pos = 0, kvdim = 0;
  bf16_t* ring_row = nullptr;
  float eps = 0.f;
};
// GT_ROUTE: moe_route of n routers' logits [n][E] (router r: bias[r] -> idx[r][k], w[r][k])
struct TailRoute {
  const float* logits = nullptr;
  const float* bias[2] = {nullptr, nullptr};
  int* idx[2] = {nullptr, nullptr};
  float* w[2] = {nullptr, nullptr};
  int n = 0, E = 0, k = 0;
  float scale = 0.f;
};
// the sinkhorn finish of a one-token hc step from its summed mixes (hc_finish for one row). hc_dec can leave it to
// the next GEMV group (HcDecA::mix_out): its outputs only feed the following hc step, so it runs in an extra
// workgroup beside that group's rows instead of on the critical path.
struct HcFin {
  const float* mix = nullptr;  // [25]; nullptr = nothing to finish
  const float* scale = nullptr;
  const float* base = nullptr;
  float eps = 0.f, hc_eps = 0.f;
  int iters = 0, D = 0;
  float* pre = nullptr;
  float* post = nullptr;
  float* comb = nullptr;
};
struct GGemv {
  GSeg s[8];
  int n = 0;
  int tail = GT_NONE;
  TailAttnIn ta;
  TailRoute tr;
  unsigned* counter = nullptr;  // with a tail: a device counter at 0 (left at 0); GT_QUANT: one per segment
  HcFin fin;                    // the previous hc step's finish (workgroup 0 when fin.mix is set)
  int nwg = 0, kqx = 0;         // (set by gemv_group; kqx: LDS staging of the qx segments' x, bf16 elements)
};
// Launch plan (runtime/sched ds4_gemv_plan): rows per wave, 16-byte chunks per lane in flight, non-temporal weight
// loads; a choice without an instantiated variant falls back to 2 x 2 (instantiated: FP8 8x1 4x2 2x2 1x2, MXFP4 1x4
// 2x2 2x4, bf16 1x2 2x2).
struct GemvPlan {
  int rpw = 2, unroll = 2;
  bool nt = true;
};
// what the plan depends on: the weight format (WF), rows of the whole launch, the longest row, SwiGLU / RoPE outputs
// (pairs: an even row count per wave)
struct GemvShape {
  int fmt = 0;
  int64_t rows = 0;
  int kmax = 0;
  bool pairs = false;
};
// checks the segments (aborts on an unsupported group) and returns their shape
GemvShape gemv_group_shape(const GGemv& g);
void gemv_group(GGemv& g, const GemvPlan& p, hipStream_t st);

// ---- one token's hyper-connection step between sublayers ----
// h' = post(h): none, y, or y = bf16(sum_j eo[j] + so) (the MoE combine: experts in order, then the shared expert);
// h'[k] = bf16(post_prev[k] y + sum_j comb_prev[j][k] h[j]). Then the mixes of h' -> pre / post / comb (sinkhorn) and
// x = bf16(rms(bf16(sum_j pre_x[j] h'[j])) * w), xq = act_quant(x) (optional).
struct HcDecA {
  const bf16_t* h = nullptr;
  bf16_t* h_out = nullptr;  // h' (post != 0; not h)
  int D = 0;
  int post = 0;             // 0 none, 1 y, 2 MoE combine
  const bf16_t* y = nullptr;
  const bf16_t* eo[8] = {};
  int neo = 0;
  const bf16_t* so = nullptr;
  const float* post_prev = nullptr;
  const float* comb_prev = nullptr;
  bool post_only = false;   // only h' (engram layers apply the engram before the mixes)
  const float* fn = nullptr;  // nullptr: no mixes (final norm)
  const float* scale = nullptr;
  const float* base = nullptr;
  float eps = 0.f, hc_eps = 0.f;
  int iters = 0;
  float* pre = nullptr;
  float* post_o = nullptr;
  float* comb = nullptr;
  const float* pre_x = nullptr;
  const float* w = nullptr;
  bf16_t* x = nullptr;
  bf16_t* xq = nullptr;
  // workgroups = partial-sum slices of the mixes (20: hc_mix_partial's order, bit-identical; 40 / 80: another order)
  int slices = 20;
  float* part = nullptr;     // [slices][25]
  float* v = nullptr;        // [D]
  unsigned* counter = nullptr;
  float* mix_out = nullptr;  // set: the summed mixes go there and the finish is left to a GGemv's HcFin
};
void hc_dec(const HcDecA& a, hipStream_t st);

// ---- one query's sparse attention (M = 1) in two launches, bit-identical to sparse_attn: every score (head, entry)
// as its fp32 chain over the 512 dims (8 heads x 32 entries per workgroup), then per 8 heads x 64 dims the online
// softmax over the 64-slot blocks (same lanes, same wave reductions) and P.V in sparse_attn's row order. Needs
// a.scratch (attn_dec_scratch floats: the scores).
size_t attn_dec_scratch(int H, int win, int64_t ldc);
void sparse_attn_dec(const AttnA& a, hipStream_t st);
size_t hc_dec_scratch_floats(int D, int slices);

}  // namespace kern::ds4
