#include "runtime/sched/attn.h"
#include <algorithm>
#include <cstdlib>

namespace korat::sched {

namespace {

int g_attn_override = -1;

// pre3 (arch/llm_attn.hip k_attn_pre3). 9070 XT, kforge exp/attn2 sweeps 2026-12-09, chosen by cycles (clocks pinned
// at 2390 MHz, kforge obs --perf pin): 16 waves of 256 VGPRs per workgroup (LDS 17 KB); hb 4 x qb 4 for g 4 (9B),
// 8 x 2 for g 8 (35B: equal to 4 x 4 within 0.5%), 2 x 8 for g 6 (27B: 6 x 2 takes 1.4x the cycles, the K tile is
// shared by fewer query groups); 3 x 4 for odd multiples of 3. The shift saves 2-6% of the cycles on every measured
// shape (S 2048-32768, first and later chunks); it draws ~8% more power, so at the 304 W cap (clocks free) it loses
// ~1% of wall time on short first chunks - the cycle count is the target (the clock is the power budget's business).
// The shifted 3 x 4 spills, so g 3 / 9 / 15 run unshifted. Other RDNA4 cards have the same VGPR / LDS per WGP, so the
// same shapes (not measured).
void pre3_shape(int g, kern::AttnPrePlan& p) {
  if (g % 8 == 0) p.hb = 8, p.qb = 2;
  else if (g % 4 == 0) p.hb = 4, p.qb = 4;
  else if (g % 2 == 0) p.hb = 2, p.qb = 8;
  else p.hb = 3, p.qb = 4;
  static const int force = getenv("KORAT_ATTN_PRE_SHIFT") ? atoi(getenv("KORAT_ATTN_PRE_SHIFT")) : -1;
  p.shift = p.hb != 3 && force != 0;
}

// Ring kernel (k_attn_ring): hb heads of one kv head x qb groups of 16 queries per workgroup. The waves share no data,
// so the shape only orders the work: 1x1 / 2x1 / 2x2 within 1% of each other, 16-wave groups ~5% slower (kforge
// exp/attn2). Instantiated: 1x1, 2x1, 4x1.
void ring_shape(int g, kern::AttnPrePlan& p) {
  p.hb = g % 2 == 0 ? 2 : 1;
  p.qb = 1;
}

// splits of the per-key decode kernel: 64 keys each, at most 64
int dec_splits(int max_len) {
  const int s = (max_len + 63) / 64;
  return s < 1 ? 1 : (s > 64 ? 64 : s);
}

// WMMA decode kernel: waves per launch - few long runs of pages beat many short ones (gfx1201, 9B 4 kv heads, b1 ctx
// 32768: 64 waves 0.231 ms, 96 0.233, 256 0.251, 512 0.278, 2048 0.313; ctx 131072: 96 0.864 ms = 620 GB/s); below
// ~64 the card idles. The same target on every GPU: the split count sets the merge order.
int dec_wsplits(int items, int kv_heads, int max_len, int* ppw) {
  static const int target = getenv("KORAT_ATTN_DEC_WAVES") ? atoi(getenv("KORAT_ATTN_DEC_WAVES")) : 96;
  const int np = std::max(1, (max_len + kern::KV_PAGE - 1) / kern::KV_PAGE);
  const int units = std::max(1, items * std::max(1, kv_heads));
  int ns = std::min({(target + units - 1) / units, np, 256});
  ns = std::max(ns, 1);
  const int pw = (np + ns - 1) / ns;
  if (ppw) *ppw = pw;
  return (np + pw - 1) / pw;
}

}  // namespace

int dit_attn_cfg(const kern::AttnArgs& a) {
  if (g_attn_override >= 0) return g_attn_override;
  if (a.v_trans) return a.Mq > 64 ? (a.qk8 ? 2 : 1) : 0;
  return a.Mq > 64 ? 1 : 0;
}

void attention_set_override(int cfg) { g_attn_override = cfg; }

namespace {
int g_ring_override = -2;
// Ring variant per Q.K type (gen_dit_ring.py VARIANTS order): bf16 R16 x batches of 8, int8 R8 x 4. 9070 XT, test_kernels
// dringt at kforge obs --perf pin 2026-12-10, kernel alone vs k_attn_vt: bf16 0.877-0.918x, int8 0.859-0.906x (Qwen 4096 q
// x 8292 keys 32 heads, MOSS 4173 joint 24 heads, Krea 4352 joint 48 / 12 kv heads); the other variants 0.90-0.99x.
constexpr int RING_BF = 5, RING_I8 = 2;
// Head dim 256 (gen_dit_ring256.py VARIANTS order): R10 B2, R8 B2 up to 512 keys. 9070 XT, test_kernels dring256t at auto
// clocks 2026-12-15, kernel alone vs k_attn<256>: 0.35x at 1280-16640 keys x 18 heads (R10 = R8 within 1%, B1 +5%);
// R8 B2 0.25-0.44x at 32-512 keys x 8 heads, R10 up to 25% slower there.
constexpr int RING_256 = 0, RING_256_SHORT = 1;
}  // namespace

// The ring reads a tiled copy of K / V^T made per call (2 bytes moved per byte of K / V): worth it where the kernel's
// ~8-14% outweighs that pass. Its share falls with the queries per key (Mq) times the heads sharing a kv head, and the
// pass runs ~2x faster while K / V stay in the MALL (64 MB on the 9070 XT). Measured (full path, pinned): Qwen-like
// Mq*G 4096 with 136 MB of tiles +3.4% / +4.6% (bf16 / int8: stays on k_attn_vt), MOSS 4173 with 51 MB -2.4% / -3.8%,
// Krea 17408 -6.2% / -7.2%. Elsewhere the same rule against that GPU's MALL (device::mall). Producers writing the tiled
// layout themselves would make it a win everywhere (not done).
static bool ring_pays(const kern::AttnArgs& a) {
  const int64_t mg = (int64_t)a.Mq * a.heads_per_kv;
  if (mg >= 6144) return true;
  const size_t mall = device::mall() ? device::mall() : uint64_t(64) << 20;
  return mg >= 2048 && kern::attention_ring_scratch(a) <= mall;
}

// Head dim 256: the ring pays at every length, the per-call copy of K + V^T included (dring256t, full path vs k_attn<256>:
// 0.37-0.39x at 1280-16640 keys, 0.31-0.68x at 512 down to 32 keys); the producer writing K tiled (Ideogram) saves
// a further ~45% of the copy.
static int ring256_variant(const kern::AttnArgs& a) { return a.lenA <= 512 ? RING_256_SHORT : RING_256; }

int dit_attn_ring(const kern::AttnArgs& a, int cfg) {
  static const int env = getenv("KORAT_DIT_RING") ? atoi(getenv("KORAT_DIT_RING")) : -2;
  if (!kern::attention_ring_ok(a)) return -1;
  if (a.d == 256) {  // the plain head-dim-256 kernel's bits whatever cfg says
    if (g_ring_override != -2) return g_ring_override;
    if (env != -2) return env;
    return ring256_variant(a);
  }
  if (!(a.qk8 ? cfg == 2 : (cfg == 0 || cfg == 1))) return -1;  // only where it has cfg's bits
  if (g_ring_override != -2) return g_ring_override;
  if (env != -2) return env;
  return ring_pays(a) ? (a.qk8 ? RING_I8 : RING_BF) : -1;
}

void attention_ring_set_override(int v) { g_ring_override = v; }

kern::AttnPrePlan attn_pre_plan(const kern::AttnPreA& a) {
  static const int env_kernel = getenv("KORAT_ATTN_PRE") ? atoi(getenv("KORAT_ATTN_PRE"))
                                : getenv("KORAT_ATTN_PRE_OLD") ? 1 : 4;
  kern::AttnPrePlan p;
  p.kernel = a.kernel ? a.kernel : env_kernel;
  if (a.kv.kv_heads <= 0 || a.heads % a.kv.kv_heads) return p;  // unsupported: kern::attn_prefill says so
  const int g = a.heads / a.kv.kv_heads;
  if (p.kernel == 4) ring_shape(g, p);
  else if (p.kernel == 1) p.hb = g % 4 == 0 ? 4 : g % 3 == 0 ? 3 : 2, p.qb = 1;
  else pre3_shape(g, p);
  return p;
}

kern::AttnDecPlan attn_dec_plan(const kern::AttnDecA& a) {
  static const bool old = getenv("KORAT_ATTN_DEC_OLD") != nullptr;
  kern::AttnDecPlan p;
  if (!old && kern::attn_decode_w_ok(a)) {
    p.w = true;
    p.ns = dec_wsplits(a.items, a.kv.kv_heads, a.max_len, &p.ppw);
  } else {
    p.ns = dec_splits(a.max_len);
  }
  return p;
}

int attn_dec_splits_max(int items, int kv_heads, int max_len) {
  return std::max(dec_splits(max_len), dec_wsplits(items, kv_heads > 0 ? kv_heads : 1, max_len, nullptr));
}

int gdn_dec_path(int M, int nv) {
  static const int env = getenv("KORAT_GDN_DEC") ? atoi(getenv("KORAT_GDN_DEC")) : -1;
  if (env >= 0) return env;
  // fused at 64 columns a block up to 16 head rows (M x nv) per WGP, then the two kernels. 2026-12-15, 9070 XT,
  // korat_graph, nv 32 / 48, M 1..32 (path 0 / 2 / 3, us): b1 14.2 / 11.9 / 11.7 (nv 48: 17.8 / 15.8 / 15.8), b8 nv 48
  // 101.8 / 92.8 / 94.2; path 2 is best or within 0.5% through M nv 512, path 0 from 768 (b32: 237.9 / 239.2); the
  // 32-column blocks (path 1) read state rows in 128-byte pieces and fall behind from b2 (b32 nv 32: 337 us)
  return (int64_t)M * nv <= int64_t(16) * device::gpu().wgps ? 2 : 0;
}

// VAE flash attention. sq (rounding, by shape): the shared-Q layout on every shape; it is faster than sq = false (with
// the nqb below) everywhere measured but D 512 x P 6144 (+2.6%). nqb (same bits): a workgroup of 8 query blocks does
// 128 queries per WGP per round; 4 takes ~1.15x the time per query (twice the K / V^T streams; D 512 at 210 VGPRs fits
// one workgroup per WGP, D 384 two) but rounds in steps of 64 queries per WGP, which wins on partly filled grids.
// 2026-12-11, 9070 XT pinned 2370 MHz (kforge 2026-12-11-vae-flash-shared-q), P 1024 .. 36864: this rule picks the
// faster nqb on 13 of 14 shapes (D 384 x P 36864: 8, 1.5% slower than 4).
kern::VaeFlashPlan vae_flash_plan(int D, int P) {
  static const int env_sq = getenv("KORAT_VAE_FLASH_SQ") ? atoi(getenv("KORAT_VAE_FLASH_SQ")) : -1;
  static const int env_nqb = getenv("KORAT_VAE_FLASH_NQB") ? atoi(getenv("KORAT_VAE_FLASH_NQB")) : 0;
  kern::VaeFlashPlan p;
  p.sq = env_sq != 0;
  if (!p.sq) {
    p.nqb = D == 384 ? 8 : 4;
    return p;
  }
  if (env_nqb) {
    p.nqb = env_nqb;
    return p;
  }
  const int64_t w = std::max(1, device::gpu().wgps);
  const int64_t r8 = (P + 128 * w - 1) / (128 * w), r4 = (P + 64 * w - 1) / (64 * w);  // rounds
  p.nqb = r4 * 0.575 < r8 ? 4 : 8;
  return p;
}

}  // namespace korat::sched
