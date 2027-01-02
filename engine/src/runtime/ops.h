// Runtime layer, ops: the entry points the models call for the linears, convolutions and DiT / vision attention. Each
// asks runtime/sched for the plan of its shape and runs the arch layer's kernel with it (arch launchers take their plans
// explicitly and choose nothing). Same arguments as the arch entry points minus the plan. LLM blocks: llm_ops.h;
// DeepSeek-V4.1 decode: ds4_ops.h.
#pragma once
#include "arch/blockq.h"
#include "arch/conv_wino.h"
#include "arch/conv_wint.h"
#include "arch/gemm_qkv.h"
#include "arch/gemm_tile.h"
#include "arch/kernels.h"
#include "arch/mid_ring.h"
#include "arch/vision.h"
#include "runtime/half.h"
#include "runtime/runtime.h"
#include "runtime/sched/attn.h"
#include "runtime/sched/gemm.h"
#include "runtime/sched/vision.h"
#include <algorithm>
#include <cstring>

namespace korat::rt {

// ---- the vision models' operators (arch/vision.h) ----
inline void fn_rows(kern::FnArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::fn_rows(a, st); }
inline void resize(kern::ResizeArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::resize(a, st); }
inline void depth_to_space(kern::D2SArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::depth_to_space(a, st); }
inline void pool(kern::PoolArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::pool(a, st); }
inline void conv_grouped(kern::GConvArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::conv_grouped(a, st); }
inline void sample(kern::SampleArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::sample(a, st); }
inline void roi_align(kern::RoiArgs a, hipStream_t st) { a.plan = sched::vis_plan(a); kern::roi_align(a, st); }

// ---- linears ----
inline void gemm(const kern::GemmA& a, const kern::GemmOut& o, hipStream_t st) {
  if (a.wl == kern::kBlocks) { const kern::GemmPlan p = sched::gemm_tile(a, o); return kern::gemm_blocks_asm(a, o, p.group, st, p.free); }  // (a GGUF file's blocks where they lie: gemm_blocks_ok, _out)
  half_out(o) ? gemm_half(a, o, st) : kern::gemm(a, o, sched::gemm_tile(a, o), st);
}
inline void gemm_glu(const kern::GemmA& a, void* out, int64_t ldo, bool out_f16, kern::Glu kind, hipStream_t st,
                     const float* bias = nullptr, kern::Layout ol = kern::Layout::Rows, int or0 = 0) {
  if (a.wl == kern::kBlocks) { const kern::GemmPlan p = sched::glu_tile(a, kind); return kern::gemm_blocks_glu_asm(a, out, ldo, out_f16, kind, bias, ol, or0, p.group, st, p.free); }
  kern::gemm_glu(a, out, ldo, out_f16, kind, sched::glu_tile(a, kind), st, bias, ol, or0);
}
// W rows grouped as [16 gate | 16 up] per 16 features; out[m, f] = silu(gate) * up
inline void gemm_swiglu(const kern::GemmA& a, void* out, int64_t ldo, bool out_f16, hipStream_t st) {
  gemm_glu(a, out, ldo, out_f16, kern::Glu::Silu, st);
}
inline void gemm_qkv(const kern::GemmA& a, const float* bias, const kern::QKVEpi& e, hipStream_t st) {
  if (sched::qkv_asm(a, e)) {
    const sched::QkvPlan p = sched::qkv_asm_plan(a, e);
    return kern::gemm_qkv_asm(a, bias, e, p.heads, p.rows, p.group, p.wgps, st, p.free);
  }
  kern::gemm_qkv(a, bias, e, sched::qkv_tile(a), st);
}
// LTX-2's projections with what follows them (arch/ltx.h): false where no kernel does both, and nothing has run
inline bool gemm_ltx(const kern::GemmA& a, const float* bias, const kern::LtxEpi& e, hipStream_t st) {
  if (!sched::ltx_asm(a, e)) return false;
  const sched::QkvPlan p = sched::ltx_asm_plan(a, e);
  kern::gemm_ltx(a, bias, e, p.heads, p.rows, p.group, p.wgps, st);
  return true;
}
// typed shorthands. W8A8: per-row activation scale sx[M], per-output-channel weight scale sw[N]
inline void gemm_i8(const int8_t* X, int64_t ldx, const float* sx, const int8_t* W, int64_t ldw, const float* sw, int M,
                    int N, int K, const kern::GemmOut& o, hipStream_t st) {
  gemm({X, ldx, kern::DT::I8, sx, W, ldw, kern::DT::I8, sw, M, N, K}, o, st);
}
inline void gemm_i8_swiglu(const int8_t* X, int64_t ldx, const float* sx, const int8_t* W, int64_t ldw, const float* sw,
                           int M, int N, int K, bf16_t* out, int64_t ldo, hipStream_t st) {
  gemm_swiglu({X, ldx, kern::DT::I8, sx, W, ldw, kern::DT::I8, sw, M, N, K}, out, ldo, false, st);
}
// (wl: how W lies; fragments: ldw = the row)
inline void gemm_bf16(const bf16_t* X, int64_t ldx, const bf16_t* W, int64_t ldw, int M, int N, int K,
                      const kern::GemmOut& o, hipStream_t st, kern::Layout wl = kern::Layout::Rows) {
  kern::GemmA a{X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::BF16, nullptr, M, N, K};
  a.wl = wl;
  gemm(a, o, st);
}
// W8A16: bf16 activations (already Hadamard-rotated for convrot weights) x int8 weights, scale sw[N]
inline void gemm_w8a16(const bf16_t* X, int64_t ldx, const int8_t* W, int64_t ldw, const float* sw, int M, int N, int K,
                       const kern::GemmOut& o, hipStream_t st) {
  gemm({X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::I8, sw, M, N, K}, o, st);
}
inline void gemm_w8a16_swiglu(const bf16_t* X, int64_t ldx, const int8_t* W, int64_t ldw, const float* sw, int M, int N,
                              int K, bf16_t* out, int64_t ldo, hipStream_t st) {
  gemm_swiglu({X, ldx, kern::DT::BF16, nullptr, W, ldw, kern::DT::I8, sw, M, N, K}, out, ldo, false, st);
}

// ---- convolution ----
inline void conv_gemm(const kern::ConvParams& p, hipStream_t st) {

  static const bool trace = getenv("KORAT_CONV_TRACE") && atoi(getenv("KORAT_CONV_TRACE"));
  if (trace) fprintf(stderr, "[conv2d] %d:%d:%d:%d:%d:%d:%d:%d:%d%s\n", p.Cin, p.Cout, p.kh, p.Ho, p.Wo, p.stride, p.upsample, (int)(p.resid != nullptr), p.frames, p.gamma ? " norm" : "");
  if (const sched::WinoPlan w = sched::conv_wino(p); w.var) return kern::conv_wino(p, w.var, w.wm, w.wn, st);
  if (p.pro || p.sums) FAIL("conv: group norms around a launch that cannot take them (rt::conv_groups)");
  kern::conv_gemm(p, sched::conv_tile(p), st);
}
// The kernels address the input through 32-bit buffer offsets (kern::conv_gemm refuses 2 GiB and more). A convolution
// past `limit` bytes on either side (a 2048^2 picture at 288 channels in the Qwen-Image 2.1 VAE decoder: 2.4 GB) runs
// in bands of output rows of about limit / 2 each, every band over the input rows its taps read (its halo, as a view:
// nothing copied; the picture's zero padding only at its top and bottom), so each output pixel is the same sum as in
// one launch. Smaller ones run as one launch. (`limit` below 2^31: tests, to force bands. NVIDIA's kernels count bytes in 32 bits without a sign, and take the whole picture alone: twice that.)
inline void conv2d(const kern::ConvParams& p, hipStream_t st, int64_t limit = int64_t(1) << (device::nvidia() ? 32 : 31)) {
  if (p.fn && !sched::conv_fn_takes(p)) {  // the function behind it as a pass of its own
    if (p.ds) FAIL("conv: channels stored as pixels, in a launch that cannot (rt::conv_d2s)");
    kern::ConvParams q = p;
    q.fn = 0; q.raw = nullptr;
    if (p.raw) q.out = p.raw;
    conv2d(q, st, limit);
    kern::FnArgs f;
    f.x = q.out; f.y = p.out; f.M = (int64_t)p.Ho * p.Wo; f.N = p.Cout; f.ldx = f.ldy = p.Cout; f.fn = (kern::Fn)p.fn; f.p = p.fn_p;
    return rt::fn_rows(f, st);
  }
  const int64_t in_row = (int64_t)p.W * (p.Cin / p.frames) * 2, out_row = (int64_t)p.Wo * p.Cout * 2;
  const int64_t big = std::max((int64_t)p.H * in_row, (int64_t)p.Ho * out_row);
  if (big < limit || p.Ho < 2) return conv_gemm(p, st);
  const int u = p.upsample ? 2 : 1, Hv = u * p.H;  // the (upsampled) rows the taps index
  if (u == 2 && p.stride % 2 == 0) FAIL("conv: %dx%d x %d channels past the kernels' offsets, upsampled with stride %d",
                                        p.W, p.H, p.Cin, p.stride);
  const int64_t nb = (2 * big + limit - 1) / limit;
  const int rows = (int)std::max<int64_t>(1, (p.Ho + nb - 1) / nb);
  for (int o0 = 0; o0 < p.Ho;) {
    int o1 = std::min(p.Ho, o0 + rows);
    // upsampled: the next band starts on an even tap row (a whole source row; its top pad then is 0, never -1)
    if (u == 2 && o1 < p.Ho && ((o1 * p.stride - p.pad_t) & 1)) o1++;
    const int v0 = o0 * p.stride - p.pad_t, v1 = (o1 - 1) * p.stride - p.pad_t + p.kh;  // tap rows [v0, v1)
    const int r0 = std::max(0, v0) / u, r1 = (std::min(Hv, v1) + u - 1) / u;          // source rows of the band
    kern::ConvParams b = p;
    b.in = p.in + r0 * in_row / 2;
    for (int f = 1; f < p.frames; f++) b.more[f - 1] = p.more[f - 1] + r0 * in_row / 2;
    b.H = r1 - r0;
    b.pad_t = u * r0 - v0;
    b.Ho = o1 - o0;
    b.out = p.out + (int64_t)o0 * p.Wo * p.Cout;
    if (p.raw) b.raw = p.raw + (int64_t)o0 * p.Wo * p.Cout;
    if (p.resid) b.resid = p.resid + (p.rC ? (int64_t)r0 * p.W * p.rC : (int64_t)o0 * p.Wo * p.Cout);
    conv_gemm(b, st);
    o0 = o1;
  }
}

// The upsampling convolution p with the shortcut around it: x, an image as p's input [H, W, Cin], every pixel fs x fs times over and
// its channels folded (kern::vae_dupup; last: the last of its ft frames, what a picture keeps) added to p's result. true: p reads x itself now; false: p as it was, and the caller adds
// the shortcut's image
inline bool conv_dup(kern::ConvParams& p, const bf16_t* x, int Cin, int Cinp, int Cout, int ft, int fs, bool last = false) {
  if (fs != 2 || Cinp != Cin || p.Cout != Cout || (Cin != Cout && (Cin != 2 * Cout || (ft != 1 && !(last && ft == 2))))) return false;
  kern::ConvParams q = p;
  q.resid = x; q.rC = Cin; q.rup = Cin != Cout && ft == 2;
  if (!sched::conv_takes(q)) return false;
  p = q;
  return true;
}

// p with the RMS norm + SiLU behind it (kern::vae_norm over all its channels, C of them no padding) in the same launch where that
// pays: p.out becomes the normed image, `raw` (or null) the convolution's own. false: p as it was
inline bool conv_norm(kern::ConvParams& p, const float* gamma, int C, bf16_t* raw) {
  kern::ConvParams q = p;
  q.gamma = gamma; q.raw = raw; q.gC = C;
  if (C != p.Cout && !sched::conv_wino(q).var) return false;
  if (!sched::conv_takes(q) || !sched::conv_norm_pays(q)) return false;
  p = q;
  return true;
}

// Two frames of a convolution over three (or one: out1 null) on the weights for that. The launch as asked: with a norm behind it only where sched::conv_pair names a build
inline void conv_pair(const kern::ConvPair& p, hipStream_t st) {
  const sched::WinoPlan w = sched::conv_pair(p);
  if (!w.var) FAIL("conv: two frames of %d x %d, %d -> %d channels: no build", p.a.Ho, p.a.Wo, p.a.Cin, p.a.Cout);
  static const bool trace = getenv("KORAT_CONV_TRACE") && atoi(getenv("KORAT_CONV_TRACE"));
  if (trace) fprintf(stderr, "[conv2d] %d:%d:3:%d:%d:1:0:%d:%d%s\n", p.a.Cin, p.a.Cout, p.a.Ho, p.a.Wo, (int)(p.a.resid != nullptr), p.out1 ? 6 : 3, p.a.gamma ? " norm" : "");
  kern::conv_wint(p, w.var, w.wm, w.wn, st);
}

// Group norms around the convolution p in its own launch where that can be (roundings free): in front (pro: ConvParams::pro will be set) and what the norm of its result needs
// (sums: ConvParams::sums will be). p's own pointers are not read. The tiles whose sums it writes; 0: it cannot
inline int conv_groups(const kern::ConvParams& p, bool pro, bool sums) {
  if (!pro && !sums) return 0;
  kern::ConvParams q = p;
  q.pro = pro ? (const float*)64 : nullptr; q.sums = sums ? (float*)64 : nullptr;
  const sched::WinoPlan w = sched::conv_wino(q);
  return w.var ? kern::wino_tiles(q, w.var, w.wm, w.wn) : 0;
}

// The convolution p with depth_to_space(d) behind it in one launch, where the kernel can: p.out becomes d's image (d.x is not written). A
// transposed convolution with kernel = stride = d.r. false: p as it was, and the caller runs both
inline bool conv_d2s(kern::ConvParams& p, const kern::D2SArgs& d) {
  kern::ConvParams q = p;
  q.out = d.y; q.ds = d.r; q.crop = d.crop;
  if (d.shuffle || d.n != 1 || d.H != p.Ho || d.W != p.Wo || d.Cp != d.C || d.r * d.r * d.C != p.Cout || (d.ldx && d.ldx != p.Cout) || p.raw ||
      (int64_t)p.H * p.W * (p.Cin / p.frames) * 2 >= int64_t(1) << 31 || !sched::conv_fn_takes(q)) return false;
  p = q;
  return true;
}

// p's channels -> the pixels (y r + a, x r + b) of an image of r times its height and width, whose others stay as they are. false: p as it was, and the caller
// moves them there
inline bool conv_place(kern::ConvParams& p, bf16_t* image, int r, int a, int b) {
  kern::ConvParams q = p;
  q.ds = r; q.one = true; q.out = image + ((int64_t)a * p.Wo * r + b) * p.Cout;
  if (p.resid || p.raw || p.fn || (int64_t)p.H * p.W * (p.Cin / p.frames) * 2 >= int64_t(1) << 31 || !sched::conv_fn_takes(q)) return false;
  p = q;
  return true;
}

// A resize or a depthwise convolution (with its activation) and the convolution p behind it, p.in the image between them (r.y, d.y): in one
// launch where that is faster (p.in then is not written), else in two. The same bits
inline void resize_conv(const kern::ResizeArgs& r, const kern::ConvParams& p, hipStream_t st) {
  if (r.y != p.in) FAIL("resize_conv: the convolution reads another image");
  if (const kern::ConvLdsPlan pl = sched::conv_lds(p, &r, nullptr); pl.var) return kern::conv_lds(p, &r, nullptr, pl, st);
  rt::resize(r, st);
  conv2d(p, st);
}
inline void dw_conv(const kern::GConvArgs& d, const kern::ConvParams& p, hipStream_t st) {
  if (d.y != p.in) FAIL("dw_conv: the convolution reads another image");
  if (const kern::ConvLdsPlan pl = sched::conv_lds(p, nullptr, &d); pl.var) return kern::conv_lds(p, nullptr, &d, pl, st);
  rt::conv_grouped(d, st);
  conv2d(p, st);
}

// ---- DiT / vision attention ----
inline void attention(const kern::AttnArgs& a, hipStream_t st) {
  const int cfg = sched::dit_attn_cfg(a), ring = sched::dit_attn_ring(a, cfg);
  if (ring >= 0) {  // the hand-allocated ring kernel: K / V^T through a tiled scratch copy (same bits as cfg's kernel)
    DBuf tiles(kern::attention_ring_scratch(a));
    kern::attention_ring(a, tiles.get(), ring, st);
    return;
  }
  kern::attention(a, cfg, st);
}
// Head dims 16 and 32, operands in fragments (arch/detr.h; where sched::narrow_frags())
inline void attention_narrow(const kern::AttnNarrowArgs& a, hipStream_t st) { kern::attention_narrow(a, sched::narrow_plan(a), st); }
// Head dim 256 with the K blocks of the ring's tiled copy written by the producer (kern::QKNormArgs::k_tiles; Ideogram):
// the ring variant for a, or -1: then the producer writes K plainly and the model calls attention(). Decide before the
// producer runs.
inline int attention_ring_ktiled(const kern::AttnArgs& a) {
  return a.d == 256 ? sched::dit_attn_ring(a, sched::dit_attn_cfg(a)) : -1;
}
// Head dim 128 with K and V^T written as ring tiles by the producer (kern::QKVEpi::tiles) or kept as tiles from an
// earlier pass: the ring variant for a, or -1: then the producer writes K / V^T plainly and the model calls attention().
// With no copy pass of its own the ring kernel is the faster one wherever it has cfg's bits
// (sched::dit_attn_ring_produced). Decide before the producer runs; then kern::attention_ring2 (models/layers RingTiles).
inline int attention_ring_produced(const kern::AttnArgs& a) {
  return a.d == 128 ? sched::dit_attn_ring_produced(a, sched::dit_attn_cfg(a)) : -1;
}
// ... and with that plan: the V^T blocks into `tiles` (kern::attention_ring_scratch(a) bytes, K already there), then
// the ring kernel (same bits as attention(a))
inline void attention_ktiled(const kern::AttnArgs& a, void* tiles, int ring, hipStream_t st) {
  kern::attention_ring_tile(a, tiles, false, true, st);
  kern::attention_ring(a, tiles, ring, st, false);
}
// ... K and V^T both there (kern::gemm_qkv with QKVEpi::hd 256)
inline void attention_tiled(const kern::AttnArgs& a, void* tiles, int ring, hipStream_t st) {
  kern::attention_ring(a, tiles, ring, st, false);
}

// ---- VAE mid-block attention ----
// One launch (scores kept on chip) in place of GEMM + softmax + GEMM, both opt-in: they round differently (unnormalised bf16 P, one division at the end). A job asks for the ring in two parts
// (sched::FreeRounding, Free::Attn; arch/mid_ring.h, tiles: kern::mid_ring_bytes(P, D)), where no assembly runs the HIP kernel (kern::vae_flash_attn; its layout and queries a workgroup:
// sched::vae_flash_plan); KORAT_VAE_FLASH=1: that one for all jobs
inline bool mid_ring(int D, int P) { return sched::mid_ring(D, P); }
// o [P, D] = softmax(q k^T / sqrt(D)) v; qkv: rows of q | k | v, ld values apart
inline void mid_ring_attn(const bf16_t* qkv, int64_t ld, int P, int D, void* tiles, bf16_t* o, int64_t ldo, hipStream_t st) {
  kern::mid_ring_tile(qkv + D, qkv + 2 * D, ld, P, D, tiles, st);
  kern::mid_ring(qkv, ld, P, tiles, P, D, 1.f / sqrtf((float)D), o, ldo, st, 0, device::gpu().wgps);
}
inline bool vae_flash(int D) {
  static const bool on = [] { const char* e = getenv("KORAT_VAE_FLASH"); return e && *e && strcmp(e, "0"); }();
  return (on || sched::free_rounding(sched::Free::Attn)) && kern::vae_flash_ok(D);
}
inline void vae_flash_attn(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt, int64_t ldv, int P, int D,
                           float scale, bf16_t* o, int64_t ldo, hipStream_t st) {
  kern::vae_flash_attn(q, k, ldqk, vt, ldv, P, D, scale, o, ldo, sched::vae_flash_plan(D, P), st);
}

}  // namespace korat::rt
