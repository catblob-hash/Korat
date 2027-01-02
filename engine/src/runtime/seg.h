
//
// While a SegScope is open (decode passes: one row, or M <= kern::kSegMaxRows rows), the GEMVs the segment kernel takes
// (kern::seg_gemv_ok; M rows also the skinny linears, kern::seg_skinny_ok, and the bf16 linears of more than 8 rows with the
// general GEMM's sums, kern::seg_gemm16_ok), the activation quant that feeds them
// (kern::seg_quant_ok) and the Gated DeltaNet steps (kern::seg_gdn_ok) are queued instead of launched. The first other use of the main stream launches the queue first: st_main() (every launch site
// passes it), sync(), the host <-> device copies and the allocator all go through it; so test seg_*() before st_main() is
// evaluated, as an argument included. A queued quant becomes the prologue of the GEMV that reads its output; each run of up
// to kSegMaxStages stages is one persistent launch, with a grid barrier in front of a stage only where it reads or
// overwrites what a stage since the last barrier wrote (M rows: or overwrites what one read; a quant is a stage of its own
// there, M workgroups writing its rows). The stream order of all work is the order of the calls, so results are the bits
// of the separate launches.
//
// A launch shares the card: it is run by the compute workgroups that are resident when it starts (the kernel's muster,

// with its own segments, a kernel on another stream); results do not depend on how many. KORAT_SEG_STATS=1 also counts
// the launches that ran short.
//
// The rest of a decode step is queued the same way (step stages, KORAT_SEG_X=0: not): the embedding rows to fp32, q / k
// norm + RoPE + the K / V cache writes, decode attention (its splits, then their merge) and the gather of the rows the
// head reads; with them a decode pass of a dense model is one launch from the embedding rows to the logits.
// The top-k of the logits rows is queued too. Cut points are wherever the model calls something the segment kernel does
// not take (logit penalties, host syncs, prefill rows):
// those keep their own kernels. KORAT_SEG=0 launches everything on its own; KORAT_SEG_TRACE=<scope> (+ KORAT_SEG_TRACE_OUT)
// writes per-workgroup stamps, KORAT_SEG_STATS=1 how each step is cut.
#pragma once
#include "arch/llm_kernels.h"
#include "arch/llm_dims.h"
#include "arch/asr_step.h"
#include "arch/chonk.h"
#include "arch/dash.h"
#include "arch/drama.h"
#include "arch/dflash.h"
#include "arch/ssm.h"
#include "arch/frame.h"
#include "arch/gemma.h"
#include "arch/llm_win.h"
#include "arch/blockq.h"
#include "arch/lowbit.h"
#include "arch/mla.h"
#include "arch/voice.h"
#include "arch/wide.h"

namespace korat::rt {

bool seg_enabled();                          // on unless KORAT_SEG=0 or the HIP path (device/path.h, Family::Decode)
bool seg_scope_open();                       // a SegScope is open and queues

// all kinds of stages queue, those that hold 16 rows in blocks. KORAT_SEG_LM=0: as other models
// owe: its Gated DeltaNet stages owe their states the updates (kern::GdnDecA::owe)
void seg_general(int M, bool experts, bool owe = false);
bool seg_general_rows();                     // ... whether 17 to 64 rows can
bool seg_quant(const kern::QuantArgs& a);    // true: queued, do not launch
bool seg_gemv(const kern::GemvA& a);         // true: queued, do not launch
bool seg_skinny(const kern::GemvA& a);       // M rows, in place of gemm_skinny: true: queued, do not launch
bool seg_gemm16(const kern::GemvA& a);       // M <= 16 rows of bf16 weights, in place of the general GEMM: true: queued
// (seg_skinny: to kern::kSegSkinnyMaxRows rows where a build has the units of two / four row tiles; else 17-32 rows as two
// row blocks, a stage each. seg_gemm16: 17-64 rows as row blocks. The same bits, seg.cpp m_lin_blocks)
bool seg_gdn(const kern::GdnDecA& a);        // true: queued, do not launch
bool seg_gdn_run(const kern::GdnRunA& a);    // several steps of one sequence
int64_t seg_launches();                      // of the decode kernel so far (tests: what is meant to be one launch)
// the fused hyper-connection (hc_down + hc_up_mix) with kern::seg_hc_scratch(f) bytes of scratch, and hc_inject.
// chain: the bits of the chain that is not fused instead (k_hc_norm + k_gemv + k_hc_act + k_gemv + k_hc_mix: the
// stream norms summed as k_hc_norm sums them), for shapes the fused kernels do not take
bool seg_hc(const kern::HcFusedA& f, void* scratch, bool chain = false);
bool seg_inject(float* x, const float* o, const float* inj, int M, int S, int H);
// the chain's own steps, in place of kern::hc_norm / hc_act / hc_mix (true: queued, do not launch): each a stage behind
// a barrier that reads and writes memory, so the chain's linears and rotations queue between them as ever
bool seg_hc_norm(const float* x, int M, int S, int H, const float* w, float eps, bf16_t* nb, float* rs);
bool seg_hc_act(const float* d, int64_t ldd, int M, int R, int S, bf16_t* a, float* inj);
bool seg_hc_mix(const float* x, const float* u, const float* rs, const float* w, int M, int S, int H, float* mixed);
// MoE: routing (k_moe_route), the combine (k_moe_combine2; init: out starts at 0, as if zeroed before; b = nullptr: all
// rows from a), the shared-expert gate (k_add_sig, rows of H), and a skinny stage over entries in device memory
// (moe_skinny's MT 1 entries; g.M their largest row count, g.x / g.out the rows they gather from / scatter to, of which
// x_rows / out_rows are in play; M: the step's token rows)
bool seg_route(const float* logits, int M, int E, int k, bool renorm, int* idx, float* w);
bool seg_combine(const float* a, const float* b, const uint8_t* sel, const float* w, int M, int k, int H, float* out, bool init);
bool seg_add_sig(const float* src, const float* g, int64_t ldg, int M, int H, float* out);
bool seg_moe_sum(const kern::MoeSumA& a);  // the two in one (kern::moe_sum; else both, one behind the other)
bool seg_moe_skinny(const kern::GemvA& g, const kern::MoeSkEntry* ents, int ne, int x_rows, int out_rows, int M);
// ... over MoE GEMV entries (kern::moe_gemv's launch with bf16 weights and activations; g.M = 8)
bool seg_moe_gemv(const kern::GemvA& g, const kern::MoeEntry* ents, int ne, int x_rows, int out_rows, int M);
// step stages, in place of bf16_rows_to_f32, gather_rows (src: src_rows rows of rb bytes) and qkv_cache; true: queued
// (KORAT_SEG_X=0: never)
bool seg_rows_f32(const bf16_t* x, int M, int N, int rep, float* y);
bool seg_gather_rows(const void* src, int src_rows, void* dst, const int* idx, int n, int64_t rb);
bool seg_qkv_cache(const kern::QKVCacheA& a);
// decode attention with the WMMA plan of sched::attn_dec_plan (two stages: the splits, their merge), in place of
// rt::attn_decode
bool seg_attn_decode(const kern::AttnDecA& a);
// ... at head widths other than 256 (arch/llm_dims.h): kern::qkv_cache_d; kern::attn_decode_d (a.scratch, a.ns, a.ppw set)
bool seg_qkv_cache_d(const kern::QkvD& a);
bool seg_attn_decode_d(const kern::AttnDecD& a);
// ... an audio frame's loop (arch/frame.h): kern::draw_rows, kern::sum_rows
// (add_rows: the rows a.add has). M: the pass's rows
bool seg_draw(const kern::DrawArgs& a, int M);
bool seg_sum_rows(const kern::SumRows& a, int add_rows, int M);
// ... of an audio decoder beside the language model (arch/drama.h; runtime/seg_drama.inc): kern::draw_frame, kern::join_rows (M: the pass's rows)
bool seg_draw_frame(const kern::DrawFrameA& a, int M);
bool seg_join(const kern::JoinA& a);
bool seg_norm_rows(const kern::QuantArgs& a);  // seg_quant for 16-bit rows that no linear of the segment reads
// Gemma's row steps (arch/gemma.h) as stages
bool seg_rows_scaled(const bf16_t* x, const float* s, int M, int N, float* y);
bool seg_post_norm_add(float* x, const float* o, const float* w, float s, int M, int H, float eps);
bool seg_ple_mix(const kern::PleMixA& a);
bool seg_combine_scaled(const float* y, const float* w, const float* c, int M, int k, int H, float* out);
bool seg_soft_cap(float* l, int64_t ld, int M, int V, float c);
bool seg_rms_rows(const float* x, const float* w, int M, int H, float eps, bf16_t* y);
bool seg_norm_add_rows(const float* a, const float* wa, const float* b, const float* wb, int M, int H, float eps, float* out);
bool seg_ple_gate(const float* g, const float* p, int64_t ldp, int M, int D, bf16_t* out);
// seg_quant of a row that is not made yet: q.x the residual, q.ry the output of the sublayer before (its rows K apart), which goes onto it behind its norm first
// (kern::kSegProPost: the new residual lies at q.ry + M K then); q.vec: kern::pack_post's
bool seg_quant_post(const kern::QuantArgs& q);
// ... with a window, a scale, heads to 512 wide (arch/llm_win.h)
bool seg_qkv_cache_w(const kern::QkvW& a);
bool seg_attn_decode_w(const kern::AttnDecW& a);
// latent attention's steps and the sigmoid router (arch/mla.h), in place of the kernels of the same names (a decode step's: runtime/seg_mla.inc)
bool seg_mla_cache(const kern::MlaCacheA& a);
bool seg_mla_rope(const kern::MlaRopeA& a);
bool seg_mla_head(const kern::MlaHeadA& a);
bool seg_mla_att(const kern::MlaAttA& a);  // (a.scratch, a.ns, a.ppw set)
bool seg_route_sig(const kern::RouteSigA& a);
bool seg_combine_any(const float* y, const float* yb, const uint8_t* sel, const float* w, int M, int k, int H, float* out, bool init);  // (any k)
bool seg_copy_f32(const float* x, float* y, int M, int H);
bool seg_moe_g4(const kern::MoeG4A& a, int x_rows, int out_rows, int M);  // int4 g64 expert entries (kern::moe_gemv_g4), in builds with latent attention's stages
// row steps of transformers with other details (arch/wide.h; runtime/seg_wide.inc)
bool seg_gate_rows(const kern::GateRowsA& a);
bool seg_glu_rows(const kern::GluRowsA& a);
bool seg_turn_rows(const kern::TurnRowsA& a);
bool seg_sum_experts(const float* y, const float* w, int M, int k, int H, float* out, bool init);
bool seg_dflash_conv(const kern::DflashConvA& a);  // arch/dflash.h (M of two and more)
// attention that chooses its keys by blocks (arch/dash.h; runtime/seg_dash.inc): M: the pass's rows
bool seg_dash_rows(const kern::DashRowsA& a);
bool seg_dash_keys(const kern::DashKeysA& a, int M);
bool seg_dash_keep(const bf16_t* k, int M, bf16_t* tail, bf16_t* to, const int* idx, int n);  // kern::gather_rows_d into the tail
bool seg_dash_choose(const kern::DashChooseA& a, int M);
bool seg_dash_attn(const kern::DashAttnA& a, int M);
// Mamba-2 layers and ReLU^2 (arch/ssm.h; runtime/seg_ssm.inc)
bool seg_ssm_step(const kern::SsmStepA& a);
bool seg_ssm_gate(const kern::SsmGateA& a);
bool seg_relu2_rows(const kern::Relu2A& a, int M);  // M: the pass's rows
// ... a recogniser's text decoder (arch/asr_step.h): kern::ln_rows, act_rows, pick_rows (M: the pass's rows)
bool seg_ln_rows(const kern::LnRows& a);
bool seg_act_rows(const kern::ActRows& a);
bool seg_pick_rows(const kern::PickRows& a, int M);
bool seg_flow_step(const kern::FlowStep& a);  // a flow head's (arch/voice.h)
// NemoChonk's steps (arch/chonk.h; runtime/seg_chonk.inc), in place of the kernels of the same names; M: the pass's rows
bool seg_streams(const kern::StreamsA& a);
bool seg_gdp(const kern::GdpA& a, int M);
bool seg_cap2_rows(const kern::Cap2A& a, int M);
bool seg_mqa_put(const kern::MqaPutA& a);
bool seg_dsa_score(const kern::DsaScoreA& a, int M);
bool seg_dsa_pick(const kern::DsaPickA& a, int M);
bool seg_mqa(const kern::MqaA& a);
// ... its experts': bq::act of rows into codes; bq::ents over x_rows rows of them onto out_rows (capped: kern::ents_capped)
bool seg_mx_rows(const kern::bq::ActA& a, int M);
bool seg_mx_sum(const float* y, const float* w, int M, int k, int H, float* out, bool init);
bool seg_mx_ents(const kern::bq::EntA& a, bool capped, int x_rows, int out_rows, int M);
// linears with weights of one to two bits (arch/lowbit.h): kern::lb::act, kern::lb::prod on its rows (had: ActA::had). KORAT_SEG_LOW=0: their launches
bool seg_low_act(const kern::lb::ActA& a);
bool seg_low_prod(const kern::lb::ProdA& p, int had, const kern::lb::ActA* one = nullptr);  // one: one row, its step to codes not queued: a part of this stage
// ... in a GGUF file's block formats (arch/blockq.h), likewise
bool seg_bq_act(const kern::bq::ActA& a);
bool seg_bq_prod(const kern::bq::ProdA& p, const kern::bq::ActA* one = nullptr);
// top-k of n logits rows (three stages), in place of kern::topk_rows; M: the pass's rows. KORAT_SEG_TOPK=0: never;
// KORAT_TOPK_J: groups of 1024 elements a unit (1, 2, 4)
bool seg_topk(const float* x, int64_t ldx, int n, int V, int K, float* val, int* idx, int M);
// launch what is queued now (before a host wait, so the GPU works meanwhile)
void seg_kick();
// a copy of `bytes` (rounded up to 16; both 16-byte aligned) from pinned host memory into device memory; the host
// signal: v into the pinned host word `flag` (device-visible pointer) once every stage queued before it is done
bool seg_copy_h2d(void* dst, const void* src, size_t bytes, int M);
bool seg_signal(unsigned* flag, unsigned v, int M);

// queueing on for the lifetime of the scope (when `on` and enabled); the destructor launches what is queued. step: the
// scope is a decode step (the plans, traces and statistics count those); false: a part of some other pass that runs as
// stages (the head of a prefill pass's few logits rows; a short prefill pass's linears), under the plan of the step
// before. lin_only: a pass of more rows than a step stage holds - only its linears queue (as row blocks), no step stage
class SegScope {
 public:
  explicit SegScope(bool on, bool step = true, bool lin_only = false);
  ~SegScope();
  SegScope(const SegScope&) = delete;
  SegScope& operator=(const SegScope&) = delete;

 private:
  bool on_ = false;
};

}  // namespace korat::rt
