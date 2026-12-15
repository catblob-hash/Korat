// Vidu S3 helpers shared by the Mini (vidu_mini) and Pro (vidu_pro) backbones: the RoPE tables of
// engine/transformer/triton_ops/rope.py build_phases. fp32 tables [rows][width / 2] per axis-split column (video: T / H /
// W widths head_dim / 4, 3 / 8, 3 / 8 in raster order; temporal: one width); the segment table one bf16 row.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/layers.h"
#include "runtime/datapath/offload.h"

namespace korat::vidu {

// K / V rows (compact [n][hidden] bf16) of one layer: in VRAM, or for a cached chunk that no longer fits, moved out
// (the model's datapath::Offload tier: pinned host memory or the spill file); kp / vp serve either through an open
// Read (the attention gather copies with hipMemcpyDefault)
struct KvRows {
  DBuf k, v;
  datapath::OffRef hk, hv;
  int n = 0;
  const bf16_t* kp(datapath::Offload::Read& r) const { return hk ? (const bf16_t*)r.ptr(*hk) : k.as<bf16_t>(); }
  const bf16_t* vp(datapath::Offload::Read& r) const { return hv ? (const bf16_t*)r.ptr(*hv) : v.as<bf16_t>(); }
};

// The official INT8 export's linear (Int8Linear: `weight` int8 [N, K] + `weight_scale` fp32 [N, K / G], groupwise W8A8)
// or, for a bf16 export, an engine Linear (stored per WConv)
struct I8Lin {
  int N = 0, K = 0, G = 0;
  DBuf w, swt;  // int8 [N][K], scales transposed [K / G][N]
  const void* wext = nullptr;  // the int8 rows living elsewhere (a streamed unit's slot) when `w` is empty
  Linear lin;
  const int8_t* wq() const { return w ? w.as<int8_t>() : (const int8_t*)wext; }
  size_t bytes() const { return w.size() + swt.size() + lin.bytes(); }
  // the weight matrix (int8 rows or the Linear's), the part a streamed unit parks in host memory
  DBuf& big() { return G ? w : lin.w; }
  void set_ext(const void* p) {
    if (G) wext = p;
    else lin.wext = p;
  }
};

I8Lin load_i8lin(const SafeTensors& st, const std::string& name, const WConv& conv);
struct LinScratch {
  DBuf q, s, w;
};
// out [M][N] bf16 = x [M][K] W^T: G > 0 with act I8: per-row per-group int8 activations x int8 weights (official
// int8_linear); act BF16: the weights dequantised to bf16; else the engine Linear
void i8lin(const I8Lin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo, WT act, LinScratch& sc);

// Moves cached chunks' K / V (in the order given) out of VRAM through `out` until `need` bytes of VRAM are free.
// KORAT_VIDU_KV=host moves every cached chunk, =gpu none. Returns the bytes moved.
size_t make_room(datapath::Offload& out, const std::vector<std::vector<KvRows>*>& chunks, size_t need);

// frequency families: Avatar Mini "exp2", Editing (Mini and Pro) "pow", Avatar Pro and the refiners "exp" (base 256)
enum class RopeMode { Exp2 = 0, Pow = 1, Exp = 2 };

float rope_freq(RopeMode m, int i, int width);

struct Rope {
  DBuf cos, sin;  // fp32 [rows][half]
  int rows = 0, half = 0;
};

// grids (frames, height, width) one after another from frame `start` (pinned: every frame at T = 0)
Rope video_rope(RopeMode m, const std::vector<std::array<int, 3>>& grids, int start, bool pinned, int hd = 128);
// positions (start + i) / interp, one axis of `width` channels
Rope temporal_rope(RopeMode m, int start, int len, int width, double interp);
// one position p of a full-width (hd) rotation, bf16 [cos hd / 2 | sin hd / 2] (Editing segment rotation)
DBuf seg_rope(RopeMode m, int p, int hd = 128);

}  // namespace korat::vidu
