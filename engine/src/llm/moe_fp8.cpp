// Routed experts in fp8 with a scale per 128 x 128 (`weight_scale_inv`: Fish Audio Drama 3, DeepSeek, Qwen's FP8 files) as the file has them (arch/fp8b.h). A blob: the tiles of gate and up as
// [16 gate | 16 up] rows, then those of down. The source, no larger: the file's codes of gate, up, down one behind the other, then their scales. The rest is the way of the block formats (moe_blocks.cpp)
#include <cstring>
#include "arch/fp8b.h"
#include "core/common.h"
#include "core/parallel.h"
#include "llm/moe.h"
#include "llm/model.h"
#include "runtime/datapath/shape.h"
#include "runtime/datapath/uploader.h"
#include "runtime/runtime.h"

namespace korat::llm {
namespace fb = kern::fp8b;

namespace {
constexpr const char* kPart[3] = {"gate_proj", "up_proj", "down_proj"};
}

bool Moe::fp8_plan(const Source& s, const std::string& ex, const LoadOpts& o) {
  if (!c_.frames.on) return false;  // (Drama 3 alone so far: DeepSeek's and Qwen's FP8 files lie the same way, but nobody has run them so; without this line they would, and round otherwise than as bf16)
  if (s.gguf() || relu2_ || c_.wide.on || H_ % 128 || I_ % 128 || (o.experts.w && *o.experts.w != kern::DT::FP8) || !(o.experts.file || o.experts.w)) return false;
  auto name = [&](int l, int e, int k) { return strf("layers.%d.%s.%d.%s.weight", file_layer(l), ex.c_str(), e, kPart[k]); };
  for (int l = 0; l < c_.layers; l++)
    for (int e = 0; e < E_; e++)
      for (int k = 0; k < 3; k++) {
        const std::string n = name(l, e, k);
        if (!s.has(n) || !s.has(n + "_scale_inv")) return false;
        const TInfo &t = s.info(n), &d = s.info(n + "_scale_inv");
        const std::vector<int64_t> want = {k < 2 ? I_ : H_, k < 2 ? H_ : I_};
        if (t.dt != korat::DT::F8E4M3 || t.shape != want || d.dt != korat::DT::F32 || d.shape != std::vector<int64_t>{want[0] / 128, want[1] / 128}) return false;
      }
  // the scales of all, read ahead: some hundred bytes each, all over the file
  const int each = I_ / 128 * (H_ / 128);
  fscale_.resize((size_t)c_.layers * E_ * 3 * each);
  parallel_for((int64_t)c_.layers * E_, 0, [&](int64_t i) {
    for (int k = 0; k < 3; k++) {
      const std::string n = name((int)(i / E_), (int)(i % E_), k) + "_scale_inv";
      memcpy(&fscale_[(size_t)(i * 3 + k) * each], s.file(n).data(s.info(n)), (size_t)each * 4);
    }
  });
  off_dn_ = (size_t)fb::bytes(2 * I_, H_);
  blob_ = align_up(off_dn_ + (size_t)fb::bytes(H_, I_), 4096);
  bbits_ = o.experts.a && kern::dt_quantized(*o.experts.a) ? 8 : 16;
  const auto m = swiglu_map(I_);
  std::vector<int> r(2 * I_);
  for (int i = 0; i < 2 * I_; i++) r[(*m)[i]] = i;
  bmap_ = upload(r, false);
  at_ = kern::DT::BF16;
  gs_ = rot_gu_ = rot_dn_ = 0;
  // (what the block formats' way asks of a layer: one size of expert, gate and up as one matrix)
  bfmt_.assign(c_.layers, {kern::bq::Fmt::S8, kern::bq::Fmt::S8, kern::bq::Fmt::S8});
  bdn_.assign(c_.layers, off_dn_);
  bblob_ = {blob_};
  bcls_.assign(c_.layers, 0);
  blk_ = fp8_ = true;
  gs_ = 128;
  if (bbits_ == 16 && pass_plan(kern::DT::FP8)) {  // (moe_pass.cpp)
    blob_ = align_up((size_t)pk_.bytes, 4096);
    bdn_.assign(c_.layers, (size_t)pk_.dn);
    bblob_ = {blob_};
  } else {
    gs_ = 0;
  }
  return true;
}

void Moe::fp8_source(const Source& s, const std::string& ex, datapath::ExpertCache::Opts& co) const {
  co.ckpt_kind = datapath::ExpertCache::Kind::Bf16;
  co.convert = [](const uint16_t*, uint8_t*, hipStream_t) { FAIL("moe: fp8 experts have no bf16 rows"); };
  const size_t part = (size_t)I_ * H_, scales = (size_t)(I_ / 128) * (H_ / 128) * 3 * 4;
  co.src_size = std::max(blob_, align_up(3 * part + scales, 4096));  // (never less than a blob: RAM then keeps the tiles, and no hit packs them again)
  const Source* const sp = &s;
  co.ckpt = [this, sp, ex, part, scales](int l, int e, uint8_t* dst) {
    // (the three lie one behind the other in most files, a scale between two: read by themselves)
    for (int k = 0; k < 3; k++) {
      const std::string n = strf("layers.%d.%s.%d.%s.weight", file_layer(l), ex.c_str(), e, kPart[k]);
      const SafeTensors& f = sp->file(n);
      const TInfo& t = sp->info(n);
      RowDst d;
      d.base = dst + k * part;
      d.device = false;
      d.pitch = part;
      Uploader::get().read_rows(f.file(t), f.file_offset(t), 1, part, d);
    }
    memcpy(dst + 3 * part, &fscale_[((size_t)l * E_ + e) * (scales / 4)], scales);
  };
  // ... all their parts at once, the scales out of memory (one expert a thread leaves the disk waiting: few are asked for at a time)
  co.pieces = [this, sp, ex, part, scales](int l, int e, std::vector<datapath::ExpertCache::Opts::Piece>& v) {
    for (int k = 0; k < 3; k++) {
      const std::string n = strf("layers.%d.%s.%d.%s.weight", file_layer(l), ex.c_str(), e, kPart[k]);
      const SafeTensors& f = sp->file(n);
      const TInfo& t = sp->info(n);
      v.push_back({f.file(t), f.file_offset(t), part, k * part});
    }
    v.push_back({{}, 0, scales, 3 * part, &fscale_[((size_t)l * E_ + e) * (scales / 4)]});
    return true;
  };
  co.convert_src = [this, part](int, const uint8_t* src, uint8_t* slot, hipStream_t st) {
    if (pass_) return pass_expert((const bf16_t*)src, slot, st);
    const float* const d = (const float*)(src + 3 * part);
    fb::PackA a;
    a.src = src; a.d = d; a.N = 2 * I_; a.K = H_; a.row = bmap_.as<int>(); a.out = slot;
    fb::pack(a, st);
    a.src = src + 2 * part; a.d = d + 2 * (I_ / 128) * (H_ / 128); a.N = H_; a.K = I_; a.row = nullptr; a.out = slot + off_dn_;
    fb::pack(a, st);
  };
}

// (moe_blocks.cpp blocks_compute's two kinds of launches)
void Moe::fp8_act(const bf16_t* x, int64_t ldx, int M, int K, DBuf& q) const {
  q = DBuf((size_t)fb::x_bytes(M, K, bbits_));
  fb::ActA a;
  a.x = x; a.ldx = ldx; a.M = M; a.K = K; a.bits = bbits_; a.q = q.as<uint8_t>();
  fb::act(a, st_main());
}
void Moe::fp8_ents(const kern::bq::Ent* e, int ne, int rows, const uint8_t* x, int N, int K, void* out, int64_t ldo, bool glu) const {
  fb::EntA a;
  a.e = e; a.ne = ne; a.rows = rows; a.x = x; a.N = N; a.K = K; a.out = out; a.ldo = ldo; a.swiglu = glu; a.bits = bbits_;
  fb::ents(a, st_main());
}

}  // namespace korat::llm
