#include "llm/gemma_encoder.h"
#include <algorithm>
#include "arch/kernels.h"
#include "runtime/runtime.h"

namespace korat::llm {

void GemmaEncoder::load(const std::string& path, const StagePrec& p, size_t budget, int max_tokens, const std::string& config) {
  LoadOpts o;
  o.dense = p;
  o.encoder = true;
  o.max_seqs = 1;
  o.max_ctx = max_tokens;
  o.kv_tokens = max_tokens;
  if (budget != SIZE_MAX) o.dense_vram = std::max<size_t>(budget, 1);
  o.vram_reserve = (size_t)512 << 20;
  m_ = std::make_unique<Model>();
  m_->load(path, config, o);
}

DBuf GemmaEncoder::encode(const std::vector<int>& ids, int pos0, const std::vector<int>& pick) {
  std::vector<int> at(layers(), -1);
  int k = 0;
  if (pick.empty())
    for (int& a : at) a = k++;
  for (int l : pick) {
    if (l < 0 || l >= layers()) FAIL("hidden state %d of %d", l, layers());
    at[l] = k++;
  }
  const size_t one = ids.size() * hidden() * 2;
  DBuf out(k * one);
  m_->hidden(ids, pos0, [&](int l, const float* x, int n) {
    if (at[l] >= 0) kern::f32_to_bf16(x, (bf16_t*)(out.as<uint8_t>() + at[l] * one), (int64_t)n * hidden(), st_main());
  });
  return out;
}

}  // namespace korat::llm
