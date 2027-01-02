#include "models/sandwich_dit.h"
#include "runtime/ops.h"
#include <cmath>

namespace korat {

SandwichDiT::Mod SandwichDiT::make_mod(const Norms& w, const float* mod, int n, int D_) {
  const size_t D = D_, all = (size_t)n * D;
  std::vector<float> a1(all), g1(all), a2(all), g2(all);
  for (int l = 0; l < n; l++)
    for (size_t k = 0; k < D; k++) {
      const size_t i = l * D + k;
      const float* p = mod ? mod + (size_t)l * 4 * D + k : nullptr;
      a1[i] = w.n1[i] * (p ? 1.f + p[0] : 1.f);
      g1[i] = w.n2[i] * (p ? tanhf(p[D]) : 1.f);
      a2[i] = w.n3[i] * (p ? 1.f + p[2 * D] : 1.f);
      g2[i] = w.n4[i] * (p ? tanhf(p[3 * D]) : 1.f);
    }
  Mod m;
  m.a1 = upload(a1, false); m.g1 = upload(g1, false); m.a2 = upload(a2, false); m.g2 = upload(g2, false);
  return m;
}

void SandwichDiT::run_blocks(std::vector<Block>& bs, datapath::UnitStack& stack, int l0, int l1, float* x, int M, const std::vector<Seg>& segs,
                           const float* cs, Work& w, const char* what) {
  const int D = D_, F = F_, O = heads_.H() * HD;  // O: the attention's width (padded heads: more than the model's)
  auto row = [&](const DBuf& b, int l) { return b.as<float>() + (size_t)l * D; };
  bool ready = false;  // w.qa holds this block's QKV activations already
  for (int l = l0; l < l1; l++) {
    stack.acquire(l);
    const Block& B = bs[l];
    const WT act = act_of(stack, l);
    const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
    auto lora = [&](const Linear& lin) { return lora_extra(lin, w.qa.xbp, w.qa.ldb, M, w.ls); };
    // x += g * rmsnorm(y), then the activations of `next`: x normed, times a
    auto resid = [&](DBuf Mod::*g, const Linear& next, DBuf Mod::*a, int ln, bool keep) {
      QuantBatch qb;
      for (auto& s : segs)
        quant_act_resid(w.qa, x, D, w.y.as<float>(), D, row(s.m->*g, l), eps_, M, D, s.r0, s.n, row(s.m->*a, ln), eps_, next, act_of(stack, ln), keep);
    };
    if (!ready) {
      QuantBatch qb;
      for (auto& s : segs) quant_act_seg(w.qa, x, D, M, D, s.r0, s.n, kern::Pro::RMSNormW, row(s.m->a1, l), nullptr, eps_, B.qkv, act, lq);
    }
    ready = false;
    Work::fit(w.o, act_in_bytes(M, O));
    Work::fit(w.y, (size_t)M * D * 4);
    {
      const kern::Layout fo = act_in_layout(B.out, act, WT::BF16, lo);
      const GemmExtra ex = lora(B.qkv);
      attend(w, M, heads_, {{&B.qkv, &w.qa, &B.qn, &B.kn, 0, M, &ex}}, cs, w.o, O, fo);
      quant_act(w.qa, w.o.get(), O, M, O, kern::Pro::BF16, nullptr, 0.f, B.out, act, lo, fo);
    }
    kern::GemmOut go;
    go.out = w.y.get(); go.ldo = D; go.mode = kern::OutMode::StoreF32;
    linear_rows(B.out, w.qa, 0, M, go, lora(B.out), !lo);
    resid(&Mod::g1, B.gate_up, &Mod::a2, l, lg);
    {
      const bool h16 = act_for(B.down.wt, act) == WT::F16;
      const kern::Layout fh = act_in_layout(B.down, act, h16 ? WT::F16 : WT::BF16, ld, &B.gate_up);
      const int64_t hl = fh == kern::Layout::Rows ? act_ld(B.down, WT::BF16) : F;
      Work::fit(w.h, act_in_bytes(M, hl));
      linear_glu(B.gate_up, w.qa, w.h.get(), hl, h16, kern::Glu::Silu, lora(B.gate_up), fh);
      quant_act(w.qa, w.h.get(), hl, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act, ld, fh);
    }
    linear_rows(B.down, w.qa, 0, M, go, lora(B.down), !ld);
    if (l + 1 < l1) {  // with the next block's activations (its weights need not be there yet)
      resid(&Mod::g2, bs[l + 1].qkv, &Mod::a1, l + 1, bs[l + 1].qkv.lora_active());
      ready = true;
    } else {
      for (auto& s : segs)
        kern::resid_rms_gate(x + (size_t)s.r0 * D, D, w.y.as<float>() + (size_t)s.r0 * D, D, s.n, D, row(s.m->g2, l), eps_, st_main());
    }
    stack.release(l);
    if (dumps()) dump(strf("%s%d", what, l), x, (size_t)M * D);
  }
}

}  // namespace korat
