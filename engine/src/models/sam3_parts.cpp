#include "models/sam3_parts.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include "arch/vision.h"
#include "runtime/ops.h"

namespace korat::sam3 {

template <class F>
static void parallel_for(int n, int T, F&& f) {
  T = std::clamp(std::min(T, (int)std::thread::hardware_concurrency()), 1, std::max(n, 1));
  std::vector<std::thread> t;
  for (int k = 1; k < T; k++) t.emplace_back([&, k] { for (int i = k; i < n; i += T) f(i); });
  for (int i = 0; i < n; i += T) f(i);
  for (auto& a : t) a.join();
}

// ---------------- names ----------------
namespace {
bool starts(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
void swap(std::string& s, const std::string& a, const std::string& b) {
  if (const size_t i = s.find(a); i != std::string::npos) s.replace(i, a.size(), b);
}
using Pairs = std::vector<std::pair<const char*, const char*>>;

// a detector tensor of the original layout (without `detector.`) by transformers' name; empty: not one of these
std::string detector_name(std::string n) {
  if (starts(n, "backbone.language_backbone.resizer.")) return "text_projection." + n.substr(35);
  if (starts(n, "geometry_encoder.")) {
    for (auto& [a, b] : Pairs{{".encode.", ".layers."}, {".cross_attn_image.", ".cross_attn."}, {".img_pre_norm.", ".vision_layer_norm."}, {"encoder.norm.", "encoder.prompt_layer_norm."},
                              {".encode_norm.", ".output_layer_norm."}})
      swap(n, a, b);
  } else if (starts(n, "transformer.encoder.")) {
    swap(n, "transformer.encoder.", "detr_encoder.");
    swap(n, ".cross_attn_image.", ".cross_attn.");
  } else if (starts(n, "transformer.decoder.")) {
    swap(n, "transformer.decoder.", "detr_decoder.");
    if (starts(n, "detr_decoder.layers."))
      for (auto& [a, b] : Pairs{{".norm1.", ".vision_cross_attn_layer_norm."}, {".catext_norm.", ".text_cross_attn_layer_norm."}, {".norm2.", ".self_attn_layer_norm."}, {".norm3.", ".mlp_layer_norm."},
                                {".cross_attn.", ".vision_cross_attn."}, {".ca_text.", ".text_cross_attn."}})
        swap(n, a, b);
    for (auto& [a, b] : Pairs{{"decoder.norm.", "decoder.output_layer_norm."}, {".presence_token_out_norm.", ".presence_layer_norm."}, {".presence_token_head.", ".presence_head."},
                              {".bbox_embed.", ".box_head."}, {".boxRPB_embed_", ".box_rpb_embed_"}})
      swap(n, a, b);
    if (!starts(n, "detr_decoder.layers."))
      for (auto& [a, b] : Pairs{{".layers.0.", ".layer1."}, {".layers.1.", ".layer2."}, {".layers.2.", ".layer3."}}) swap(n, a, b);
  } else if (starts(n, "dot_prod_scoring.")) {
    for (auto& [a, b] : Pairs{{"dot_prod_scoring.", "dot_product_scoring."}, {".prompt_mlp.out_norm.", ".text_mlp_out_norm."}, {".prompt_mlp.layers.0.", ".text_mlp.layer1."},
                              {".prompt_mlp.layers.1.", ".text_mlp.layer2."}, {".prompt_proj.", ".text_proj."}, {".hs_proj.", ".query_proj."}})
      swap(n, a, b);
  } else if (starts(n, "segmentation_head.")) {
    for (auto& [a, b] : Pairs{{"segmentation_head.", "mask_decoder."}, {".mask_predictor.mask_embed.", ".mask_embedder."}, {".instance_seg_head.", ".instance_projection."},
                              {".semantic_seg_head.", ".semantic_projection."}, {".cross_attend_prompt.", ".prompt_cross_attn."}, {".cross_attn_norm.", ".prompt_cross_attn_norm."}})
      swap(n, a, b);
  } else {
    return "";
  }
  for (auto& [a, b] : Pairs{{".linear1.", ".mlp.fc1."}, {".linear2.", ".mlp.fc2."}, {".norm1.", ".layer_norm1."}, {".norm2.", ".layer_norm2."}, {".norm3.", ".layer_norm3."}, {".out_proj.", ".o_proj."}}) swap(n, a, b);
  return n;
}
}  // namespace

std::string tracker_name(std::string n, bool multiplex);  // (sam3_click.cpp)

Format format_of(SafeTensors& st) {
  Format f;
  f.vision.norm1 = "norm1"; f.vision.norm2 = "norm2";
  f.vision.qkv = {"attn.qkv"}; f.vision.out = "attn.proj"; f.vision.up = {"mlp.fc1"}; f.vision.down = "mlp.fc2";
  const std::string bb = "detector.backbone.vision_backbone.";
  // (the names of the two models as they were trained)
  std::vector<std::pair<std::string, std::string>> trained;
  for (auto& kv : st.all())
    for (auto& [a, b] : Pairs{{"sam3_model.", "detector."}, {"sam2_predictor.", "tracker."}})
      if (starts(kv.first, a)) trained.push_back({b + kv.first.substr(strlen(a)), kv.first});
  for (auto& [n, k] : trained) st.alias(n, k);
  if (st.has(bb + "trunk.pos_embed")) {
    f.kind = Format::Original;
    f.det = "det:"; f.trk = "trk:";
    f.trunk = bb + "trunk.";
    f.vision.block = f.trunk + "blocks.";
    f.multiplex = st.has(bb + "interactive_convs.0.conv_1x1.weight");
    f.necks = f.multiplex ? std::vector<std::string>{bb + "convs.", bb + "interactive_convs.", bb + "propagation_convs."} : std::vector<std::string>{bb + "convs.", bb + "sam2_convs.", bb + "sam2_convs."};
    const std::string T = "detector.backbone.language_backbone.encoder.";
    f.text.block = T + "transformer.resblocks.";
    f.text.norm1 = "ln_1"; f.text.norm2 = "ln_2"; f.text.qkv = {"attn.in_proj"}; f.text.out = "attn.out_proj"; f.text.up = {"mlp.c_fc"}; f.text.down = "mlp.c_proj";
    std::vector<std::pair<std::string, const TInfo*>> all;
    for (auto& kv : st.all()) all.push_back({kv.first, &kv.second});
    for (auto& t : trained) all.push_back({t.first, &st.info(t.first)});
    const std::string in = ".in_proj_";
    for (auto& [k, t] : all) {
      std::string n;
      if (starts(k, T)) {
        const size_t i = k.find(in);
        if (i != std::string::npos) st.alias(k.substr(0, i) + ".in_proj." + k.substr(i + in.size()), k);
        else if (k == T + "token_embedding.weight") st.alias(f.det + "text_encoder.text_model.embeddings.token_embedding.weight", k);
        else if (k == T + "positional_embedding") st.alias(f.det + "text_encoder.text_model.embeddings.position_embedding.weight", k);
        else if (starts(k, T + "ln_final.")) st.alias(f.det + "text_encoder.text_model.final_layer_norm." + k.substr(T.size() + 9), k);
        continue;
      }
      if (starts(k, "detector.")) {
        n = detector_name(k.substr(9));
        if (n.empty()) continue;
        n = f.det + n;
      } else if (starts(k, "tracker.")) {
        n = tracker_name(k.substr(starts(k, "tracker.model.") ? 14 : 8), f.multiplex);
        if (n.empty()) continue;
        n = f.trk + n;
        f.has_tracker = true;
      } else {
        continue;
      }
      if (const size_t i = n.find(in); i != std::string::npos) {  // [q; k; v]
        const int64_t D = t->shape[0] / 3;
        const std::string a = n.substr(0, i + 1), b = "_proj." + n.substr(i + in.size());
        for (int j = 0; j < 3; j++) st.alias(a + "qkv"[j] + b, k, j * D, D);
      } else {
        st.alias(n, k);
      }
    }
    return f;
  }
  for (const char* p : {"detector_model.", ""}) {
    const std::string d = p, v = d + "vision_encoder.backbone.";
    if (!st.has(v + "embeddings.position_embeddings") || !st.has(d + "detr_decoder.presence_token.weight")) continue;
    f.kind = d.empty() ? Format::Detector : Format::Whole;
    f.det = d; f.trk = "tracker_model.";
    f.trunk = v;
    f.vision.block = v + "layers.";
    f.vision.norm1 = "layer_norm1"; f.vision.norm2 = "layer_norm2";
    f.vision.qkv = {"attention.q_proj", "attention.k_proj", "attention.v_proj"}; f.vision.out = "attention.o_proj";
    f.text.block = d + "text_encoder.text_model.encoder.layers.";
    f.text.norm1 = "layer_norm1"; f.text.norm2 = "layer_norm2";
    f.text.qkv = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}; f.text.out = "self_attn.out_proj"; f.text.up = {"mlp.fc1"}; f.text.down = "mlp.fc2";
    f.has_tracker = !d.empty() && st.has("tracker_neck.fpn_layers.0.proj1.weight");
    f.necks = {d + "vision_encoder.neck.fpn_layers.", "tracker_neck.fpn_layers.", "tracker_neck.fpn_layers."};
    return f;
  }
  return f;
}

// ---------------- linears ----------------
Linear stack(const SafeTensors& st, const std::vector<std::string>& names, bool up, int least) {
  struct Part { std::vector<float> w, b; int N = 0, K = 0, taps = 1, at = 0; };
  std::vector<Part> ps(names.size());
  int N = 0, K = 0;
  for (size_t i = 0; i < names.size(); i++) {
    Part& p = ps[i];
    const TInfo& t = st.info(names[i] + ".weight");
    if (t.shape.size() < 2) FAIL("%s: no linear", names[i].c_str());
    for (size_t j = 2; j < t.shape.size(); j++) p.taps *= (int)t.shape[j];
    p.N = (int)t.shape[0]; p.K = (int)t.shape[1] * p.taps;
    if (up) {
      if (p.taps != 4) FAIL("%s: no 2x2 transposed convolution", names[i].c_str());
      p.N = 4 * (int)t.shape[1]; p.K = (int)t.shape[0];
    }
    p.w = st.to_f32(names[i] + ".weight");
    if (st.has(names[i] + ".bias")) p.b = st.to_f32(names[i] + ".bias");
    p.at = N;
    N += pad32(p.N);
    if (K && p.K != K) FAIL("%s: %d inputs beside %d", names[i].c_str(), p.K, K);
    K = p.K;
  }
  Conv c;
  c.cin = K; c.cin_p = std::max(pad32(K), least);
  c.cout = c.cout_p = N;
  c.k = 1;
  auto part = [&](int o) -> const Part* {
    size_t i = ps.size() - 1;
    while (ps[i].at > o) i--;
    return o - ps[i].at < ps[i].N ? &ps[i] : nullptr;
  };
  conv_weights(c, true, [&](int o, uint16_t* d) {
    const Part* p = part(o);
    if (!p) return;
    const int r = o - p->at;
    if (up) {
      const int C = p->N / 4;
      for (int i = 0; i < K; i++) d[i] = f2bf(p->w[((size_t)i * C + r % C) * 4 + r / C]);
    } else {
      const float* s = p->w.data() + (size_t)r * K;
      const int C = K / p->taps;
      for (int t = 0; t < p->taps; t++)
        for (int i = 0; i < C; i++) d[t * C + i] = f2bf(s[(size_t)i * p->taps + t]);
    }
  });
  std::vector<float> b(N, 0.f);
  for (auto& p : ps)
    if (!p.b.empty())
      for (int o = 0; o < p.N; o++) b[p.at + o] = p.b[up ? o % (p.N / 4) : o];
  c.b = upload(b, false);
  return conv_linear(std::move(c));
}

void gemm(const Linear& l, const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode, kern::Act act) {
  kern::GemmOut o;
  o.out = y; o.ldo = ldy; o.mode = mode; o.act = act;
  linear_any(l, x, ldx, M, o);
}
DBuf gemm(const Linear& l, const bf16_t* x, int64_t ldx, int M, kern::Act act) {
  DBuf y((size_t)M * l.N * 2);
  gemm(l, x, ldx, M, y.get(), l.N, kern::OutMode::StoreBF16, act);
  return y;
}
kern::Layout heads_layout() { return sched::narrow_frags() ? kern::Layout::Frag : kern::Layout::Rows; }
DBuf heads(const Linear& l, const bf16_t* x, int64_t ldx, int M) {
  kern::GemmOut o;
  o.ol = heads_layout();
  DBuf y((size_t)kern::lay_bytes(o.ol, M, l.N * 2));
  o.out = y.get(); o.ldo = l.N;
  linear_any(l, x, ldx, M, o);
  return y;
}
void Mlp::load(const SafeTensors& st, const std::vector<std::string>& names, int least) {
  l.clear();
  for (auto& n : names) l.push_back(stack(st, {n}, false, least));
}
void Mlp::run(const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode, kern::Layout ol) const {
  DBuf h;
  for (size_t i = 0; i + 1 < l.size(); i++) {
    DBuf n = gemm(l[i], x, ldx, M, kern::Act::Relu);
    h = std::move(n);
    x = h.as<bf16_t>(); ldx = l[i].N;
  }
  kern::GemmOut o;
  o.out = y; o.ldo = ldy; o.mode = mode; o.ol = ol;
  linear_any(l.back(), x, ldx, M, o);
}
DBuf Mlp::run(const bf16_t* x, int64_t ldx, int M) const {
  DBuf y((size_t)M * N() * 2);
  run(x, ldx, M, y.get(), N());
  return y;
}
size_t Mlp::bytes() const {
  size_t n = 0;
  for (auto& a : l) n += a.bytes();
  return n;
}

void HostLinear::load(const SafeTensors& st, const std::string& name) {
  const TInfo& t = st.info(name + ".weight");
  N = (int)t.shape[0]; K = (int)(t.numel() / N);
  w = st.to_f32(name + ".weight");
  b = st.has(name + ".bias") ? st.to_f32(name + ".bias") : std::vector<float>(N, 0.f);
}
void HostLinear::add(const float* x, float* y) const {
  for (int n = 0; n < N; n++) {
    float s = 0.f;
    const float* r = &w[(size_t)n * K];
    for (int k = 0; k < K; k++) s += r[k] * x[k];
    y[n] += s + b[n];
  }
}
std::vector<float> HostLinear::run(const std::vector<float>& x) const {
  if ((int)x.size() != K) FAIL("SAM 3: %zu values for a linear of %d", x.size(), K);
  std::vector<float> y(N, 0.f);
  add(x.data(), y.data());
  return y;
}
void HostMlp::load(const SafeTensors& st, const std::vector<std::string>& names) {
  l.assign(names.size(), {});
  for (size_t i = 0; i < names.size(); i++) l[i].load(st, names[i]);
}
std::vector<float> HostMlp::run(std::vector<float> x) const {
  for (size_t i = 0; i < l.size(); i++) {
    x = l[i].run(x);
    if (i + 1 < l.size())
      for (float& v : x) v = std::max(v, 0.f);
  }
  return x;
}

void Norm::load(const SafeTensors& st, const std::string& name, float e) {
  w = load_vec_f32(st, name + ".weight");
  b = load_vec_f32(st, name + ".bias");
  eps = e;
}
void Norm::run(float* x, int M, int D, bool keep, bf16_t* y, const bf16_t* pos, bf16_t* yp, const float* pos32) const {
  kern::NormRowsArgs a;
  a.x = x; a.ldx = a.ldz = a.ldy = a.ldp = a.ldyp = D; a.M = M; a.D = D;
  a.w = w.as<float>(); a.b = b.as<float>(); a.eps = eps;
  a.z = keep ? x : nullptr; a.y = y; a.pos = pos; a.pos32 = pos32; a.yp = yp;
  kern::norm_rows(a, st_main());
}
void rows_bf16(const float* x, int M, int D, bf16_t* y, const bf16_t* pos, bf16_t* yp, const float* pos32) {
  kern::NormRowsArgs a;
  a.x = x; a.ldx = a.ldy = a.ldp = a.ldyp = D; a.M = M; a.D = D;
  a.y = y; a.pos = pos; a.pos32 = pos32; a.yp = yp;
  kern::norm_rows(a, st_main());
}

// ---------------- the memory encoder's last part ----------------
void Fuser::load(const SafeTensors& st, const std::string& name) {
  for (int i = 0; i < 2; i++) {
    const std::string p = name + std::to_string(i) + ".";
    Block& b = l[i];
    const std::vector<float> w = st.to_f32(p + "depthwise_conv.weight");  // [D, 1, 7, 7]
    if (w.size() != (size_t)D * 49) FAIL("%s: unexpected depthwise convolution", p.c_str());
    std::vector<uint16_t> r(w.size());
    for (int c = 0; c < D; c++)
      for (int t = 0; t < 49; t++) r[(size_t)t * D + c] = f2bf(w[(size_t)c * 49 + t]);
    b.w = upload(r, false);
    b.b = load_vec_f32(st, p + "depthwise_conv.bias");
    b.scale = load_vec_f32(st, p + "scale");
    b.n.load(st, p + "layer_norm", 1e-6f);
    b.up = stack(st, {p + "pointwise_conv1"}); b.down = stack(st, {p + "pointwise_conv2"});
  }
}
size_t Fuser::bytes() const {
  size_t n = 0;
  for (auto& b : l) n += b.w.size() + b.up.bytes() + b.down.bytes();
  return n;
}
void Fuser::run(float* x, bf16_t* y, int g, const std::function<void(int)>& after) const {
  const int M = g * g;
  DBuf t((size_t)M * D * 2);
  for (int i = 0; i < 2; i++) {  // depthwise convolution, norm, two linears, a gate a channel
    const Block& b = l[i];
    if (i) rows_bf16(x, M, D, y);
    kern::GConvArgs c;
    c.x = y; c.H = c.W = c.Ho = c.Wo = g; c.C = c.Cp = c.Cout = c.Coutp = c.groups = D;
    c.w = b.w.as<bf16_t>(); c.bias = b.b.as<float>(); c.kh = c.kw = 7; c.pad_t = c.pad_l = 3; c.y = t.as<bf16_t>();
    rt::conv_grouped(c, st_main());
    kern::NormRowsArgs a;
    a.x16 = a.y = t.as<bf16_t>(); a.ldx = a.ldy = D; a.M = M; a.D = D; a.w = b.n.w.as<float>(); a.b = b.n.b.as<float>(); a.eps = b.n.eps;
    kern::norm_rows(a, st_main());
    const DBuf h = gemm(b.up, t.as<bf16_t>(), D, M, kern::Act::GeluErf);
    kern::GemmOut o;
    o.out = x; o.ldo = D; o.mode = kern::OutMode::ResidGateF32; o.gate = b.scale.as<float>();
    linear_any(b.down, h.as<bf16_t>(), b.up.N, M, o);
    if (after) after(i);
  }
}

// ---------------- attention ----------------
void attend(const Heads& q, int Mq, const Heads& k, const Heads& v, int Mk, int D, int n, const Linear& out, float* x, const Bias& bias, kern::OutMode mode) {
  DBuf o((size_t)Mq * D * 2);
  if (heads_layout() == kern::Layout::Frag) {
    kern::AttnNarrowArgs a;
    a.q = q.p; a.q_ld = q.ld; a.qc = q.c; a.k = k.p; a.k_ld = k.ld; a.kc = k.c; a.v = v.p; a.v_ld = v.ld; a.vc = v.c;
    a.Mq = Mq; a.Mk = Mk; a.heads = n; a.d = D / n;
    a.by = bias.y; a.bx = bias.x; a.kh = bias.kh; a.kw = bias.kw; a.q0 = bias.q0; a.ldb = bias.ld;
    a.o = o.as<bf16_t>(); a.o_ts = D;
    rt::attention_narrow(a, st_main());
    gemm(out, o.as<bf16_t>(), D, Mq, x, out.N, mode);
    return;
  }
  kern::AttnBiasArgs a;
  a.d = D / n; a.heads = n; a.scale = 1.f / sqrtf((float)a.d);
  a.q = q.p + q.c; a.q_ts = q.ld; a.k = k.p + k.c; a.k_ts = k.ld; a.v = v.p + v.c; a.v_ts = v.ld;
  a.q_hs = a.k_hs = a.v_hs = a.o_hs = a.d;
  a.Mq = Mq; a.Mk = Mk; a.o = o.as<bf16_t>(); a.o_ts = D;
  a.by = bias.y; a.bx = bias.x; a.kh = bias.kh; a.kw = bias.kw; a.q0 = bias.q0; a.ldb = bias.ld;
  kern::attention_bias(a, st_main());
  gemm(out, o.as<bf16_t>(), D, Mq, x, out.N, mode);
}

// ---------------- the pyramid ----------------
size_t conv_bytes(const Conv& c) { return c.w.size() + c.wf.size() + c.wz.size() + c.b.size(); }

void Neck::load(const SafeTensors& st, const std::string& p, bool original) {
  for (int i = 0; i < 3; i++) {
    const std::string n = p + std::to_string(i) + ".";
    if (i == 0) {
      l[i].up1 = stack(st, {n + (original ? "dconv_2x2_0" : "scale_layers.0")}, true);
      l[i].up2 = stack(st, {n + (original ? "dconv_2x2_1" : "scale_layers.2")}, true);
    } else if (i == 1) {
      l[i].up1 = stack(st, {n + (original ? "dconv_2x2" : "scale_layers.0")}, true);
    }
    l[i].one = stack(st, {n + (original ? "conv_1x1" : "proj1")});
    l[i].three = load_conv(st, n + (original ? "conv_3x3" : "proj2"));
  }
}
size_t Neck::bytes() const {
  size_t n = 0;
  for (auto& a : l) n += a.up1.bytes() + a.up2.bytes() + a.one.bytes() + conv_bytes(a.three);
  return n;
}
Map new_map(int H, int W, int C) {
  Map m;
  m.H = H; m.W = W; m.C = C;
  m.x = DBuf((size_t)H * W * m.Cp() * 2 + 64);  // (a linear of 32 channels reads 64: the next pixel's times 0)
  return m;
}
Map conv_map(const Conv& c, const Map& x, int stride) {
  if (x.C != c.cin) FAIL("SAM 3: a map of %d channels for a convolution of %d", x.C, c.cin);
  const int pad = c.k / 2;
  Map o = new_map((x.H + 2 * pad - c.k) / stride + 1, (x.W + 2 * pad - c.k) / stride + 1, c.cout);
  kern::ConvParams p{};
  p.in = x.x.as<bf16_t>(); p.H = x.H; p.W = x.W; p.Cin = c.cin_p;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.bias = c.b.as<float>();
  p.kh = p.kw = c.k; p.stride = stride; p.pad_t = p.pad_l = pad;
  p.Ho = o.H; p.Wo = o.W; p.out = o.x.as<bf16_t>();
  rt::conv2d(p, st_main());
  return o;
}
Map pixel_map(const Linear& l, const Map& x, int C) {
  if (l.K != x.Cp() || l.N != pad32(C)) FAIL("SAM 3: a 1x1 of %d x %d on %d channels", l.N, l.K, x.C);
  Map o = new_map(x.H, x.W, C);
  kern::GemmOut g;
  g.out = o.x.get(); g.ldo = o.Cp(); g.mode = kern::OutMode::StoreBF16;
  linear_any(l, x.x.as<bf16_t>(), x.Cp(), x.H * x.W, g);
  return o;
}
Map enlarge(const Linear& l, const bf16_t* x, int H, int W, kern::Act act) {
  Map y = new_map(2 * H, 2 * W, l.N / 4);
  kern::D2SArgs a;
  a.ldx = l.N; a.H = H; a.W = W; a.C = y.C; a.r = 2; a.y = y.x.as<bf16_t>(); a.Cp = y.Cp();
  if (act == kern::Act::None && l.wt == WT::BF16 && l.wl == kern::Layout::Frag && l.w && !l.ws && !l.group && l.loras.empty() && (!l.ldw || l.ldw == l.K)) {
    kern::ConvParams p{};  // both in one launch, where the kernel can
    p.in = x; p.H = p.Ho = H; p.W = p.Wo = W; p.Cin = l.K; p.Cout = l.N; p.kh = p.kw = p.stride = 1;
    p.wf = l.w.as<bf16_t>(); p.bias = l.bias ? l.bias.as<float>() : nullptr;
    if (rt::conv_d2s(p, a)) { rt::conv2d(p, st_main()); return y; }
  }
  const DBuf t = gemm(l, x, l.K, H * W, act);
  a.x = t.as<bf16_t>();
  rt::depth_to_space(a, st_main());
  return y;
}
Map Neck::level(int i, const Map& x) const {
  Map m;
  const Map* s = &x;
  if (i < 2) {
    if (l[i].up1.K != x.Cp()) FAIL("SAM 3: a map of %d channels for a transposed convolution of %d", x.C, l[i].up1.K);
    m = enlarge(l[i].up1, x.x.as<bf16_t>(), x.H, x.W, i == 0 ? kern::Act::GeluErf : kern::Act::None);
    if (i == 0) m = enlarge(l[i].up2, m.x.as<bf16_t>(), m.H, m.W);
    s = &m;
  }
  return conv_map(l[i].three, pixel_map(l[i].one, *s, l[i].one.N));
}

// ---------------- positions, pictures ----------------
void sine128(float p, float* o, int n) {
  for (int i = 0; i < n; i++) {
    const float a = p / std::pow(10000.f, (float)(i & ~1) / n);
    o[i] = i & 1 ? std::cos(a) : std::sin(a);
  }
}
std::vector<uint16_t> sine_grid(int h, int w, int n) {
  auto axis = [&](int m) {
    std::vector<float> t((size_t)m * n);
    for (int i = 0; i < m; i++) sine128((float)(i + 1) / ((float)m + 1e-6f) * 6.283185307179586f, &t[(size_t)i * n], n);
    return t;
  };
  const std::vector<float> y = axis(h), x = axis(w);
  std::vector<uint16_t> o((size_t)h * w * 2 * n);
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++)
      for (int i = 0; i < n; i++) {
        o[((size_t)r * w + c) * 2 * n + i] = f2bf(y[(size_t)r * n + i]);
        o[((size_t)r * w + c) * 2 * n + n + i] = f2bf(x[(size_t)c * n + i]);
      }
  return o;
}

template <int C, class T>
static std::vector<float> resize_rows(const T* px, int W, int H, int w, int h) {
  struct Taps { std::vector<int> from; std::vector<float> w; int n = 0; };  // of an axis: n weights an output
  auto taps = [](int in, int out) {
    Taps t;
    const float scale = (float)in / out, sup = std::max(scale, 1.f), inv = scale >= 1.f ? 1.f / scale : 1.f;
    t.n = (int)std::ceil(sup) * 2 + 1;
    t.from.resize(out);
    t.w.assign((size_t)out * t.n, 0.f);
    for (int i = 0; i < out; i++) {
      const float c = scale * (i + 0.5f);
      const int a = std::max((int)(c - sup + 0.5f), 0), n = std::min(std::min((int)(c + sup + 0.5f), in) - a, t.n);
      float s = 0.f;
      for (int j = 0; j < n; j++) s += t.w[(size_t)i * t.n + j] = std::max(0.f, 1.f - std::fabs((a + j + 0.5f - c) * inv));
      for (int j = 0; j < n; j++) t.w[(size_t)i * t.n + j] /= s;
      t.from[i] = a;
    }
    return t;
  };
  const Taps tx = taps(W, w), ty = taps(H, h);
  std::vector<float> mid((size_t)w * H * C), o((size_t)w * h * C, 0.f);
  parallel_for(H, 8, [&](int y) {
    const T* s = px + (size_t)y * W * C;
    float* d = &mid[(size_t)y * w * C];
    for (int x = 0; x < w; x++, d += C) {
      const float* k = &tx.w[(size_t)x * tx.n];
      float a[C] = {};
      const int n = std::min(tx.n, W - tx.from[x]);
      for (int j = 0; j < n; j++)
        for (int c = 0; c < C; c++) a[c] += k[j] * s[(tx.from[x] + j) * C + c];
      for (int c = 0; c < C; c++) d[c] = a[c];
    }
  });
  parallel_for(h, 8, [&](int y) {
    float* a = &o[(size_t)y * w * C];
    const float* k = &ty.w[(size_t)y * ty.n];
    const int n = std::min(ty.n, H - ty.from[y]);
    for (int j = 0; j < n; j++) {
      const float* s = &mid[(size_t)(ty.from[y] + j) * w * C];
      for (int i = 0; i < w * C; i++) a[i] += k[j] * s[i];
    }
  });
  return o;
}
std::vector<uint8_t> resize_antialias(const uint8_t* rgb, int W, int H, int w, int h) {
  if (W == w && H == h) return std::vector<uint8_t>(rgb, rgb + (size_t)W * H * 3);
  const std::vector<float> f = resize_rows<3>(rgb, W, H, w, h);
  std::vector<uint8_t> o(f.size());
  for (size_t i = 0; i < o.size(); i++) o[i] = (uint8_t)std::clamp((int)std::nearbyint(f[i]), 0, 255);
  return o;
}
std::vector<float> resize_antialias(const float* x, int W, int H, int w, int h) {
  if (W == w && H == h) return std::vector<float>(x, x + (size_t)W * H);
  return resize_rows<1>(x, W, H, w, h);
}

}  // namespace korat::sam3
