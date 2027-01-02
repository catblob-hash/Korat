#include "models/clip_vision.h"
#include <cmath>
#include "models/vit_image.h"
#include "runtime/ops.h"

namespace korat {

static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

namespace {
struct Names { std::string cls, pos, patch, pre; VitNames v; };
bool names(const SafeTensors& st, Names& n) {
  for (const char* p : {"visual.", "", "model.visual."})
    if (const std::string P = p; st.has(P + "cls_embedding") && st.has(P + "transformer.0.attn.to_qkv.weight")) {
      n = {P + "cls_embedding", P + "pos_embedding", P + "patch_embedding", P + "pre_norm", {}};
      n.v.block = P + "transformer.";
      n.v.norm1 = "norm1"; n.v.norm2 = "norm2"; n.v.qkv = {"attn.to_qkv"}; n.v.out = "attn.proj"; n.v.up = {"mlp.0"}; n.v.down = "mlp.2";
      return true;
    }
  for (const char* p : {"vision_model.", "", "clip_vision.vision_model.", "image_encoder.vision_model."})
    if (const std::string P = p; st.has(P + "embeddings.class_embedding") && st.has(P + "pre_layrnorm.weight")) {
      n = {P + "embeddings.class_embedding", P + "embeddings.position_embedding.weight", P + "embeddings.patch_embedding", P + "pre_layrnorm", {}};
      n.v.block = P + "encoder.layers.";
      n.v.norm1 = "layer_norm1"; n.v.norm2 = "layer_norm2"; n.v.qkv = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}; n.v.out = "self_attn.out_proj";
      n.v.up = {"mlp.fc1"}; n.v.down = "mlp.fc2";
      return true;
    }
  return false;
}
}  // namespace

bool ClipVision::is_clip_vision(const SafeTensors& st) { Names n; return names(st, n); }

void ClipVision::load(const std::string& path, const StagePrec& prec, size_t reserve) {
  if (path == path_ && prec == prec_) return;
  unload();
  auto st = std::make_shared<SafeTensors>(path);
  Names n;
  if (!names(*st, n)) FAIL("%s does not look like CLIP's picture encoder", path.c_str());
  patch_.load(*st, n.patch);
  grid_.load(*st, n.cls, n.pos);
  pre_.load(*st, n.pre, 1e-5f);
  VitShape s;
  s.heads = 16;
  s.eps = 1e-5f;
  if (grid_.D != 1280 || patch_.p != 14 || grid_.n != kSize / 14) FAIL("%s: a picture encoder %d wide with patches of %d, Wan reads ViT-H/14's rows", path.c_str(), grid_.D, patch_.p);
  vit_.load(st, n.v, s, prec, reserve, "CLIP's picture encoder");
  prec_ = prec;
  path_ = path;
}
void ClipVision::unload() {
  vit_.unload();
  patch_ = VitPatch(); grid_ = VitGrid(); pre_ = Norm32();
  path_.clear();
}

std::vector<float> ClipVision::encode(const uint8_t* rgb, int W, int H, const Show& show) {
  if (!loaded()) FAIL("CLIP's picture encoder not loaded");
  std::vector<float> px = resize_cubic(rgb, W, H, kSize, kSize);
  for (size_t i = 0; i < px.size(); i++) px[i] = (px[i] - kMean[i % 3]) / kStd[i % 3];
  const int M = rows(), D = dim(), n = grid_.n;
  const int64_t ld = vit_.ldx();
  DBuf e((size_t)M * ld * 4), x((size_t)M * ld * 4);
  h2d(e.get(), download<float>(grid_.rows(n, n, ld).get(), (size_t)M * ld).data(), (size_t)M * ld * 4);
  patch_.run(px.data(), 1, kSize, kSize, e.as<float>() + ld, ld, true);
  pre_.run(e.as<float>(), ld, M, D, x.as<float>(), ld);
  auto out = [&](const DBuf& d) {
    const std::vector<float> v = download<float>(d.get(), (size_t)M * ld);
    std::vector<float> r((size_t)M * D);
    for (int i = 0; i < M; i++) std::copy_n(&v[(size_t)i * ld], D, &r[(size_t)i * D]);
    return r;
  };
  if (show) show("embed", out(x));
  Vit::Work w;
  vit_.run(x.as<float>(), vit_.seq(M), 0, vit_.layers() - 1, w);
  std::vector<float> r = out(x);
  if (show) show("rows", r);
  return r;
}

}  // namespace korat
