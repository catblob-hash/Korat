// The models SCAIL-2 (engine_scail.cpp) runs on, Wan 2.1's: umT5-XXL, the DiT, the video VAE, the picture half of OpenCLIP ViT-H/14.
#include "pipeline/wan_run.h"

namespace korat {

// ---------------- models ----------------
void Engine::ensure_umt5(const std::string& path, const StagePrec& p) {
  const WConv conv = p.conv(WT::I8);  // 16-bit weights: int8 unless the stage asks otherwise, as every text encoder
  umt5_.set_precision(p);
  if (umt5_.loaded() && umt5_.path() == path && umt5_.conv() == conv) {
    // layers in RAM since an earlier job: back while there is room besides the DiT job's working memory (as ensure_te)
    if (umt5_.streamed_layers() > 0) vram_.promote_once("umt5", std::max<size_t>((1536ull << 20) + work_reserved(), dit_reserve_));
    return;
  }
  if (umt5_.loaded()) umt5_.unload();
  SafeTensors probe(path);
  size_t need = 0;
  for (auto& kv : probe.all()) {
    const TInfo& t = kv.second;
    if (t.shape.size() != 2 || kv.first == "shared.weight" || kv.first == "token_embedding.weight" || kv.first.rfind("encoder.embed", 0) == 0) continue;
    const bool b16 = t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32;
    need += b16 ? (size_t)t.numel() * conv.bits() / 8 : stored_gpu_bytes(probe, kv.first, t);
  }
  if (wan_.loaded() && device_free_mem() + vram_.unused_cache_bytes("wan") < need + (1536ull << 20)) {
    make_room(512ull << 20, "wan");  // next to the loaded DiT: every layer streams, the DiT stays
    umt5_.load(path, conv, 0);
    return;
  }
  make_room(need, "umt5");
  const size_t fr = device_free_mem(), keep = datapath::VramGov::kMargin + work_reserved();
  umt5_.load(path, conv, fr >= need + keep ? SIZE_MAX : fr > keep ? fr - keep : 0);
}

void Engine::ensure_wan(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8, int rows, size_t reserve, const std::vector<LoraSpec>& loras) {
  dit_reserve_ = reserve;
  if (wan_.loaded() && wan_.lora_needs_reload(loras)) {
    wan_.unload();
    wan_conds_.clear();
  }
  if (wan_.loaded() && wan_.path() == path && conv_serves(wan_.conv(), conv, wan_.weight_type(), wan_.native_act())) {
    vram_.fit(wan_.weights(), reserve, "wan", "Wan DiT");
  } else {
    if (wan_.loaded()) wan_.unload();
    wan_conds_.clear();
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(probe, kv.first, t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.shape.size() == 2 && (kv.first.find("blocks.") != std::string::npos || kv.first.find("transformer.layers.") != std::string::npos))
        n = (size_t)t.numel() * conv.bits() / 8;
      need += n;
    }
    make_room(need + reserve, "wan");
    wan_.load(path, conv, reserve, rows, loras);
  }
  wan_.set_act({act ? *act : wan_.native_act(), conv.by});
  wan_.set_attn8(attn8);
  if (active_loras(loras) != wan_.loras()) {
    wan_conds_.clear();  // (the text's K / V go through them too)
    if (const size_t tails = wan_.tails_ahead(loras)) vram_.fit(wan_.weights(), reserve + tails, "wan", "Wan DiT");  // (their room first: 1.5 GB a file of rank 256)
    wan_.set_loras(loras);
    if (!active_loras(loras).empty()) vram_.fit(wan_.weights(), reserve, "wan", "Wan DiT");  // (tails lie in VRAM: 2 GB at rank 256)
  }
}

void Engine::ensure_wanvae(const std::string& path, bool encoder, bool decoder, size_t work) {
  if (path.empty()) FAIL("this step needs the Wan video VAE");
  device_trim();  // (the DiT's scratch blocks are of other sizes; the governor would count them as room)
  if (wanvae_.serves(path) && wanvae_.has_encoder() >= encoder && wanvae_.has_decoder() >= decoder) {
    vram_.phase_room(work, "wanvae", "Wan VAE");
    return;
  }
  size_t file = 0;
  SafeTensors probe(path);
  for (auto& kv : probe.all()) file += (size_t)kv.second.numel() * 2;  // (runs in bf16)
  if (sched::free_rounding()) file *= 3;  // (Conv::wz)
  // (weights and working memory: units to RAM first, models go only when that is not enough)
  if (!vram_.phase_room(file + work, "wanvae", "Wan VAE")) make_room(file + work, "wanvae");
  wanvae_.load(path, encoder, decoder);
}

std::pair<std::string, Engine::Cond> Engine::wan_text(const std::string& te_path, const StagePrec& te_p, std::vector<int> ids,
                                                      const std::function<void(json)>& ev, json& timings) {
  const sched::FreeRounding rounds(te_p.free);
  if (ids.empty()) FAIL("empty token list");
  if (ids.size() > 512) {
    LOGW("prompt of %zu tokens cut to the 512 Wan reads", ids.size());
    ids.resize(512);
    ids.back() = 1;
  }
  const std::string ck = "wan|" + te_path + "|" + stage_key(te_p) + "|" + hex(fnv(ids.data(), ids.size() * 4)) + strf("|%zu", ids.size());
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    ensure_umt5(te_path, te_p);
    DBuf h;
    with_room("text encoder", &umt5_.weights(), [&] { h = umt5_.encode(ids); });
    Cond c;
    c.L = (int)ids.size();
    c.emb = download<float>(h.get(), (size_t)c.L * umt5_.hidden());
    cond_cache_[ck] = std::move(c);
    timings["te_mode"] = umt5_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<float> Engine::wan_clip(const std::string& path, const StagePrec& p, const uint8_t* rgb, int W, int H, const std::function<void(json)>& ev, json& timings) {
  if (path.empty()) FAIL("this model reads the picture through CLIP too: it needs its picture encoder (clip_vision_h)");
  const std::string key = path + "|" + stage_key(p) + "|" + hex(fnv(rgb, (size_t)W * H * 3, W * 31 + H));
  if (auto it = wan_clips_.find(key); it != wan_clips_.end()) return it->second;
  ev({{"event", "stage"}, {"stage", "clip"}});
  Timer t;
  device_trim();
  size_t need = 512ull << 20;  // (its working memory and what the runtime takes with the first kernels)
  if (!wan_eye_.loaded() || wan_eye_.path() != path || !(wan_eye_.prec() == p)) {
    SafeTensors probe(path);
    for (auto& kv : probe.all())
      if (kv.first.find("textual") == std::string::npos) need += (size_t)kv.second.numel() * 2;
  }
  if (!vram_.phase_room(need, "waneye", "CLIP")) make_room(need, "waneye");
  std::vector<float> r;
  with_room("CLIP", wan_.loaded() ? &wan_.weights() : nullptr, [&] {
    wan_eye_.load(path, p, 256ull << 20);
    r = wan_eye_.encode(rgb, W, H);
  });
  while (wan_clips_.size() > 64) wan_clips_.erase(wan_clips_.begin());
  wan_clips_[key] = r;
  timings["clip_ms"] = timings.value("clip_ms", 0.0) + t.ms();
  return r;
}

}  // namespace korat
