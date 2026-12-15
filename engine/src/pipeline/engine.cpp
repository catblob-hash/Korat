#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace korat {

RGBAImage load_rgba(const std::string& path, int w, int h) {
  RGBAImage im;
  im.w = w; im.h = h;
  im.px.resize((size_t)w * h * 4);
  std::ifstream f(path, std::ios::binary);
  if (!f) FAIL("cannot read image %s", path.c_str());
  f.read((char*)im.px.data(), im.px.size());
  if ((size_t)f.gcount() != im.px.size()) FAIL("image %s: expected %zu bytes", path.c_str(), im.px.size());
  return im;
}

void save_rgba(const std::string& path, const std::vector<uint8_t>& px) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary);
    if (!f) FAIL("cannot write %s", path.c_str());
    f.write((const char*)px.data(), px.size());
  }
  if (rename(tmp.c_str(), path.c_str()) != 0) FAIL("cannot rename %s", tmp.c_str());
}

// Linear latent -> RGB preview map fitted on decoded images (see tools/ref/fit_preview.py).
#include "pipeline/preview_factors.inc"

Engine::Engine() {
  register_vram();
  batcher_ = std::thread([this] {
    (void)hipSetDevice(dev().id);
    batcher_loop();
  });
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> lk(st_mu_);
    quit_ = true;
  }
  batch_cv_.notify_all();
  if (batcher_.joinable()) batcher_.join();
}

void Engine::configure(const json& o) {
  std::unique_lock<std::timed_mutex> g(gpu_mu_);
  if (o.contains("lora_mode")) {
    const std::string m = o["lora_mode"].get<std::string>();
    if (m != "merge" && m != "dynamic") FAIL("lora_mode must be merge or dynamic");
    lora_dynamic_ = m == "dynamic";
  }
  max_batch_rows_ = std::max(1024, o.value("max_batch_rows", max_batch_rows_));
  batch_wait_ms_ = o.value("batch_wait_ms", batch_wait_ms_);
  group_rows_ = std::max(1, o.value("group_rows", group_rows_.load()));
  LOGI("engine options: lora %s, max_batch_rows %d, batch_wait %.0f ms, group_rows %d",
       lora_dynamic_ ? "dynamic" : "merge", max_batch_rows_, batch_wait_ms_, group_rows_.load());
}

json Engine::options() const {
  return {{"lora_mode", lora_dynamic_ ? "dynamic" : "merge"}, {"max_batch_rows", max_batch_rows_},
          {"batch_wait_ms", batch_wait_ms_}, {"group_rows", group_rows_.load()}};
}

// ---------------- job admission ----------------
void Engine::begin_job(const std::string& wkey) {
  std::unique_lock<std::mutex> lk(st_mu_);
  st_cv_.wait(lk, [&] { return exclusive_wait_ == 0 && (inflight_ == 0 || wkey == weights_key_); });
  if (inflight_ == 0) weights_key_ = wkey;
  inflight_++;
}

void Engine::finish_job(int rows) {
  {
    std::lock_guard<std::mutex> lk(st_mu_);
    inflight_--;
    inflight_rows_ -= rows;
    if (rows > 0) admitted_--;
    if (admitted_ == 0) max_transient_ = 0;
  }
  st_cv_.notify_all();
}

bool Engine::others_in_flight() {
  std::lock_guard<std::mutex> lk(st_mu_);
  return inflight_ > 1;
}

size_t Engine::work_reserved() {
  std::lock_guard<std::mutex> lk(st_mu_);
  return admitted_ > 0 ? std::max((size_t)std::min(max_batch_rows_, inflight_rows_) * work_per_row_, max_transient_) : 0;
}

void Engine::wait_vram(std::unique_lock<std::timed_mutex>& g, size_t resident, int rows, size_t per_row, size_t transient) {
  // The batch's working memory is allocated per pass (and cached), so it counts as free here; what this job keeps
  // (conditionings, K/V caches) plus one stacked pass of every job in flight (up to max_batch_rows) must fit. While
  // other jobs are in flight the job waits for one to finish rather than evicting the text encoder (reloading it
  // for every job costs more than the batching gains); alone, it may evict it.
  const size_t margin = 1024ull << 20;
  for (;;) {
    int others_rows;
    bool others;  // admitted jobs holding memory (jobs waiting here hold none and don't count: no mutual waits)
    size_t others_transient;
    {
      std::lock_guard<std::mutex> lk(st_mu_);
      others = admitted_ > 0;
      others_rows = inflight_rows_;
      others_transient = max_transient_;
    }
    // transient GPU work runs one at a time (stacked passes, VAE encode / decode): the largest must fit
    const size_t work = std::max((size_t)std::min(max_batch_rows_, others_rows + rows) * per_row,
                                 std::max(transient, others_transient));
    device_trim();
    if (device_free_mem() < resident + work + margin) vram_.drop_unused();  // conditionings / K/V caches no job uses
    if (!others && device_free_mem() < resident + work + margin) vram_.unload_once();
    if (getenv("KORAT_BATCH_MEM"))
      LOGI("admission: free %.2f GiB, job keeps %.2f GiB, transient work %.2f GiB, %s", device_free_mem() / 1073741824.0,
           resident / 1073741824.0, work / 1073741824.0, others ? "others admitted" : "alone");
    if (!others || device_free_mem() >= resident + work + margin) {
      std::lock_guard<std::mutex> lk(st_mu_);
      inflight_rows_ += rows;
      admitted_++;
      work_per_row_ = per_row;
      max_transient_ = std::max(max_transient_, transient);
      return;
    }
    // wait for an admitted job to finish (it frees its conditionings / caches)
    g.unlock();
    {
      std::unique_lock<std::mutex> lk(st_mu_);
      const int n = admitted_;
      st_cv_.wait_for(lk, std::chrono::seconds(2), [&] { return admitted_ < n; });
    }
    g.lock();
  }
}

bool is_oom(const std::exception& e) { return strstr(e.what(), "out of GPU memory") != nullptr; }

void Engine::wait_for_memory(std::unique_lock<std::timed_mutex>& g, int attempt, size_t need, const std::string& keep) {
  // drop what no job uses; alone, evict models (make_room); else let a job in flight finish and free its share
  vram_.drop_unused();
  bool alone;
  {
    std::lock_guard<std::mutex> lk(st_mu_);
    alone = admitted_ <= 1;
  }
  if (alone) {
    LOGW("out of GPU memory, freeing %.1f GiB (attempt %d)", need / 1073741824.0, attempt);
    make_room(need, keep);
    return;
  }
  LOGW("out of GPU memory, waiting for a job in flight (attempt %d)", attempt);
  g.unlock();
  {
    std::unique_lock<std::mutex> lk(st_mu_);
    const int n = admitted_;
    st_cv_.wait_for(lk, std::chrono::seconds(3), [&] { return admitted_ < n; });
  }
  g.lock();
  device_trim();
}

Engine::Exclusive::Exclusive(Engine& eng) : e(eng) {
  std::unique_lock<std::mutex> lk(e.st_mu_);
  e.exclusive_wait_++;
  e.st_cv_.wait(lk, [&] { return e.inflight_ == 0; });
  e.exclusive_wait_--;
  e.inflight_++;  // keeps generate jobs out while this runs
  e.weights_key_ = "#exclusive";
  lk.unlock();
  g = std::unique_lock<std::timed_mutex>(e.gpu_mu_);
}

Engine::Exclusive::~Exclusive() {
  if (g.owns_lock()) g.unlock();
  {
    std::lock_guard<std::mutex> lk(e.st_mu_);
    e.inflight_--;
    e.weights_key_.clear();
  }
  e.st_cv_.notify_all();
}

// ---------------- step batcher ----------------
// Each job thread inside its sampler loop has at most one evaluation queued. Once every sampling job has one queued
// (or the oldest has waited batch_wait_ms), all of them run: compatible ones in stacked passes of up to
// max_batch_rows rows.
void Engine::eval(EvalReq& r) {
  Timer t;
  {
    std::lock_guard<std::mutex> lk(st_mu_);
    pending_.push_back(&r);
  }
  batch_cv_.notify_all();
  std::unique_lock<std::mutex> lk(st_mu_);
  done_cv_.wait(lk, [&] { return r.done; });
  r.wait_ms = t.ms();
  if (!r.err.empty()) FAIL("%s", r.err.c_str());
}

void Engine::batcher_loop() {
  using clock = std::chrono::steady_clock;
  std::unique_lock<std::mutex> lk(st_mu_);
  clock::time_point first{};
  size_t seen = 0;
  for (;;) {
    if (quit_) return;
    if (pending_.empty()) {
      seen = 0;
      batch_cv_.wait(lk);
      continue;
    }
    if (seen == 0) first = clock::now();
    seen = pending_.size();
    const bool all = (int)pending_.size() >= sampling_;
    const double waited = std::chrono::duration<double, std::milli>(clock::now() - first).count();
    if (!all && waited < batch_wait_ms_) {
      batch_cv_.wait_for(lk, std::chrono::microseconds((int64_t)((batch_wait_ms_ - waited) * 1000) + 100));
      continue;
    }
    std::vector<EvalReq*> reqs(pending_.begin(), pending_.end());
    pending_.clear();
    seen = 0;
    lk.unlock();
    {
      std::unique_lock<std::timed_mutex> g(gpu_mu_);
      run_batch(reqs);
    }
    lk.lock();
    for (auto* r : reqs) r->done = true;
    done_cv_.notify_all();
  }
}

void Engine::run_batch(std::vector<EvalReq*>& reqs) {
  // groups of compatible requests, in arrival order
  std::vector<std::vector<EvalReq*>> groups;
  for (auto* r : reqs) {
    bool placed = false;
    for (auto& gr : groups)
      if (gr[0]->family == r->family && gr[0]->key == r->key) { gr.push_back(r); placed = true; break; }
    if (!placed) groups.push_back({r});
  }
  for (auto& gr : groups) {
    size_t i = 0;
    while (i < gr.size()) {
      // one pass: requests while the rows fit (always at least one)
      std::vector<EvalReq*> pass;
      int rows = 0;
      const int cap = max_batch_rows_once_ > 0 ? max_batch_rows_once_ : max_batch_rows_;
      max_batch_rows_once_ = 0;
      while (i < gr.size() && (pass.empty() || rows + gr[i]->rows <= cap)) {
        rows += gr[i]->rows;
        pass.push_back(gr[i++]);
      }
      try {
        static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
        const size_t base = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
        for (auto* r : pass) h2d(r->dx, r->x->data(), r->x->size() * 4);
        if (pass[0]->family == 0) {
          std::vector<QwenImageDiT::Item> items;
          for (auto* r : pass) items.insert(items.end(), r->qwen.begin(), r->qwen.end());
          dit_.set_act(pass[0]->act);
          dit_.set_attn8(pass[0]->attn8);
          dit_.forward_batch(items);
          batched_items_ += (int64_t)items.size();
        } else if (pass[0]->family == 3) {
          std::vector<IdeogramDiT::Item> items;
          for (auto* r : pass) items.insert(items.end(), r->ideo.begin(), r->ideo.end());
          ideo_.set_act(pass[0]->act);
          ideo_.forward_batch(items);
          batched_items_ += (int64_t)items.size();
        } else if (pass[0]->family == 2) {
          std::vector<KreaDiT::Item> items;
          for (auto* r : pass) items.insert(items.end(), r->krea.begin(), r->krea.end());
          krea_.set_act(pass[0]->act);
          krea_.set_attn8(pass[0]->attn8);
          krea_.forward_batch(items);
          batched_items_ += (int64_t)items.size();
        } else {
          std::vector<MossDiT::Item> items;
          for (auto* r : pass) items.insert(items.end(), r->moss.begin(), r->moss.end());
          moss_.set_act(pass[0]->act);
          moss_.set_attn8(pass[0]->attn8);
          moss_.forward_batch(items);
          batched_items_ += (int64_t)items.size();
        }
        for (auto* r : pass)
          for (size_t k = 0; k < r->dv.size(); k++) {
            r->v[k]->resize(r->x->size());
            d2h(r->v[k]->data(), r->dv[k], r->x->size() * 4);
          }
        if (mem_log) {
          const size_t peak = scratch_peak_reset() - base;
          LOGI("batch: %zu requests, %d rows, scratch peak %.0f MiB (%.0f KiB / row)", pass.size(), rows, peak / 1048576.0,
               peak / 1024.0 / std::max(rows, 1));
        }
        batches_++;
        batched_evals_ += (int64_t)pass.size();
      } catch (std::exception& e) {
        try { device_trim(); } catch (...) {}
        if (pass.size() > 1 && is_oom(e)) {
          // the stacked pass did not fit: run its requests one by one (same results, see forward_batch)
          LOGW("stacked pass of %zu requests out of memory, running them one by one", pass.size());
          i -= pass.size();
          max_batch_rows_once_ = std::max(1, rows / 2);
          continue;
        }
        LOGE("batched evaluation failed: %s", e.what());
        for (auto* r : pass) r->err = e.what();
      }
    }
  }
}

void Engine::register_vram() {
  using M = datapath::VramGov::Model;
  using C = datapath::VramGov::Cache;
  auto none = [] { return (size_t)0; };
  // caches: what make_room drops first; owner = the model whose jobs use them (fit counts their unused bytes free)
  vram_.add(C{"dit", [this] { return !prefix_cache_.empty(); }, [this] { prefix_cache_.clear(); },
              [this] { prefix_cache_.remove_if([](const PrefixEntry& e) { return e.pre.use_count() == 1; }); },
              [this] {
                size_t n = 0;
                for (auto& e : prefix_cache_)
                  if (e.pre.use_count() == 1) n += e.pre->bytes();
                return n;
              }});
  vram_.add(C{"moss", [this] { return !moss_conds_.empty(); }, [this] { moss_conds_.clear(); },
              [this] { moss_conds_.remove_if([](const MossCondEntry& e) { return e.c.use_count() == 1; }); },
              [this] {
                size_t n = 0;
                for (auto& e : moss_conds_)
                  if (e.c.use_count() == 1) n += e.c->bytes();
                return n;
              }});
  vram_.add(C{"moss", [this] { return !moss_rkv_.empty(); }, [this] { moss_rkv_.clear(); },
              [this] { moss_rkv_.remove_if([](const RefKVEntry& e) { return e.kv.use_count() == 1; }); },
              [this] {
                size_t n = 0;
                for (auto& e : moss_rkv_)
                  if (e.kv.use_count() == 1) n += e.kv->bytes();
                return n;
              }});
  // Krea / Ideogram keep their conditionings by key (the job's own stay even when no job holds them yet)
  vram_.add(C{"krea", [this] { return !krea_conds_.empty(); }, [this] { drop_krea_caches(); }, nullptr,
              [this] {
                size_t n = 0;
                for (auto& e : krea_conds_)
                  if (e.c.use_count() == 1) n += e.c->bytes();
                return n;
              }});
  vram_.add(C{"ideogram", [this] { return !ideo_conds_.empty(); }, [this] { drop_ideo_caches(); }, nullptr,
              [this] {
                size_t n = 0;
                for (auto& e : ideo_conds_)
                  if (e.c.use_count() == 1) n += e.c->bytes();
                return n;
              }});
  // H3's refined text rows: kept while its DiT is loaded
  vram_.add(C{"h3", [this] { return !h3_txt_.empty(); }, nullptr, nullptr, [this] {
                size_t n = 0;
                for (auto& kv : h3_txt_) n += kv.second.size();
                return n;
              }});
  // models, in eviction order
  vram_.add(M{"te", "text encoder", [this] { return te_.loaded(); }, [this] { return te_.bytes(); },
              [this] { return &te_.weights(); }, true, [this] { te_.park(); }, [this] { te_.unload(); }});
  vram_.add(M{"dit", "DiT", [this] { return dit_.loaded(); }, [this] { return dit_.bytes(); },
              [this] { return &dit_.weights(); }, false, nullptr, [this] {
                dit_.unload();
                dit_key_.clear();
                prefix_cache_.clear();
              }});
  vram_.add(M{"moss", "MOSS DiT", [this] { return moss_.loaded(); }, [this] { return moss_.bytes(); },
              [this] { return &moss_.weights(); }, false, nullptr, [this] {
                moss_.unload();
                moss_key_.clear();
                drop_moss_caches();
              }});
  vram_.add(M{"krea", "Krea DiT", [this] { return krea_.loaded(); }, [this] { return krea_.bytes(); },
              [this] { return &krea_.weights(); }, false, nullptr, [this] {
                krea_.unload();
                krea_key_.clear();
                drop_krea_caches();
              }});
  vram_.add(M{"ideogram", "Ideogram DiT", [this] { return ideo_.loaded(); }, [this] { return ideo_.bytes(); },
              [this] { return &ideo_.weights(); }, false, nullptr, [this] {
                ideo_.unload();
                ideo_key_.clear();
                drop_ideo_caches();
              }});
  vram_.add(M{"ksr", "ImageSR DiT", [this] { return ksr_.loaded(); }, [this] { return ksr_.bytes(); }, nullptr, false,
              nullptr, [this] { ksr_.unload(); }});
  vram_.add(M{"h3", "H3 DiT", [this] { return h3_.loaded(); }, [this] { return h3_.bytes(); },
              [this] { return &h3_.weights(); }, false, nullptr, [this] {
                h3_.unload();
                h3_key_.clear();
                h3_txt_.clear();
              }});
  vram_.add(M{"h3vae", "", [this] { return h3vae_.loaded(); }, none, nullptr, false, nullptr, [this] { h3vae_.unload(); }});
  vram_.add(M{"h3vvae", "", [this] { return h3vvae_.loaded(); }, none, nullptr, false, nullptr, [this] { h3vvae_.unload(); }});
  vram_.add(M{"h3avae", "", [this] { return h3avae_.loaded(); }, none, nullptr, false, nullptr, [this] { h3avae_.unload(); }});
  vram_.add(M{"vae", "", [this] { return vae_.loaded(); }, none, nullptr, false, nullptr, [this] { vae_.unload(); }});
  // Vidu S3's models (a Vidu job runs alone and loads them stage by stage)
  vram_.add(M{"vidu", "",
              [this] {
                return vmini_.loaded() || vpro_.loaded() || vref_.loaded() || wvae_.loaded() || t5_.loaded() ||
                       vdac_.loaded() || vw2v_.loaded();
              },
              none, nullptr, false, nullptr, [this] { unload_vidu(""); }});
  vram_.add(M{"fvae", "", [this] { return fvae_.loaded(); }, none, nullptr, false, nullptr, [this] { fvae_.unload(); }});
  vram_.set_busy([this] { return others_in_flight(); });
}

void Engine::drop_moss_caches() {
  moss_conds_.clear();
  moss_rkv_.clear();
}

void Engine::ensure_te(const std::string& path, const StagePrec& lm, const StagePrec& vis, bool lm_head, bool vision) {
  const WConv conv = lm.conv(WT::I8);  // 16-bit decoder weights: int8 unless the stage asks otherwise
  te_.set_precision(lm);
  te_.set_max_layers(0);
  te_.set_vision_precision(vis);
  if (te_.loaded() && te_.path() == path && te_.conv() == conv && (!lm_head || te_.has_lm_head())) {
    // layers demoted for an earlier job: back to VRAM while it has room. A DiT with streamed blocks has the first claim
    // (it reads them every step; the encoder runs once a job), and the encoder leaves the DiT job's working memory.
    // (the same slack as VramGov::fit: what the encoder takes back must not make the next DiT job demote)
    // Pictures coming and the vision tower not loaded: it loads next, room for its weights and activations (512 MiB)
    // too, the encoder's own layers to RAM when short.
    const size_t slack = 512ull << 20;
    const size_t keep = std::max<size_t>((1536ull << 20) + work_reserved(), dit_reserve_ > slack ? dit_reserve_ - slack : 0);
    const size_t tower = vision ? te_.vision_load_bytes() : 0;
    const size_t need = keep + (tower ? tower + (512ull << 20) : 0);
    if (tower && device_free_mem() < need) vram_.fit(te_.weights(), need, "te", "text encoder");
    else if (te_.streamed_layers() > 0) vram_.promote_once("te", need);
    return;
  }
  // decoder weights on the GPU (quantised ones as stored, 16-bit ones per conv; the vision tower as stored) + the
  // lm_head when needed
  SafeTensors probe(path);
  auto gpu_bytes = [&](const std::string& name, const TInfo& t) {
    const bool conv16 = t.shape.size() == 2 && (t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) &&
                        name.find("visual.") == std::string::npos;
    return conv16 ? (size_t)t.numel() * kern::dt_bits(conv.to) / 8 : stored_gpu_bytes(t);
  };
  // GGUF: every tensor is listed under its file name and its HF alias (core/gguf.h); count the aliases only (MTP /
  // nextn blocks have none and are not loaded). Without output.weight the head is the (tied) embedding table.
  const bool gg = probe.is_gguf();
  const std::string head = !gg || probe.has("lm_head.weight") ? "lm_head.weight"
                           : probe.has("model.language_model.embed_tokens.weight") ? "model.language_model.embed_tokens.weight"
                                                                                  : "model.embed_tokens.weight";
  size_t need = 0, layers = 0;  // layers: the decoder stack's share (what te_.load's budget places)
  for (auto& kv : probe.all()) {
    if (gg && kv.first.rfind("model.", 0) != 0 && kv.first.rfind("lm_head", 0) != 0) continue;
    if (kv.first.find("embed_tokens") == std::string::npos && (lm_head || kv.first.rfind("lm_head", 0) != 0)) {
      const size_t b = gpu_bytes(kv.first, kv.second);
      need += b;
      if (kv.first.find("layers.") != std::string::npos && kv.first.find("visual.") == std::string::npos) layers += b;
    }
  }
  if (lm_head && head != "lm_head.weight" && probe.has(head)) need += gpu_bytes(head, probe.info(head));
  if (!lm_head && (dit_.loaded() || moss_.loaded() || h3_.loaded() || krea_.loaded() || ideo_.loaded())) {
    // Encoding next to a loaded DiT that leaves no room for the whole text encoder: stream its layers from RAM (two
    // in flight) instead of evicting the DiT, which the job would reload right after. release_streamed_te() parks it
    // after the encode (layers in RAM, no VRAM); the next encode streams it again without a reload.
    const size_t cached = vram_.unused_cache_bytes("dit");  // what make_room can free without evicting a model
    // jobs sampling meanwhile need their stacked passes' working memory: a resident encoder must leave it
    if (device_free_mem() + cached < need + (1536ull << 20) + work_reserved()) {
      const bool same = te_.loaded() && te_.path() == path && te_.conv() == conv;
      if (same) te_.park();  // loaded: all of it streamed from RAM, no reload
      else if (te_.loaded()) te_.unload();
      // Krea 2's 12 GB DiT leaves about its planned working memory free: asking for 1.5 GB (+ make_room's margin)
      // here would evict it; a streamed Qwen3-VL-4B pass needs two layers in flight and small activations
      if (krea_.loaded()) make_room(512ull << 20, "krea");
      else if (ideo_.loaded()) make_room(512ull << 20, "ideogram");
      else make_room(1536ull << 20, "te");
      if (!same) te_.load(path, conv, false, 0);
      return;
    }
  }
  size_t budget = SIZE_MAX;
  if (!(te_.loaded() && te_.path() == path && te_.conv() == conv)) {
    if (te_.loaded()) te_.unload();
    make_room(need, "te");
    // a GPU that cannot hold the whole encoder even with nothing else loaded (8 GB: Qwen3-VL-8B int8 is 6.5 GiB, its
    // vision tower 1.1 more): the decoder layers that do not fit next to the rest (tower, head), make_room's margin and
    // the admitted jobs' working memory stream from RAM. Placement never changes results.
    const size_t fr = device_free_mem(), keep = (need - layers) + datapath::VramGov::kMargin + work_reserved();
    if (fr < need + datapath::VramGov::kMargin) budget = fr > keep ? fr - keep : 0;
  } else {
    if (probe.has(head)) make_room(gpu_bytes(head, probe.info(head)), "te");
  }
  te_.load(path, conv, lm_head, budget);
}

void Engine::ensure_dit(const std::string& path, const WConv& conv, std::optional<WT> act, bool attn8,
                        const std::vector<QwenImageDiT::LoraSpec>& loras, size_t reserve) {
  dit_reserve_ = reserve;
  bool load = !(dit_.loaded() && dit_.path() == path && dit_.conv() == conv);
  if (!load && dit_.lora_needs_reload(loras, lora_dynamic_)) {  // merged LoRAs only come out by reloading
    LOGI("DiT: LoRAs changed and the old ones are merged into the weights, reloading");
    load = true;
  }
  if (!load) {  // loaded: fit its block placement to this job's working memory (blocks to RAM, or back)
    vram_.fit(dit_.weights(), reserve, "dit", "DiT");
  }
  if (load) {
    if (dit_.loaded()) { dit_.unload(); dit_key_.clear(); }
    SafeTensors probe(path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& t = kv.second;
      size_t n = stored_gpu_bytes(t);
      if ((t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.numel() > (1 << 20))
        n = (size_t)t.numel() * kern::dt_bits(conv.to) / 8;
      need += n;
    }
    prefix_cache_.clear();
    make_room(need + reserve, "dit");
    dit_.load(path, conv, reserve);
  }
  dit_.set_act(act ? *act : dit_.native_act());
  dit_.set_attn8(attn8);
  dit_.set_loras(loras, lora_dynamic_);
  // weights + LoRA setup (prefixes also depend on the activation / attention types and strengths: their own keys)
  std::string key = path + "|" + wconv_name(conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) key += strf("|%s@%g", l.path.c_str(), l.strength);
  if (key != dit_key_) prefix_cache_.clear();
  dit_key_ = key;
}

void Engine::prune_prefixes(const std::vector<std::string>& keep) {
  prefix_cache_.remove_if([&](const PrefixEntry& e) {
    return e.pre.use_count() == 1 && std::find(keep.begin(), keep.end(), e.key) == keep.end();
  });
}

void Engine::ensure_vae(const std::string& path) {
  if (vae_.loaded() && vae_.path() == path) return;
  make_room(700ull << 20, "vae");
  vae_.load(path);
}

Engine::Cond Engine::encode_cond(const json& c, const std::vector<RGBAImage>& imgs, const StagePrec& te,
                                 const StagePrec& vis, const std::string& te_path) {
  const std::vector<int> ids = c.at("tokens").get<std::vector<int>>();
  const int drop = c.value("drop", 0);
  ensure_te(te_path, te, vis, false, !imgs.empty());
  const int img_tok = te_.cfg().image_token;
  std::vector<VLImage> vl;
  for (auto& im : imgs) {
    VLImage v;
    v.w = im.w; v.h = im.h;
    v.rgb.resize((size_t)im.w * im.h * 3);
    for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
      const int a = im.px[i * 4 + 3];
      for (int ch = 0; ch < 3; ch++)  // alpha over white, as the vision encoder was trained
        v.rgb[i * 3 + ch] = (uint8_t)((im.px[i * 4 + ch] * a + 255 * (255 - a) + 127) / 255);
    }
    vl.push_back(std::move(v));
  }
  DBuf h = te_.encode(ids, vl);
  const int Hd = te_.cfg().hidden;
  auto hv = download<float>(h.get(), ids.size() * Hd);
  Cond out;
  bool in_img = false;
  for (size_t i = drop; i < ids.size(); i++) {
    if (ids[i] == img_tok) {
      if (!in_img) out.slots.push_back(out.L);
      in_img = true;
      continue;
    }
    in_img = false;
    out.emb.insert(out.emb.end(), hv.begin() + i * Hd, hv.begin() + (i + 1) * Hd);
    out.L++;
  }
  return out;
}

std::vector<uint8_t> Engine::preview_rgb(const std::vector<float>& x0, int h, int w) {
  std::vector<uint8_t> rgb((size_t)h * w * 3);
  for (int t = 0; t < h * w; t++)
    for (int c = 0; c < 3; c++) {
      float v = kPreviewBias[c];
      for (int k = 0; k < 64; k++) v += x0[(size_t)t * 64 + k] * kPreviewFactors[k][c];
      v = std::min(1.f, std::max(-1.f, v));
      rgb[(size_t)t * 3 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
    }
  return rgb;
}

// LoRA list of a job: {"path", "strength"} entries. Dynamic LoRA mode: the deployment's full list in a fixed order
// (strength 0 = off for this job); the weights are set up with strength 1 and the job's strengths go per pass.
template <class Spec>
static void job_loras(const json& M, bool dynamic, std::vector<Spec>& specs, std::vector<float>& strengths) {
  if (!M.contains("loras")) return;
  for (auto& l : M["loras"]) {
    const float s = l.value("strength", 1.f);
    specs.push_back({l.at("path").get<std::string>(), dynamic ? 1.f : s});
    strengths.push_back(s);
  }
  if (!dynamic) strengths.clear();
}

std::string strengths_key(const std::vector<float>& s) {
  std::string k;
  for (float v : s) k += strf("%g,", v);
  return k;
}

// sigma schedule: an explicit "sigmas" list (descending, a final 0 appended when missing) or scheduler + steps
std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler) {
  if (job.contains("sigmas") && job["sigmas"].is_array() && !job["sigmas"].empty()) {
    std::vector<float> s = job["sigmas"].get<std::vector<float>>();
    for (size_t i = 0; i < s.size(); i++) {
      if (!(s[i] >= 0.f && s[i] <= 1.f)) FAIL("sigmas must lie in [0, 1]");
      if (i > 0 && s[i] > s[i - 1]) FAIL("sigmas must not increase");
    }
    if (s.back() != 0.f) s.push_back(0.f);
    if (s.size() < 2 || s[0] <= 0.f) FAIL("sigmas need at least one step");
    return s;
  }
  return from_scheduler();
}

void Engine::generate(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  std::string fam = job.value("model", "");
  if (fam.empty()) {
    SafeTensors probe(job.at("models").at("dit").get<std::string>());
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", "transformer.", ""})
      if (probe.find(std::string(p) + "shared_block_modulation.weight") ||
          probe.find(std::string(p) + "shared_block_modulation._weight_qdata"))
        fam = "moss";
    if (fam.empty())
      for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
        if (probe.find(std::string(p) + "video_patch_proj.weight") && probe.find(std::string(p) + "condition_proj.weight")) fam = "h3";
    if (fam.empty() && KreaDiT::is_krea(probe)) fam = "krea";
    if (fam.empty() && IdeogramDiT::is_ideogram(probe)) fam = "ideogram";
    if (fam.empty() && KsrDiT::is_ksr(probe)) fam = "ksr";
  }
  if (fam == "moss") return generate_moss(job, emit, cancel);
  if (fam == "krea") return generate_krea(job, emit, cancel);
  if (fam == "ideogram") return generate_ideogram(job, emit, cancel);
  if (fam == "ksr") {
    Exclusive ex(*this);
    return generate_ksr(job, emit, cancel);
  }
  if (fam == "h3") {
    Exclusive ex(*this);
    return generate_h3(job, emit, cancel);
  }
  if (fam == "vidu") {
    Exclusive ex(*this);
    return generate_vidu(job, emit, cancel);
  }
  generate_qwen(job, emit, cancel);
}

void Engine::samples(const json& job, const Emit& emit, std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  const json& jobs = job.at("jobs");
  const int n = (int)jobs.size();
  if (n == 0) FAIL("samples: no jobs");
  // (rows of a job: 16-pixel tokens, twice with a negative; the largest job counts)
  int64_t rows = 1;
  for (const json& j : jobs) {
    const int64_t w = j.value("width", 1024), h = j.value("height", 1024);
    rows = std::max(rows, ((w + 15) / 16) * ((h + 15) / 16) * (j.contains("uncond") ? 2 : 1) * std::max(1, j.value("frames", 1)));
  }
  const int par = (int)std::clamp<int64_t>(group_rows_.load() / rows, 1, n);
  LOGI("samples %s: %d jobs, %d at once (%lld rows each)", id.c_str(), n, par, (long long)rows);
  std::mutex mu;
  std::vector<char> finished(n, 0);
  std::vector<json> done(n);
  int lead = 0, next = 0;  // lead: the first job still running (its progress is the command's)
  bool stopped = false;
  std::string error;
  auto run_one = [&](int k) {
    json j = jobs[k];
    j["id"] = strf("%s/%d", id.c_str(), k);
    Emit ev = [&, k](const json& e) {
      const std::string kind = e.value("event", "");
      std::lock_guard<std::mutex> lk(mu);
      if (kind == "done") {
        done[k] = e;
        done[k].erase("id");
      } else if (kind == "cancelled") {
        stopped = true;
      } else if (k == lead) {
        json f = e;
        f["id"] = id;
        emit(f);
      } else if (e.contains("preview")) {
        std::remove(e["preview"].get<std::string>().c_str());
      }
    };
    try {
      generate(j, ev, cancel);
    } catch (std::exception& ex) {
      std::lock_guard<std::mutex> lk(mu);
      LOGE("samples %s: job %d failed: %s", id.c_str(), k, ex.what());
      if (error.empty()) error = ex.what();
      cancel.store(true);
    }
    std::lock_guard<std::mutex> lk(mu);
    finished[k] = 1;
    while (lead < n && finished[lead]) lead++;
  };
  auto worker = [&] {
    for (;;) {
      int k;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (next >= n || cancel.load()) return;
        k = next++;
      }
      run_one(k);
    }
  };
  std::vector<std::thread> ts;
  for (int t = 1; t < par; t++)
    ts.emplace_back([&] {
      (void)hipSetDevice(dev().id);
      worker();
    });
  worker();
  for (auto& t : ts) t.join();
  if (!error.empty()) throw Error(error);
  if (stopped || cancel.load()) {
    emit({{"id", id}, {"event", "cancelled"}});
    return;
  }
  emit({{"id", id}, {"event", "done"}, {"jobs", done}});
}

std::pair<std::string, Engine::Cond> Engine::qwen_text(const std::string& te_path, const StagePrec& te_p, const StagePrec& vis_p,
                                                       const json& c, const std::vector<RGBAImage>& imgs, const std::string& img_key,
                                                       const std::function<void(json)>& ev, json& timings) {
  const auto ids = c.at("tokens").get<std::vector<int>>();
  const std::string ck = te_path + "|" + stage_key(te_p) + (imgs.empty() ? "" : "|v:" + stage_key(vis_p)) + "|" +
                         hex(fnv(ids.data(), ids.size() * 4)) + "|" + std::to_string(c.value("drop", 0)) + "|" + img_key;
  if (!cond_cache_.count(ck)) {
    ev({{"event", "stage"}, {"stage", "text_encoder"}});
    cond_cache_[ck] = encode_cond(c, imgs, te_p, vis_p, te_path);
    timings["te_mode"] = te_.mode_desc();
  }
  return {ck, cond_cache_.at(ck)};
}

std::vector<float> Engine::qwen_latent(const std::string& vae_path, const RGBAImage& im, const std::function<void(json)>& ev) {
  const std::string k = vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h));
  if (!lat_cache_.count(k)) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    ensure_vae(vae_path);
    if (vae_.wan21()) FAIL("%s is the Qwen-Image (Wan2.1, 16 channel) VAE; Qwen-Image 2.1 needs its own", vae_path.c_str());
    if (im.w % 16 || im.h % 16) FAIL("image size %dx%d must be a multiple of 16", im.w, im.h);
    DBuf l = vae_.encode(im.px.data(), im.h, im.w);
    lat_cache_[k] = download<float>(l.get(), (size_t)(im.h / 16) * (im.w / 16) * 64);
  }
  return lat_cache_.at(k);
}

std::vector<uint8_t> Engine::qwen_image(std::unique_lock<std::timed_mutex>& g, const std::string& vae_path, const float* dx, int lh, int lw) {
  ensure_vae(vae_path);
  if (vae_.wan21()) FAIL("%s is the Qwen-Image (Wan2.1, 16 channel) VAE; Qwen-Image 2.1 needs its own", vae_path.c_str());
  const int W = lw * 16, H = lh * 16;
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  if (mem_log) {
    size_t f = 0, tot = 0;
    (void)hipMemGetInfo(&f, &tot);
    LOGI("before decode: hip free %.2f GiB, free incl. cache %.2f GiB, scratch in use %.2f GiB, prefixes cached %zu",
         f / 1073741824.0, device_free_mem() / 1073741824.0, scratch_in_use() / 1073741824.0, prefix_cache_.size());
  }
  const size_t mbase = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
  std::vector<uint8_t> img;
  for (int attempt = 1;; attempt++) {
    try {
      img = vae_.decode(dx, lh, lw);
      break;
    } catch (std::exception& e) {
      if (!is_oom(e) || attempt > 20) throw;
      wait_for_memory(g, attempt, (size_t)W * H * kQwenDecodePerPixel, "vae");
    }
  }
  if (mem_log) {
    const size_t pk = scratch_peak_reset() - mbase;
    LOGI("vae decode %dx%d: scratch peak %.0f MiB (%.0f B / pixel)", W, H, pk / 1048576.0, (double)pk / ((double)W * H));
  }
  return img;
}

void Engine::generate_qwen(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  // (a "sample" job with its conditionings, references and init as values needs no text encoder, and no VAE when
  // it keeps its latent)
  const std::string te_path = M.value("te", std::string());
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.value("vae", std::string());
  const bool keep_latent = job.contains("output_value");
  std::vector<QwenImageDiT::LoraSpec> loras;
  std::vector<float> strengths;  // per-job LoRA strengths (dynamic mode)
  job_loras(M, lora_dynamic_, loras, strengths);
  const json P = job.value("precision", json::object());
  const StagePrec te_p = parse_stage(P, "te", kTeDefault), vis_p = parse_stage(P, "vision", kAutoDefault);
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  const int W = job.at("width").get<int>(), H = job.at("height").get<int>();
  if (W % 16 || H % 16) FAIL("width/height must be multiples of 16");
  const int lh = H / 16, lw = W / 16, T = lh * lw;
  const float cfg = job.value("cfg", 1.f);

  // DiT weight state this job needs: jobs with another one wait until those in flight are done
  std::string wkey = "qwen|" + dit_path + "|" + wconv_name(dit_conv) + (lora_dynamic_ ? "|dyn" : "");
  for (auto& l : loras) wkey += strf("|%s@%g", l.path.c_str(), l.strength);
  begin_job(wkey);
  int job_rows = 0;
  struct Done {
    Engine& e;
    int& rows;
    ~Done() { e.finish_job(rows); }
  } done_guard{*this, job_rows};
  std::unique_lock<std::timed_mutex> g(gpu_mu_);

  // references: pictures (seen by the text encoder and VAE-encoded here) or latent values (with the conditionings
  // as values: the text encoder saw their pictures)
  std::vector<RGBAImage> imgs;
  std::string img_key;
  std::vector<std::shared_ptr<const LatentVal>> ref_vals;
  if (job.contains("images"))
    for (auto& im : job["images"]) {
      if (is_value(im)) {
        ref_vals.push_back(latent_value(im, "qwen"));
        continue;
      }
      imgs.push_back(load_rgba(im.at("path").get<std::string>(), im.at("w").get<int>(), im.at("h").get<int>()));
      img_key += hex(fnv(imgs.back().px.data(), imgs.back().px.size(), imgs.back().w * 31 + imgs.back().h)) + ",";
    }
  if (!imgs.empty() && !ref_vals.empty()) FAIL("references are either all pictures or all latents");

  // ---- text encoder ----
  auto text_in = [&](const json& cj) -> std::pair<std::string, Cond> {
    if (is_value(cj)) {
      auto v = cond_value(cj, "qwen");
      return {v->key, v->c};
    }
    if (!ref_vals.empty()) FAIL("references given as latents need the conditionings as values");
    return qwen_text(te_path, te_p, vis_p, cj, imgs, img_key, ev, timings);
  };
  Timer t;
  const std::pair<std::string, Cond> tc = text_in(job.at("cond"));
  const bool use_cfg = cfg > 1.f && job.contains("uncond") && !job["uncond"].is_null();
  const std::pair<std::string, Cond> tu = use_cfg ? text_in(job.at("uncond")) : std::pair<std::string, Cond>();
  const std::string& ck = tc.first;
  const std::string& uk = tu.first;
  const Cond& cond_c = tc.second;
  const Cond& cond_u = tu.second;
  while (cond_cache_.size() > 16) cond_cache_.erase(cond_cache_.begin());
  release_streamed_te();
  timings["text_encoder_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- reference latents ----
  t.reset();
  std::vector<std::string> lat_keys;
  std::vector<std::vector<float>> lats;
  std::vector<std::pair<int, int>> ref_hw;  // (h, w) in tokens
  for (auto& im : imgs) {
    if (im.w % 16 || im.h % 16) FAIL("reference image size must be a multiple of 16");
    lat_keys.push_back(vae_path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)));
    lats.push_back(qwen_latent(vae_path, im, ev));
    ref_hw.push_back({im.h / 16, im.w / 16});
  }
  for (auto& v : ref_vals) {
    lat_keys.push_back("v" + hex(fnv(v->x.data(), v->x.size() * 4, v->w * 31 + v->h)));
    lats.push_back(v->x);
    ref_hw.push_back({v->h, v->w});
  }
  // img2img / inpainting: the init image's latent and the per-token mask
  InitLatent init;
  if (job.contains("init") && job["init"].is_object()) {
    const json& J = job["init"];
    init.on = true;
    init.C = 64;
    if (is_value(J)) {
      auto v = latent_value(J, "qwen");
      if (v->w != lw || v->h != lh) FAIL("init latent is %dx%d, the output is %dx%d", v->w * 16, v->h * 16, W, H);
      init.x0 = v->x;
    } else {
      RGBAImage im = load_rgba(J.at("path").get<std::string>(), J.at("w").get<int>(), J.at("h").get<int>());
      if (im.w != W || im.h != H) FAIL("init image is %dx%d, the output is %dx%d", im.w, im.h, W, H);
      init.x0 = qwen_latent(vae_path, im, ev);
    }
    init.denoise = job.value("denoise", 1.f);
    if (!(init.denoise > 0.f && init.denoise <= 1.f)) FAIL("denoise must be in (0, 1]");
    if (job.contains("mask") && job["mask"].is_object()) init.m = load_token_mask(job["mask"], lw, lh);
  } else if (job.contains("mask") && !job["mask"].is_null()) {
    FAIL("a mask needs an init image");
  }
  while (lat_cache_.size() > 16) lat_cache_.erase(lat_cache_.begin());
  timings["vae_encode_ms"] = t.ms();

  // ---- DiT + prefix caches ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  auto prefix_len = [&](const Cond& c) {
    int Pn = c.L;
    for (auto& hw : ref_hw) Pn += hw.first * hw.second;
    return Pn;
  };
  const int Pc = prefix_len(cond_c), Pu = use_cfg ? prefix_len(cond_u) : 0;
  const size_t kv_row = (size_t)QwenImageDiT::D * 2 * 2 * QwenImageDiT::L;
  const size_t per_row = 160000;
  const int rows = T * (use_cfg ? 2 : 1);
  const Accel accel = parse_accel(job);
  // step cache state of the job's passes (persistent while it samples) + its transient memory
  const size_t cache_bytes = AccelRun(accel, 1).bytes(use_cfg ? 2 : 1, T, T, QwenImageDiT::D);
  {
    // working memory: prefix K/V caches (cond + uncond) and the activations of the largest pass
    // (and the VAE decode's: one at a time with the passes, so the larger of the two)
    size_t reserve = (size_t)(Pc + Pu) * kv_row + std::max((size_t)std::max(Pc, rows) * per_row, (size_t)W * H * kQwenDecodePerPixel) +
                     cache_bytes + (1536ull << 20);
    if (lora_dynamic_) reserve = std::max<size_t>(reserve, (size_t)max_batch_rows_ * per_row + (1536ull << 20));
    ensure_dit(dit_path, dit_conv, dit_p.a, dit_p.attn8, loras, reserve);
  }
  const WT act = dit_.act();
  const bool attn8 = dit_p.attn8;
  timings["dit_mode"] = dit_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  t.reset();
  // prefixes depend on the weights, the activation / attention types, the LoRA strengths and the conditioning
  const std::string pk_base = dit_key_ + "|a=" + kern::dt_name(act) + (attn8 ? "|attn8" : "") + "|s=" + strengths_key(strengths);
  auto pkey = [&](const std::string& ckey) {
    std::string key = pk_base + "#" + ckey;
    for (auto& k : lat_keys) key += "#" + k;
    return key;
  };
  const std::string pk_c = pkey(ck), pk_u = use_cfg ? pkey(uk) : std::string();
  prune_prefixes({pk_c, pk_u});
  wait_vram(g, (size_t)(Pc + Pu) * kv_row + (size_t)rows * 64 * 4 * 4 + cache_bytes, rows, per_row,
            (size_t)W * H * kQwenDecodePerPixel);
  job_rows = rows;
  auto get_prefix = [&](const Cond& c, const std::string& key) -> std::shared_ptr<DitPrefix> {
    for (auto& e : prefix_cache_)
      if (e.key == key) return e.pre;
    ev({{"event", "stage"}, {"stage", "prefix"}});
    DBuf demb = upload(c.emb);
    std::vector<DBuf> dl;
    std::vector<DitRef> refs;
    for (size_t i = 0; i < lats.size(); i++) {
      dl.push_back(upload(lats[i]));
      refs.push_back({dl.back().as<float>(), ref_hw[i].first, ref_hw[i].second});
    }
    int Pn = c.L;
    for (auto& r : refs) Pn += r.h * r.w;
    const size_t need = (size_t)Pn * QwenImageDiT::D * 2 * 2 * QwenImageDiT::L + ((size_t)Pn * 200000);
    if (device_free_mem() < need + (1536ull << 20) && te_.loaded()) {
      LOGI("unloading text encoder to fit the prefix cache");
      te_.unload();
      device_trim();
    }
    auto pre = std::make_shared<DitPrefix>();
    dit_.set_act(act);
    dit_.set_attn8(attn8);
    dit_.build_prefix(demb.as<float>(), c.L, c.slots, refs, lh, lw, *pre, strengths.empty() ? nullptr : &strengths);
    prefix_cache_.push_back({key, pre});
    return pre;
  };
  std::shared_ptr<DitPrefix> pc = get_prefix(cond_c, pk_c);
  std::shared_ptr<DitPrefix> pu = use_cfg ? get_prefix(cond_u, pk_u) : nullptr;
  timings["prefix_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- sampling (steps go through the batcher) ----
  t.reset();
  const std::vector<float> sigmas = job_sigmas(job, [&] {
    ScheduleParams sp;
    sp.scheduler = job.value("scheduler", "flowmatch");
    sp.steps = job.value("steps", 40);
    sp.mu = job.contains("mu") && !job["mu"].is_null() ? job["mu"].get<float>() : -1.f;
    sp.shift_terminal = job.value("shift_terminal", 0.02f);
    return denoise_tail(sp.steps, init.on ? init.denoise : 1.f, [&](int n) {
      ScheduleParams q = sp;
      q.steps = n;
      return make_sigmas(q, T);
    });
  });
  SamplerParams smp;
  smp.sampler = job.value("sampler", "euler");
  smp.eta = job.value("eta", 1.f);
  uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  std::vector<float> x((size_t)T * 64);
  rng.normal(x.data(), x.size());
  if (init.on) init.start(x, sigmas[0]);
  else
    for (auto& v : x) v *= sigmas[0];
  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sigmas}});
  auto dx = std::make_unique<DBuf>((size_t)T * 64 * 4);
  auto dv = std::make_unique<DBuf>((size_t)T * 64 * 4);
  std::unique_ptr<DBuf> dvu;
  if (use_cfg) dvu = std::make_unique<DBuf>((size_t)T * 64 * 4);
  const int preview_every = job.value("preview_every", 1);
  const std::string preview_path = job.value("preview_path", "");
  const std::string bkey = strf("a=%s%s", kern::dt_name(act), attn8 ? "|attn8" : "");
  std::vector<float> v, vu;
  double wait_ms = 0;
  AccelRun ac(accel, (int)sigmas.size() - 1);
  Denoiser model = [&](const std::vector<float>& xin, float sigma, std::vector<float>& x0) {
    const AccelRun::Guide gm = ac.begin(AccelRun::step_of(sigmas, sigma), use_cfg);
    EvalReq r;
    r.family = 0; r.key = bkey; r.act = act; r.attn8 = attn8; r.rows = T; r.x = &xin; r.dx = dx->as<float>();
    QwenImageDiT::Item it;
    it.x = dx->as<float>(); it.h = lh; it.w = lw; it.sigma = sigma; it.pre = pc.get();
    it.strengths = strengths.empty() ? nullptr : &strengths; it.v_out = dv->as<float>();
    it.cache = ac.cache_ptr(); it.cache_pass = 0;
    r.qwen.push_back(it); r.dv.push_back(dv->as<float>()); r.v.push_back(&v);
    if (gm == AccelRun::Full) {
      it.pre = pu.get(); it.v_out = dvu->as<float>(); it.cache_pass = 1;
      r.qwen.push_back(it); r.dv.push_back(dvu->as<float>()); r.v.push_back(&vu);
      r.rows += T;
    }
    eval(r);
    wait_ms += r.wait_ms;
    if (use_cfg) ac.combine(gm, cfg, v, vu);
    for (size_t k = 0; k < v.size(); k++) x0[k] = xin[k] - sigma * v[k];
  };
  Timer step_t;
  StepCallback cb = [&](int step, int tot, const std::vector<float>& x0) {
    json e = {{"event", "step"}, {"step", step}, {"total", tot}, {"ms", step_t.ms()}};
    step_t.reset();
    if (!preview_path.empty() && (step % preview_every == 0 || step == tot)) {
      auto rgb = preview_rgb(x0, lh, lw);
      const std::string p = preview_path + strf(".%d", step);
      std::ofstream(p, std::ios::binary).write((const char*)rgb.data(), rgb.size());
      e["preview"] = p;
      e["preview_w"] = lw;
      e["preview_h"] = lh;
    }
    ev(e);
    return !cancel.load();
  };
  Denoiser masked;
  if (init.masked()) masked = masked_denoiser(model, init);
  bool ok;
  g.unlock();
  {
    SamplingScope sc(*this);
    ok = sample(smp, sigmas, x, rng, init.masked() ? masked : model, cb);
  }
  g.lock();
  pc.reset();
  pu.reset();
  ac.cache.release();
  if (!ok) { ev({{"event", "cancelled"}}); return; }
  init.finish(x);
  timings["sampling_ms"] = t.ms();
  timings["batch_wait_ms"] = wait_ms;
  if (accel.any()) timings["accel"] = ac.report();

  if (keep_latent) {  // "sample": the latent stays here for the next node
    dx.reset(); dv.reset(); dvu.reset();
    const std::string vid = job.at("output_value").get<std::string>();
    put_latent(vid, {"qwen", 64, lh, lw, std::move(x)});
    timings["total_ms"] = total.ms();
    if (!others_in_flight()) device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
    return;
  }

  // ---- decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_decode"}});
  h2d(dx->get(), x.data(), x.size() * 4);
  std::vector<uint8_t> img = qwen_image(g, vae_path, dx->as<float>(), lh, lw);
  dx.reset(); dv.reset(); dvu.reset();
  const std::string out = job.at("output").get<std::string>();
  save_rgba(out, img);
  timings["vae_decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  if (!others_in_flight()) device_trim();
  ev({{"event", "done"}, {"output", out}, {"width", W}, {"height", H}, {"seed", seed}, {"timings", timings}});
}

void Engine::prompt_enhance(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  Exclusive ex(*this);
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  const std::string path = job.at("model").get<std::string>();
  // "precision": {"pe": {w, a}, "vision": {w, a}} or, from older clients, "w8a16" | "w8a8"
  StagePrec lm_p = kTeDefault, vis_p = kAutoDefault;
  if (job.contains("precision")) {
    const json& P = job["precision"];
    if (P.is_string()) lm_p = parse_stage(json{{"pe", P}}, "pe", kTeDefault);
    else { lm_p = parse_stage(P, "pe", kTeDefault); vis_p = parse_stage(P, "vision", kAutoDefault); }
  }
  Timer t;
  ev({{"event", "stage"}, {"stage", "load_pe"}});
  // GGUF LLMs: the vision tower's mmproj file ("" = one found next to the model, when an image comes)
  te_.set_mmproj(job.value("mmproj", ""));
  // the DiT and its prefixes are dropped only if the LLM does not fit next to them
  ensure_te(path, lm_p, vis_p, true);
  std::vector<VLImage> vl;
  if (job.contains("images"))
    for (auto& im : job["images"]) {
      RGBAImage r = load_rgba(im.at("path").get<std::string>(), im.at("w").get<int>(), im.at("h").get<int>());
      VLImage v;
      v.w = r.w; v.h = r.h;
      v.rgb.resize((size_t)r.w * r.h * 3);
      for (size_t i = 0; i < (size_t)r.w * r.h; i++) {
        const int a = r.px[i * 4 + 3];
        for (int ch = 0; ch < 3; ch++) v.rgb[i * 3 + ch] = (uint8_t)((r.px[i * 4 + ch] * a + 255 * (255 - a) + 127) / 255);
      }
      vl.push_back(std::move(v));
    }
  const json p = job.value("params", json::object());
  Qwen3VL::GenParams gp;
  gp.max_new_tokens = p.value("max_new_tokens", 1024);
  gp.temperature = p.value("temperature", 0.7f);
  gp.top_p = p.value("top_p", 0.8f);
  gp.top_k = p.value("top_k", 20);
  gp.min_p = p.value("min_p", 0.f);
  gp.presence_penalty = p.value("presence_penalty", 0.f);
  gp.repetition_penalty = p.value("repetition_penalty", 1.f);
  gp.seed = p.value("seed", (uint64_t)0);
  gp.stop_ids = p.value("stop_ids", std::vector<int>{151645, 151643});
  const double load_ms = t.ms();
  ev({{"event", "stage"}, {"stage", "pe_generate"}});
  t.reset();
  std::vector<int> buf;
  Timer flush_t;
  int count = 0;
  double first_ms = -1;
  count = te_.generate(job.at("tokens").get<std::vector<int>>(), vl, gp, [&](int tok) {
    if (first_ms < 0) first_ms = t.ms();
    buf.push_back(tok);
    if (flush_t.ms() > 40) {
      ev({{"event", "tokens"}, {"ids", buf}});
      buf.clear();
      flush_t.reset();
    }
    return !cancel.load();
  });
  if (!buf.empty()) ev({{"event", "tokens"}, {"ids", buf}});
  const double gen_ms = t.ms();
  device_trim();
  ev({{"event", cancel ? "cancelled" : "done"},
      {"count", count},
      {"timings", {{"load_ms", load_ms}, {"prefill_ms", first_ms}, {"generate_ms", gen_ms}, {"pe_mode", te_.mode_desc()},
                   {"tok_per_s", count > 1 ? (count - 1) / ((gen_ms - first_ms) / 1000.0) : 0.0}}}});
}

json Engine::status() {
  size_t f = 0, tot = 0;
  (void)hipMemGetInfo(&f, &tot);
  json jobs;
  {
    std::lock_guard<std::mutex> lk(st_mu_);
    jobs = {{"in_flight", inflight_}, {"sampling", sampling_}, {"pending_evals", pending_.size()},
            {"batches", batches_}, {"batched_evals", batched_evals_}, {"batched_items", batched_items_}};
  }
  {
    std::lock_guard<std::mutex> lk(val_mu_);
    jobs["values"] = cond_vals_.size() + latent_vals_.size();
  }
  std::unique_lock<std::timed_mutex> g(gpu_mu_, std::chrono::milliseconds(200));
  if (!g.owns_lock())
    return {{"event", "status"}, {"device", dev().name}, {"vram_total", tot}, {"vram_free", f}, {"busy", true},
            {"jobs", jobs}, {"options", options()}};
  json j = {{"event", "status"},
            {"jobs", jobs},
            {"options", options()},
            {"device", dev().name},
            {"vram_total", tot},
            {"vram_free", device_free_mem()},
            {"te", te_.loaded() ? te_.path() : ""},
            {"dit", dit_.loaded() ? dit_.path() : ""},
            {"dit_weights", dit_.loaded() ? kern::dt_name(dit_.weight_type()) : ""},
            {"dit_streamed_blocks", dit_.streamed_blocks()},
            {"vae", vae_.loaded() ? vae_.path() : (fvae_.loaded() ? fvae_.path() : "")},
            {"moss_dit", moss_.loaded() ? moss_.path() : ""},
            {"moss_dit_streamed_blocks", moss_.streamed_blocks()},
            {"h3_dit", h3_.loaded() ? h3_.path() : ""},
            {"krea_dit", krea_.loaded() ? krea_.path() : ""},
            {"krea_dit_streamed_blocks", krea_.streamed_blocks()},
            {"ideogram_dit", ideo_.loaded() ? ideo_.path() : ""},
            {"ideogram_dit_streamed_blocks", ideo_.streamed_blocks()},
            {"ksr_dit", ksr_.loaded() ? ksr_.path() : ""},
            {"h3_dit_streamed_blocks", h3_.streamed_blocks()},
            {"te_streamed_layers", te_.streamed_layers()},
            {"cached_conds", cond_cache_.size()},
            {"cached_prefixes", prefix_cache_.size()},
            {"samplers", list_samplers()},
            {"schedulers", list_schedulers()}};
  return j;
}

void Engine::unload(const std::string& what) {
  Exclusive ex(*this);
  if (what == "all" || what == "te") te_.unload();
  if (what == "all" || what == "dit") {
    dit_.unload(); dit_key_.clear(); prefix_cache_.clear();
    moss_.unload(); moss_key_.clear(); drop_moss_caches();
    h3_.unload(); h3_key_.clear(); h3_txt_.clear();
    krea_.unload(); krea_key_.clear(); drop_krea_caches();
    ideo_.unload(); ideo_key_.clear(); drop_ideo_caches();
    ksr_.unload();
  }
  if (what == "all" || what == "vae") { vae_.unload(); fvae_.unload(); h3vae_.unload(); h3vvae_.unload(); h3avae_.unload(); }
  if (what == "all" || what == "cache") {
    cond_cache_.clear(); lat_cache_.clear(); prefix_cache_.clear(); drop_moss_caches(); drop_krea_caches(); drop_ideo_caches(); h3_txt_.clear();
  }
  device_trim();
}

}  // namespace korat
