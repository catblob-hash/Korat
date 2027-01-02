// VoxCPM2, and VoxCPM 1.5 and 0.5B, under the command "speech" (engine_speech.cpp): the pieces of a job are spoken side by side, a patch (0.16 s) of all of them a launch.
// Job: {"cmd": "speech", "model": path (its config.json beside it), "more": [paths] (GGUF: the files with the rest of it), "codec": path (audiovae.pth or .safetensors, or the GGUF
//       file with the VAE), "precision": {"speech": {w, a}}, "loras": [{"path", "strength"}],
//       "pieces": [{"tokens": [..] (the words, those of "before" in front of them), "voice": which of "voices" it speaks in the voice of, "before": which of them it goes on from,
//                   "seed", "most": patches at most, "bad": patches from which on it is a failure and made again}],
//       "voices": [{"path": raw fp32 mono at the rate the VAE hears: 16 kHz, VoxCPM 1.5 44.1}],
//       "steps": 10, "guidance": 2, "least": 2 (it ends behind a later patch than this), "tries": 3, "output": path, "stream": patches}
//      -> raw fp32 samples at 48 kHz (1.5: 44.1, 0.5B: 16) of all pieces, one after the other; done {"samples": [of each piece], "sample_rate": 48000, "seeds": [..]}.
//      With "stream" (nothing is made again then) the file grows while it is spoken: an event {"event": "sound", "samples": in the file so far, "piece": k, "end": it is over} every
//      so many patches, the pieces in turn, made side by side all the same. The samples are the whole sound's, whatever "stream" is
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <list>
#include <set>
#include "models/voxcpm.h"
#include "models/voxcpm_vae.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

std::vector<LoraSpec> speech_loras(const json& job);  // engine_speech.cpp

struct VoxModels {
  VoxCpm lm;
  VoxVae vae;
  std::string key, vae_path;  // path + codec + precision
  std::list<std::pair<std::string, std::vector<float>>> voices;  // latents of the last recordings
};

bool Engine::vox_loaded() const { return vox_ && vox_->lm.loaded(); }
std::string Engine::vox_path() const { return vox_loaded() ? vox_->key.substr(0, vox_->key.find('|')) : ""; }

void Engine::unload_vox() {
  if (!vox_) return;
  vox_->lm.unload();
  vox_->vae.unload();
  vox_->key.clear();
  vox_->vae_path.clear();
}

void Engine::register_vox() {
  vox_ = std::make_shared<VoxModels>();
  using M = datapath::VramGov::Model;
  vram_.add(M{"speech", "VoxCPM2", [this] { return vox_->lm.loaded() || vox_->vae.bytes() > 0; }, [this] { return vox_->lm.bytes() + vox_->vae.bytes(); }, nullptr, false, nullptr, [this] { unload_vox(); }});
}

void Engine::speech_vox(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const std::string path = job.at("model").get<std::string>(), codec = job.at("codec").get<std::string>(), out = job.at("output").get<std::string>();
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "speech", kAutoDefault);
  const sched::FreeRounding free_rounds(prec.free);
  VoxCpm::Way way;
  way.steps = job.value("steps", way.steps);
  way.guidance = job.value("guidance", way.guidance);
  if (way.steps < 1 || way.steps > 1000) FAIL("steps must lie between 1 and 1000");
  const int least = job.value("least", 2), tries = std::max(1, job.value("tries", 3)), stream = job.value("stream", 0);
  const std::vector<LoraSpec> loras = speech_loras(job);
  const std::vector<std::string> more = job.value("more", std::vector<std::string>());
  std::vector<VoxCpm::Request> q;
  std::vector<int> voice, before, bad;
  for (auto& j : job.at("pieces")) {
    VoxCpm::Request r;
    r.text = j.at("tokens").get<std::vector<int>>();
    r.seed = j.value("seed", (uint64_t)0);
    r.min_patches = least;
    r.max_patches = j.value("most", 2000);
    if (r.text.empty()) FAIL("a piece without words");
    if (r.max_patches < 1 || r.max_patches > 30000) FAIL("a piece has between 1 and 30000 patches");
    voice.push_back(j.value("voice", -1));
    before.push_back(j.value("before", -1));
    bad.push_back(j.value("bad", 0));
    q.push_back(std::move(r));
  }
  const json voices = job.value("voices", json::array());
  if (q.empty()) FAIL("nothing to say");
  for (size_t k = 0; k < q.size(); k++)
    if (voice[k] >= (int)voices.size() || before[k] >= (int)voices.size()) FAIL("a piece asks for a voice of %zu that is not there", voices.size());

  Exclusive ex(*this);
  VoxModels& V = *vox_;
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t;
  // next to the weights: the K / V pages of half a minute of every sequence that runs, and the VAE's planes at the full rate
  const int side = std::min((int)q.size(), VoxCpm::kMaxSeqs);
  const size_t work = (512ull << 20) + (size_t)side * (48ull << 20) + V.vae.work(250);
  std::string key = path + "|" + codec + "|" + stage_key(prec) + speech_lora_key(loras);
  for (auto& m : more) key += "|" + m;
  auto whole = [&](const SafeTensors& st, const char* skip) {
    size_t bytes = 0;
    std::set<size_t> counted;  // (a GGUF file's tensors have two names)
    for (auto& kv : st.all()) {
      const size_t end = st.file_end(kv.second), has = st.file(kv.second).size;
      if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", st.path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
      if ((!skip || (kv.first.rfind(skip, 0) != 0 && kv.first.find("token_embd") == std::string::npos)) && counted.insert(kv.second.offset).second) bytes += kv.second.numel() * 2;
    }
    return bytes;
  };
  if (V.key != key) {
    ev({{"event", "stage"}, {"stage", "load_speech"}});
    const bool same_vae = V.vae_path == codec;
    if (!same_vae) unload_vox();
    V.lm.unload();
    V.key.clear();
    size_t bytes = 0;
    {
      const SafeTensors st(path), cs(codec);
      if (!VoxVae::is_vae(cs)) FAIL("%s is not VoxCPM's audio VAE", codec.c_str());
      bytes = whole(st, "base_lm.embed_tokens");
      for (auto& m : more) bytes += whole(SafeTensors(m), nullptr);
      if (!same_vae && codec != path && std::find(more.begin(), more.end(), codec) == more.end()) bytes += 2 * whole(cs, "encoder.");
    }
    make_room(bytes + work, "speech");
    try {
      V.lm.load(path, prec, loras, more);
      V.vae.load(codec, false, true);
      V.vae_path = codec;
    } catch (...) {
      unload_vox();
      device_trim();
      throw;
    }
    V.key = key;
  } else if (device_free_mem() < work) {
    make_room(work, "speech");
  }
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // the recordings' latents: whole patches, filled up behind (a voice) or in front (what it goes on from)
  const int D = V.lm.dim(), P = V.lm.patch(), chunk = V.vae.chunk(), hop = V.vae.hop(), rate = V.vae.out();
  if (V.vae.channels() != D) FAIL("%s has %d channels, the model %d", codec.c_str(), V.vae.channels(), D);
  std::vector<std::vector<float>> held;
  held.reserve(2 * q.size());
  auto latents = [&](int v, bool front) -> const std::vector<float>* {
    const std::string file = voices[v].at("path").get<std::string>();
    std::ifstream f(std::filesystem::u8path(file), std::ios::binary | std::ios::ate);
    if (!f) FAIL("cannot read the voice %s", file.c_str());
    std::vector<float> x((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
    if (x.size() < (size_t)V.vae.in() / 10) FAIL("the voice %s has %zu samples only", file.c_str(), x.size());
    const std::string k = codec + "|" + hex(fnv(x.data(), x.size() * 4)) + (front ? "|b" : "|v");
    for (auto it = V.voices.begin(); it != V.voices.end(); ++it)
      if (it->first == k) {
        V.voices.splice(V.voices.begin(), V.voices, it);
        held.push_back(it->second);
        return &held.back();
      }
    ev({{"event", "stage"}, {"stage", "voice"}});
    const size_t whole_patch = (size_t)P * chunk, pad = (whole_patch - x.size() % whole_patch) % whole_patch;
    x.insert(front ? x.begin() : x.end(), pad, 0.f);
    std::vector<float> z;
    with_room("the voice's encoder", nullptr, [&] {
      V.vae.load(codec, true, true);
      z = V.vae.encode(x);
    });
    V.voices.emplace_front(k, z);
    if (V.voices.size() > 32) V.voices.pop_back();
    held.push_back(std::move(z));
    return &held.back();
  };
  for (size_t k = 0; k < q.size(); k++) {
    if (voice[k] >= 0) q[k].voice = latents(voice[k], false);
    if (before[k] >= 0) q[k].before = latents(before[k], true);
    if (cancel) { ev({{"event", "cancelled"}}); return; }
  }
  V.vae.drop_encoder();
  if (!voices.empty()) timings["voice_ms"] = t.ms();
  t.reset();
  ev({{"event", "stage"}, {"stage", "speech"}});

  // what the VAE hears before a piece's first patch: the last three of what it goes on from, as officially
  std::vector<std::vector<float>> z(q.size()), ahead(q.size());
  for (size_t k = 0; k < q.size(); k++)
    if (q[k].before) {
      const std::vector<float>& b = *q[k].before;
      const size_t n = std::min(b.size(), (size_t)3 * P * D);
      ahead[k].assign(b.end() - n, b.end());
    }
  const std::string tmp = stream > 0 ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  size_t said = 0, own = 0, cur = 0;  // samples in the file, of this piece; (stream) the piece whose sound is being written
  auto write = [&](const std::vector<float>& x) {
    f.write((const char*)x.data(), (std::streamsize)(x.size() * 4));
    if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
    said += x.size();
    own += x.size();
  };
  json samples = json::array();
  std::vector<uint8_t> over(q.size(), 0);
  int spoken = 0;  // frames of the piece in the file already
  auto stream_to = [&](int T, bool end) {  // the sound of the frames up to T
    const int R = (int)(ahead[cur].size() / D);
    while (spoken < T) {  // (a piece that waited for those before it is long)
      const int to = std::min(T, spoken + 250);
      write(V.vae.decode({z[cur].data()}, R + spoken, R + to)[0]);
      if (!timings.contains("first_ms")) timings["first_ms"] = t.ms();
      spoken = to;
    }
    f.flush();
    ev({{"event", "sound"}, {"samples", said}, {"sample_rate", rate}, {"piece", cur}, {"end", end}});
  };
  auto stream_on = [&] {
    while (cur < q.size()) {
      const int T = (int)((z[cur].size() - ahead[cur].size()) / D);
      const bool end = over[cur];
      if (!end && T - spoken < stream * P) return;
      stream_to(T, end);
      if (!end) return;
      samples.push_back(own);
      cur++;
      own = 0;
      spoken = 0;
    }
  };
  size_t patches = 0;
  int launches = 0;
  double first = 0;
  Timer beat;
  std::vector<int> todo(q.size());
  for (size_t k = 0; k < q.size(); k++) todo[k] = (int)k;
  const int rounds = stream > 0 ? 1 : tries;
  for (int round = 0; round < rounds && !todo.empty() && !cancel; round++) {
    std::vector<VoxCpm::Request> now;
    for (int k : todo) now.push_back(q[k]);
    with_room("VoxCPM2", nullptr, [&] {
      if (said || cur) FAIL("the card has no room to go on");
      for (int k : todo) z[k] = ahead[k], over[k] = 0;
      V.lm.generate(now, way, side, [&](int i, const float* p) {
        std::vector<float>& to = z[todo[i]];
        to.insert(to.end(), p, p + P * D);
        patches++;
        if (stream > 0) stream_on();
        if (beat.ms() > 200) {
          ev({{"event", "step"}, {"step", patches}, {"total", 0}, {"ms", beat.ms()}});
          beat.reset();
        }
        return !cancel;
      }, [&](int i) { over[todo[i]] = 1; });
    });
    launches += V.lm.stats.launches;
    if (!round) first = V.lm.stats.first_ms;
    // a piece that runs on and on is made again, with the next seed; the last try stays
    std::vector<int> again;
    for (int k : todo)
      if (bad[k] > 0 && round + 1 < rounds && (int)((z[k].size() - ahead[k].size()) / (P * D)) >= bad[k]) q[k].seed++, again.push_back(k);
    todo = again;
  }
  auto stopped = [&] {
    f.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
  };
  if (cancel) return stopped();
  timings["sample_ms"] = t.ms();
  timings["first_patch_ms"] = first;
  timings["patches"] = patches;
  timings["launches"] = launches;
  t.reset();
  if (stream > 0) with_room("the audio VAE", nullptr, stream_on);
  json seeds = json::array();
  for (auto& r : q) seeds.push_back(r.seed);
  for (size_t k = samples.size(); k < z.size(); k++) {
    if (cancel) return stopped();
    const int R = (int)(ahead[k].size() / D);
    std::vector<float> x;
    with_room("the audio VAE", nullptr, [&] { x = V.vae.decode(z[k]); });
    x.erase(x.begin(), x.begin() + (size_t)R * hop);
    write(x);
    samples.push_back(x.size());
  }
  f.close();
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  sync();
  timings["decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  timings["mode"] = V.lm.desc();
  device_trim();
  ev({{"event", "done"}, {"samples", samples}, {"sample_rate", rate}, {"seeds", seeds}, {"timings", timings}});
}

}  // namespace korat
