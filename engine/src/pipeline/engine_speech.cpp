// Speech as one command: OmniVoice (models/omnivoice.h) over tokens the backend made, in a voice of its own or in that of a recording. A job runs
// alone; the model is loaded by the first job that names it and stays until something needs the room.
// Job: {"cmd": "speech", "model": path, "codec": path (the Higgs audio tokenizer v2), "precision": {"speech": {w, a}},
//       "pieces": [{"tokens": [..], "frames": n}]: everything in front of the sound, and how long it is (25 frames a second),
//       "voice": {"path": raw fp32 mono at 24 kHz, "frames": n (of 960 samples)}, or its codes themselves in place of the path, "codes": [n x 8]: they stand in front of every piece; without it a job of
//                several pieces speaks all others in the voice of the first,
//       "loras": [{"path", "strength"}] (models/speech_lora.h; of every model this command runs),
//       "steps": 32, "guidance": 2, "seed", "t_shift", "layer_penalty", "position_temperature", "class_temperature", "output": path, "stream": true}
//      -> raw fp32 samples of all pieces, one after the other; done {"samples": [of each piece], "sample_rate": 24000}
//      With "stream" a piece is decoded as soon as it is there: an event {"event": "sound", "samples": in the file so far, "piece": k, "end": true} each
// The files may be GGUF (core/gguf_speech.h).
#include <algorithm>
#include <filesystem>
#include <fstream>
#include "models/chatter_files.h"
#include "models/qwen_files.h"
#include "models/chatter_t3.h"
#include "models/kokoro.h"
#include "models/voxcpm.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

void Engine::unload_speech() {
  speech_.unload();
  speech_key_.clear();
}

std::vector<LoraSpec> speech_loras(const json& job) {
  std::vector<LoraSpec> l;
  for (auto& j : job.value("loras", json::array())) l.push_back({j.at("path").get<std::string>(), j.value("strength", 1.f)});
  return active_loras(l);
}

void Engine::ensure_speech(const std::string& path, const std::string& codec, const StagePrec& prec, const std::vector<LoraSpec>& loras, size_t work) {
  const std::string key = path + "|" + codec + "|" + stage_key(prec) + speech_lora_key(loras);
  if (speech_key_ == key) {
    vram_.fit(speech_.weights(), work, "speech", "OmniVoice");
    return;
  }
  unload_speech();
  const WConv conv = prec.conv(WT::BF16);
  size_t bytes = 0;
  {
    const SafeTensors st(path), cs(codec);
    if (!OmniVoice::is_omnivoice(st)) FAIL("%s is no speech model this engine runs (OmniVoice, Qwen3-TTS, VoxCPM, Drama 3, Kokoro, Chatterbox), or a part of it is missing", path.c_str());
    if (!HiggsAudioDecoder::is_higgs(cs)) FAIL("%s is not OmniVoice's codec, the Higgs audio tokenizer v2", codec.c_str());
    for (const SafeTensors* s : {&st, &cs})
      for (auto& kv : s->all()) {
        const size_t end = s->file_end(kv.second), has = s->file(kv.second).size;
        if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", s->path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
        if (s == &cs) {
          if (kv.first.rfind("acoustic_decoder.", 0) == 0) bytes += kv.second.numel() * 4;
        } else if (kv.first.rfind("llm.embed_tokens", 0) != 0) {  // (the text's rows stay in the file)
          bytes += kv.first.rfind("audio_embeddings", 0) == 0 ? kv.second.numel() * 4 : kv.second.numel() * conv.bits() / 8;
        }
      }
  }
  make_room(bytes + work, "speech");
  try {
    speech_.set_precision(prec);
    const size_t free = device_free_mem();
    speech_.load(path, conv, free > work ? free - work : 1, codec, loras);
  } catch (...) {
    unload_speech();
    device_trim();
    throw;
  }
  speech_key_ = key;
}

std::vector<int> Engine::voice_codes(const std::string& codec, const std::string& file, int frames, const std::function<void(json)>& ev) {
  std::ifstream f(std::filesystem::u8path(file), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read the voice %s", file.c_str());
  std::vector<float> x((size_t)f.tellg() / 4);
  f.seekg(0);
  f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
  if (frames < 1 || x.size() != (size_t)frames * HiggsAudioEncoder::kHop) FAIL("the voice %s has %zu samples, not %d frames", file.c_str(), x.size(), frames);
  const std::string key = codec + "|" + hex(fnv(x.data(), x.size() * 4));
  for (auto it = voices_.begin(); it != voices_.end(); ++it)
    if (it->first == key) {
      voices_.splice(voices_.begin(), voices_, it);
      return it->second;
    }
  ev({{"event", "stage"}, {"stage", "voice"}});
  // (DAC's first units hold five planes of 64 channels at the full rate)
  const size_t work = (512ull << 20) + x.size() * 64 * 4 * 6;
  if (voice_key_ != codec) {
    voice_.unload();
    voice_key_.clear();
    make_room((1024ull << 20) + work, "voice");
    voice_.load(codec);
    voice_key_ = codec;
  } else if (device_free_mem() < work) {
    make_room(work, "voice");
  }
  std::vector<int> codes;
  with_room("the voice encoder", nullptr, [&] { codes = voice_.encode(x); });
  voices_.emplace_front(key, codes);
  if (voices_.size() > 32) voices_.pop_back();
  return codes;
}

void Engine::speech(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  if (job.value("model", "").empty()) return speech_chatter(job, emit, cancel);  // (a recording said anew: no model that reads)
  if (is_fish(job.at("model").get<std::string>())) return speech_fish(job, emit, cancel);
  {
    SafeTensors st(job.at("model").get<std::string>());
    qwen_names(st, job.value("rest", job.value("codec", "")));
    if (QwenTts::is_talker(st)) return speech_qwen(job, emit, cancel);
    if (VoxCpm::is_voxcpm(st)) return speech_vox(job, emit, cancel);
    if (Kokoro::is_kokoro(st)) return speech_kokoro(job, emit, cancel);
    chatter_names(st, job.value("codec", ""));
    if (ChatterT3::is_t3(st)) return speech_chatter(job, emit, cancel);
  }
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const std::string path = job.at("model").get<std::string>(), codec = job.at("codec").get<std::string>(), out = job.at("output").get<std::string>();
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "speech", kAutoDefault);
  const sched::FreeRounding free_rounds(prec.free);
  const std::vector<LoraSpec> loras = speech_loras(job);
  const bool stream = job.contains("stream") && (job["stream"].is_boolean() ? job["stream"].get<bool>() : job["stream"].get<double>() > 0);
  OmniVoiceParams p;
  p.steps = job.value("steps", p.steps);
  p.guidance = job.value("guidance", p.guidance);
  p.t_shift = job.value("t_shift", p.t_shift);
  p.layer_penalty = job.value("layer_penalty", p.layer_penalty);
  p.position_temperature = job.value("position_temperature", p.position_temperature);
  p.class_temperature = job.value("class_temperature", p.class_temperature);
  if (p.steps < 1 || p.steps > 1000) FAIL("steps must lie between 1 and 1000");
  if (!(p.t_shift > 0.f)) FAIL("t_shift must be above 0");
  std::vector<OmniVoice::Request> pieces;
  int longest = 0, rows = 0;
  for (auto& j : job.at("pieces")) {
    OmniVoice::Request r;
    r.text = j.at("tokens").get<std::vector<int>>();
    r.T = j.at("frames").get<int>();
    if (r.text.empty() || r.T < 1 || r.T > 25 * 3600) FAIL("a piece of %zu tokens and %d frames", r.text.size(), r.T);
    longest = std::max(longest, r.T);
    rows = std::max(rows, (int)r.text.size() + 2 * r.T);
    pieces.push_back(std::move(r));
  }
  if (pieces.empty()) FAIL("nothing to say");
  const bool voice = job.contains("voice");
  const int frames = voice ? job["voice"].at("frames").get<int>() : pieces.size() > 1 ? pieces[0].T : 0;

  Exclusive ex(*this);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t;
  std::vector<int> ref;
  if (voice) {
    if (const json& v = job["voice"]; v.contains("codes")) {  // (8 books of 1024)
      ref = v["codes"].get<std::vector<int>>();
      if (frames < 1 || ref.size() != (size_t)frames * 8 || std::any_of(ref.begin(), ref.end(), [](int c) { return c < 0 || c >= 1024; }))
        FAIL("a voice of %zu codes for %d frames of 8, or one the codec does not know", ref.size(), frames);
    } else {
      ref = voice_codes(codec, v.at("path").get<std::string>(), frames, ev);
    }
    timings["voice_ms"] = t.ms();
    t.reset();
    if (cancel) { ev({{"event", "cancelled"}}); return; }
  }
  // next to the weights: the codec's planes at the full rate (five of 32 channels, and the block before's), or the network's rows with the logits
  const size_t work = (512ull << 20) + std::max((size_t)longest * 960 * 32 * 4 * 9, (size_t)(rows + frames) * (160 << 10));
  if (speech_key_ != path + "|" + codec + "|" + stage_key(prec) + speech_lora_key(loras)) ev({{"event", "stage"}, {"stage", "load_speech"}});
  ensure_speech(path, codec, prec, loras, work);
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "speech"}});

  TorchCpuGen gen(job.value("seed", (uint64_t)0));
  const int steps = p.steps * (int)pieces.size();
  std::vector<std::vector<int>> codes;
  json samples = json::array();
  const std::string tmp = stream ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  size_t said = 0;
  auto stopped = [&] {
    f.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
  };
  auto decode = [&](size_t k) {
    std::vector<float> x;
    with_room("the codec", &speech_.weights(), [&] { x = speech_.codec().decode(codes[k], pieces[k].T); });
    f.write((const char*)x.data(), (std::streamsize)(x.size() * 4));
    samples.push_back(x.size());
    said += x.size();
  };
  Timer s;
  for (size_t k = 0; k < pieces.size(); k++) {
    OmniVoice::Request& r = pieces[k];
    r.ref = voice || !k ? ref : codes[0];
    // (a step that ran out of memory starts the piece over, with the noise it had)
    const TorchCpuGen from = gen;
    std::vector<int> c;
    with_room("OmniVoice", &speech_.weights(), [&] {
      gen = from;
      c = speech_.generate(r, p, gen, [&](int i, const std::vector<int>&) {
        ev({{"event", "step"}, {"step", (int)k * p.steps + i + 1}, {"total", steps}, {"ms", s.ms()}});
        s.reset();
        return !cancel;
      });
    });
    if (cancel) return stopped();
    codes.push_back(std::move(c));
    if (stream) {
      decode(k);
      f.flush();
      if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
      if (!k) timings["first_ms"] = t.ms();
      ev({{"event", "sound"}, {"samples", said}, {"sample_rate", HiggsAudioEncoder::kRate}, {"piece", k}, {"end", true}});
    }
  }
  timings["sample_ms"] = t.ms();
  t.reset();
  for (size_t k = samples.size(); k < codes.size(); k++) {
    if (cancel) return stopped();
    decode(k);
  }
  f.close();
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  sync();
  timings["decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  timings["mode"] = speech_.mode_desc();
  device_trim();
  ev({{"event", "done"}, {"samples", samples}, {"sample_rate", HiggsAudioEncoder::kRate}, {"timings", timings}});
}

}  // namespace korat
