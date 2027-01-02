// Chatterbox (and Turbo, Nano, Multilingual) under the command "speech" (engine_speech.cpp): text tokens -> speech tokens (models/chatter_t3.h) -> sound (models/s3gen.h), in the voice of a recording.
// Job: {"cmd": "speech", "model": path of T3 (not needed where every piece is a recording), "codec": path of S3Gen (Turbo, Nano: the mean flow's), "encoder": path of the voice encoder (ve.safetensors; only with "voices"),
//       (GGUF files: models/chatter_files.h; one file may be several of the four)
//       "builtin": path of conds.pt (the voice the makers give; only where a piece names no other), "precision": {"speech": {w, a}} (T3's; S3Gen runs in fp32),
//       "pieces": [{"tokens": [..] (without start and stop), "voice": which of "voices" (-1: the built-in one), "seed"}
//                  | {"sound": path of raw fp32 mono at 16 kHz, "voice", "seed"}: what is said there in the voice (the makers' ChatterboxVC)],
//       "voices": [{"path": raw fp32 mono at 24 kHz, "path16": the same at 16 kHz}],
//       "exaggeration": 0.5, "guidance": 0.5 (0: without; neither with Turbo), "temperature": 0.8, "top_p", "top_k", "min_p", "repetition": 1.2, "most": 1000 (speech tokens of a piece, 25 a second),
//       "steps": 0 (of the flow; 0: the model's own 10, or 2), "output": path, "stream": bool}
//      -> raw fp32 samples at 24 kHz of all pieces, one after the other; done {"samples": [of each piece], "tokens": [speech tokens of each], "sample_rate": 24000}. With "stream" the file grows piece
//      by piece: an event {"event": "sound", "samples": in the file so far, "piece": k, "end": true} each, the first piece made alone
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <list>
#include "models/chatter_files.h"
#include "models/chatter_t3.h"
#include "models/speech_lora.h"
#include "models/s3gen.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {
std::vector<LoraSpec> speech_loras(const json& job);  // engine_speech.cpp

struct ChatterModels {
  struct Voice { ChatterT3::Voice t3; S3Gen::Voice s3; };
  ChatterT3 t3;
  S3Gen s3;
  VoiceEncoder ve;
  std::string key, s3_path, ve_path;                    // T3's path + precision; the others'
  std::list<std::pair<std::string, Voice>> voices;      // of the last recordings
};

namespace {
constexpr int kSilence = 4299;                           // Turbo's speech tokens end in three of these
std::vector<float> samples_of(const std::string& path) {
  std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read the voice %s", path.c_str());
  std::vector<float> x((size_t)f.tellg() / 4);
  f.seekg(0);
  f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
  return x;
}
std::vector<int> ints(const SafeTensors& st, const std::string& n) {
  const std::vector<float> v = st.to_f32(n);
  return std::vector<int>(v.begin(), v.end());
}
}  // namespace

bool Engine::chatter_loaded() const { return chatter_ && chatter_->t3.loaded(); }
std::string Engine::chatter_path() const { return chatter_loaded() ? chatter_->key.substr(0, chatter_->key.find('|')) : ""; }

void Engine::unload_chatter() {
  if (!chatter_) return;
  chatter_->t3.unload();
  chatter_->s3.unload();
  chatter_->ve.unload();
  chatter_->key.clear();
  chatter_->s3_path.clear();
  chatter_->ve_path.clear();
}

void Engine::register_chatter() {
  chatter_ = std::make_shared<ChatterModels>();
  using M = datapath::VramGov::Model;
  vram_.add(M{"speech", "Chatterbox", [this] { return chatter_->t3.loaded() || chatter_->s3.loaded(); }, [this] { return chatter_->t3.bytes() + chatter_->s3.bytes() + chatter_->ve.bytes(); }, nullptr, false, nullptr,
              [this] { unload_chatter(); }});
}

void Engine::speech_chatter(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const std::string path = job.value("model", ""), codec = job.at("codec").get<std::string>(), out = job.at("output").get<std::string>();
  const std::string encoder = job.value("encoder", ""), builtin = job.value("builtin", "");
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "speech", kAutoDefault);
  const sched::FreeRounding free_rounds(prec.free);
  const bool stream = job.contains("stream") && (job["stream"].is_boolean() ? job["stream"].get<bool>() : job["stream"].get<double>() > 0);
  const json pieces = job.at("pieces"), voices = job.value("voices", json::array());
  if (pieces.empty()) FAIL("nothing to say");
  bool own = false, says = false, repeats = false;
  for (auto& p : pieces) {
    (p.contains("sound") ? repeats : says) = true;
    const int v = p.value("voice", -1);
    if (v >= (int)voices.size()) FAIL("a piece asks for a voice of %zu that is not there", voices.size());
    own |= v < 0;
  }
  if (says && path.empty()) FAIL("no T3 to say the text with");
  if (own && builtin.empty()) FAIL("Chatterbox speaks in the voice of a recording, or in the one of its conds.pt, which is not there");
  if (says && !voices.empty() && encoder.empty()) FAIL("Chatterbox's voice encoder (ve.safetensors) is not there");

  Exclusive ex(*this);
  ChatterModels& C = *chatter_;
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t;
  const size_t work = (size_t)1536 << 20;  // K / V pages of eight pieces, the flow's and the vocoder's planes of a minute
  auto whole = [&](const SafeTensors& st, int bits) {
    size_t bytes = 0;
    for (auto& kv : st.all()) {
      const size_t end = st.file_end(kv.second), has = st.file(kv.second).size;
      if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", st.path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
      if (kv.first.rfind("tfmr.", 0) == 0 || bits == 32) bytes += kv.second.numel() * bits / 8;
    }
    return bytes;
  };
  const std::vector<LoraSpec> loras = speech_loras(job);
  const std::string key = path + "|" + stage_key(prec) + speech_lora_key(loras);
  // the encoders of a recording's voice stand in S3Gen's file: they are loaded with it when one is to be heard for the first time
  const bool hear = !voices.empty() || repeats;
  if ((says && C.key != key) || C.s3_path != codec || (hear && !C.s3.encoders())) {
    ev({{"event", "stage"}, {"stage", "load_speech"}});
    const bool t3 = says && C.key != key, s3 = C.s3_path != codec || (hear && !C.s3.encoders());
    size_t bytes = 0;
    if (t3) {
      SafeTensors st(path);
      chatter_names(st, codec);
      if (!ChatterT3::is_t3(st)) FAIL("%s is not Chatterbox's T3", path.c_str());
      bytes += whole(st, kern::dt_bits(prec.conv(WT::BF16).to));
      C.t3.unload();
      C.key.clear();
    }
    if (s3) {
      SafeTensors st(codec);
      chatter_names(st);
      if (!S3Gen::is_s3gen(st)) FAIL("%s is not Chatterbox's S3Gen", codec.c_str());
      bytes += whole(st, 32);
      C.s3.unload();
      C.s3_path.clear();
    }
    make_room(bytes + work, "speech");
    try {
      if (t3) { C.t3.load(path, prec, loras, codec); C.key = key; }
      if (s3) { C.s3.load(codec, hear); C.s3_path = codec; }
      if (says && (C.t3.kind() == ChatterT3::Kind::Turbo) != C.s3.mean_flow()) FAIL("%s does not go with %s: Turbo's and Nano's sound is made by s3gen_meanflow.safetensors, the others' by s3gen.safetensors", codec.c_str(), path.c_str());
    } catch (...) {
      unload_chatter();
      device_trim();
      throw;
    }
  } else if (device_free_mem() < work) {
    make_room(work, "speech");
  }
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- the voices
  const bool turbo = says && C.t3.kind() == ChatterT3::Kind::Turbo;
  std::vector<ChatterModels::Voice> held;
  for (auto& v : voices) {
    const std::vector<float> x24 = samples_of(v.at("path").get<std::string>()), x16 = says ? samples_of(v.at("path16").get<std::string>()) : std::vector<float>();
    if (x24.size() < 24000 / 2 || (says && x16.size() < 16000 / 2)) FAIL("the voice %s has %.2f seconds only", v.at("path").get<std::string>().c_str(), x24.size() / 24000.0);
    const std::string k = codec + "|" + encoder + "|" + (turbo ? "t" : says ? "l" : "s") + hex(fnv(x24.data(), x24.size() * 4)) + hex(fnv(x16.data(), x16.size() * 4));
    auto it = std::find_if(C.voices.begin(), C.voices.end(), [&](auto& e) { return e.first == k; });
    if (it != C.voices.end()) {
      C.voices.splice(C.voices.begin(), C.voices, it);
      held.push_back(it->second);
      continue;
    }
    ev({{"event", "stage"}, {"stage", "voice"}});
    ChatterModels::Voice a;
    with_room("the voice's encoders", nullptr, [&] {
      a.s3 = C.s3.embed(x24);
      if (!says) return;
      if (C.ve_path != encoder) { C.ve.load(encoder); C.ve_path = encoder; }
      // (what T3 hears of it: its first 6 seconds, Turbo 15)
      const size_t first = std::min(x16.size(), (size_t)16000 * (turbo ? 15 : 6));
      a.t3.tokens = C.s3.speech_tokens(std::vector<float>(x16.begin(), x16.begin() + first), C.t3.prompt_len());
      a.t3.speaker = C.ve.embed(x16);
    });
    C.voices.emplace_front(k, a);
    if (C.voices.size() > 16) C.voices.pop_back();
    held.push_back(std::move(a));
  }
  ChatterModels::Voice given;
  if (own) {
    SafeTensors st(builtin);
    chatter_names(st);
    const bool rows = st.has("t3.rows");  // (llama.cpp's files have T3's rows of it ready)
    for (const char* n : {"t3.speaker_emb", "t3.cond_prompt_speech_tokens", "gen.prompt_token", "gen.prompt_feat", "gen.embedding"})
      if (!st.has(n) && !(rows && n[0] == 't')) FAIL("%s has no %s: it is not the voice of a Chatterbox", builtin.c_str(), n);
    if (rows) {
      given.t3.rows = st.to_f32("t3.rows");
    } else {
      given.t3.speaker = st.to_f32("t3.speaker_emb");
      given.t3.tokens = ints(st, "t3.cond_prompt_speech_tokens");
    }
    given.s3 = {ints(st, "gen.prompt_token"), st.to_f32("gen.prompt_feat"), st.to_f32("gen.embedding")};
  }
  if (!voices.empty()) timings["voice_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "speech"}});

  std::vector<ChatterT3::Request> q;
  std::vector<const ChatterModels::Voice*> who;
  std::vector<std::vector<int>> repeat;  // the tokens of the pieces that are recordings
  for (auto& p : pieces) {
    ChatterT3::Request r;
    const int v = p.value("voice", -1);
    who.push_back(v < 0 ? &given : &held[v]);
    repeat.emplace_back();
    if (p.contains("sound")) {
      const std::vector<float> x = samples_of(p.at("sound").get<std::string>());
      with_room("the recording's tokens", nullptr, [&] { repeat.back() = C.s3.speech_tokens(x, 0); });
      if (repeat.back().empty()) FAIL("%s is too short", p.at("sound").get<std::string>().c_str());
      r.seed = p.value("seed", (uint64_t)q.size());
      q.push_back(std::move(r));
      continue;
    }
    r.text = p.at("tokens").get<std::vector<int>>();
    if (r.text.empty()) FAIL("a piece without words");
    r.voice = &who.back()->t3;
    r.seed = p.value("seed", job.value("seed", (uint64_t)0) + q.size());
    r.exaggeration = job.value("exaggeration", 0.5f);
    r.guidance = job.value("guidance", 0.5f);
    r.temperature = job.value("temperature", 0.8f);
    r.top_p = job.value("top_p", turbo ? 0.95f : 1.f);
    r.top_k = job.value("top_k", turbo ? 1000 : 0);
    r.min_p = job.value("min_p", turbo ? 0.f : 0.05f);
    r.repetition = job.value("repetition", 1.2f);
    r.most = job.value("most", 1000);
    if (r.most < 1 || r.most > 4000) FAIL("a piece has between 1 and 4000 speech tokens");
    if (!(r.repetition > 0)) FAIL("the penalty of repetitions is above 0");
    q.push_back(std::move(r));
  }
  const int steps = job.value("steps", 0);
  if (steps < 0 || steps > 200) FAIL("steps lie between 1 and 200 (0: the model's own)");

  const std::string tmp = stream ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  json samples = json::array(), counts = json::array();
  size_t said = 0, done = 0;
  double tokens_ms = 0, sound_ms = 0;
  int64_t spoken = 0;
  Timer beat;
  while (done < q.size() && !cancel) {
    // (recordings one by one, texts side by side)
    size_t n = 1;
    if (repeat[done].empty()) while (n < (stream && !done ? 1 : 8) && done + n < q.size() && repeat[done + n].empty()) n++;
    const std::vector<ChatterT3::Request> some(q.begin() + done, q.begin() + done + n);
    std::vector<std::vector<int>> got;
    Timer a;
    if (!repeat[done].empty()) got = {repeat[done]};
    else with_room("Chatterbox", nullptr, [&] {
      got.assign(n, {});
      C.t3.generate(some, (int)n, [&](int k, int token) {
        if (token < ChatterT3::kSpeech) got[k].push_back(token), spoken++;
        if (beat.ms() > 200) {
          ev({{"event", "step"}, {"step", spoken}, {"total", 0}, {"ms", beat.ms()}});
          beat.reset();
        }
        return !cancel;
      });
    });
    tokens_ms += a.ms();
    a.reset();
    for (size_t k = 0; k < n && !cancel; k++, done++) {
      counts.push_back(got[k].size());
      if (got[k].empty()) FAIL("the model ended before it said anything: try another seed");
      if (turbo && repeat[done].empty()) got[k].insert(got[k].end(), 3, kSilence);
      std::vector<float> x;
      with_room("Chatterbox's decoder", nullptr, [&] { x = C.s3.sound(got[k], who[done]->s3, {steps, q[done].seed}); });
      f.write((const char*)x.data(), (std::streamsize)(x.size() * 4));
      if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
      said += x.size();
      samples.push_back(x.size());
      if (!done) timings["first_ms"] = t.ms();
      if (stream) { f.flush(); ev({{"event", "sound"}, {"samples", said}, {"sample_rate", 24000}, {"piece", samples.size() - 1}, {"end", true}}); }
    }
    sound_ms += a.ms();
  }
  f.close();
  if (cancel && done < q.size()) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
    return;
  }
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  timings["sample_ms"] = tokens_ms;
  timings["decode_ms"] = sound_ms;
  timings["speech_tokens"] = spoken;
  timings["total_ms"] = total.ms();
  if (says) timings["mode"] = C.t3.desc();
  device_trim();
  ev({{"event", "done"}, {"samples", samples}, {"tokens", counts}, {"sample_rate", 24000}, {"timings", timings}});
}

}  // namespace korat
