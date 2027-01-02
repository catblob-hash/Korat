// Qwen3-TTS under the command "speech" (engine_speech.cpp): the pieces of a job are spoken side by side, a frame of all of them a launch.
// Job: {"cmd": "speech", "model": path (its config.json beside it), "codec": path (Qwen3-TTS-Tokenizer-12Hz), "rest": path (of llama.cpp's pair the mmproj, where the codec is another file), "precision": {"speech": {w, a}},
//       "pieces": [{"tokens": [..] ("<|im_start|>assistant\n" and the words, nothing behind them), "instruct": [..], "language": id, "speaker": id (or "mix": [[id, how much], ..]), "voice": which of "voices" (or "mix_voices": [[which, how much], ..]: their vectors put together,
//                   no codes),
//                   "text_first": bool, "seed"}],
//       "voices": [{"path": raw fp32 mono at 24 kHz, "words": [..] (none: the voice alone, without its codes in the prompt)}],
//       "temperature", "top_k", "top_p", "repetition_penalty", "sub_temperature", "sub_top_k", "sub_top_p", "max_frames", "output": path,
//       "loras": [{"path", "strength"}], "stream": frames}
//      -> raw fp32 samples of all pieces, one after the other; done {"samples": [of each piece], "sample_rate": 24000}.
//      With "stream" the file grows while it is spoken: an event {"event": "sound", "samples": in the file so far, "piece": k, "end": it is over} every so many frames, made
//      with 25 frames of context (the whole sound is made of runs of 300 frames with 25 before them: its samples differ a little from the streamed ones). Several pieces are
//      made side by side all the same; the file has them one behind the other
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include "models/qwen_files.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

std::vector<LoraSpec> speech_loras(const json& job);  // engine_speech.cpp

void Engine::unload_tts() {
  tts_.unload();
  tts_codec_.unload();
  tts_key_.clear();
}

static std::vector<float> samples_of(const std::string& file) {
  std::ifstream f(std::filesystem::u8path(file), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read the voice %s", file.c_str());
  std::vector<float> x((size_t)f.tellg() / 4);
  f.seekg(0);
  f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
  if (x.size() < 2400) FAIL("the voice %s has %zu samples only", file.c_str(), x.size());
  return x;
}

const QwenTtsVoice& Engine::tts_voice(const std::string& path, const std::string& codec, const std::string& rest, const std::string& file, bool codes, const std::function<void(json)>& ev) {
  const std::vector<float> x = samples_of(file);
  const std::string key = path + "|" + codec + "|" + hex(fnv(x.data(), x.size() * 4)) + (codes ? "|c" : "");
  for (auto it = tts_voices_.begin(); it != tts_voices_.end(); ++it)
    if (it->first == key) {
      tts_voices_.splice(tts_voices_.begin(), tts_voices_, it);
      return it->second;
    }
  ev({{"event", "stage"}, {"stage", "voice"}});
  const size_t work = (256ull << 20) + x.size() * 64 * 4 * 6;
  QwenTtsVoice v;
  if (tts_spk_key_ != path) {
    make_room((200ull << 20) + work, "voice");
    SafeTensors st(path);
    qwen_names(st, rest);
    if (!QwenTtsSpeaker::is_speaker(st)) FAIL("%s speaks with no recorded voice: only the Base models do", path.c_str());
    tts_spk_.load(st);
    tts_spk_key_ = path;
  }
  if (codes && tts_enc_key_ != codec) {
    make_room((400ull << 20) + work, "voice");
    tts_enc_.load(codec);
    tts_enc_key_ = codec;
  }
  if (device_free_mem() < work) make_room(work, "voice");
  with_room("the voice's encoders", nullptr, [&] {
    v.speaker = tts_spk_.embed(x);
    if (codes) v.codes = tts_enc_.encode(x, v.T);
  });
  tts_voices_.emplace_front(key, std::move(v));
  if (tts_voices_.size() > 32) tts_voices_.pop_back();
  return tts_voices_.front().second;
}

void Engine::speech_qwen(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const std::string path = job.at("model").get<std::string>(), codec = job.at("codec").get<std::string>(), more = job.value("rest", codec), out = job.at("output").get<std::string>();
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "speech", kAutoDefault);
  const sched::FreeRounding free_rounds(prec.free);
  auto way = [&](const std::string& pre) {
    kern::DrawP p;
    const float t = job.value(pre + "temperature", 0.9f), top = job.value(pre + "top_p", 1.f);
    if (!(t >= 0.f) || !(top > 0.f) || top > 1.f) FAIL("%stemperature is not below 0, %stop_p above 0 and not above 1", pre.c_str(), pre.c_str());
    p.it = t > 0.f ? 1.f / t : 0.f;
    p.top_k = std::max(0, job.value(pre + "top_k", 50));
    p.tail = 1.f - top;
    return p;
  };
  kern::DrawP first = way(""), rest = way("sub_");
  first.rep = job.value("repetition_penalty", 1.05f);
  if (!(first.rep > 0.f)) FAIL("repetition_penalty is above 0");
  first.irep = 1.f / first.rep;
  const int most = job.value("max_frames", 8192), stream = job.value("stream", 0);
  if (most < 1 || most > 32768) FAIL("max_frames lies between 1 and 32768");
  const std::vector<LoraSpec> loras = speech_loras(job);
  std::vector<QwenTts::Request> q;
  std::vector<int> voice;  // of each piece
  std::vector<std::vector<std::pair<int, float>>> mixed;  // ... several put together
  for (auto& j : job.at("pieces")) {
    QwenTts::Request r;
    r.text = j.at("tokens").get<std::vector<int>>();
    r.instruct = j.value("instruct", std::vector<int>());
    r.language = j.value("language", -1);
    r.speaker = j.value("speaker", -1);
    r.text_first = j.value("text_first", true);
    r.seed = j.value("seed", (uint64_t)0);
    r.max_frames = most;
    r.first = first;
    r.rest = rest;
    if (r.text.size() < 4) FAIL("a piece without words");
    r.mix = j.value("mix", std::vector<std::pair<int, float>>());
    mixed.push_back(j.value("mix_voices", std::vector<std::pair<int, float>>()));
    voice.push_back(j.value("voice", -1));
    q.push_back(std::move(r));
  }
  const json voices = job.value("voices", json::array());
  if (q.empty()) FAIL("nothing to say");
  for (int v : voice)
    if (v >= (int)voices.size()) FAIL("a piece asks for voice %d of %zu", v, voices.size());
  for (auto& m : mixed)
    for (auto& v : m)
      if (v.first < 0 || v.first >= (int)voices.size()) FAIL("a piece asks for voice %d of %zu", v.first, voices.size());

  Exclusive ex(*this);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t;
  std::vector<QwenTtsVoice> heard;
  for (auto& v : voices) {
    heard.push_back(tts_voice(path, codec, more, v.at("path").get<std::string>(), !v.value("words", json::array()).empty(), ev));
    if (cancel) { ev({{"event", "cancelled"}}); return; }
  }
  for (size_t k = 0; k < q.size(); k++)
    if (voice[k] >= 0) {
      q[k].voice = &heard[voice[k]];
      q[k].words = voices[voice[k]].value("words", std::vector<int>());
    }
  std::vector<QwenTtsVoice> blend(q.size());
  for (size_t k = 0; k < q.size(); k++)
    if (!mixed[k].empty()) {
      for (auto& [v, w] : mixed[k]) {
        const std::vector<float>& s = heard[v].speaker;
        blend[k].speaker.resize(s.size(), 0.f);
        for (size_t i = 0; i < s.size(); i++) blend[k].speaker[i] += w * s[i];
      }
      q[k].voice = &blend[k];
      q[k].words.clear();
    }
  if (!voices.empty()) timings["voice_ms"] = t.ms();
  t.reset();
  // next to the weights: the K / V pages of a minute of every sequence that runs, and the codec's planes at the full rate (300 frames: 5 of 96 channels)
  const int side = std::min((int)q.size(), DepthLoop::kMaxSeqs);
  const size_t work = (1024ull << 20) + (size_t)side * (120ull << 20);
  const std::string key = path + "|" + codec + "|" + stage_key(prec) + speech_lora_key(loras);
  if (tts_key_ != key) {
    ev({{"event", "stage"}, {"stage", "load_speech"}});
    unload_tts();
    size_t bytes = 0;
    {
      SafeTensors st(path), cs(codec);
      qwen_names(st, more);
      qwen_names(cs);
      std::set<std::pair<const SafeTensors*, size_t>> counted;  // (a GGUF file's tensors have two names)
      if (!QwenTtsDecoder::is_decoder(cs)) FAIL("%s is not Qwen3-TTS's codec, Qwen3-TTS-Tokenizer-12Hz", codec.c_str());
      for (const SafeTensors* s : {&st, &cs})
        for (auto& kv : s->all()) {
          const size_t end = s->file_end(kv.second), has = s->file(kv.second).size;
          if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", s->path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
          if (s == &cs ? kv.first.rfind("decoder.", 0) == 0 : kv.first.rfind("talker.", 0) == 0 && kv.first.find("text_embedding") == std::string::npos && kv.first.find("text_embd") == std::string::npos)
            if (counted.insert({s, kv.second.offset}).second) bytes += s == &cs ? kv.second.nbytes : kv.second.numel() * 2;
        }
    }
    make_room(bytes + work, "speech");
    try {
      tts_.load(path, prec, loras, more);
      tts_codec_.load(codec);
    } catch (...) {
      unload_tts();
      device_trim();
      throw;
    }
    tts_key_ = key;
  } else {
    if (device_free_mem() < work) make_room(work, "speech");
  }
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "speech"}});

  constexpr int kG = 16, kBefore = 25;
  const int hop = tts_codec_.hop();
  std::vector<std::vector<int>> codes(q.size());
  const std::string tmp = stream > 0 ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  json samples = json::array();
  size_t cur = 0, said = 0, own = 0;  // (stream) the piece whose sound is being written, samples in the file, of this piece
  int spoken = 0;                     // ... its frames there
  std::vector<uint8_t> over(q.size(), 0);
  auto write = [&](const float* x, size_t n) {
    f.write((const char*)x, (std::streamsize)(n * 4));
    if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  };
  // the codes of a piece's sound, a recording's in front as the codec had them
  auto front = [&](size_t k) { return q[k].voice && q[k].voice->T ? q[k].voice->T : 0; };
  auto stream_to = [&](int T, bool end) {
    const int R = front(cur);
    std::vector<int> c;
    if (R) c = q[cur].voice->codes;
    c.insert(c.end(), codes[cur].begin(), codes[cur].end());
    while (spoken < T) {  // (a piece that waited for those before it is long)
      const int a = R + spoken, b = std::min(R + T, a + 300), from = std::max(0, a - kBefore);
      const std::vector<float> x = tts_codec_.pass(&c[(size_t)from * kG], b - from, a - from);
      write(x.data(), x.size());
      if (!said) timings["first_ms"] = t.ms();
      spoken = b - R;
      said += x.size();
      own += x.size();
    }
    f.flush();
    ev({{"event", "sound"}, {"samples", said}, {"sample_rate", 24000}, {"piece", cur}, {"end", end}});
  };
  // what there is of the pieces in turn: those behind the one that is being written wait
  auto stream_on = [&] {
    while (cur < q.size()) {
      const int T = (int)(codes[cur].size() / kG);
      const bool end = over[cur];
      if (!end && T - spoken < stream) return;
      stream_to(T, end);
      if (!end) return;
      samples.push_back(own);
      cur++;
      own = 0;
      spoken = 0;
    }
  };
  size_t frames = 0;
  Timer beat;
  with_room("Qwen3-TTS", nullptr, [&] {
    for (auto& c : codes) c.clear();
    if (said || cur) FAIL("the card has no room to go on");
    std::fill(over.begin(), over.end(), 0);
    tts_.generate(q, side, [&](int k, const int* c) {
      codes[k].insert(codes[k].end(), c, c + kG);
      frames++;
      if (stream > 0) stream_on();
      if (beat.ms() > 200) {
        ev({{"event", "step"}, {"step", frames}, {"total", 0}, {"ms", beat.ms()}});
        beat.reset();
      }
      return !cancel;
    }, [&](int k) { over[k] = 1; });
  });
  auto stopped = [&] {
    f.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
  };
  if (cancel) return stopped();
  timings["sample_ms"] = t.ms();
  timings["frames"] = frames;
  timings["launches"] = tts_.stats.launches;
  t.reset();
  if (stream > 0) with_room("the codec", nullptr, stream_on);
  for (size_t k = samples.size(); k < codes.size(); k++) {
    if (cancel) return stopped();
    const int T = (int)(codes[k].size() / kG), R = front(k);
    if (!T) {
      samples.push_back(0);
      continue;
    }
    std::vector<int> c;
    if (R) c = q[k].voice->codes;
    c.insert(c.end(), codes[k].begin(), codes[k].end());
    std::vector<float> x;
    with_room("the codec", nullptr, [&] { x = tts_codec_.decode(c, R + T); });
    if (x.size() != (size_t)(R + T) * hop) FAIL("the codec made %zu samples of %d frames", x.size(), R + T);
    const size_t cut = R ? (size_t)((double)R / (R + T) * (double)x.size()) : 0;  // (as officially: the recording's part of the whole)
    write(x.data() + cut, x.size() - cut);
    samples.push_back(x.size() - cut);
  }
  f.close();
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  sync();
  timings["decode_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  timings["mode"] = tts_.desc();
  device_trim();
  ev({{"event", "done"}, {"samples", samples}, {"sample_rate", 24000}, {"timings", timings}});
}

}  // namespace korat
