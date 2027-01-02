// Hearing for songs (YuE2): a recording -> the tokens of its score, window by window (models/sheetsage.h), or -> the codes it would have been sung from
// (models/yue2_ears.h). What windows there are, what each begins with and what the tokens mean is the backend's (backend/src/song/sheet.rs).
// Job: {"cmd": "song_hear", "what": "score" | "codes",
//   "model": SheetSage2's file | the head that reads codes, "mert": MERT-v2-FullSong's (codes; a score only where "model" holds the adapter alone),
//   "precision": {"w", "a"},                                                    default: bf16
//   "input": raw fp32 mono at 24 kHz, "offset": first sample, "samples": n (a score: at most 300 s of them),
//   "prefix": [tokens], "stop": seconds, "max_length": 5120}                    (a score)
//   -> done {"tokens": [..] | "codes": [..], "timings"}; step {step: tokens so far} while a score is written
#include <filesystem>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_song.h"
#include "pipeline/engine_util.h"

namespace korat {

void Engine::unload_song_hear() {
  song_.sheet.unload();
  song_.ears.unload();
}

void Engine::register_song_hear() {
  using M = datapath::VramGov::Model;
  vram_.add(M{"song_sheet", "SheetSage2", [this] { return song_.sheet.loaded(); }, [this] { return song_.sheet.bytes(); }, nullptr, false, nullptr, [this] { song_.sheet.unload(); }});
  vram_.add(M{"song_ears", "what hears YuE2's codes", [this] { return song_.ears.loaded(); }, [this] { return song_.ears.bytes(); }, nullptr, false, nullptr, [this] { song_.ears.unload(); }});
}

void Engine::song_hear(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total, t;
  json timings = json::object();
  auto lap = [&](const char* name) {
    sync();
    timings[name] = timings.value(name, 0.0) + t.ms();
    t.reset();
  };
  const std::string what = job.value("what", std::string("score")), model = job.at("model").get<std::string>(), mert = job.value("mert", std::string());
  if (what != "score" && what != "codes") FAIL("unknown \"what\" %s", what.c_str());
  const StagePrec prec = parse_stage(json{{"x", job.value("precision", json::object())}}, "x", kAutoDefault);
  const int64_t n = job.at("samples").get<int64_t>(), at = job.value("offset", (int64_t)0);
  std::vector<float> pcm;
  {
    const std::string path = job.at("input").get<std::string>();
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f || at < 0 || n < 1 || (int64_t)f.tellg() < (at + n) * 4) FAIL("%s does not hold %lld samples from %lld on", path.c_str(), (long long)n, (long long)at);
    pcm.resize((size_t)n);
    f.seekg(at * 4);
    f.read((char*)pcm.data(), n * 4);
    for (float x : pcm)
      if (!std::isfinite(x)) FAIL("the recording holds what is no number");
  }
  // (weights and caches; over 300 s the convolutions' planes and the rows of a block, over windows of codes their logits)
  const size_t weights = size_t(1650) << 20, work = size_t(what == "score" ? 800 : 1300) << 20;
  json out;
  with_room(what == "score" ? "SheetSage2" : "what hears YuE2's codes", nullptr, [&] {
    out = json();
    if (what == "score") {
      if (!song_.sheet.serves(model, mert, prec)) {
        song_.sheet.unload();
        make_room(weights + work, "song_sheet");
        song_.sheet.load(model, mert, prec, work);
      }
      lap("load_ms");
      ev({{"event", "stage"}, {"stage", "hear"}});
      song_.sheet.hear(pcm.data(), n);
      lap("hear_ms");
      ev({{"event", "stage"}, {"stage", "score"}});
      const std::vector<int> prefix = job.at("prefix").get<std::vector<int>>();
      const double stop = job.value("stop", 300.0);
      int k = 0;
      const std::vector<int> r = song_.sheet.write(prefix, stop, job.value("max_length", (int)SheetSage::kContext), [&](int token) {
        k++;
        // (how far the recording is written down: the last time stamp)
        if (token >= SheetSage::Time && token < SheetSage::Meter) ev({{"event", "step"}, {"stage", "score"}, {"step", token - SheetSage::Time}, {"total", std::max(1, (int)(stop * 100))}});
        return !cancel;
      });
      timings["tokens"] = k;
      lap("write_ms");
      if (!r.empty()) out = {{"tokens", r}};
    } else {
      if (!song_.ears.serves(model, mert, prec)) {
        song_.ears.unload();
        make_room(weights + work, "song_ears");
        song_.ears.load(model, mert, prec, work);
      }
      lap("load_ms");
      ev({{"event", "stage"}, {"stage", "hear"}});
      const std::vector<int> r = song_.ears.run(pcm.data(), n, [&] { return !cancel; });
      lap("hear_ms");
      if (!r.empty()) out = {{"codes", r}};
    }
  });
  if (cancel || out.is_null()) return ev({{"event", "cancelled"}});
  timings["total_ms"] = total.ms();
  out["event"] = "done";
  out["timings"] = timings;
  ev(out);
}

}  // namespace korat
