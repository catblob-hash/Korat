// Fish Audio Drama 3 under the command "speech" (engine_speech.cpp): speeches side by side, each of takes one behind the other; prompts come from the backend piece by piece.
// Job: {"cmd": "speech", "model": path (its config.json beside it), "codec": path (codec.pth), "precision": {"speech": {w, a}, "experts": {w, a}},
//       "with": path (llama.cpp's pair: the mmproj file, whose audio decoder this is; "codec" may be the same one),
//       "recordings": [{"path": raw fp32 mono at 44.1 kHz} | {"codes": [10 a frame ..]}],
//       "speeches": [{"seed", "takes": [{"prompt": [PART ..], "frames": at most so many, "lines": sounds with a mark between two (none: 0)}],
//                     "sound": [{"take": k} | {"recording": k}, both with "from", "to"] (none: all takes, one behind the other)}],
//         PART: {"tokens": [..]} | {"recording": k, "from", "to"} | {"take": k, "from", "to"} (frames; an earlier take of this speech); "keep": true: other prompts begin like this up to here
//       "loras": [{"path", "strength"}] (added as the weights load: models/speech_lora.h),
//       "temperature", "top_p", "top_k", "code_top_k", "epsilon", "sampling": "omni" | "fish" | "reference" | "reference_ras",
//       "side": speeches at once, "stream": frames, "return_codes": bool, "output": path}
//      -> raw fp32 samples of all speeches, one after the other; done {"samples": [of each], "lines": [[samples in front of each mark] ..], "cut": [takes that came to their last frame without
//      an end ..], "codes": [[..] ..], "sample_rate": 44100}.
//      With "stream" (one speech) the file grows while it is spoken: {"event": "sound", "samples": so far, "sample_rate"}, the first time after so many frames, then in growing pieces up to 24; the samples
//      are those of the whole sound, bit for bit. Without "speeches": {"codes": [of each recording]}
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <list>
#include "llm/drama.h"
#include "models/fish_codec.h"
#include "models/speech_lora.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

using Codes = std::shared_ptr<const std::vector<int>>;

struct FishModel {
  llm::Model m;
  FishCodec codec;
  std::string key, codec_key;
  std::list<std::pair<std::string, Codes>> voices;  // recordings heard, the last used in front
  bool on = false;
  size_t bytes = 0;
};

namespace {
constexpr int kB = FishCodec::kBooks, kPlaces = 4, kLongest = 10240;
constexpr int64_t kRows = 24576;                     // of K / V for all sequences together
constexpr size_t kReserve = 2048ull << 20;           // for the passes' planes and the codec's, or its encoder

std::vector<float> samples_of(const std::string& file) {
  std::ifstream f(std::filesystem::u8path(file), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read the recording %s", file.c_str());
  std::vector<float> x((size_t)f.tellg() / 4);
  f.seekg(0);
  f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
  if (x.size() < 4410) FAIL("the recording %s has %zu samples only", file.c_str(), x.size());
  return x;
}
void whole_file(const SafeTensors& st) {
  for (auto& kv : st.all()) {
    const size_t end = st.file_end(kv.second), has = st.file(kv.second).size;
    if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", st.path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
  }
}
}  // namespace

bool Engine::is_fish(const std::string& path) { return llm::is_drama(path); }
bool Engine::fish_loaded() const { return fish_ && fish_->on; }
std::string Engine::fish_path() const { return fish_loaded() ? fish_->key.substr(0, fish_->key.find('|')) : ""; }

void Engine::unload_fish() {
  if (!fish_) return;
  const auto heard = std::move(fish_->voices);
  fish_ = std::make_shared<FishModel>();
  fish_->voices = heard;
}

void Engine::register_fish() {
  fish_ = std::make_shared<FishModel>();
  using M = datapath::VramGov::Model;
  vram_.add(M{"speech", "Drama 3", [this] { return fish_->on || fish_->codec.loaded() || fish_->codec.hears(); }, [this] { return fish_->bytes + fish_->codec.bytes(); }, nullptr, false, nullptr,
              [this] { unload_fish(); }});
}

void Engine::speech_fish(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  std::string path = job.at("model").get<std::string>();
  if (const size_t n = path.rfind("model.safetensors.index.json"); n != std::string::npos && n > 0) path.resize(n - 1);  // (a model in several files: its folder)
  const std::string codec = job.at("codec").get<std::string>(), out = job.value("output", "");
  const json P = job.value("precision", json::object());
  const StagePrec prec = parse_stage(P, "speech", kAutoDefault), experts = parse_stage(P, "experts", prec);
  const sched::FreeRounding free_rounds(prec.free);
  llm::DrawWay way;
  way.temperature = job.value("temperature", 1.f);
  way.top_p = job.value("top_p", 0.9f);
  way.top_k = job.value("top_k", 0);
  way.epsilon = job.value("epsilon", 0.f);
  {
    const std::string s = job.value("sampling", "omni");
    using W = llm::DrawWay;
    if (s == "omni") way.kind = W::Omni;
    else if (s == "fish") way.kind = W::Fish;
    else if (s == "reference") way.kind = W::Reference;
    else if (s == "reference_ras") way.kind = W::ReferenceRas;
    else FAIL("\"sampling\": omni, fish, reference or reference_ras, not %s", s.c_str());
  }
  way.code_top_k = job.value("code_top_k", way.any() ? 0 : 30);  // (reference sampling knows no cap of the other codes but top_k)
  if (!(way.temperature >= 0.f) || !(way.top_p > 0.f) || way.top_p > 1.f || way.top_k < 0 || way.code_top_k < 0 || !(way.epsilon >= 0.f) || way.epsilon >= 1.f)
    FAIL("temperature is not below 0, top_p above 0 and not above 1, top_k not below 0, epsilon at least 0 and below 1");
  const int stream = job.value("stream", 0), side = job.value("side", kPlaces);
  const json recs = job.value("recordings", json::array()), speeches = job.value("speeches", json::array());
  if (recs.empty() && speeches.empty()) FAIL("nothing to say");
  if (stream > 0 && speeches.size() != 1) FAIL("\"stream\" goes with one speech");
  if (!speeches.empty() && out.empty()) FAIL("\"output\" is missing");

  Exclusive ex(*this);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  // ---- the recordings as codes; the encoder stays only as long as it is needed
  Timer t;
  FishModel& F = *fish_;
  std::vector<Codes> heard;
  for (const json& r : recs) {
    if (r.contains("codes")) {
      auto c = std::make_shared<std::vector<int>>(r["codes"].get<std::vector<int>>());
      if (c->empty() || c->size() % kB) FAIL("a recording's codes are %d a frame", kB);
      for (size_t i = 0; i < c->size(); i++)
        if ((*c)[i] < 0 || (*c)[i] >= 4096) FAIL("audio code %d", (*c)[i]);
      heard.push_back(c);
      continue;
    }
    const std::vector<float> x = samples_of(r.at("path").get<std::string>());
    const std::string key = codec + "|" + hex(fnv(x.data(), x.size() * 4));
    auto it = std::find_if(F.voices.begin(), F.voices.end(), [&](auto& v) { return v.first == key; });
    if (it == F.voices.end()) {
      ev({{"event", "stage"}, {"stage", "voice"}});
      // (the encoder's weights; five planes of 64 channels of a piece at the full rate; those behind the convolutions, 86 values a second, for the whole sound)
      const size_t work = (512ull << 20) + x.size() / 512 * 1024 * 4 * 8;
      if (!F.codec.hears()) {
        SafeTensors st(codec);
        whole_file(st);  // (as the file has it: under other names some are worked out)
        const std::string pre = FishCodec::prefix(st);
        make_room((900ull << 20) + work, "speech");
        F.codec.load_encoder(st, pre);
      } else if (device_free_mem() < work) {
        make_room(work, "speech");
      }
      std::vector<int> c;
      with_room("the voice encoder", nullptr, [&] { int T; c = F.codec.encode(x, T); });
      F.voices.emplace_front(key, std::make_shared<const std::vector<int>>(std::move(c)));
      if (F.voices.size() > 64) F.voices.pop_back();
      it = F.voices.begin();
    } else {
      F.voices.splice(F.voices.begin(), F.voices, it);
    }
    heard.push_back(it->second);
    if (cancel) { F.codec.unload_encoder(); ev({{"event", "cancelled"}}); return; }
  }
  if (F.codec.hears()) {
    F.codec.unload_encoder();
    device_trim();
  }
  if (!recs.empty()) timings["voice_ms"] = t.ms();
  if (speeches.empty()) {
    json all = json::array();
    for (auto& c : heard) all.push_back(*c);
    timings["total_ms"] = total.ms();
    ev({{"event", "done"}, {"codes", all}, {"samples", json::array()}, {"sample_rate", FishCodec::kRate}, {"timings", timings}});
    return;
  }
  // ---- the speeches
  auto frames_of = [&](const json& p, llm::Part& a) {
    a.from = p.value("from", 0);
    a.to = p.value("to", -1);
    if (p.contains("recording")) {
      const int k = p["recording"].get<int>();
      if (k < 0 || k >= (int)heard.size()) FAIL("recording %d of %zu", k, heard.size());
      a.codes = heard[k];
      const int T = (int)a.codes->size() / kB;
      if (a.to < 0 || a.to > T) a.to = T;
      if (a.from < 0 || a.from > a.to) FAIL("frames %d to %d of a recording of %d", a.from, a.to, T);
    } else {
      a.take = p.at("take").get<int>();
    }
  };
  std::vector<llm::Speech> q;
  std::vector<std::vector<llm::Part>> sound;
  for (const json& s : speeches) {
    llm::Speech sp;
    sp.way = way;
    sp.seed = s.value("seed", (uint64_t)0);
    for (const json& k : s.at("takes")) {
      llm::Take tk;
      tk.most = k.value("frames", 2048);
      tk.lines = k.value("lines", 0);
      if (tk.most < 1 || tk.most >= kLongest) FAIL("a take of up to %d frames", tk.most);
      for (const json& p : k.at("prompt")) {
        llm::Part a;
        if (p.contains("tokens")) a.tokens = p["tokens"].get<std::vector<int>>();
        else frames_of(p, a);
        a.keep = p.value("keep", false);
        tk.prompt.push_back(std::move(a));
      }
      sp.takes.push_back(std::move(tk));
    }
    if (sp.takes.empty()) FAIL("a speech without a take");
    std::vector<llm::Part> w;
    for (const json& p : s.value("sound", json::array())) w.emplace_back(), frames_of(p, w.back());
    if (!w.empty() && stream > 0) FAIL("\"stream\" goes with the takes alone, not with \"sound\"");
    if (w.empty())
      for (size_t k = 0; k < sp.takes.size(); k++) w.emplace_back().take = (int)k;
    for (const llm::Part& a : w)
      if (!a.codes && (a.take < 0 || a.take >= (int)sp.takes.size())) FAIL("\"sound\" asks for take %d of %zu", a.take, sp.takes.size());
    q.push_back(std::move(sp));
    sound.push_back(std::move(w));
  }
  t.reset();
  std::vector<LoraSpec> loras;
  for (auto& j : job.value("loras", json::array())) loras.push_back({j.at("path").get<std::string>(), j.value("strength", 1.f)});
  loras = active_loras(loras);
  const json half = job.value("with", json());
  const std::string key = path + "|" + (half.is_string() ? half.get<std::string>() : "") + "|" + stage_key(prec) + "|" + stage_key(experts) + speech_lora_key(loras);
  if (F.key != key || F.codec_key != codec || !F.on) {
    ev({{"event", "stage"}, {"stage", "load_speech"}});
    unload_fish();
    device_trim();
    FishModel& N = *fish_;
    SafeTensors cs(codec);
    whole_file(cs);
    const std::string pre = FishCodec::prefix(cs);
    // the dense weights and the states stay in VRAM; experts take what is left, so everything else goes
    size_t have = 0, all = 0;
    (void)hipMemGetInfo(&have, &all);
    make_room(all > (2048ull << 20) ? all - (2048ull << 20) : all, "speech");
    try {
      N.codec.load_decoder(cs, pre);
      llm::LoadOpts o;
      o.dense = o.head = prec;
      o.experts = experts;
      if (!prec.w) o.dense.file = o.head.file = true;
      if (!experts.w) o.experts.file = true;
      if (half.is_string()) o.with = half.get<std::string>();
      else if (cs.has("a.gen.code.embd.weight")) o.with = codec;  // (llama.cpp's pair: the audio decoder lies beside the codec)
      o.merged = loras;
      o.max_seqs = kPlaces;
      o.max_ctx = kLongest;
      o.kv_tokens = kRows;
      o.vram_reserve = kReserve;
      const size_t before = device_free_mem();
      N.m.load(path, "", o);
      if (!N.m.cfg().frames.on) FAIL("%s is not Drama 3", path.c_str());
      const size_t now = device_free_mem();
      N.bytes = before > now ? before - now : 0;
    } catch (...) {
      unload_fish();
      device_trim();
      throw;
    }
    N.key = key;
    N.codec_key = codec;
    N.on = true;
  } else if (device_free_mem() < (1024ull << 20)) {
    make_room(1024ull << 20, "speech");
  }
  FishModel& M = *fish_;
  for (const llm::Speech& s : q)
    for (const llm::Take& k : s.takes)
      if (k.lines > 1 && M.m.cfg().frames.line < 0) FAIL("%s cannot tell where a line ends: this kind of file leaves the mark between lines out", path.c_str());
  timings["load_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "speech"}});
  t.reset();

  const std::string tmp = stream > 0 ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  size_t said = 0;
  auto write = [&](const std::vector<float>& x) {
    f.write((const char*)x.data(), (std::streamsize)(x.size() * 4));
    if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
    said += x.size();
  };
  auto stopped = [&] {
    f.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
  };
  // ---- a stream: its frames so far, of all takes
  std::vector<int> run;
  int spoken = 0, piece = stream;
  double decode_ms = 0;
  auto stream_to = [&](int T) {
    if (T <= spoken) return;
    Timer d;
    with_room("the codec", nullptr, [&] { write(M.codec.frames(run.data(), T, spoken, T)); });
    f.flush();
    spoken = T;
    decode_ms += d.ms();
    ev({{"event", "sound"}, {"samples", said}, {"sample_rate", FishCodec::kRate}});
  };
  Timer beat;
  int frames = 0;
  llm::Speaker sp(M.m);
  const auto got = sp.run(q, side, [&](int, int, const int* c) {
    if (c) {
      frames++;
      if (stream > 0) {
        run.insert(run.end(), c, c + kB);
        const int T = (int)run.size() / kB;
        if (T - spoken >= piece) {
          stream_to(T);
          piece = std::min(std::max(stream, 24), piece * 2);
        }
      }
    }
    if (beat.ms() > 200) {
      ev({{"event", "step"}, {"step", frames}, {"total", 0}, {"ms", beat.ms()}});
      beat.reset();
    }
    return !cancel;
  });
  if (cancel) return stopped();
  timings["sample_ms"] = t.ms() - decode_ms;
  timings["frames"] = frames;
  timings["passes"] = sp.stats.passes;
  timings["prompt_rows"] = sp.stats.rows;
  timings["kept_rows"] = sp.stats.kept;
  timings["prompt_ms"] = sp.stats.prompt_ms;
  timings["frames_ms"] = sp.stats.frames_ms;
  t.reset();
  json samples = json::array(), lines = json::array(), cut = json::array(), codes = json::array();
  const bool give = job.value("return_codes", false);
  for (size_t k = 0; k < q.size(); k++) {
    if (cancel) return stopped();
    json cu = json::array(), li = json::array(), co = json::array();
    for (size_t j = 0; j < got[k].size(); j++) {
      if (got[k][j].cut) cu.push_back(j);
      if (give) co.push_back(got[k][j].codes);
    }
    std::vector<int> all;
    for (const llm::Part& a : sound[k]) {
      const std::vector<int>& c = a.codes ? *a.codes : got[k][a.take].codes;
      const int T = (int)c.size() / kB, to = a.to < 0 ? T : std::min(a.to, T), from = std::min(a.from, to), at = (int)all.size() / kB;
      if (!a.codes)
        for (int e : got[k][a.take].ends)
          if (e >= from && e <= to) li.push_back((int64_t)(at + e - from) * FishCodec::kHop);
      all.insert(all.end(), c.begin() + (size_t)from * kB, c.begin() + (size_t)to * kB);
    }
    const int T = (int)all.size() / kB;
    if (stream > 0) stream_to(T);
    else if (T) {
      std::vector<float> x;
      with_room("the codec", nullptr, [&] { x = M.codec.decode(all); });
      write(x);
    }
    samples.push_back((int64_t)T * FishCodec::kHop);
    lines.push_back(li);
    cut.push_back(cu);
    if (give) codes.push_back(co);
  }
  f.close();
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  sync();
  timings["decode_ms"] = t.ms() + decode_ms;
  timings["total_ms"] = total.ms();
  json done = {{"event", "done"}, {"samples", samples}, {"lines", lines}, {"cut", cut}, {"sample_rate", FishCodec::kRate}, {"timings", timings}};
  if (give) done["codes"] = codes;
  ev(done);
}

}  // namespace korat
