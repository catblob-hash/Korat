// Kokoro-82M under the command "speech" (engine_speech.cpp): phonemes in the voice of a style table, several pieces side by side as far as its LSTMs go.
// Job: {"cmd": "speech", "model": path (.pth or .safetensors, its config.json beside it),
//       "codec": the second file of llama.cpp's GGUF pair,
//       "pieces": [{"tokens": [..] (phonemes by the model's table, nothing around them), "row": which row of the voice (the official: the phonemes of the text less 1), "speed": 1,
//                   "voice": which of "voices" (0), "seed": of the source's noise}],
//       "voices": [[{"path": .pt, .safetensors or raw fp32 (.bin): a table [rows][1][256]; "tensor": which one of a file with several; "weight": 1}, ..], ..]: each one table, or several mixed (weights over their sum),
//       "output": path, "stream": bool}
//      -> raw fp32 samples at 24 kHz of all pieces, one after the other; done {"samples": [of each piece], "frames": [[of the start, of each phoneme, of the end]] (of 600 samples),
//      "sample_rate": 24000}. With "stream" the file grows piece by piece: an event {"event": "sound", "samples": in the file so far, "piece": k, "end": true} each, the first piece made alone
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include "core/gguf.h"
#include "core/os.h"
#include "models/kokoro.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "runtime/datapath/codec/pak/pak.h"

namespace korat {

struct KokoroModels {
  Kokoro net;
  std::string path;
};

bool Engine::kokoro_loaded() const { return kokoro_ && kokoro_->net.loaded(); }
std::string Engine::kokoro_path() const { return kokoro_loaded() ? kokoro_->path : ""; }

void Engine::unload_kokoro() {
  if (!kokoro_) return;
  kokoro_->net.unload();
  kokoro_->path.clear();
}

void Engine::register_kokoro() {
  kokoro_ = std::make_shared<KokoroModels>();
  using M = datapath::VramGov::Model;
  vram_.add(M{"speech", "Kokoro", [this] { return kokoro_->net.loaded(); }, [this] { return kokoro_->net.bytes(); }, nullptr, false, nullptr, [this] { unload_kokoro(); }});
}

// a voice's table: rows of `width` values
static std::vector<float> style_table(const std::string& path, const std::string& tensor, int width) {
  std::vector<float> v;
  const auto p = std::filesystem::u8path(path);
  if (std::string file, name; gguf::inside(path, file, name)) {  // (a voice in an audio.cpp package)
    auto take = [&](const uint8_t* m, size_t size) {
      const auto [at, n] = gguf::inside(m, size, file, name);
      v.resize(n / 4);
      memcpy(v.data(), m + at, v.size() * 4);
    };
    if (const std::string real = pak::stands_for(file); real != file) {  // compressed: the files in a package lie in front of its tensors
      const auto f = pak::open(real);
      std::vector<uint8_t> head(f->h.head_bytes);
      pak::read_all(*f, 0, head.size(), head.data());
      take(head.data(), f->h.src_bytes);
    } else {
      const int fd = os::open_read(file);
      if (fd < 0) FAIL("cannot read the voice %s", path.c_str());
      const size_t size = os::size(fd);
      const uint8_t* m = os::map(fd, size);
      if (!m) FAIL("cannot map %s", file.c_str());
      take(m, size);
      os::unmap(m, size);
      os::close(fd);
    }
  } else if (p.extension() == ".bin") {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) FAIL("cannot read the voice %s", path.c_str());
    v.resize((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read((char*)v.data(), (std::streamsize)(v.size() * 4));
  } else {
    const SafeTensors st(path);
    if (tensor.empty() && st.all().size() != 1) FAIL("%s is no voice of Kokoro's: %zu tensors in it", path.c_str(), st.all().size());
    v = st.to_f32(tensor.empty() ? st.all().begin()->first : tensor);
  }
  if (v.empty() || v.size() % width) FAIL("%s is no voice of Kokoro's: %zu values, not rows of %d", path.c_str(), v.size(), width);
  return v;
}

void Engine::speech_kokoro(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const sched::FreeRounding free_rounds(rounds_free(job, "speech"));
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const std::string path = job.at("model").get<std::string>(), beside = job.value("codec", ""), out = job.at("output").get<std::string>();
  const bool stream = job.contains("stream") && (job["stream"].is_boolean() ? job["stream"].get<bool>() : job["stream"].get<double>() > 0);
  const json voices = job.at("voices"), pieces = job.at("pieces");
  if (pieces.empty()) FAIL("nothing to say");
  if (voices.empty()) FAIL("Kokoro speaks in one of its voices: none is named");

  const std::string key = beside.empty() ? path : path + "|" + beside;
  Exclusive ex(*this);
  Kokoro& net = kokoro_->net;
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t;
  // what the decoder holds for a sound of a minute; longer ones ask for room as they come
  const size_t work = (size_t)1536 << 20;
  if (kokoro_->path != key || !net.loaded()) {
    ev({{"event", "stage"}, {"stage", "load_speech"}});
    unload_kokoro();
    size_t bytes = 0;
    for (const std::string& p : {path, beside}) {
      if (p.empty()) continue;
      const SafeTensors st(p);
      for (auto& kv : st.all()) {
        bytes += kv.second.numel() * 4;
        const size_t end = st.file_end(kv.second), has = st.file(kv.second).size;
        if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", p.c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
      }
    }
    make_room(bytes + work, "speech");
    try {
      net.load(path, beside);
      kokoro_->path = key;
    } catch (...) {
      unload_kokoro();
      device_trim();
      throw;
    }
  } else if (device_free_mem() < work) {
    make_room(work, "speech");
  }
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // the voices, each mixed
  const int W = net.style();
  std::vector<std::vector<float>> tables;
  for (auto& own : voices) {
    std::vector<float> table;
    double whole = 0;
    for (auto& v : own) whole += v.value("weight", 1.0);
    if (!(whole > 0)) FAIL("the weights of the voices add up to %g", whole);
    for (auto& v : own) {
      const std::vector<float> x = style_table(v.at("path").get<std::string>(), v.value("tensor", ""), W);
      if (table.empty()) table.assign(x.size(), 0.f);
      if (table.size() != x.size()) FAIL("%s has %zu rows, the voice before it %zu", v.at("path").get<std::string>().c_str(), x.size() / W, table.size() / W);
      const float w = (float)(v.value("weight", 1.0) / whole);
      for (size_t i = 0; i < x.size(); i++) table[i] += own.size() == 1 ? x[i] : w * x[i];
    }
    tables.push_back(std::move(table));
  }
  std::vector<Kokoro::Request> q;
  for (auto& j : pieces) {
    Kokoro::Request r;
    const std::vector<int> ids = j.at("tokens").get<std::vector<int>>();
    if (ids.empty()) FAIL("a piece without phonemes");
    if ((int)ids.size() + 2 > net.longest()) FAIL("a piece of %zu phonemes: Kokoro takes up to %d at once", ids.size(), net.longest() - 2);
    r.ids.push_back(0);
    r.ids.insert(r.ids.end(), ids.begin(), ids.end());
    r.ids.push_back(0);
    const size_t who = j.value("voice", (size_t)0);
    if (who >= tables.size()) FAIL("a piece in voice %zu of %zu", who, tables.size());
    const std::vector<float>& table = tables[who];
    const int rows = (int)(table.size() / W);
    const int row = std::min(std::max(j.value("row", (int)ids.size() - 1), 0), rows - 1);
    r.style.assign(table.begin() + (size_t)row * W, table.begin() + (size_t)(row + 1) * W);
    r.speed = j.value("speed", 1.f);
    if (!(r.speed >= 0.1f && r.speed <= 10.f)) FAIL("a speed of %g: between 0.1 and 10", r.speed);
    r.seed = j.value("seed", (uint64_t)q.size());
    q.push_back(std::move(r));
  }
  ev({{"event", "stage"}, {"stage", "speech"}});

  const std::string tmp = stream ? out : out + ".tmp";
  std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary);
  size_t said = 0, done = 0;
  json samples = json::array(), frames = json::array();
  bool stop = false;
  // the LSTMs of so many pieces run side by side, their sounds are made one after the other
  while (done < q.size() && !stop) {
    const size_t n = stream && !done ? 1 : std::min<size_t>(16, q.size() - done);
    const std::vector<Kokoro::Request> some(q.begin() + done, q.begin() + done + n);
    const size_t before = done;
    with_room("Kokoro", nullptr, [&] {
      net.speak(some, [&](int k, Kokoro::Speech& s) {
        if (before + k < done) return !cancel.load();  // (again, after room was made: that one is written)
        f.write((const char*)s.samples.data(), (std::streamsize)(s.samples.size() * 4));
        if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
        said += s.samples.size();
        samples.push_back(s.samples.size());
        frames.push_back(s.frames);
        if (!done) timings["first_ms"] = t.ms();
        done++;
        if (stream) { f.flush(); ev({{"event", "sound"}, {"samples", said}, {"sample_rate", Kokoro::kRate}, {"piece", samples.size() - 1}, {"end", true}}); }
        ev({{"event", "step"}, {"step", done}, {"total", q.size()}, {"ms", t.ms()}});
        stop = cancel;
        return !stop;
      });
    });
  }
  f.close();
  if (stop && done < q.size()) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(tmp), ec);
    ev({{"event", "cancelled"}});
    return;
  }
  if (!f) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (tmp != out) std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(out));
  timings["sample_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  timings["mode"] = "fp32";
  device_trim();
  ev({{"event", "done"}, {"samples", samples}, {"frames", frames}, {"sample_rate", Kokoro::kRate}, {"timings", timings}});
}

}  // namespace korat
