// A recording without its noise, for a voice that is to be followed: ZipEnhancer (models/zipenhancer.h).
// Job: {"cmd": "denoise", "model": path, "input": raw fp32 mono at 16 kHz, "output": path} -> as many samples; done {"samples", "sample_rate": 16000}
#include <algorithm>
#include <filesystem>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

void Engine::denoise(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(std::move(j)); };
  const std::string path = job.at("model").get<std::string>(), in = job.at("input").get<std::string>(), out = job.at("output").get<std::string>();
  std::ifstream f(std::filesystem::u8path(in), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read %s", in.c_str());
  std::vector<float> x((size_t)f.tellg() / 4);
  f.seekg(0);
  f.read((char*)x.data(), (std::streamsize)(x.size() * 4));
  Timer total;
  Exclusive ex(*this);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  // (the weights of the attention along the times: four heads of 101 frequencies, a row for each of a stretch's 160 a second; and the planes around them)
  const size_t T = std::max<size_t>(std::min<size_t>(x.size(), 6 * ZipEnhancer::kRate), 2 * ZipEnhancer::kRate) / 100 + 1, work = 4 * 101 * T * T * 4 + T * 201 * 64 * 4 * 12 + (64ull << 20);
  if (cleaner_key_ != path) {
    cleaner_.unload();
    cleaner_key_.clear();
    make_room(work + (32ull << 20), "voice");
    cleaner_.load(path);
    cleaner_key_ = path;
  } else if (device_free_mem() < work) {
    make_room(work, "voice");
  }
  ev({{"event", "stage"}, {"stage", "denoise"}});
  std::vector<float> y = cleaner_.clean(std::move(x), [&](int, int) { return !cancel; });
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  std::ofstream o(std::filesystem::u8path(out), std::ios::binary);
  o.write((const char*)y.data(), (std::streamsize)(y.size() * 4));
  o.close();
  if (!o) FAIL("cannot write %s (is the disk full?)", out.c_str());
  device_trim();
  ev({{"event", "done"}, {"samples", y.size()}, {"sample_rate", ZipEnhancer::kRate}, {"timings", {{"total_ms", total.ms()}}}});
}

}  // namespace korat
