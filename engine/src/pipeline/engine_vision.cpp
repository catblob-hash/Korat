// The vision models as one command: what is where (SAM 3), engine_segment.cpp. A job runs alone; its model
// is loaded by the first job that names it and stays until something needs the room.
// Job: {"cmd": "vision", "task": "segment", "model": path, "precision": {"vision": {w, a}}}, and what those files say
#include "pipeline/vision_io.h"

namespace korat {

// A file cut short (a download that stopped) says so by name, before anything is loaded
static void whole(const SafeTensors& s) {
  for (auto& kv : s.all()) {
    const size_t end = s.file_end(kv.second);
    const size_t has = s.file(kv.second).size;
    if (has < end) FAIL("%s is incomplete: it has %.1f MB, %s ends at %.1f MB", s.path().c_str(), has / 1e6, kv.first.c_str(), end / 1e6);
  }
}

VisionKind vision_kind(const std::string& path) {
  SafeTensors st(path);
  whole(st);
  return sam3::format_of(st).kind != sam3::Format::None ? VisionKind::Sam3 : VisionKind::None;
}

void Engine::unload_vision() {
  vision_ = std::make_shared<VisionModels>();
  vision_key_.clear();
}
bool Engine::vision_loaded() const { return vision_ && vision_->loaded(); }
size_t Engine::vision_bytes() const { return vision_ ? vision_->bytes() : 0; }

void Engine::ensure_vision(const std::string& path, const StagePrec& prec, size_t work) {
  const std::string key = path + "|" + stage_key(prec);
  if (vision_key_ == key) return make_room(work, "vision");
  unload_vision();
  const VisionKind kind = vision_kind(path);
  if (kind == VisionKind::None) FAIL("%s is no vision model this engine runs, or a part of it is missing", path.c_str());
  // what it takes on the GPU
  const WConv conv = prec.conv(WT::BF16);
  size_t bytes = 0;
  {
    const SafeTensors s(path);
    for (auto& kv : s.all()) {
      const TInfo& t = kv.second;
      bytes += t.shape.size() == 2 && t.numel() > (1 << 16) && t.dt != DT::I8 && t.dt != DT::U8 ? (size_t)t.numel() * conv.bits() / 8 : stored_gpu_bytes(s, kv.first, t);
    }
  }
  make_room(bytes + work, "vision");
  try {
    vision_->sam.load(path, prec, work);
  } catch (...) {
    unload_vision();  // (half a model is none)
    device_trim();
    throw;
  }
  vision_key_ = key;
}

void Engine::vision(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string task = job.value("task", "");
  if (task == "segment") return vision_segment(job, emit, cancel);
  FAIL("unknown vision task %s", task.c_str());
}

}  // namespace korat
