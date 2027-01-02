// What the vision jobs (engine_vision.cpp, engine_segment.cpp) share: pictures and frames in, files out.
#pragma once
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <optional>
#include <thread>
#include "models/sam3_follow.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

// What a file is, by its tensors' names
enum class VisionKind { None, Sam3 };
VisionKind vision_kind(const std::string& path);

// The vision models: one at a time
struct VisionModels {
  Sam3 sam;
  std::vector<std::unique_ptr<Sam3Tracker>> tracks;  // a stream of its own for each phrase and for the clicks, kept for the next clip
  bool loaded() const { return sam.loaded(); }
  size_t bytes() const {
    size_t n = 0;
    if (sam.loaded()) n += sam.bytes();
    for (auto& t : tracks) n += t->bytes();
    return n;
  }
  std::string mode() const { return sam.mode_desc(); }
};

// The frames of a job's video, raw RGB8. {path, w, h, frames}: one file with all of them. With "chunk": frames that come while the job runs:
// files `path`.0, `path`.1, .. of up to that many frames each, taken away once read, and `path`.end after the last; "frames" is then what is expected. "mask": true: RGBA8, a mask of
// something in the frame behind its colours
struct Frames {
  std::ifstream f;
  std::string path;
  int W = 0, H = 0, n = 0, chunk = 0, C = 3;
  size_t bytes() const { return (size_t)W * H * C; }
  explicit Frames(const json& v) {
    path = v.at("path").get<std::string>();
    W = v.at("w").get<int>(); H = v.at("h").get<int>(); n = v.at("frames").get<int>(); chunk = v.value("chunk", 0); C = v.value("mask", false) ? 4 : 3;
    if (W < 1 || H < 1 || n < 1 || chunk < 0) FAIL("a video of %d frames of %dx%d", n, W, H);
    if (chunk) return;
    f.open(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) FAIL("cannot read video %s", path.c_str());
    if ((size_t)f.tellg() != bytes() * n) FAIL("video %s: expected %d frames of %dx%d", path.c_str(), n, W, H);
  }
  std::vector<uint8_t> at(int i) {
    if (chunk) FAIL("these frames come one after the other");
    std::vector<uint8_t> px(bytes());
    f.seekg((std::streamoff)bytes() * i);
    f.read((char*)px.data(), px.size());
    if ((size_t)f.gcount() != px.size()) FAIL("the video ends before frame %d", i);
    return px;
  }
  // the next frame; empty: there is none (or the job is cancelled)
  std::vector<uint8_t> next(const std::atomic<bool>& cancel) {
    if (!chunk) return at_ < n ? at(at_++) : std::vector<uint8_t>();
    if (pos_ >= held_.size() && !fetch(cancel)) return {};
    std::vector<uint8_t> px(held_.begin() + pos_, held_.begin() + pos_ + bytes());
    pos_ += bytes();
    at_++;
    return px;
  }

 private:
  bool fetch(const std::atomic<bool>& cancel) {
    namespace fs = std::filesystem;
    const fs::path file = fs::u8path(path + "." + std::to_string(part_)), end = fs::u8path(path + ".end");
    std::error_code ec;
    const auto t0 = std::chrono::steady_clock::now();
    while (!fs::exists(file, ec)) {
      if (cancel || (fs::exists(end, ec) && !fs::exists(file, ec))) return false;  // (the end is written last)
      if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) FAIL("the video's frames stopped coming at %d", at_);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::ifstream s(file, std::ios::binary | std::ios::ate);
    if (!s) FAIL("cannot read %s", (path + "." + std::to_string(part_)).c_str());
    held_.resize((size_t)s.tellg());
    s.seekg(0);
    s.read((char*)held_.data(), held_.size());
    if (held_.empty() || (size_t)s.gcount() != held_.size() || held_.size() % bytes()) FAIL("part %d of the video holds no whole frames of %dx%d", part_, W, H);
    s.close();
    fs::remove(file, ec);
    part_++;
    pos_ = 0;
    return true;
  }
  std::vector<uint8_t> held_;
  size_t pos_ = 0;
  int part_ = 0, at_ = 0;
};

// Runs make() ahead of what is done with its result: the next frame is read and prepared while the card works on this one
template <class T>
struct Ahead {
  std::function<std::optional<T>()> make;
  std::future<std::optional<T>> f;
  explicit Ahead(std::function<std::optional<T>()> m) : make(std::move(m)) { go(); }
  ~Ahead() { if (f.valid()) f.wait(); }
  std::optional<T> next() {
    if (!f.valid()) return std::nullopt;
    std::optional<T> r = f.get();
    if (r) go();
    return r;
  }

 private:
  void go() { f = std::async(std::launch::async, make); }
};

// (alpha dropped, as the official pipelines' convert("RGB"))
struct Rgb {
  std::vector<uint8_t> px;
  int W = 0, H = 0;
};
inline Rgb rgb_of(const json& I) {
  const RGBAImage a = load_rgba(I.at("path").get<std::string>(), I.at("w").get<int>(), I.at("h").get<int>());
  if (a.w < 1 || a.h < 1) FAIL("an empty picture");
  Rgb r;
  r.W = a.w; r.H = a.h;
  r.px.resize((size_t)a.w * a.h * 3);
  for (size_t i = 0; i < (size_t)a.w * a.h; i++)
    for (int c = 0; c < 3; c++) r.px[i * 3 + c] = a.px[i * 4 + c];
  return r;
}

// A file that is there once all of it is
struct OutFile {
  std::string path;
  std::ofstream f;
  explicit OutFile(const std::string& p) : path(p), f(std::filesystem::u8path(p + ".tmp"), std::ios::binary) {
    if (!f) FAIL("cannot write %s", p.c_str());
  }
  ~OutFile() {
    if (!f.is_open()) return;
    f.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(path + ".tmp"), ec);
  }
  void put(const void* p, size_t n) { f.write((const char*)p, (std::streamsize)n); }
  void done() {
    f.close();
    if (!f) FAIL("cannot write %s (is the disk full?)", path.c_str());
    std::filesystem::rename(std::filesystem::u8path(path + ".tmp"), std::filesystem::u8path(path));
  }
};

// Masks as runs, u32 each, row after row through the whole picture: how many 0, how many 1, how many 0, .. at: where the next ones begin, in u32
struct Runs {
  OutFile out;
  size_t at = 0;
  std::vector<uint32_t> r;
  explicit Runs(const std::string& path) : out(path) {}
  // -> {"at", "runs"}
  json mask(const std::vector<uint8_t>& m) {
    r.clear();
    uint8_t now = 0;
    size_t from = 0;
    for (size_t i = 0; i < m.size(); i++)
      if ((m[i] != 0) != (now != 0)) { r.push_back((uint32_t)(i - from)); from = i; now = !now; }
    r.push_back((uint32_t)(m.size() - from));
    return put();
  }

 private:
  json put() {
    out.put(r.data(), r.size() * 4);
    json j = {{"at", at}, {"runs", r.size()}};
    at += r.size();
    return j;
  }
};

}  // namespace korat
