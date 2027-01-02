// The codes a recording would have been sung from: YuE2's makers did not publish what turns sound into codes, Mothersuperior and others trained heads for it on MERT-v2-FullSong
// (yue2-mothersuperior-realaudio-tokenizer-v4 and its successors, one structure): the state behind one block of MERT over pieces of 30 seconds, brought to 25 frames a second and
// normed a channel over the whole song, then a small transformer over windows of 512 frames, half overlapping, the middle of each kept.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/mert2.h"

namespace korat {

class Yue2Ears {
 public:
  static constexpr int kWindow = 512, kDim = 512, kCodes = 32768, kState = 21;  // (behind block 20, counted from 0)
  static bool is(const SafeTensors& st);
  // mert: MERT-v2-FullSong's own file (a merged SheetSage2's attention is another)
  void load(const std::string& path, const std::string& mert, const StagePrec& prec, size_t reserve);
  bool serves(const std::string& path, const std::string& mert, const StagePrec& prec) const { return (vit_.layers() > 0) && path == path_ && mert == parent_ && prec == asked_; }
  void unload();
  bool loaded() const { return (vit_.layers() > 0); }
  size_t bytes() const { return mert_.bytes() + vit_.bytes() + head_.bytes(); }
  // 24 kHz mono, at least a second -> a code a frame, 25 a second. go: false ends it (the result is empty then)
  std::vector<int> run(const float* pcm, int64_t n, const std::function<bool()>& go = {});
  // the two halves (tests): rows [T][1024] as the head reads them; their codes
  std::vector<float> features(const float* pcm, int64_t n, const std::function<bool()>& go = {});
  std::vector<int> codes(const std::vector<float>& rows, const std::function<bool()>& go = {});
  Mert2& mert() { return mert_; }

 private:
  std::string path_, parent_;
  StagePrec prec_, asked_;
  Mert2 mert_;
  Vit vit_;
  VitNorm norm_;
  Linear in_, head_;
  std::vector<float> pos_;
};

}  // namespace korat
