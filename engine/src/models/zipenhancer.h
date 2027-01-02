// ZipEnhancer (Alibaba, ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base, Apache-2.0): takes the noise out of a recording at 16 kHz. What VoxCPM's package runs over a
// reference before it follows it ("denoise"). Its spectrum (windows of 25 ms every 6.25 ms) as magnitude^0.3 and phase goes through a dense encoder of 64 channels, four Zipformer
// blocks that look along the frequencies and along the times, and two decoders, one for each. fp32; what is no product of matrices: arch/denoise.h.
#pragma once
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/safetensors.h"
#include "runtime/runtime.h"

namespace korat {

class ZipEnhancer {
 public:
  static constexpr int kRate = 16000;
  static bool is_zipenhancer(const SafeTensors& st);
  void load(const std::string& path);
  void unload();
  bool loaded() const { return C_ > 0; }
  size_t bytes() const { return bytes_; }


  // 1.5 are kept. As many samples as came in
  std::vector<float> clean(std::vector<float> x, const std::function<bool(int done, int all)>& on = nullptr);
  // One pass over a stretch as it is
  std::vector<float> pass(const std::vector<float>& x);

  std::function<void(const char* name, const std::vector<float>& v)> tap;

 private:
  const float* w(const std::string& name) const;
  void dense(const std::string& p, DBuf& map, int T, int F);
  void layer(const std::string& p, DBuf& x, int T, int F, bool over_t);
  void block(const std::string& p, DBuf& x, int T, int F);
  void norm(const std::string& p, float* x, int T, int F, int64_t lt, int64_t lf, bool border);

  std::string pre_;
  std::unordered_map<std::string, DBuf> t_;
  std::unordered_map<std::string, float> scale_;  // e^log_scale of the norms
  std::unordered_map<std::string, std::vector<float>> pool_;
  std::vector<std::pair<int, int>> down_;  // of the four blocks: over the times, over the frequencies
  int C_ = 0, H_ = 4, dq_ = 0, dp_ = 0, dv_ = 0, pos_ = 0, K_ = 0;
  size_t bytes_ = 0;
};

}  // namespace korat
