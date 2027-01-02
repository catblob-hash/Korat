// OmniVoice (k2-fsa): text, and maybe a voice as audio codes, to speech by masked diffusion over codes.
//   LM      a Qwen3 stack without a causal mask (rotate-half RoPE, RMS norms on q and k), over rows of text tokens and rows of audio frames, a
//           frame being 8 codes of 1024 and a mask code, its row the sum of their 8 embeddings; one head of 8 x 1025 values
//   sampler every step runs the text with the frames and the frames alone, guides one by the other, takes the best code of each masked
//           cell, and keeps the k surest ones (a schedule), a penalty on the later codebooks and Gumbel noise in the ranking
//   codec   the decoder of the Higgs audio tokenizer v2: codebooks, a linear, a DAC decoder; 25 frames a second -> 24 kHz
// Names: llm.*, audio_embeddings, audio_heads (model.safetensors) and quantizer.*, fc2, acoustic_decoder.* (audio_tokenizer/).
// The noise is torch's CPU generator's, so a seed gives what the official code gives on the CPU, as far as the logits agree.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "models/codec1d.h"
#include "models/host_rows.h"
#include "models/layers.h"
#include "models/speech_lora.h"
#include "pipeline/torch_rng.h"

namespace korat {

// Decoder half of transformers' HiggsAudioV2TokenizerModel
class HiggsAudioDecoder {
 public:
  static bool is_higgs(const SafeTensors& st);
  void load(const std::string& path);
  void unload() { *this = HiggsAudioDecoder(); }
  bool loaded() const { return dac_.loaded(); }
  int books() const { return rvq_.Q; }
  int hop() const { return dac_.hop(); }
  size_t bytes() const { return bytes_; }
  std::vector<float> decode(const std::vector<int>& codes, int T) const;  // [T][books] -> T hop samples

 private:
  RvqTable rvq_;
  DacDecoder dac_;
  size_t bytes_ = 0;
};

struct OmniVoiceParams {  // OmniVoiceGenerationConfig
  int steps = 32;
  float guidance = 2.f, t_shift = 0.1f, layer_penalty = 5.f, position_temperature = 5.f, class_temperature = 0.f;
};

class OmniVoice {
 public:
  static bool is_omnivoice(const SafeTensors& st);
  // path: the model's folder or its model.safetensors; the codec beside it (audio_tokenizer/) or at `codec`
  void load(const std::string& path, const WConv& conv, size_t budget = SIZE_MAX, const std::string& codec = "", const std::vector<LoraSpec>& loras = {});
  void unload();
  bool loaded() const { return loaded_; }
  void set_precision(const StagePrec& p) { p_ = p; }
  int books() const { return Q_; }
  int vocab() const { return V_; }  // of a codebook, the mask code (the last) included
  size_t bytes() const { return bytes_ + codec_.bytes(); }
  datapath::WeightStream& weights() { return stack_.ws(); }
  std::string mode_desc() const;
  HiggsAudioDecoder& codec() { return codec_; }

  struct Request {
    std::vector<int> text;  // style and text tokens, as _prepare_inference_inputs joins them
    std::vector<int> ref;   // codes of the voice [frames][books] (may be empty)
    int T = 0;              // frames to make
  };
  // codes [T][books]. on_step(step, codes) after every one; false stops
  std::vector<int> generate(const Request& r, const OmniVoiceParams& p, TorchCpuGen& gen,
                            const std::function<bool(int, const std::vector<int>&)>& on_step = {});
  // logits of the last r.T rows for given codes [T][books] (checks): with the text, and alone; [T][books][vocab] each
  void logits(const Request& r, const std::vector<int>& codes, std::vector<float>& cond, std::vector<float>& uncond);
  static std::vector<int> schedule(int cells, const OmniVoiceParams& p);  // cells fixed at each step
  // checks of the sampler: called instead of the network with the step, logits [T][books][vocab] with the text, then alone
  std::function<void(int, float*, float*)> stand_in;

 private:
  struct Layer {
    Linear qkv, o, gate_up, down;
    DBuf n1, n2, qn, kn;
  };
  struct Pass {  // rows of one request: [text | ref | T] padded to S, then [T] alone (guided)
    int P = 0, R = 0, T = 0, C = 0, S = 0, M = 0;  // C = P + R + T
    bool guided = true;
    DBuf text, row, cs;
    std::vector<int> codes;                        // [M][books], -1 for none
  };
  Pass prepare(const Request& r, bool guided);
  void forward(Pass& s, DBuf& logits);             // rows [C - T, C) and then S + [0, T): from logits row 0 and S - (C - T)

  WConv conv_{WT::BF16};
  StagePrec p_;
  std::shared_ptr<const SafeTensors> st_;
  HostTable emb_;
  std::vector<Layer> layers_;
  DBuf audio_emb_, norm_;
  Linear heads_;
  datapath::UnitStack stack_{"OmniVoice"};
  HiggsAudioDecoder codec_;
  int D_ = 0, H_ = 0, HK_ = 0, F_ = 0, Q_ = 0, V_ = 0;
  float theta_ = 1e6f, eps_ = 1e-6f;
  size_t bytes_ = 0;
  bool loaded_ = false;
};

}  // namespace korat
