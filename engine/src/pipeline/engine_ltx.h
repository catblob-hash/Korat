// LTX-2 / 2.3 / 2.5: the parts of a job, held by the engine
#pragma once
#include <string>
#include <vector>
#include "llm/gemma_encoder.h"
#include "models/ltx_audio.h"
#include "models/ltx_audio_enc.h"
#include "models/ltx_diffvae.h"
#include "models/ltx_dit.h"
#include "models/ltx_text.h"
#include "models/ltx_upsampler.h"
#include "models/ltx_vae.h"

namespace korat {

// What the text encoder and its connectors make of a prompt: L rows for each stream, all of them attended to (2.3 / 2.5: 4096 and 2048 wide,
// 1024 rows, registers behind the prompt; 2.0: 3840 both)
struct LtxRows {
  std::string key;
  int L = 0;
  std::vector<float> video, audio;  // [L][width]
};
struct LtxModels {
  LtxDiT dit;
  LtxVideoVAE vae;
  LtxDiffVAE pix;
  LtxUpsampler up;
  LtxAudio audio;
  LtxAudioEncoder ears;
  llm::GemmaEncoder te;      // the text encoder (path and precision: te_key), and what follows it
  std::string te_key;
  LtxConnectors text;
  void unload_decoders() { vae.unload(); pix.unload(); up.unload(); audio.unload(); ears.unload(); }
};

}  // namespace korat
