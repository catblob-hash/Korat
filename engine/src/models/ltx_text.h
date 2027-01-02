// LTX-2 / 2.3 / 2.5: from the text encoder's hidden states to the rows the DiT attends to. A projection of all states of a token (Gemma's 49 x 3840
// columns) for each stream, then a connector for each: a small transformer over 1024 rows, the prompt's tokens first, learnt registers behind them,
// RMSNorms without weights, one q / k norm over all heads, a rotation by the row's place, (2.3 on) a gate a head, a GELU feed-forward.
//   2.0: one projection for both streams, states normed over the prompt; connectors of 2 blocks, 30 heads of 128
//   2.3, 2.5: a projection a stream, states normed by token; connectors of 8 blocks, 32 heads of 128 (picture) and 64 (sound), gates
// 6.4 GB of bf16 that run once a prompt: every part is streamed through two slots, nothing stays on the card.
// Names: Lightricks' files (text_embedding_projection.*, video_embeddings_connector.* under model.diffusion_model.) and diffusers' connectors folder.
// The two halves may lie in different files: 2.5 ships the projection with the text encoder and the connectors with the DiT.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "models/layers.h"
#include "runtime/datapath/stack.h"

namespace korat {

class LtxConnectors {
 public:
  static constexpr int kRows = 1024;  // what the DiT sees, whatever the prompt's length
  static bool has_projection(const SafeTensors& st);
  static bool has_connectors(const SafeTensors& st);

  // opens the files; their weights come with the first run()
  void load(const std::string& projection, const std::string& connectors);
  void unload();
  bool loaded() const { return loaded_; }
  bool serves(const std::string& projection, const std::string& connectors) const { return loaded_ && projection == proj_path_ && connectors == conn_path_; }
  int inputs() const { return K_; }         // columns a token: states x hidden width
  int width(bool audio) const { return s_[audio].W; }
  size_t bytes() const { return proj_.slot_bytes() + conn_.slot_bytes(); }
  datapath::WeightStream& weights() { return conn_.ws(); }
  datapath::WeightStream& projection() { return proj_.ws(); }
  void release_slots();                     // no VRAM kept
  // what a prompt of n tokens takes: its states' rows, held while the encoder runs, and what run() takes besides
  size_t rows_bytes(int n) const { return (size_t)n * K_ * 2; }
  size_t work_bytes() const;

  // A prompt of n tokens (1 .. kRows): begin, every hidden state as the encoder makes it (state l of `states`, [n][hidden] fp32 on the device), run -> [kRows][width]
  void begin(int n, int hidden, int states);
  void state(int l, const float* x);
  void run(std::vector<float>& video, std::vector<float>& audio);

 private:
  struct Block {
    Linear qk, v, gate, out, up, down;
    DBuf qn, kn;
  };
  struct Stream {
    int W = 0, H = 0, hd = 0;               // the connector's
    std::vector<Linear> proj;               // rows of the projection, a piece each
    std::vector<float> bias, regs;          // [W]; [registers][W]
    std::vector<Block> blocks;
    DBuf freq, ones;                        // [W / 2]; [W]
  };
  void start();
  void project(const Stream& s, int u0, std::vector<float>& x);
  void connect(const Stream& s, int u0, std::vector<float>& x, const char* what);

  bool loaded_ = false, by_token_ = false;  // by_token: 2.3 on
  int K_ = 0;
  std::string proj_path_, conn_path_;
  Stream s_[2];
  datapath::UnitStack proj_{"LTX text projection"}, conn_{"LTX connectors"};
  struct Units {                            // of a stack that has not started
    std::shared_ptr<const SafeTensors> st;
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
  } up_, uc_;
  int piece_ = 0;                           // rows of the projection in a unit
  // the prompt
  int n_ = 0, hidden_ = 0, states_ = 0, got_ = 0;
  DBuf rows_, stat_;
};

}  // namespace korat
