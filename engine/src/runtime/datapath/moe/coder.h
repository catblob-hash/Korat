// Data path, MoE: how the expert cache (cache.h) keeps experts in RAM: coded, without loss (the coding: codec/ggz), by the GPU on
// the way down and on the way up. Experts are asked for one by one and at once, so they differ from streamed units
// (codec/coded.h): a layer's experts share one set of tables, made of a few of them when the cache is filled; an expert's coded size is
// known to the GPU only and nobody waits for it: it goes down in a RAM slot of a fixed size, a little more than the experts looked at
// needed, with a list of its chunks in front. One that does not fit says so there and is not kept.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/runtime.h"

namespace korat::datapath {

class ExpertCoder {
 public:
  // slot: bytes of an expert as the kernels read it
  ExpertCoder(size_t slot, int layers);
  ~ExpertCoder();
  ExpertCoder(const ExpertCoder&) = delete;
  ExpertCoder& operator=(const ExpertCoder&) = delete;

  // A layer's tables, out of some of its experts in VRAM. The host waits
  void learn(int layer, const std::vector<const uint8_t*>& experts, hipStream_t st);
  // Every layer is known: bytes of a RAM slot, of one place on the card for what comes up (the caller's), and VRAM of the coder's own
  void ready();
  size_t bytes() const { return cap_; }
  static constexpr size_t kSlack = 8192;  // the decoder loads its words ahead: a place on the card is so much longer
  size_t vram() const;

  // Down: experts in VRAM into RAM slots. read(n) is called when what reads the first n of them is queued on st (they may be overwritten behind it)
  struct Down {
    int layer;
    const uint8_t* dev;
    uint8_t* host;
  };
  void down(const std::vector<Down>& v, hipStream_t st, const std::function<void(size_t n)>& read);
  // Once that is done: the bytes that count in a RAM slot, 0: the expert did not fit, there is nothing
  static size_t held(const uint8_t* host) { return *(const uint32_t*)host; }

  // Up: coded experts, copied to `at` on the card from the RAM slot `host` (held() bytes) by work queued on st before, into VRAM slots. At most kBatch at a time
  struct Up {
    int layer;
    const uint8_t *host, *at;
    uint8_t* dev;
  };
  static constexpr int kBatch = 64;
  void up(const std::vector<Up>& v, hipStream_t st);
  // FAILs if something that came up did not decode. Cheap: looks at what the call before asked for
  void check(hipStream_t st);

 private:
  struct Layer {
    bool known = false;
    ggz::Plan plan;
    ggz::Models models;
    DBuf enc, dec;             // tables
    std::vector<uint32_t> coded, plain;  // the slot's chunks that are coded, and those that stay as they are (scales behind the codes)
    size_t most = 0;                     // bytes of the longest of the experts looked at
  };
  // a RAM slot: its numbers (ggz::Row), the chunks that are as they are, the coded ones
  static size_t head(const Layer& l) { return (4 * (l.coded.size() + 3) + 15) & ~(size_t)15; }
  size_t front(const Layer& l) const;
  size_t chunk(uint32_t c) const;  // bytes of the slot's chunk c
  size_t slot_, nchunks_ = 0, cap_ = 0;
  std::vector<Layer> layers_;
  DBuf tens_;                  // [layers][2] ggz::GTensor: the coder's, the decoder's
  ggz::Launch enc_[2], dec_[2];  // by the precision of the tables
  // rings of jobs: page-locked and on the card
  struct Ring {
    uint8_t *h = nullptr, *d = nullptr;
    size_t each = 0;
    int next = 0;
    hipEvent_t ev[4] = {};
  };
  uint8_t* turn(Ring& r, uint8_t** dev, hipEvent_t* ev);
  Ring down_, up_;
  static constexpr int kGroup = 4;  // experts coded side by side
  DBuf out_;                        // ... and their coded bytes
  DBuf err_;
  uint32_t* err_host_ = nullptr;
  hipEvent_t err_ev_ = nullptr;
  bool asked_ = false;
};

}  // namespace korat::datapath
