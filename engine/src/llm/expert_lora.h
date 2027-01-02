// Adapters on routed experts, merged where an expert is read from the published folder (Moe's `ckpt` readers): its rows += scale B A in fp32, rounded once to bf16. An expert is changed on the thread
// that reads it, as often as it is read; what the cache keeps of it is the changed one.
#pragma once
#include <functional>
#include <memory>
#include <vector>
#include "arch/layout.h"
#include "core/safetensors.h"

namespace korat::llm {

// What one adapter changes of layer `layer`'s experts. PEFT keeps the experts of a layer as one parameter [E, N, K] with lora_A [r E, K] (expert e: rows r e ..) and lora_B [N, r E] (column r' of
// expert e: r' E + e); its versions before 0.19 took N for the inputs (swapped: lora_A [r E, N], lora_B [K, r E]). one: matrices of a single expert, [r, K] and [N, r]
struct ExpertChange {
  std::shared_ptr<SafeTensors> from;
  std::string a, b;
  int one = -1;       // the expert (-1: all)
  bool down = false;  // down_proj [H, I]; else gate_up_proj [2 I, H], or up_proj [I, H] of experts without a gate
  int row0 = 0, rows = 0;  // of its matrix
  int r = 0;
  bool swapped = false;
  float scale = 1.f;
  std::shared_ptr<std::vector<uint8_t>> near;  // b by experts, [E][rows of b][r], in its own type (changed_experts)
};

// `read` (layer, expert, dst: U gate_up rows in slot order `map` (null: as they are), then the down rows, bf16, both as `wl` lays them) with the changes [layer]
std::function<void(int, int, uint8_t*)> changed_experts(std::function<void(int, int, uint8_t*)> read, std::vector<std::vector<ExpertChange>> changes, int E, int H, int I, int U,
                                                        std::shared_ptr<const std::vector<int>> map, kern::Layout wl);

}  // namespace korat::llm
