

#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <string>

namespace korat::device {

struct Gpu {
  std::string gfx;
  int wgps = 0;
  double mhz = 0;
  size_t l2 = 0;
  size_t vram = 0;
};

Gpu from_props(const hipDeviceProp_t& p);

const Gpu& gpu();
void select(int hip_device);
void select(const Gpu& g);

const char* built_archs();
bool built_for(const std::string& arch);

struct Emu {
  int wgps = 0, ses = 4;
  std::string gfx;
  size_t l2 = 0, vram = 0;
};
const Emu* emu();

std::string emu_cu_mask(const Emu& e);

bool rdna4();

bool nvidia();

bool tuned_here();

int lds_per_wgp();

size_t mall();

}
