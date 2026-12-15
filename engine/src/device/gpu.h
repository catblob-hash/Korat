// Device layer, gpu: which GPU the engine runs on, read from HIP at run time. This is what every device branch
// (tune.cpp) switches on. The layer keeps no table of cards and no measured figures: those live in kforge hwdb
// (board 7550-148c-2435 = the box's RX 9070 XT, arch/gfx1201); here are only the branches that follow from them.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <string>

namespace korat::device {

struct Gpu {
  std::string gfx;   // gfx target without features ("gfx1201")
  int wgps = 0;      // workgroup processors (HIP multiProcessorCount)
  size_t l2 = 0;     // bytes (HIP l2CacheSize)
  size_t vram = 0;   // bytes (HIP totalGlobalMem)
};

Gpu from_props(const hipDeviceProp_t& p);
// the selected GPU: set by device_init (select), else taken from the current HIP device on first use
const Gpu& gpu();
void select(int hip_device);  // under emulation (emu()) the emulated part's facts replace HIP's
void select(const Gpu& g);    // tests: pretend to run on another GPU
// the gfx targets this GPU module has code for (CMake GPU_ARCH, ','-separated) and whether a gcnArchName is one of them
// (a generic target such as gfx12-generic counts for every processor of its family)
const char* built_archs();
bool built_for(const std::string& arch);

// ---- emulation of a smaller RDNA4 part on a full Navi 48 (development: check and tune the derived branches) ----
// KORAT_EMU_GPU="wgps=16,ses=2,gfx=gfx1200,l2=4,vram=8": run on `wgps` WGPs (an HSA_CU_MASK the engine sets before HIP
// starts, spread over `ses` shader engines: 4, or 2 = SE0 + SE2 complete, Navi 44's layout), report that WGP count, gfx,
// L2 (MiB) and VRAM (GiB, the rest held by a ballast allocation) to every branch. What it cannot change: the L2 and
// MALL capacity the kernels actually see, DRAM bandwidth (set an mclk level from outside), the power budget. The
// profiles of the real parts live in kforge hwdb / scripts (no card table here).
struct Emu {
  int wgps = 0, ses = 4;
  std::string gfx;  // empty: the card's own
  size_t l2 = 0, vram = 0;  // bytes; 0: the card's own
};
const Emu* emu();  // nullptr unless KORAT_EMU_GPU is set (FAILs on a malformed value)
// the HSA_CU_MASK value for e on the first GPU agent: CUs 2k, 2k+1 make WGP k, which sits on shader engine k % 4 (KFD
// maps the mask symmetrically; measured on the RX 9070 XT, kforge hwdb cu-mask-wgp-mapping)
std::string emu_cu_mask(const Emu& e);

// ---- the branch keys ----
// gfx12 (RDNA4): the only target the arch layer has kernels for
bool rdna4();
// gfx1201 with 32 WGPs (full Navi 48: RX 9070 XT, AI PRO R9700): the launch choices in tune.cpp were measured on this
// configuration (the box's RX 9070 XT); on every other GPU they are derived by rule and untested
bool tuned_here();
// LDS bytes per WGP. HIP's figure is not per WGP on gfx12 (sharedMemPerMultiprocessor = 2 MiB on the 9070 XT), so
// RDNA4 takes the ISA's 128 KiB [kforge lds-128k-per-wgp]; elsewhere the 64 KiB a workgroup can always have
int lds_per_wgp();
// Infinity Cache (MALL) bytes; HIP does not report it. 0 when unknown (not RDNA4)
size_t mall();

}  // namespace korat::device
