#include "device/gpu.h"
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include "core/common.h"

namespace korat::device {

namespace {

std::once_flag g_once;
Gpu g_gpu;
bool g_selected = false;

std::string gfx_of(const char* arch) {  // "gfx1201:sramecc-:xnack-" -> "gfx1201"
  std::string a = arch;
  const size_t c = a.find(':');
  return c == std::string::npos ? a : a.substr(0, c);
}

std::once_flag g_emu_once;
Emu g_emu;
bool g_emu_on = false;

void parse_emu() {
  const char* env = getenv("KORAT_EMU_GPU");
  if (!env || !*env) return;
  const std::string s = env;
  Emu e;
  size_t a = 0;
  while (a < s.size()) {
    const size_t b = std::min(s.find(',', a), s.size());
    const std::string kv = s.substr(a, b - a);
    const size_t q = kv.find('=');
    if (q == std::string::npos) FAIL("KORAT_EMU_GPU: '%s' is not key=value", kv.c_str());
    const std::string k = kv.substr(0, q), v = kv.substr(q + 1);
    if (k == "wgps") e.wgps = atoi(v.c_str());
    else if (k == "ses") e.ses = atoi(v.c_str());
    else if (k == "gfx") e.gfx = v;
    else if (k == "l2") e.l2 = (size_t)(atof(v.c_str()) * 1048576.0);
    else if (k == "vram") e.vram = (size_t)(atof(v.c_str()) * 1073741824.0);
    else FAIL("KORAT_EMU_GPU: unknown key '%s' (wgps, ses, gfx, l2, vram)", k.c_str());
    a = b + 1;
  }
  if (e.wgps < 1 || (e.ses != 4 && e.ses != 2) || e.wgps > 8 * e.ses)
    FAIL("KORAT_EMU_GPU: wgps must be 1..32 on 4 shader engines (ses=4), 1..16 on ses=2");
  g_emu = e;
  g_emu_on = true;
}

}  // namespace

const Emu* emu() {
  std::call_once(g_emu_once, parse_emu);
  return g_emu_on ? &g_emu : nullptr;
}

std::string emu_cu_mask(const Emu& e) {
  std::string m = "0:";
  int n = 0;
  for (int k = 0; k < 32 && n < e.wgps; k++) {
    if (e.ses == 2 && k % 4 != 0 && k % 4 != 2) continue;  // SE0 + SE2
    m += strf("%s%d-%d", n ? "," : "", 2 * k, 2 * k + 1);
    n++;
  }
  return m;
}

Gpu from_props(const hipDeviceProp_t& p) {
  Gpu g;
  g.gfx = gfx_of(p.gcnArchName);
  g.wgps = p.multiProcessorCount;
  g.l2 = (size_t)p.l2CacheSize;
  g.vram = p.totalGlobalMem;
  return g;
}

void select(const Gpu& g) {
  g_gpu = g;
  g_selected = true;
}

void select(int hip_device) {
  hipDeviceProp_t p;
  HIP_CHECK(hipGetDeviceProperties(&p, hip_device));
  Gpu g = from_props(p);
  if (const Emu* e = emu()) {  // HIP still reports the whole card under a CU mask
    if (!getenv("HSA_CU_MASK"))
      FAIL("KORAT_EMU_GPU: start the program through device_init (it sets the CU mask before HIP starts)");
    g.wgps = e->wgps;
    if (!e->gfx.empty()) g.gfx = e->gfx;
    if (e->l2) g.l2 = e->l2;
    if (e->vram) g.vram = std::min(g.vram, e->vram);
  }
  select(g);
}

const Gpu& gpu() {
  std::call_once(g_once, [] {
    if (g_selected) return;
    int d = 0;
    HIP_CHECK(hipGetDevice(&d));
    select(d);
  });
  return g_gpu;
}

#ifndef KORAT_GPU_ARCHS
#define KORAT_GPU_ARCHS "gfx12-generic"
#endif

const char* built_archs() { return KORAT_GPU_ARCHS; }

namespace {
// the processors a generic target's code runs on (LLVM AMDGPUUsage, "generic processors")
const char* generic_members(const std::string& target) { return target == "gfx12-generic" ? "gfx1200,gfx1201" : nullptr; }

bool in_list(const std::string& arch, const std::string& list) {  // arch starts with one of the ','-separated names
  size_t a = 0;
  while (a <= list.size()) {
    const size_t b = std::min(list.find(',', a), list.size());
    if (b > a) {
      const std::string t = list.substr(a, b - a);
      const char* members = generic_members(t);
      if (members ? in_list(arch, members) : arch.rfind(t, 0) == 0) return true;
    }
    a = b + 1;
  }
  return false;
}
}  // namespace

bool built_for(const std::string& arch) { return in_list(arch, KORAT_GPU_ARCHS); }

bool rdna4() { return gpu().gfx.rfind("gfx12", 0) == 0; }

bool tuned_here() {
  const Gpu& g = gpu();
  return g.gfx == "gfx1201" && g.wgps == 32;
}

int lds_per_wgp() { return rdna4() ? 131072 : 65536; }

size_t mall() {
  // RDNA4 Infinity Cache [kforge hwdb rdna4-parts, from AMD's ROCm GPU specification table]: Navi 44 (gfx1200: RX 9060
  // XT / 9060) 32 MiB; Navi 48 (gfx1201) 64 MiB, 48 MiB on its 24-WGP parts (RX 9070 GRE, AI PRO R9600D). No WGP count
  // from HIP keeps the 9070 XT's anchor.
  const Gpu& g = gpu();
  if (g.gfx == "gfx1200") return uint64_t(32) << 20;
  if (g.gfx == "gfx1201") return g.wgps > 0 && g.wgps <= 24 ? uint64_t(48) << 20 : uint64_t(64) << 20;
  return 0;
}

}  // namespace korat::device
