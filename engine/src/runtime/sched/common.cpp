#include "runtime/sched/common.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace korat::sched {

using device::gpu;

bool measured() { return device::tuned_here() || gpu().wgps <= 0; }

double l2_share() {
  const device::Gpu& g = gpu();
  if (g.l2 == 0) return 1.0;
  return std::min(1.0, (double)g.l2 / g.wgps / (256.0 * 1024));
}

static bool parse_lossy(const char* list, Lossy& out) {
  Lossy l;
  const char* p = list ? list : "";
  while (*p) {
    const char* e = p;
    while (*e && *e != ',') e++;
    const std::string w(p, e);
    if (w == "moe-bf16") l.moe_bf16 = true;
    else if (w == "gdn-fp16") l.gdn_fp16 = true;
    else if (!w.empty()) return false;
    p = *e ? e + 1 : e;
  }
  out = l;
  return true;
}

static Lossy& lossy_mut() {
  static Lossy l = [] {
    Lossy v;
    if (const char* e = getenv("KORAT_LOSSY"); e && !parse_lossy(e, v)) fprintf(stderr, "KORAT_LOSSY=%s: unknown name\n", e);
    return v;
  }();
  return l;
}
const Lossy& lossy() { return lossy_mut(); }
bool set_lossy(const char* list) { return parse_lossy(list, lossy_mut()); }

int fill_workgroups(bool heavy) {
  // 128 workgroups per WGP (256 for heavier per-element work): 4096 / 8192 measured on the 9070 XT's 32 WGPs
  if (measured()) return heavy ? 8192 : 4096;
  return (heavy ? 256 : 128) * gpu().wgps;
}

SegSplit seg_split(int resident) {
  static const int env_nc = getenv("KORAT_SEG_NC") ? atoi(getenv("KORAT_SEG_NC")) : -1;
  static const int env_pf = getenv("KORAT_SEG_PF") ? atoi(getenv("KORAT_SEG_PF")) : -1;
  static const int env_win = getenv("KORAT_SEG_WIN") ? atoi(getenv("KORAT_SEG_WIN")) : -1;
  SegSplit p;
  p.stream = env_pf >= 0 ? env_pf : measured() ? 16 : std::max(0, resident / 10);
  p.compute = env_nc > 0 ? env_nc : measured() ? 144 : resident - p.stream;
  p.compute = std::max(1, std::min(p.compute, resident));  // every compute workgroup must be resident (grid barrier)
  if (p.compute + p.stream > resident) p.stream = std::max(0, resident - p.compute);
  // window: 32 MB, half the 9070 XT's MALL (measured); elsewhere half that GPU's MALL
  const int win_mb = env_win >= 0 ? env_win : measured() || !device::mall() ? 32 : (int)(device::mall() >> 21);
  p.win_chunks = win_mb * 32;
  return p;
}

}  // namespace korat::sched
