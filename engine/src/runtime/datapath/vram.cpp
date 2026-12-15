#include "runtime/datapath/vram.h"
#include <algorithm>

namespace korat::datapath {

void VramGov::make_room(size_t bytes, const std::string& keep) {
  auto ok = [&] { return device_free_mem() >= bytes + kMargin; };
  if (ok()) return;
  device_trim();
  if (ok()) return;
  bool any = false;
  for (const Cache& c : c_) any |= c.drop && c.any();
  if (any) {
    LOGI("freeing cached prefixes / reference K/V for room");
    for (const Cache& c : c_)
      if (c.drop) c.drop();  // entries jobs in flight hold stay alive with them
    device_trim();
    if (ok()) return;
  }
  // the models' weights to RAM (streamed from there, no reload) before any model is unloaded
  if (demote_others(bytes, keep)) return;
  // the once models park first (their units stay in RAM for the next job), then go
  auto once_out = [&] {
    for (const Model& m : m_) {
      if (!m.once || keep == m.key || !m.loaded()) continue;
      if (m.park) {
        m.park();
        device_trim();
        if (ok()) return true;
        if (m.bytes() < (256ull << 20)) continue;  // parked, it holds next to nothing: unloading frees no room
      }
      LOGI("unloading %s (%.1f GiB) to make room", m.name.c_str(), m.bytes() / 1073741824.0);
      m.unload();
      device_trim();
      if (ok()) return true;
    }
    return false;
  };
  if (busy()) {  // the other models and the VAEs serve the jobs in flight: only the once models may go
    once_out();
    return;
  }
  if (once_out()) return;
  for (const Model& m : m_) {
    if (m.once || keep == m.key || !m.loaded()) continue;
    if (!m.name.empty()) LOGI("unloading %s (%.1f GiB) to make room", m.name.c_str(), m.bytes() / 1073741824.0);
    m.unload();
    device_trim();
    if (ok()) return;
  }
}

bool VramGov::demote_others(size_t bytes, const std::string& keep) {
  for (const Model& m : m_) {
    if (!m.ws || keep == m.key || !m.loaded()) continue;
    const size_t f = device_free_mem();
    if (f >= bytes + kMargin) return true;
    if (m.ws()->demote(bytes + kMargin - f)) device_trim();
  }
  return device_free_mem() >= bytes + kMargin;
}

size_t VramGov::unused_cache_bytes(const std::string& owner) const {
  size_t n = 0;
  for (const Cache& c : c_)
    if (c.owner == owner && c.unused_bytes) n += c.unused_bytes();
  return n;
}

void VramGov::fit(WeightStream& ws, size_t reserve, const std::string& owner, const char* what) {
  const size_t cached = unused_cache_bytes(owner);
  const size_t slack = 512ull << 20;
  const size_t f = device_free_mem();
  if (f + cached + slack < reserve) {
    size_t need = reserve - f - cached;
    for (const Model& m : m_) {  // the once models' units first (read once a job, this stack's every step)
      if (!m.once || !m.ws || !m.loaded()) continue;
      WeightStream* o = m.ws();
      if (o == &ws || o->n_streamed() >= o->units()) continue;
      if (o->demote(need)) device_trim();
      const size_t f2 = device_free_mem();
      if (f2 + cached + slack >= reserve) return;
      need = reserve - f2 - cached;
    }
    LOGI("%s: job needs %.1f GiB of working memory, %.1f GiB of blocks to RAM", what, reserve / 1073741824.0,
         need / 1073741824.0);
    if (ws.demote(need)) device_trim();
    return;
  }
  if (ws.n_streamed() > 0 && !busy() && f > reserve + kMargin) ws.promote(f - reserve - kMargin);
}

void VramGov::drop_unused() {
  for (const Cache& c : c_)
    if (c.drop_unused) c.drop_unused();
  device_trim();
}

void VramGov::unload_once() {
  for (const Model& m : m_)
    if (m.once && m.loaded()) {
      LOGI("unloading %s to make room for the job", m.name.c_str());
      m.unload();
      device_trim();
    }
}

void VramGov::release_once() {
  for (const Model& m : m_) {
    if (!m.once || !m.park || !m.ws || !m.loaded()) continue;
    WeightStream* w = m.ws();
    if (w->n_streamed() > 0 && w->n_streamed() == w->units()) {
      m.park();
      device_trim();
    }
  }
}

void VramGov::promote_once(const std::string& key, size_t keep) {
  for (const Model& m : m_) {
    if (m.key != key || !m.once || !m.ws || !m.loaded()) continue;
    WeightStream* w = m.ws();
    if (w->n_streamed() == 0 || per_step_streams()) return;
    const size_t f = device_free_mem();
    if (f > keep) w->promote(f - keep);
  }
}

bool VramGov::per_step_streams() const {
  std::vector<const WeightStream*> once;
  for (const Model& m : m_)
    if (m.once && m.ws) once.push_back(m.ws());
  for (WeightStream* ws : WeightStream::all())
    if (std::find(once.begin(), once.end(), ws) == once.end() && ws->n_streamed() > 0) return true;
  return false;
}

}  // namespace korat::datapath
