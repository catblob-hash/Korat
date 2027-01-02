#include "runtime/datapath/vram.h"
#include <algorithm>

namespace korat::datapath {

std::vector<const VramGov::Model*> VramGov::by_worth() const {
  std::vector<const Model*> v;
  std::vector<std::pair<double, const Model*>> w;
  std::vector<size_t> at;
  for (const Model& m : m_) {
    v.push_back(&m);
    if (const WeightStream* s = m.ws && m.loaded() ? m.ws() : nullptr) w.push_back({s->use_rate(), &m}), at.push_back(v.size() - 1);
  }
  std::stable_sort(w.begin(), w.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (size_t i = 0; i < at.size(); i++) v[at[i]] = w[i].second;
  return v;
}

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
  for (const Model* p : by_worth()) {
    const Model& m = *p;
    if (m.once || keep == m.key || !m.loaded()) continue;
    if (!m.name.empty()) LOGI("unloading %s (%.1f GiB) to make room", m.name.c_str(), m.bytes() / 1073741824.0);
    m.unload();
    device_trim();
    if (ok()) return;
  }
}

bool VramGov::demote_others(size_t bytes, const std::string& keep) {
  for (const Model* p : by_worth()) {
    const Model& m = *p;
    if (!m.ws || keep == m.key || !m.loaded()) continue;
    // again while it is short: a whole model must not go for the few MiB a round came out under its estimate
    for (bool more = true; more;) {
      const size_t f = device_free_mem();
      if (f >= bytes + kMargin) return true;
      more = m.ws()->demote(bytes + kMargin - f) > 0;
      if (more) device_trim();
    }
  }
  return device_free_mem() >= bytes + kMargin;
}

size_t VramGov::relieve(size_t bytes, WeightStream* running) {
  device_trim();
  const size_t f0 = device_free_mem();
  auto got = [&] {
    device_trim();
    const size_t f = device_free_mem();
    return f > f0 ? f - f0 : 0;
  };
  drop_unused();
  size_t g = got();
  for (const Model& m : m_) {
    if (g >= bytes) break;
    if (!m.once || !m.ws || !m.loaded() || m.ws() == running) continue;
    m.ws()->demote(bytes - g);
    g = got();
  }
  if (g < bytes && running) {
    running->demote(bytes - g);
    g = got();
  }
  return g;
}

bool VramGov::phase_room(size_t bytes, const std::string& keep, const char* what) {
  // what the phase can take at once: the free VRAM less the scratch pool's blocks (sized for the phase before: the
  // allocator gives them back only by emptying the pool, which waits for the driver, and the next phase allocates
  // its blocks again). `bytes` is a ceiling (the decode estimates run 7-18% over the measured peaks): a small floor
  // on top, not kMargin (fit made the room ahead with its slack; asking more here would lend weights at every decode)
  const size_t need = bytes + (256ull << 20);
  auto avail = [] {
    const size_t f = device_free_mem(), c = scratch_cached();
    return f > c ? f - c : 0;
  };
  if (avail() >= need) return true;
  const size_t fa = avail(), ca = scratch_cached();
  Timer tt;
  size_t lent = 0;
  auto lend = [&](bool once, auto&& room) {
    for (const Model* p : by_worth()) {
      const Model& m = *p;
      if (!m.ws || m.once != once || keep == m.key || !m.loaded()) continue;
      WeightStream* w = m.ws();
      if (!w) continue;
      for (size_t r = room(); r < need;) {  // again while it is short (a round can come out a few MiB under the ask)
        const size_t got = w->demote(need - r);
        if (!got) break;
        lent += got;
        r = room();
      }
      if (room() >= need) return true;
    }
    return false;
  };
  // the once models' units first (the text encoder's): read once a job, so lending them costs what keeping this
  // phase's room free all job long cost
  bool done = lend(true, avail);
  const char* how = "";
  if (!done && device_free_mem() >= need) {  // the pool's blocks make up the rest (reused, or given back by the pool)
    done = true;
    how = ", the scratch pool's blocks the rest";
  }
  if (!done) {
    drop_unused();
    done = device_free_mem() >= need;
  }
  if (!done) {  // the per-step stacks' units (the next job's fit takes them back)
    device_trim();
    done = lend(false, [] { return device_free_mem(); });
  }
  LOGI("%s: %.2f GiB of working memory, %.2f GiB of weights lent to it in %.0f ms (free %.2f GiB besides %.2f cached)%s%s",
       what, bytes / 1073741824.0, lent / 1073741824.0, tt.ms(), fa / 1073741824.0, ca / 1073741824.0, how,
       done ? "" : " (still short)");
  return done;
}

size_t VramGov::lendable() const {
  size_t n = 0;
  for (const Model& m : m_)
    if (m.ws && m.loaded())
      if (const WeightStream* w = m.ws()) n += w->lendable();
  return n;
}

size_t VramGov::unused_cache_bytes(const std::string& owner) const {
  size_t n = 0;
  for (const Cache& c : c_)
    if (c.owner == owner && c.unused_bytes) n += c.unused_bytes();
  return n;
}

void VramGov::fit(WeightStream& ws, size_t reserve, const std::string& owner, const char* what, size_t ahead) {
  const size_t cached = unused_cache_bytes(owner);
  const size_t slack = 512ull << 20;
  const size_t want = reserve + ahead;
  size_t f = device_free_mem();
  if (f + cached + slack < want) {
    size_t need = want - f - cached;
    for (const Model& m : m_) {  // the once models' units first (read once a job, this stack's every step)
      if (!m.once || !m.ws || !m.loaded()) continue;
      WeightStream* o = m.ws();
      if (o == &ws || o->n_streamed() >= o->units()) continue;
      if (o->demote(need)) device_trim();
      f = device_free_mem();
      if (f + cached + slack >= want) return;
      need = want - f - cached;
    }
    if (f + cached + slack >= reserve) return;  // the rest of `ahead`: the next phase's own (phase_room)
    need = reserve - f - cached;
    LOGI("%s: job needs %.1f GiB of working memory, %.1f GiB of blocks to RAM", what, reserve / 1073741824.0,
         need / 1073741824.0);
    if (ws.demote(need)) device_trim();
    return;
  }
  if (ws.n_streamed() > 0 && !busy() && f > want + kMargin) ws.promote(f - want - kMargin);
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
