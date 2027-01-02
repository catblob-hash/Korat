#include "runtime/datapath/links.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#include "core/common.h"
#include "core/os.h"
#include "device/gpu.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/runtime.h"
#ifndef _WIN32
#include <sys/sysmacros.h>
#endif

namespace korat::datapath {
namespace fs = std::filesystem;

namespace {
std::string word(std::string s) {  // (one of a line's)
  while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
  for (char& c : s)
    if (isspace((unsigned char)c)) c = '_';
  return s;
}

#ifndef _WIN32
std::string line(const fs::path& p) {
  std::ifstream f(p);
  std::string s;
  std::getline(f, s);
  return s;
}

// bytes / s of a lane at so many GT/s, its coding taken off
double lane(double gts) { return gts <= 5 ? gts * 0.8 / 8 * 1e9 : gts <= 32 ? gts * 128 / 130 / 8 * 1e9 : gts * 242 / 256 / 8 * 1e9; }

// A PCI device's way up to the processor. The speed a hop runs at now says nothing (links slow down when idle), what both of its ends can do does; its width is dealt out once. `way`: its narrowest hop, as 32.0x16
double hops(const fs::path& dev, std::string& way) {
  double least = 0;
  std::error_code ec;
  for (fs::path p = fs::canonical(dev, ec); !ec && fs::exists(p / "max_link_speed", ec); p = p.parent_path()) {
    const double w = atof(line(p / "current_link_width").c_str());
    double s = atof(line(p / "max_link_speed").c_str());
    if (const double up = atof(line(p.parent_path() / "max_link_speed").c_str()); up > 0) s = std::min(s, up);
    if (w <= 0 || s <= 0) continue;
    if (const double r = lane(s) * w; !least || r < least) least = r, way = strf("%.1fx%.0f", s, w);
  }
  return least;
}

Carrier block(const fs::path& b, int depth) {  // b: a disk's or a partition's folder in /sys
  std::error_code ec;
  if (depth > 4) return {};
  // made of others: a raid, a volume, an encrypted one
  std::vector<Carrier> parts;
  for (const auto& e : fs::directory_iterator(b / "slaves", ec)) parts.push_back(block(fs::canonical(e.path(), ec), depth + 1));
  if (!parts.empty()) {
    const std::string level = line(b / "md" / "level");
    Carrier c{level.empty() ? "" : level + ":", 0};
    bool all = true;
    for (const Carrier& p : parts) {
      c.id += (&p == &parts[0] ? "" : "+") + p.id;
      all &= p.most > 0;
      c.most = level == "raid1" || level.empty() ? std::max(c.most, p.most) : c.most + p.most;
    }
    if (!all) c.most = 0;
    return c;
  }
  if (fs::exists(b / "partition", ec)) return block(b.parent_path(), depth + 1);
  Carrier c;
  const std::string model = line(b / "device" / "model"), serial = line(b / "device" / "serial");
  c.id = word("drive:" + (model.empty() ? b.filename().string() : model));
  if (!serial.empty()) c.id += strf("#%08x", (unsigned)std::hash<std::string>{}(word(serial)));  // (two of a kind are two)
  std::string way;
  for (fs::path p = fs::canonical(b / "device", ec); !ec && p.has_relative_path() && p != p.root_path(); p = p.parent_path()) {
    if (const double r = hops(p, way); r > 0) {
      c.most = r, c.id += "@" + way;
      break;
    }
    if (const std::string ata = line(p / "sata_spd"); !ata.empty()) {  // (an older bus on the way: 6.0 Gbps, 8 of 10 bits)
      if (const double g = atof(ata.c_str()); g > 0) c.most = g * 1e8, c.id += strf("@sata%.1f", g);
      break;
    }
  }
  return c;
}
#endif
}  // namespace

Carrier gpu_link() {
  char bus[64] = {0};
  if (hipDeviceGetPCIBusId(bus, sizeof bus, dev().id) != hipSuccess) (void)hipGetLastError();
  Carrier c{word("gpu:" + dev().name), 0};
#ifndef _WIN32
  std::string way;
  c.most = hops(fs::path("/sys/bus/pci/devices") / bus, way);
  if (c.most > 0) c.id += "@" + way;
#else
  c.id += std::string("@") + bus;
#endif
  return c;
}

Carrier drive_of(uint64_t dev) {
#ifndef _WIN32
  std::error_code ec;
  const fs::path b = fs::canonical(strf("/sys/dev/block/%u:%u", (unsigned)major((dev_t)dev), (unsigned)minor((dev_t)dev)), ec);
  if (!ec) return block(b, 0);
#endif
  return {dev ? strf("drive:%llx", (unsigned long long)dev) : "", 0};
}

Carrier ram_of() {
  std::string cpu;
#ifndef _WIN32
  std::ifstream f("/proc/cpuinfo");
  for (std::string l; std::getline(f, l);)
    if (l.rfind("model name", 0) == 0) {
      cpu = l.substr(l.find(':') + 2);
      break;
    }
#else
  if (const char* e = getenv("PROCESSOR_IDENTIFIER")) cpu = e;
#endif
  return {word(strf("ram:%s:%.0fGiB", cpu.c_str(), (double)HostMem::get().mem_total() / (1 << 30))), 0};
}

Carrier gpu_itself(const char* what) { return {word(strf("%s:%s:%s:%dwgp", what, dev().name.c_str(), dev().arch.c_str(), device::gpu().wgps)), 0}; }

// ---------------------------------------------------------------------------------------------- what is kept
std::string rates_file() {
  static const std::string f = [] {
    if (const char* e = getenv("KORAT_RATES")) return std::string(strcmp(e, "0") ? e : "");
    const std::string c = os::cache_dir();
    return c.empty() ? c : c + "/korat/rates.txt";
  }();
  return f;
}

namespace {
std::mutex g_file_mu;
using Kept = std::map<std::string, std::vector<double>>;
Kept read_kept() {
  Kept k;
  std::ifstream f(rates_file());
  for (std::string l; std::getline(f, l);) {
    std::istringstream s(l);
    std::string id;
    s >> id;
    std::vector<double> v;
    for (double x; s >> x;)
      if (x > 0 && x < 1e6) v.push_back(x * 1e9);
    if (!id.empty() && id[0] != '#' && !v.empty()) k[id] = std::move(v);
  }
  return k;
}
void keep(const std::string& id, const std::vector<double>& w) {
  if (rates_file().empty() || id.empty()) return;
  std::lock_guard<std::mutex> g(g_file_mu);
  Kept k = read_kept();  // (another process may have written meanwhile)
  k[id] = w;
  std::error_code ec;
  fs::create_directories(fs::path(rates_file()).parent_path(), ec);
  const std::string t = rates_file() + strf(".%d", os::pid());
  {
    std::ofstream f(t);
    f << "# GB/s that Korat's engine saw of this machine's links and GPUs, half a second each, the newest last. May be deleted\n";
    for (const auto& [i, v] : k) {
      f << i;
      // A decoder's correction is usually near one. In the file's units two decimal places would lose it entirely.
      for (double x : v) f << strf(x < 1e7 ? " %.9g" : " %.2f", x / 1e9);
      f << "\n";
    }
    if (!f) return (void)fs::remove(t, ec);
  }
  fs::rename(t, rates_file(), ec);
  if (ec) fs::remove(t, ec);
}
}  // namespace

// ---------------------------------------------------------------------------------------------- what is learnt
Learnt::Learnt(Kind k, Carrier c, double guess) : kind_(k), c_(std::move(c)), guess_(guess) {
  if (rates_file().empty() || c_.id.empty()) return;
  std::lock_guard<std::mutex> g(g_file_mu);
  Kept old = read_kept();
  if (auto it = old.find(c_.id); it != old.end()) w_ = std::move(it->second);
  if (w_.size() > (size_t)kWindows) w_.erase(w_.begin(), w_.end() - kWindows);
}

void Learnt::saw(double rate) { saw(rate, std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

void Learnt::saw(double rate, double now) {
  if (!(rate > 0) || (c_.most > 0 && rate > c_.most)) return;  // (more than it can carry: it did not carry it)
  std::vector<double> w;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (began_ >= 0 && now - began_ >= kWindow) {
      close();
      if (w_.size() == 1 || w_.size() % 4 == 0) w = w_;
    }
    if (began_ < 0) began_ = now;
    sum_ += rate, n_++;
  }
  if (!w.empty()) keep(c_.id, w);
}

void Learnt::close() {  // (lock held)
  w_.push_back(sum_ / n_);
  if (w_.size() > (size_t)kWindows) w_.erase(w_.begin());
  began_ = -1, sum_ = 0, n_ = 0;
}

void Learnt::once(double rate) {
  if (!(rate > 0) || (c_.most > 0 && rate > c_.most)) return;
  std::vector<double> w;
  {
    std::lock_guard<std::mutex> g(mu_);
    w_.push_back(rate);
    if (w_.size() > (size_t)kWindows) w_.erase(w_.begin());
    w = w_;
  }
  keep(c_.id, w);
}

int Learnt::windows() const {
  std::lock_guard<std::mutex> g(mu_);
  return (int)w_.size();
}

bool Learnt::known() const {
  std::lock_guard<std::mutex> g(mu_);
  return !w_.empty() || n_;
}

double Learnt::get() const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<double> v = w_;
  if (n_) v.push_back(sum_ / n_);
  if (v.empty()) return guess_;
  // of a link the best (each is the mean of half a second, and what cannot be is not among them): one look at it while it is left alone outweighs a whole run beside somebody
  const size_t at = kind_ == Link ? 0 : v.size() / 2;
  std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)at, v.end(), std::greater<double>());
  return v[at];
}

}  // namespace korat::datapath
