

#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace korat::sched {

size_t peak_cap(const char* stretch, int kpx = 1024);

int peak_line(const char* stretch);

struct PeakTight {
  explicit PeakTight(int attempt);
  ~PeakTight();
  PeakTight(const PeakTight&) = delete;
  PeakTight& operator=(const PeakTight&) = delete;
 private:
  int up_;
};

struct Bands {
  int from = 0, band = 0;
};

std::vector<Bands> band_choices(int rows, int cols, const std::vector<int>& froms, bool all = false);

Bands pick_bands(const char* stretch, const std::string& cls, int size, const std::vector<Bands>& choices,
                 const std::function<size_t(Bands)>& peak);

void set_bands_override(const char* stretch, Bands b);

const char* peak_text();

}
