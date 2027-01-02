

#pragma once
#include <vector>

namespace korat::sched {

struct UnpackLatency {
  struct At { double bytes, s; };
  std::vector<At> at;
  bool measured = false;
  double seconds(double bytes) const;
};

struct UnpackShape {
  int fit = 2;
  double chunk = 65280;
  int waves = 8;
};

struct UnpackLaunch {
  double work = 0;
  int fit = 2;
};
const UnpackLatency& unpack_latency(int fit = 2);

UnpackLatency unpack_rdna4(int wgps, double mhz, const UnpackShape& x);

UnpackLatency unpack_blackwell(int sms, double mhz, bool bf16, double chunk = 65280);

}
