

#pragma once
#include "arch/free1d.h"

namespace korat::sched {

struct Free1d { int var = 0; int wt = 1; };

Free1d free1d(int up, int Cout, int taps, int Cin, int stride);

Free1d free1d_launch(int var, int N, int up, int Cout, int taps, int Cin);

struct Free1dRoom { int w3 = 256, w7 = 512, w11 = 512; };
Free1dRoom free1d_room(Free1dRoom r);
struct Free1dRooms {
  Free1dRoom old;
  explicit Free1dRooms(Free1dRoom r) : old(free1d_room(r)) {}
  ~Free1dRooms() { free1d_room(old); }
};

int free1d_unit(int C, int taps);

}
