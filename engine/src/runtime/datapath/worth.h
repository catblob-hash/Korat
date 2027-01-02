// Data path: who gets the fast memory. Everything that could lie there - weights every pass reads, an encoder only pictures need, room for a longer chunk of a prompt, K / V beyond the one sequence
// that has to fit - is a Claim, and one number compares them: the seconds of waiting a second that the next byte takes away,
//     worth = uses a second x (seconds a use waits without the byte - with it) / bytes.
// It is no constant of a kind of data. How often is measured (EventRate) and only begins as a guess; and the first gigabyte of a claim is worth something else than the last: copies hide behind the
// computing up to a point, two slots have to be there before anything streams, a cache's best entries come first. So a claim says what a use waits at a few sizes (`at`), and `share` goes down the
// lower convex hull of those points, always the steepest step of any claim first, and searches what the last steps leave open (few claims, so to the end: some 0.1 ms).
// tests/test_worth.cpp compares it with the best of all shares, and with what simpler rules give: a fixed importance a kind of data waits several times as long.
#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace korat::datapath {

struct Claim {
  struct Point {
    size_t bytes = 0;
    double wait = 0;   // seconds a use waits with so many bytes in the fast memory
  };
  std::string name;
  double uses = 1;     // a second (or per any other unit of time, the same for all claims)
  std::vector<Point> at;  // by bytes; the first is the least it can live with (it gets that before anybody gets more)
};

struct Share {
  std::vector<int> point;      // of each claim: which of its points
  std::vector<size_t> bytes;
  double wait = 0;             // the sum of uses x wait
  bool fits = true;            // false: not even everybody's least
};
Share share(size_t room, const std::vector<Claim>& claims);

// ---- the usual curves ----
// A stack of units read in order, once a use, `n` of them streamed over a bus (bytes / s) through two slots of the largest: what the copies take beyond the time the pass computes anyway
// (compute: seconds a use, at the rate the card reads the units; the copies overlap it and take a share of that rate). Points: every number of streamed units, all resident last. away >= 0: it may also have nothing there, not even slots, between its uses (an
// encoder without a picture): what a use then waits beyond a wholly streamed one
// n of the units that are no larger than cap, spread evenly over them (each copy hides behind the computing between two of them)
std::vector<int> spread_units(const std::vector<size_t>& units, size_t cap, int n);
// Where the streamed units of a stack lie between two passes: in RAM as they are, coded in RAM, or with the drive. A pass takes the longest of
//   the GPU:    its kernels, which take longer over weights that come coded
//   the link:   all that goes up, or all that comes down
//   RAM:        both, for it reads or writes, and what the drive delivers is written there first
//   the drive:  what neither fits RAM, read all through the pass as long as there is a ring for it (Uploader::ahead)

// closed form and the proof for like units).
// Weights do not change, so the copy in RAM stays while a slot in VRAM has another, and nothing has to come down again. To take it away and copy the unit down after its use makes room for one unit more, and costs RAM the way
// down in every pass (measured on two channels: up alone 56 GB/s, both at once 29 and 28). It never pays while RAM holds them all; once it does not it sometimes does (`turning`): then at least every other unit has to
// turn, so that at any time one of the two slots has a unit that lies nowhere else
struct Machine {
  double link = 0, ram = 0, drive = 0;  // bytes / s: what moves them. Of the kernels it knows only `Work`
  double crossings = 2;                 // how often a byte from the drive goes through RAM: in and out, twice as often where a CPU has a part in it
  // A slot comes free one unit before its use. What the drive has brought of its unit by then waits in a ring of buffers of `buffer` bytes of RAM for `holds` bytes of weights, `least` of them always there
  // (0: no such ring, reads begin when the slot comes free)
  double buffer = 0, holds = 1;
  int least = 0;
  double slip = 0;                      // s: how much longer than that a unit from the drive was seen to hold the pass up (putting it in its place beside the model's own launches takes its time too)
};
struct Work {
  double compute = 0;  // seconds the GPU takes for a pass over weights as they are
  double coded = 0;    // ... and longer for each byte of weights that comes coded, by the kernel that reads them so (codec/coded_kernel.h)
};
struct InRam {
  int plain = 0, coded = 0, away = 0;  // units
  double pass = 0;                     // s
  int turning = 0;                     // of the plain ones: how many are not in RAM while they are in VRAM
  int ring = 0;                        // buffers of the ring; none while nothing lies with the drive
};
// n units of `unit` bytes, coded `ratio` of that; the drive delivers `stored` bytes of one (1: as they are, else they come coded); room: bytes of RAM for them; spare: bytes more that units which turn take (< 0: these cannot)
double pass_time(const InRam& at, double unit, double ratio, double stored, const Work& w, const Machine& m);
// The units with the drive lie evenly among the others (the ring holds a part of one). What the counts leave of the room is the ring's, as far as it helps.
// Of choices that are as fast: none that comes down again, then the fewest with the drive, then the fewest coded, then the smallest ring
// keep: at least so many as they are (what lies there so and is not to be read again); none fits: pass is infinite
InRam place_in_ram(int n, double unit, double ratio, double stored, const Work& w, double room, const Machine& m, double spare = -1, int keep = 0);

Claim stack_claim(const std::string& name, double uses, const std::vector<size_t>& units, double compute, double bus, double away = -1);
// a cache whose entries are used so often (uses a second each, any order) and cost `miss` seconds when they are not there
Claim cache_claim(const std::string& name, const std::vector<double>& uses, size_t entry, double miss, size_t least = 0);

// Is it worth moving? What the new share saves in `horizon` seconds against what the copies take (each byte that comes in, once over the bus)
bool worth_moving(const std::vector<Claim>& claims, const std::vector<int>& now, const Share& then, double horizon, double bus);

}  // namespace korat::datapath
