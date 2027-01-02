// Data path: who carries the bytes, what it can carry at most, and what it was seen to give.
//
// Neither a table nor one measurement does. A table (this card, that drive) is right about a part and wrong about the machine around it: the slot, the riser, the raid, the other card in the box. One measurement when the
// engine starts is right about the machine and wrong about the moment: a link that sleeps, a browser, an unpacker beside it. So all three things are used for what each is good for:
//   - the system says WHO it is (Carrier): the way of the card to the processor and of a drive, hop by hop, and from that what it can carry at most. That is a ceiling, never an estimate, and a name to keep what was learnt under;
//   - transfers the engine makes anyway say what it GIVES (Learnt::saw), as long as it runs;
//   - what was learnt is kept between runs, under the name, so that a run begins with what the last ones knew. Another slot, another drive, another card is another name.
//
// What else goes on can only make a transfer slower, never faster. So of a link not the mean counts but the best of the last while (kWindows of half a second in which it was used): a disturbance that passes changes nothing,
// one that stays is all there is after some seconds and then the truth. Of a GPU it is the other way round as well: a cool card runs above what it holds (3 % and more), so there the middle counts.
#pragma once
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace korat::datapath {

struct Carrier {
  std::string id;   // "": the system does not say
  double most = 0;  // bytes / s, 0: it does not say
};
Carrier gpu_link();            // of the card this process runs on: the narrowest hop up to the processor
Carrier drive_of(uint64_t dev);  // of a file's st_dev; a raid 0 carries what its members do together
Carrier ram_of();              // the processor and how much there is: the system tells no more without privileges
Carrier gpu_itself(const char* what);  // the card and a kind of work on it

class Learnt {
 public:
  enum Kind { Link, Gpu };
  static constexpr int kWindows = 32;
  static constexpr double kWindow = 0.5;  // s
  Learnt(Kind k, Carrier c, double guess);  // guess: what holds until anything was seen, by it or in an earlier run
  // A transfer (work) at `rate`. now: seconds of any clock that only runs forward
  void saw(double rate, double now);
  void saw(double rate);
  void once(double rate);  // a measurement of its own: counts as a window
  int windows() const;     // how many there are, this run's and earlier ones'
  double get() const;
  bool known() const;  // anything was seen, now or in an earlier run
  const Carrier& carrier() const { return c_; }

 private:
  const Kind kind_;
  const Carrier c_;
  const double guess_;
  mutable std::mutex mu_;
  std::vector<double> w_;  // the last windows' means, the oldest first
  double began_ = -1, sum_ = 0;
  int n_ = 0;
  void close();
};

// The file it is kept in ($KORAT_RATES, else rates.txt in Korat's cache folder; "0": nowhere): a line a carrier, its last windows
std::string rates_file();

}  // namespace korat::datapath
