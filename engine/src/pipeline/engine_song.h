// Songs (YuE2): the parts of a job, held by the engine (engine_song.cpp)
#pragma once
#include <string>
#include "llm/song.h"
#include "models/sheetsage.h"
#include "models/yue2_ears.h"
#include "models/yue2_sound.h"
#include "models/yue2_vae.h"

namespace korat {

struct SongModels {
  llm::SongLm lm;
  Yue2Sound sound;
  Yue2Vae vae;
  SheetSage sheet;                     // engine_song_hear.cpp
  Yue2Ears ears;
};

// Ways through the flow from noise (t = 1) to sound (0) in n even steps, after the makers' (midpoint) and yue2.cpp's / goldhub's (the others)
enum class SongSolver { Midpoint, Euler, Heun, Ab2 };
SongSolver song_solver(const std::string& name);
inline int song_evals(SongSolver s) { return s == SongSolver::Midpoint || s == SongSolver::Heun ? 2 : 1; }

}  // namespace korat
