// ControlNets of a generate job: "controls": [{"path", "image": {path, w, h}, "mask": {path, w, h}, "strength", "start", "end"}], in the order they act. image: raw RGBA at any size (its
// middle in the shape of the picture is resized as ComfyUI does it); mask: a byte a pixel, 255 = to be made (inpainting files; none: nothing is); start, end: percent of the noise
// schedule. The files here are ControlNet-LLLite's (models/lllite.h); those with blocks of their own are models/control_net.h's.
#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include "models/lllite.h"
#include "pipeline/engine_util.h"

namespace korat {

struct LiteInputs {
  std::vector<std::string> paths;
  LiteJob job;
  std::string key;  // of what the model is with them (their files)
  explicit operator bool() const { return !paths.empty(); }
  size_t bytes = 0;  // of their conditions
};
// what needs no model: the files and their places in the job
bool has_lites(const json& job);
std::string lites_key(const json& job);  // "": none
// the conditions of a picture of W x H for a flow model of this shift (kept for the next request)
LiteInputs lite_inputs(const json& job, int W, int H, float shift);

// A SnapRef adapter's own words: which LoRAs it has, for which modes
struct SnapFile {
  std::string path, mode;
  int ref_t = 10;
  std::vector<float> row;                      // of the mode, added to the time embedding while a picture is read
  std::vector<LoraSpec> reads, draws;          // their first is the mode's plain one, the rest branches
  std::string key;
};
SnapFile snap_file(const std::string& path, const std::string& mode);
// Mix: every picture read in a mode of its own (cs | char | style; two: every character picture another character, two at most), the target seeing all of them, a style from 10 / 28 of the
// depth on. `all`: the LoRAs of all the modes together
struct SnapMix {
  SnapFile all;
  std::vector<SnapFile> modes;
  std::vector<int> of;                         // each picture's
  std::vector<float> bias;                     // .. and the logarithm of its strength
  // the strengths of all.reads for a picture, behind `own`
  std::vector<float> strengths(size_t picture, const std::vector<float>& own) const;
  int first(size_t picture, int blocks) const { return modes[of[picture]].mode == "style" ? std::min(std::max((int)std::floor(10.0 / 28 * blocks + 0.5), 0), blocks - 1) : 0; }
};
SnapMix snap_mix(const std::string& path, const std::vector<std::string>& roles, const std::vector<float>& strength, bool two);

// ... for MOSS-Image (snapref-moss/1): one reader, or two whose readings add up (character and style). The pictures each reads, by their place in the job
struct SnapReader {
  LoraSpec read, draw;
  std::vector<float> lam, role;  // [layers][heads], the gain in it; [3072]
  int step = 0;                  // of the pictures' places on the RoPE's first axis
  std::vector<int> pictures;
};
// mode: auto (what the file is made for) | cs | char | style | duo (every picture another character) | mix (the first a character, the others styles)
std::vector<SnapReader> snap_moss(const std::string& path, const std::string& mode, int pictures);

}  // namespace korat
