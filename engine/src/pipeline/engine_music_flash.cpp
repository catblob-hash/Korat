// ACE-Music V1 Flash as the command "music" with "flash" in it: a planner (llm/planner.h over llm/loop.cpp) writes a song's plan, its score and its music tokens; a DiT (models/ace_flash_dit.h)
// makes latents of the tokens window by window, a decoder (models/ace_flash_decoder.h) the sound. A job runs alone; the models stay until something needs the room.
//
// Every job:  {"cmd": "music", "id", "flash": {"lm": folder of the planner (config.json, model.safetensors, loop/), "dit": dit/weights.safetensors, "decoder": decoder/weights.safetensors,
//                                              "text": the file with the two text encoders (default: "dit"),
//                                              "drafter": folder of the drafter or none (llm/draft.h: "song" only; the same distribution, another song for a seed),

//                                              ComfyUI's one file, or audio.cpp's GGUF: its path in "lm", "dit" and "decoder"; Serveurperso's GGUF files a part each,
//                                              its -tokenizer- as "lora" and "projector" of a "listener"
//              "loops": 1 | 2 | 3 (rounds of the planner's middle layers; default: as its files say, 2),
//              "precision": {"lm": {w, a}, "text": {w, a}, "dit": {w, a}},          defaults: as stored (the decoder: fp16)
//              "op": "write" | "song" | "listen" | "encode"}
//
// "op": "write": one stage of text (the plan, the score)
//   "tokens": [everything before the stage], "done": [what it has already, e.g. given fields: it goes on behind them],
//   "limit": tokens it may have in all, "ids": [from, to) it may write, "stops": [ids that end it (they are not returned)],
//   "until": "</abc>" (a text that ends it; the tokens up to and with the one that completes it are returned), "tokenizer": path of tokenizer.json (with "until"),
//   "sampling": {"temperature": 1, "top_k": 30, "top_p": .9, "penalty": 1, "window": 0}, "seed": n
//   events: {"event": "tokens", "tokens": [new ones]};  done: {"event": "done", "tokens": [all, "done" too], "why": "stop" | "until" | "length", "stop": id, "timings"}
//
// "op": "song": the music tokens and their sound
//   "tokens": [everything before the stage], "first": id of music token 0, "codes": how many there are (32768), "stops", "limit": frames at most (25 a second), "sampling" (defaults
//   temperature 1, top_k 100, top_p .95, penalty 1.2, window 50), "seed" (of the tokens; the noise's: "noise_seed", default the same);
//   or "music": [music tokens 0 .. of the whole song]: nothing is planned (a song made anew from its tokens, tokens of a recording)
//   "prompt": [tokens of the DiT's description text], "lyrics": [.. of its lyrics text],
//   "solver": "midpoint" | "euler" | "ab3", "steps": 16, "shift": 1,
//   "streaming": true (windows of 768 frames as the tokens come, 512 new ones each; "redo": 16 | 12 | 32: frames that go over from one window to the next; "hold": 256: frames
//                at a window's end whose sound waits for the next. Sooner than the makers': "first_window": 256 with "hold" of 48 or so: the first sound after 256 tokens, not 768) | false: all frames in one pass once they are there,
//                (where the planner, the DiT and the decoder do not fit the card together, all tokens come first and then the windows: 8 GB in bf16)
//   "from": {"tokens": [the music tokens kept, an even number], "latent": path [frames][128] fp32, "sound": path of the song's raw samples}: goes on behind the first so many frames
//           of an earlier song (its words, plan and tokens before them are in "tokens" as they were); the new song's file begins with them,
//   "output": path (raw fp32, two values a sample, 48 kHz), "latent": path to write the latent to (or none)
//   events: {"event": "stage", "stage": "load_planner" | "text" | "load_dit" | "load_decoder" | "song"}, {"event": "music", "tokens": [new ones], "frames": so far},
//           {"event": "step", "step", "total", "ms"} of a window's evaluations, {"event": "sound", "samples": so far in the file}, {"event": "note", "message"}
//   done: {"event": "done", "output", "samples", "sample_rate": 48000, "channels": 2, "tokens": [all music tokens], "why": "stop" | "length", "timings"}
//
// "op": "listen": the music tokens of a sound (for "music" of a song made anew, or "from"), by the planner with the weights of HoppouAI's audio tokenizer (its LoRA, its projector;
//   the planner in bf16, two rounds of the loop)
//   "listener": {"lora", "projector": paths}, "latent": path [frames][128] fp32, "tokens": [the prompt before the frames], "tail": [between them and the answer], "first", "codes"
//   events: {"event": "step", "step": frames done, "total": frames};  done: {"event": "done", "tokens": [music tokens 0 .., one a frame], "timings"}
//
// "op": "encode": the latent of a recording (for "listen", and for "from" of a song that goes on behind it), by the MS2 encoder
//   "encoder": path, "sound": path (raw fp32, two values a sample, 48 kHz), "latent": path to write [frames][128] fp32 to (a frame: 1920 samples, the last one filled up)
//   events: {"event": "step", "step": frames done, "total": frames};  done: {"event": "done", "frames", "latent", "timings"}
// A cancelled job: {"event": "cancelled"}; what a song has given out so far stays in its file.
//
// A run of one token (16 with a penalty, 250 without) is a planner that hangs: it goes on from before the run with other draws, three times at most (as the makers').
#include <cmath>
#include <filesystem>
#include <fstream>
#include "llm/draft.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "llm/planner.h"
#include "models/ace_flash_decoder.h"
#include "models/ace_flash_dit.h"
#include "models/ace_flash_encoder.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/flash_song.h"
#include "pipeline/job_files.h"
#include "runtime/runtime.h"
#include "runtime/sched/gemm.h"

namespace korat {

namespace fs = std::filesystem;

struct FlashModels {
  std::unique_ptr<llm::Model> lm;
  std::string lm_key, lm_path;
  std::unique_ptr<llm::Drafter> draft;  // made for `lm` and a stage's tokens
  std::string draft_key;
  bool writing = false;                 // a stage is under way: the planner may give its layers' room, but not go
  void drop_lm() {
    if (writing) return;
    draft.reset();
    draft_key.clear();
    lm.reset();
    lm_key.clear();
    lm_bytes = 0;
  }
  size_t lm_bytes = 0;
  AceFlashDit dit;
  std::vector<LoraSpec> dit_loras;
  AceFlashDecoder dec;
  AceFlashEncoder enc;
  std::list<std::pair<std::string, std::vector<float>>> texts;  // conditions of the last songs
};

namespace {
struct Writing {
  bool& on;
  explicit Writing(bool& b) : on(b) { on = true; }
  ~Writing() { on = false; }
};
constexpr int kContext = 24576, Z = kFlashLatent;

size_t file_bytes(const std::string& p) {
  return (size_t)pak::bytes_of(p);
}
std::vector<LoraSpec> loras_of(const json& files, const char* key) {
  std::vector<LoraSpec> v;
  for (auto& l : files.value(key, json::array())) v.push_back({l.at("path").get<std::string>(), l.value("strength", 1.f)});
  return active_loras(v);
}
// a DiT's layers on the card, about
size_t dit_bytes(const std::string& path, const WConv& conv) {
  const SafeTensors st(path);
  size_t n = 0;
  for (auto& [name, t] : st.all()) {
    if (name.rfind("model.", 0) != 0 || name.find("layers.") == std::string::npos) continue;
    n += t.shape.size() == 2 && t.nbytes >= t.numel() * 2 ? (size_t)t.numel() * conv.bits() / 8 : t.nbytes;
  }
  return n + ((size_t)64 << 20);
}
std::string lm_file(const std::string& p) { return fs::is_directory(fs::u8path(p)) ? p + "/model.safetensors" : p; }
std::vector<float> read_raw(const std::string& p, size_t from, size_t most) {  // values
  std::ifstream f(fs::u8path(p), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read %s", p.c_str());
  const size_t have = (size_t)f.tellg() / 4;
  std::vector<float> v(from < have ? std::min(most, have - from) : 0);
  f.seekg((std::streamoff)(from * 4));
  f.read((char*)v.data(), (std::streamsize)(v.size() * 4));
  if (!f) FAIL("cannot read %s", p.c_str());
  return v;
}
// ComfyUI's one file (and audio.cpp's, whose names are read as that one's: core/gguf.cpp) has no config.json: the planner in it, by its shapes
std::string lm_config(const std::string& path) {
  if (fs::is_directory(fs::u8path(path))) return "";
  const SafeTensors st(path);
  if (const std::string own = st.meta("acemusic-lm.config_json"); !own.empty()) return own;  // (Serveurperso's GGUF)
  const std::string p = "text_encoders.lm.";
  if (!st.has(p + "embed_tokens.weight")) return "";
  int L = 0;
  json kinds = json::array();
  for (; st.has(p + strf("layers.%d.input_layernorm.weight", L)); L++) kinds.push_back(st.has(p + strf("layers.%d.linear_attn.A_log", L)) ? "linear_attention" : "full_attention");
  const auto& e = st.info(p + "embed_tokens.weight").shape;
  json t{{"model_type", "qwen3_5_text"}, {"hidden_size", e.at(1)}, {"vocab_size", e.at(0)}, {"num_hidden_layers", L}, {"layer_types", kinds}, {"num_attention_heads", 8}, {"num_key_value_heads", 2},
         {"head_dim", 256}, {"intermediate_size", st.info(p + "layers.0.mlp.gate_proj.weight").shape.at(0)}, {"linear_num_key_heads", 16}, {"linear_num_value_heads", 16}, {"linear_key_head_dim", 128},
         {"linear_value_head_dim", 128}, {"linear_conv_kernel_dim", 4}, {"rms_norm_eps", 1e-6}, {"tie_word_embeddings", true}, {"partial_rotary_factor", .25}, {"eos_token_id", 248044},
         {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 1e7}, {"partial_rotary_factor", .25}}}};
  return json{{"model_type", "qwen3_5"}, {"text_config", t}, {"tie_word_embeddings", true}}.dump();
}
}  // namespace

bool Engine::flash_loaded() const { return flash_ && (flash_->lm || flash_->dit.loaded() || flash_->dec.loaded()); }
std::string Engine::flash_path() const { return flash_ && flash_->dit.loaded() ? flash_->dit.path() : ""; }

void Engine::unload_flash() {
  if (!flash_) return;
  flash_->drop_lm();
  flash_->dit.unload();
  flash_->dit.unload_text();
  flash_->dec.unload();
  flash_->enc.unload();
  flash_->texts.clear();
}

void Engine::register_flash() {
  flash_ = std::make_shared<FlashModels>();
  using M = datapath::VramGov::Model;
  FlashModels* f = flash_.get();
  vram_.add(M{"flash_text", "Flash's text encoders", [f] { return f->dit.text_loaded(); }, [f] { return f->dit.text_bytes(); }, [f] { return &f->dit.prompt_tower().weights(); }, true, nullptr, [f] { f->dit.unload_text(); }});
  vram_.add(M{"flash_lm", "Flash's planner", [f] { return (bool)f->lm; }, [f] { return f->lm_bytes + (f->draft ? f->draft->bytes() : 0); }, [f]() -> datapath::WeightStream* { return f->lm ? &f->lm->weights() : nullptr; }, false, nullptr,
              [f] { f->drop_lm(); }});
  vram_.add(M{"flash", "Flash DiT", [f] { return f->dit.loaded(); }, [f] { return f->dit.bytes(); }, [f] { return &f->dit.tower().weights(); }, false, nullptr, [f] { f->dit.unload(); }});
  vram_.add(M{"flash", "Flash's decoder", [f] { return f->dec.loaded(); }, [f] { return f->dec.bytes() + f->enc.bytes(); }, nullptr, false, nullptr, [f] { f->dec.unload(); f->enc.unload(); }});
}

void Engine::music_flash(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total, t;
  json timings = json::object();
  auto lap = [&](const char* name) { timings[name] = t.ms(); t.reset(); };
  const json& files = job.at("flash");
  const json P = job.value("precision", json::object());
  const StagePrec pl = parse_stage(P, "lm", kAutoDefault), pd = parse_stage(P, "dit", kAutoDefault), pt = parse_stage(P, "text", kAutoDefault);
  const sched::FreeRounding free_rounds(pl.free || pd.free || pt.free);
  const std::string op = job.value("op", std::string("song"));
  if (op != "write" && op != "song" && op != "listen" && op != "encode") FAIL("no operation %s of this model", op.c_str());

  // ---- what the planner is asked ----
  llm::SongStage ask;
  const bool write = op == "write", listen = op == "listen", encode = op == "encode";
  std::vector<int> codes;
  const bool given = !write && !listen && !encode && job.contains("music") && !job["music"].is_null();
  const int first = job.value("first", 248077), count = job.value("codes", 32768);
  const json from = write || listen || encode ? json() : job.value("from", json());
  if (given) codes = job["music"].get<std::vector<int>>();
  else if (!listen && !encode) {
    const json s = job.value("sampling", json::object());
    ask.prefix = job.at("tokens").get<std::vector<int>>();
    ask.stops = job.value("stops", std::vector<int>());
    ask.limit = job.at("limit").get<int>();
    ask.temperature = s.value("temperature", 1.f);
    ask.top_k = s.value("top_k", write ? 30 : 100);
    ask.top_p = s.value("top_p", write ? .9f : .95f);
    ask.penalty = s.value("penalty", write ? 1.f : 1.2f);
    ask.window = s.value("window", write ? 0 : 50);
    ask.seed = job.value("seed", (uint64_t)0);
    if (!(ask.temperature > 0.f) || ask.top_k < 0 || !(ask.top_p > 0.f) || ask.top_p > 1.f || !(ask.penalty >= 1.f) || ask.window < 0) FAIL("sampling: numbers out of range");
    if (write) {
      const std::vector<int> r = job.at("ids").get<std::vector<int>>();
      if (r.size() != 2) FAIL("\"ids\" has a first token and the one behind the last");
      ask.from = r[0]; ask.to = r[1];
      ask.done = job.value("done", std::vector<int>());
    } else {
      ask.from = first; ask.to = first + count;
      if (!from.is_null()) {
        codes = from.at("tokens").get<std::vector<int>>();
        for (int c : codes) ask.done.push_back(first + c);
      }
    }
    if (ask.limit < 1 || (int)ask.done.size() > ask.limit) FAIL("a stage of at most %d tokens that has %zu", ask.limit, ask.done.size());
  }
  for (int c : codes) if (c < 0 || c >= count) FAIL("music token %d of %d", c, count);

  Exclusive ex(*this);
  FlashModels& F = *flash_;
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- the parts, as a job comes to them ----
  auto need_lm = [&] {
    const std::string path = files.at("lm").get<std::string>();
    const int loops = listen ? 2 : job.value("loops", 0);
    std::vector<LoraSpec> loras;
    if (listen) loras.push_back({job.at("listener").at("lora").get<std::string>(), 1.f});
    else loras = loras_of(files, "lm_loras");
    std::string key = path + "|" + stage_key(pl) + "|" + std::to_string(loops);
    for (const LoraSpec& l : loras) key += strf("|%s*%g", l.path.c_str(), l.strength);
    if (F.lm && F.lm_key == key) return;
    t.reset();
    ev({{"event", "stage"}, {"stage", "load_planner"}});
    F.drop_lm();
    llm::LoadOpts o;
    o.dense = o.head = pl;
    o.max_seqs = 1;
    o.max_ctx = kContext;
    o.kv_tokens = kContext;
    o.prefix_ram = 0;
    o.loops = loops;
    o.merged = loras;
    o.vram_reserve = (size_t)512 << 20;
    // its matrices once more, for the time of the load, the pages of its keys and values, the table of the loop's first states
    const size_t bytes = file_bytes(lm_file(path));
    const bool one = !fs::is_directory(fs::u8path(path));
    make_room(std::min(bytes, (size_t)4 << 30) + (one ? 0 : bytes / 8) + ((size_t)1 << 30), "flash_lm");
    sync();
    const size_t before = device_free_mem();
    auto m = std::make_unique<llm::Model>();
    {  // (a language model places its own matrices, as in korat-llm)
      struct Off {
        const bool was = sched::enc_asm();
        Off() { sched::set_enc_asm(false); }
        ~Off() { sched::set_enc_asm(was); }
      } off;
      m->load(path, lm_config(path), o);
    }
    sync();
    device_trim();
    const size_t after = device_free_mem();
    F.lm = std::move(m);
    F.lm_key = key;
    F.lm_path = path;
    F.lm_bytes = before > after ? before - after : 0;
    timings["load_planner_ms"] = t.ms();
  };

  const std::string dec = files.value("decoder", std::string());
  auto need_decoder = [&] {
    if (F.dec.loaded() && F.dec.path() == dec) return;
    t.reset();
    ev({{"event", "stage"}, {"stage", "load_decoder"}});
    F.dec.unload();
    make_room(F.dec.weight_bytes(dec) + AceFlashDecoder::work_bytes(AceFlashDecoder::kChunk), "flash");
    F.dec.load(dec);
    timings["load_decoder_ms"] = t.ms();
  };

  if (encode) {
    const std::string to = job.at("latent").get<std::string>(), path = job.at("encoder").get<std::string>();
    const std::vector<float> sound = read_raw(job.at("sound").get<std::string>(), 0, (size_t)-1);
    if (sound.empty() || sound.size() % 2) FAIL("the recording has %zu numbers", sound.size());
    need_decoder();
    t.reset();
    if (F.enc.path() != path) {
      ev({{"event", "stage"}, {"stage", "load_encoder"}});
      F.enc.load(path);
    }
    vram_.phase_room(AceFlashEncoder::work_bytes(), "flash", "the MS2 encoder");
    lap("load_encoder_ms");
    ev({{"event", "stage"}, {"stage", "encode"}});
    std::vector<float> z;
    with_room("the MS2 encoder", nullptr, [&] {
      z = F.enc.encode(sound, F.dec, [&](int done, int of) {
        ev({{"event", "step"}, {"step", done}, {"total", of}});
        return !cancel;
      });
    });
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    write_whole(to, z);
    lap("encode_ms");
    timings["total_ms"] = total.ms();
    ev({{"event", "done"}, {"latent", to}, {"frames", z.size() / Z}, {"timings", timings}});
    return;
  }

  if (write) {
    const std::string until = job.value("until", std::string());
    std::shared_ptr<const std::vector<std::string>> texts;
    if (!until.empty()) texts = llm::tokenizer_texts(job.at("tokenizer").get<std::string>());
    need_lm();
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    t.reset();
    const char* why = "length";
    const Writing writing(F.writing);
    std::vector<int> all, fresh;
    int stop = -1;
    with_room("Flash's planner", nullptr, [&] {
      if (!all.empty()) FAIL("the card has no room to go on");
      llm::SongWriter w(*F.lm, ask);
      std::string tail;
      for (int k : ask.done) if (texts && k < (int)texts->size()) tail += (*texts)[k];
      Timer beat;
      for (int k; !cancel && (k = w.next()) >= 0;) {
        fresh.push_back(k);
        if (texts) {
          tail += k < (int)texts->size() ? (*texts)[k] : std::string();
          if (tail.find(until) != std::string::npos) { why = "until"; break; }
          if (tail.size() > until.size() + 64) tail.erase(0, tail.size() - until.size());
        }
        if (beat.ms() > 100) {
          ev({{"event", "tokens"}, {"tokens", fresh}});
          fresh.clear();
          beat.reset();
        }
      }
      all = w.tokens();
      if (w.stopped()) why = "stop", stop = w.stop();
      timings["read_ms"] = w.stats.read_ms;
      timings["write_ms"] = w.stats.write_ms;
      timings["tokens"] = w.stats.steps;
    });
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    if (!fresh.empty()) ev({{"event", "tokens"}, {"tokens", fresh}});
    timings["total_ms"] = total.ms();
    ev({{"event", "done"}, {"tokens", all}, {"why", why}, {"stop", stop}, {"timings", timings}});
    return;
  }

  if (listen) {
    llm::SongEar e;
    e.head = job.at("tokens").get<std::vector<int>>();
    e.tail = job.at("tail").get<std::vector<int>>();
    e.first = first;
    e.codes = count;
    const std::vector<float> latent = read_raw(job.at("latent").get<std::string>(), 0, (size_t)-1);
    need_lm();
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    t.reset();
    ev({{"event", "stage"}, {"stage", "listen"}});
    const Writing writing(F.writing);
    std::vector<int> all;
    with_room("Flash's listener", nullptr, [&] {
      all = llm::song_tokens(*F.lm, job.at("listener").at("projector").get<std::string>(), e, latent, [&](int done, int of) {
        ev({{"event", "step"}, {"step", done}, {"total", of}});
        return !cancel;
      });
    });
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    lap("listen_ms");
    timings["total_ms"] = total.ms();
    ev({{"event", "done"}, {"tokens", all}, {"timings", timings}});
    return;
  }

  // ---- a song ----
  FlashSolver solver;
  solver.kind = job.value("solver", solver.kind);
  solver.steps = job.value("steps", solver.steps);
  solver.shift = job.value("shift", solver.shift);
  if ((solver.kind != "midpoint" && solver.kind != "euler" && solver.kind != "ab3") || solver.steps < 1 || solver.steps > 1000 || !(solver.shift > 0.f)) FAIL("no solver %s with %d steps", solver.kind.c_str(), solver.steps);
  const bool streaming = job.value("streaming", true);
  const int first_window = job.value("first_window", kFlashWindow), redo = job.value("redo", 16), hold = job.value("hold", kFlashContext);
  if ((first_window != kFlashWindow && first_window != kFlashContext) || redo < 0 || redo > kFlashContext) FAIL("a first window of %d frames, %d frames that go over", first_window, redo);
  if (hold < redo + 16 || hold > kFlashContext) FAIL("%d frames held back of a window: between %d and %d", hold, redo + 16, kFlashContext);
  const uint64_t noise_seed = job.value("noise_seed", job.value("seed", (uint64_t)0));
  const std::string out = job.at("output").get<std::string>(), latent_out = job.value("latent", std::string());
  std::vector<int> words[2] = {job.at("prompt").get<std::vector<int>>(), job.at("lyrics").get<std::vector<int>>()};
  for (int k = 0; k < 2; k++) {
    if (words[k].empty()) FAIL("\"%s\" has no tokens", k ? "lyrics" : "prompt");
    if (words[k].size() > (k ? 2048u : 512u)) words[k].resize(k ? 2048 : 512);   // (as the makers cut them)
  }
  const int text_rows = (int)(words[0].size() + words[1].size()) + 2;
  const std::string dit = files.at("dit").get<std::string>(), text = files.value("text", dit);

  auto need_dit = [&](int rows) {
    const WConv conv = pd.conv();
    const size_t work = AceFlashDit::work_bytes(rows);
    const std::vector<LoraSpec> loras = loras_of(files, "dit_loras");
    if (!F.dit.loaded() || F.dit.path() != dit || !(F.dit.conv() == conv) || F.dit_loras != loras) {
      t.reset();
      ev({{"event", "stage"}, {"stage", "load_dit"}});
      F.dit.unload();
      make_room(dit_bytes(dit, conv) + work, "flash");
      with_room("Flash DiT", nullptr, [&] {
        F.dit.load(dit, conv, work, rows);
        F.dit_loras.clear();
        F.dit.tower().adapt(loras);
      });
      F.dit_loras = loras;
      timings["load_dit_ms"] = timings.value("load_dit_ms", 0.0) + t.ms();
    } else {
      vram_.fit(F.dit.tower().weights(), work, "flash", "Flash DiT");
    }
    F.dit.set_act(pd.act(F.dit.tower().weight_type()));
  };
  // the texts' rows in front of the frames: the encoders run once a song and make room for the rest
  const std::string text_key = dit + "|" + text + "|" + stage_key(pt) + "|" + hex(fnv(words[0].data(), words[0].size() * 4)) + hex(fnv(words[1].data(), words[1].size() * 4)) + strf("x%zu", words[0].size());
  std::vector<float> cond;
  auto need_text = [&] {
    if (!cond.empty()) return;
    for (auto& [k, v] : F.texts) if (k == text_key) { cond = v; return; }
    need_dit(text_rows + kFlashWindow);   // (its projections make the rows)
    t.reset();
    ev({{"event", "stage"}, {"stage", "text"}});
    const WConv conv = pt.conv();
    const size_t work = FlashTower::work_bytes(1024, 3584, 2048);
    const SafeTensors st(text);
    size_t bytes = 0;
    for (auto& [n, i] : st.all()) if (n.find("prompt_encoder.") != std::string::npos || n.find("lyrics_encoder.") != std::string::npos) bytes += n.find("embed_tokens") == std::string::npos ? i.nbytes : 0;
    if (!F.dit.text_loaded() || !(F.dit.text_conv() == conv)) {
      F.dit.unload_text();
      make_room(bytes + work, "flash");
    }
    with_room("Flash's text encoders", &F.dit.prompt_tower().weights(), [&] {
      F.dit.load_text(text, conv, work);
      F.dit.set_text_act(pt.act(F.dit.prompt_tower().weight_type()));
      cond = F.dit.condition(words[0], words[1]);
    });
    F.texts.emplace_front(text_key, cond);
    if (F.texts.size() > 8) F.texts.pop_back();
    timings["text_ms"] = t.ms();
  };

  std::ofstream file(fs::u8path(out), std::ios::binary);
  if (!file) FAIL("cannot write %s", out.c_str());
  int64_t samples = 0;
  double first_sound = 0, dit_ms = 0, dec_ms = 0;
  int evaluations = 0, windows = 0;
  auto give = [&](const std::vector<float>& x) {
    if (x.empty()) return;
    file.write((const char*)x.data(), (std::streamsize)(x.size() * 4));
    file.flush();
    if (!file) FAIL("cannot write %s (is the disk full?)", out.c_str());
    if (!samples) first_sound = total.ms();
    samples += (int64_t)x.size() / 2;
    ev({{"event", "sound"}, {"samples", samples}});
  };

  // the latents of a window's tokens [0, n); rows - n more frames stand behind them in its pass
  auto denoise = [&](const int* tokens, int n, int rows, const std::vector<float>& known, int locked, const std::vector<float>& noise) {
    std::vector<float> rest, x;
    for (int i = n; i < rows; i++) rest.insert(rest.end(), F.dit.silence(i), F.dit.silence(i) + Z);
    with_room("Flash DiT", &F.dit.tower().weights(), [&] {
      const AceFlashDit::Window w = F.dit.window(cond, tokens, n, rows);
      Timer beat;
      int k = 0;
      x = flash_denoise(solver, n, known, locked, noise, rest, [&](const std::vector<float>& state, float at, std::vector<float>& v) {
        if (cancel) return false;
        F.dit.forward(w, state.data(), at, v.data());
        evaluations++;
        ev({{"event", "step"}, {"step", ++k}, {"total", solver.evaluations()}, {"ms", beat.ms()}});
        beat.reset();
        return true;
      });
    });
    for (float q : x) if (!std::isfinite(q)) FAIL("the DiT gave numbers that are none");
    return x;
  };

  FlashTimeline line(redo, first_window, hold);
  if (!from.is_null()) {
    const int n = (int)codes.size();
    if (n < 2 || n % 2) FAIL("a song goes on behind an even number of frames, not %d", n);
    std::vector<float> l = read_raw(from.at("latent").get<std::string>(), 0, (size_t)n * Z);
    if (l.size() != (size_t)n * Z) FAIL("the earlier song's latent has %zu frames, not %d", l.size() / Z, n);
    const std::string sound = from.at("sound").get<std::string>();
    if (fs::u8path(sound) == fs::u8path(out)) FAIL("the new song needs a file of its own");
    const std::vector<float> kept = read_raw(sound, 0, (size_t)n * kFlashSamples * 2);
    if (kept.size() != (size_t)n * kFlashSamples * 2) FAIL("the earlier song's sound ends before frame %d", n);
    line.branch(std::move(l), read_raw(sound, kept.size(), (size_t)kFlashContext * kFlashSamples * 2));
    give(kept);
    first_sound = 0;
  }

  // one window: false where the job was cancelled
  auto render = [&](const FlashWindow& w) {
    need_text();
    need_dit(text_rows + kFlashWindow);
    t.reset();
    std::vector<float> noise = flash_noise(kFlashWindow, noise_seed);
    const int n = w.end - w.start;
    noise.resize((size_t)n * Z);
    const std::vector<float> x = denoise(&codes[w.start], n, n, line.reference(w), w.locked(), noise);
    dit_ms += t.ms();
    if (x.empty()) return false;
    need_decoder();
    vram_.phase_room(AceFlashDecoder::work_bytes(n), "flash", "Flash's decoder");
    t.reset();
    const int64_t base = (int64_t)w.start * kFlashSamples;
    int64_t begin = line.given();
    std::vector<float> sound;
    bool early = line.fresh() && w.stable() > 0;  // the song's first samples go out with the decoder's first piece
    with_room("Flash's decoder", nullptr, [&] {
      sound.clear();
      const int64_t start = begin;
      F.dec.pieces(x.data(), n, start - base, [&](const std::vector<float>& p) {
        if (early) {
          early = false;
          const int64_t k = std::min<int64_t>((int64_t)p.size() / 2, w.stable());
          give(std::vector<float>(p.begin(), p.begin() + k * 2));
          line.early(k);
          begin = k;
          sound.assign(p.begin() + k * 2, p.end());
        } else {
          sound.insert(sound.end(), p.begin(), p.end());
        }
        return !cancel;
      });
    });
    dec_ms += t.ms();
    if (cancel) return false;
    for (float q : sound) if (!std::isfinite(q)) FAIL("the decoder gave numbers that are none");
    give(line.accept(w, x, std::move(sound), begin));
    windows++;
    return true;
  };

  // ---- the tokens, and windows as soon as they are there ----
  const char* why = "length";
  double plan_ms = 0;
  auto cancelled = [&] {
    file.close();
    ev({{"event", "cancelled"}});
  };
  auto windows_of = [&](int have, bool closed) {
    FlashWindow w;
    while (line.next(have, closed, w)) if (!render(w)) return false;
    return true;
  };
  if (given) {
    if (codes.empty()) FAIL("a song without music tokens");
    if (streaming && !windows_of((int)codes.size(), true)) return cancelled();
  } else {
    need_lm();
    if (cancel) return cancelled();
    ev({{"event", "stage"}, {"stage", "song"}});
    llm::Drafter* drafter = nullptr;
    if (const std::string d = files.value("drafter", std::string()); !d.empty()) {
      const llm::Model::Run run = llm::SongRule(ask).run();
      const std::string key = d + strf("|%d+%d", run.lo, run.n);
      if (!F.draft || F.draft_key != key) {
        t.reset();
        F.draft.reset();
        F.draft_key.clear();
        make_room(file_bytes(d + "/model.safetensors") / 2 + ((size_t)512 << 20), "flash_lm");  // (its table and head are the planner's)
        auto x = std::make_unique<llm::Drafter>();
        x->load(d, *F.lm, run);
        F.draft = std::move(x);
        F.draft_key = key;
        timings["load_drafter_ms"] = t.ms();
      }
      drafter = F.draft.get();
    }
    std::optional<Writing> writing(F.writing);
    // A planner that gave its layers' room to the others would read them from RAM for every token: where the parts do not all fit, the song is planned first
    bool together = streaming;
    if (streaming) {
      const size_t have = device_free_mem() + F.dit.bytes() + F.dec.bytes();
      const size_t want = dit_bytes(dit, pd.conv()) + F.dec.weight_bytes(dec) + std::max(AceFlashDit::work_bytes(text_rows + kFlashWindow), AceFlashDecoder::work_bytes(AceFlashDecoder::kChunk)) + datapath::VramGov::kMargin;
      together = have > want;
      if (!together) LOGI("Flash: the planner and the DiT do not fit together (%.1f of %.1f GiB free): the song is planned first", have / 1073741824.0, want / 1073741824.0);
    }
    std::unique_ptr<llm::SongWriter> w;
    with_room("Flash's planner", nullptr, [&] { w = std::make_unique<llm::SongWriter>(*F.lm, ask, drafter); });
    const int hang = ask.penalty > 1.f && ask.window > 0 ? 16 : 250;
    int again = 0, told = (int)codes.size(), run = 0;
    Timer beat;
    for (;;) {
      Timer step;
      const int k = w->next();
      plan_ms += step.ms();
      if (cancel) return cancelled();
      const bool over = k < 0;
      if (!over) {
        run = !codes.empty() && codes.back() == k - first ? run + 1 : 1;
        codes.push_back(k - first);
        if (run >= hang) {
          if (again == 3) FAIL("the planner writes one token again and again (%d), also with other draws: another precision or another seed may help", k - first);
          again++;
          codes.resize(codes.size() - run);
          ev({{"event", "note"}, {"message", strf("music token %d came %d times in a row; the song goes on from before", k - first, run)}});
          w->rewind((int)codes.size(), ask.seed + again);
          run = 0;
          for (size_t i = codes.size(); i-- && codes[i] == codes.back();) run++;
          told = std::min(told, (int)codes.size());
          continue;
        }
      }
      // (a run at the end may be taken back)
      const int safe = over ? (int)codes.size() : (int)codes.size() - run;
      if (safe > told && (over || beat.ms() > 200)) {
        ev({{"event", "music"}, {"tokens", std::vector<int>(codes.begin() + told, codes.begin() + safe)}, {"frames", safe}});
        told = safe;
        beat.reset();
      }
      if (together && !over && safe >= line.wanted() && !windows_of(safe, false)) return cancelled();
      if (over) {
        if (w->stopped()) why = "stop";
        timings["plan_read_ms"] = w->stats.read_ms;
        timings["plan_passes"] = w->stats.steps;
        timings["plan_tokens"] = w->tokens().size() - ask.done.size();
        if (w->stats.rounds) timings["guesses"] = w->stats.guesses, timings["guesses_kept"] = w->stats.kept;
        break;
      }
    }
    w.reset();
    writing.reset();
    if (codes.empty()) FAIL("the planner ended the song before its first token");
    if (streaming && !windows_of((int)codes.size(), true)) return cancelled();
  }
  if (streaming) {
    give(line.finish());
  } else {
    const int n = (int)codes.size(), rows = n + n % 2;
    if (!from.is_null()) FAIL("a song that goes on is rendered window by window");
    need_text();
    need_dit(text_rows + rows);
    t.reset();
    const std::vector<float> x = denoise(codes.data(), n, rows, {}, 0, flash_noise(n, noise_seed));
    dit_ms = t.ms();
    if (x.empty()) return cancelled();
    need_decoder();
    vram_.phase_room(AceFlashDecoder::work_bytes(n), "flash", "Flash's decoder");
    t.reset();
    bool some = false;
    with_room("Flash's decoder", nullptr, [&] {
      if (some) FAIL("the card has no room to go on");
      F.dec.pieces(x.data(), n, 0, [&](const std::vector<float>& p) { some = true; give(p); return !cancel; });
    });
    dec_ms = t.ms();
    if (cancel) return cancelled();
    if (!latent_out.empty()) write_whole(latent_out, x);
    windows = 1;
  }
  file.close();
  if (!file) FAIL("cannot write %s (is the disk full?)", out.c_str());
  if (streaming && !latent_out.empty()) write_whole(latent_out, line.latent());
  timings["plan_ms"] = plan_ms;
  timings["dit_ms"] = dit_ms;
  timings["decode_ms"] = dec_ms;
  timings["evaluations"] = evaluations;
  timings["windows"] = windows;
  if (first_sound > 0) timings["first_sound_ms"] = first_sound;
  timings["total_ms"] = total.ms();
  timings["planner"] = F.lm ? F.lm->desc() : "";
  timings["dit"] = F.dit.tower().mode_desc();
  ev({{"event", "done"}, {"output", out}, {"samples", samples}, {"sample_rate", 48000}, {"channels", 2}, {"tokens", codes}, {"why", why}, {"timings", timings}});
}

}  // namespace korat
