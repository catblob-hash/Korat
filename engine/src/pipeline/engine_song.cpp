// Songs as one command: YuE2 (llm/song.h writes the score and the codes, models/yue2_sound.h makes latents of them, models/yue2_vae.h the sound) over tokens the backend

// Job: {"cmd": "song",
//   "models": {"lm": the checkpoint (any form of models/yue2_file.h), "sound": its other half where that is a file of its own, "vae": the decoder (default: in "lm"), "vae_wide": what widens its latent (goldhub's U1 to its D256),
//              "encoder": an encoder, for a hum (default: "vae", then "lm")},
//   "precision": {"lm": {w, a}, "sound": {w, a, attn}},                       default: as stored
//   "loras": [{"path", "strength"}],                                            each to the halves it names
//   "mode": "full" | "melody" | "off",                                         (off: no score; which instruction the tokens hold is the backend's)
//   "text": [tokens up to the score], "no_words": [the same without lyrics], "bare": [the instruction alone]: the last two for guided codes,
//   "score": {"tokens": [..], "open": bool}                                     a score given: whole, or a beginning the model goes on from
//   "score_sampling" / "sampling": {"temperature", "top_p", "top_k", "penalty", "window", "min_tokens", "max_tokens"},
//   "guidance": 1 (of the codes), "words": the lyrics' own (default: the same),
//   "before": [codes]                                                          the song's beginning, which the model goes on from
//   "takes": [{"seed": n, "noise_seed": n (default: seed), "score": [tokens], "codes": [..], "latents": path}, ..]   what a take has already is not made
//   "until": "score" | "codes" | "latents" | "sound",
//   "steps": 32, "solver": "midpoint" | "euler" | "heun" | "ab2",
//   "hum": {"path": raw fp32 stereo at 48 kHz (the carrier: a sine that follows the voice), "samples": n, "at": seconds, "guidance": 1},
//   "outputs": [a path a take], "latent_outputs": [..]}
//   -> raw fp32 stereo, two values a sample, written piece by piece; latents [frames][64] fp32. Events: stage {score | codes | sound | decode}, tokens {take, stage, tokens} as they
//      are drawn, step {step, total}, sound {take, samples so far, of}; done {"takes": [{"score", "score_ended", "codes", "codes_ended", "samples", "prompt"}], "sample_rate", "timings"}
#include "pipeline/engine_song.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/torch_rng.h"

namespace korat {

namespace fs = std::filesystem;
using llm::SongLm;
using llm::SongSampling;

SongSolver song_solver(const std::string& n) {
  if (n == "midpoint") return SongSolver::Midpoint;
  if (n == "euler") return SongSolver::Euler;
  if (n == "heun") return SongSolver::Heun;
  if (n == "ab2") return SongSolver::Ab2;
  FAIL("unknown solver %s", n.c_str());
}

namespace {
constexpr int kC = Yue2Sound::kLatent;

SongSampling sampling_of(const json& j, SongSampling s) {
  if (!j.is_object()) return s;
  s.temperature = j.value("temperature", s.temperature);
  s.top_p = j.value("top_p", s.top_p);
  s.top_k = j.value("top_k", s.top_k);
  s.penalty = j.value("penalty", s.penalty);
  s.window = j.value("window", s.window);
  s.min_tokens = j.value("min_tokens", s.min_tokens);
  s.max_tokens = j.value("max_tokens", s.max_tokens);
  if (!(s.temperature >= 0 && s.temperature <= 5) || !(s.top_p > 0 && s.top_p <= 1) || s.top_k < 1 || !(s.penalty > 0) || s.window < 1 || s.window > 512 || s.min_tokens < 0 || s.max_tokens < 1)
    FAIL("sampling: numbers out of range");
  s.min_tokens = std::min(s.min_tokens, s.max_tokens);
  return s;
}

std::vector<float> read_floats(const std::string& path, int64_t n, const char* what) {
  std::ifstream f(fs::u8path(path), std::ios::binary | std::ios::ate);
  if (!f) FAIL("cannot read %s %s", what, path.c_str());
  if (n < 0) n = (int64_t)f.tellg() / 4;
  if ((int64_t)f.tellg() != n * 4) FAIL("%s %s has %lld bytes, not %lld numbers", what, path.c_str(), (long long)f.tellg(), (long long)n);
  std::vector<float> v((size_t)n);
  f.seekg(0);
  f.read((char*)v.data(), (std::streamsize)(v.size() * 4));
  if (!f) FAIL("cannot read %s %s", what, path.c_str());
  for (float x : v)
    if (!std::isfinite(x)) FAIL("%s %s holds what is no number", what, path.c_str());
  return v;
}

size_t half_bytes(const SafeTensors& st, bool nar, const WConv& conv) {  // of the layers of a half, as loaded
  size_t n = 0;
  for (auto& kv : st.all()) {
    const std::string name = yue2_name(kv.first);
    if (name.empty() || (name.find(".nar_") != std::string::npos) != nar || name.find("latent_pos") != std::string::npos || (!nar && name.find("embed_tokens") != std::string::npos)) continue;
    const TInfo& t = kv.second;
    n += (t.dt == DT::BF16 || t.dt == DT::F16 || t.dt == DT::F32) && t.shape.size() == 2 ? (size_t)t.numel() * conv.bits() / 8 : stored_gpu_bytes(st, kv.first, t);
  }
  return n;
}

// a take on its way
struct Track {
  uint64_t seed = 0, noise = 0;
  std::vector<int> score, codes;             // the score's tokens; codes from 0
  bool scored = false, coded = false, score_ended = true, codes_ended = true;
  std::vector<int> prompt;                   // text, score, start of music
  std::vector<float> z;                      // latents [T][64]
  int64_t samples = 0;
};
}  // namespace

void Engine::unload_song() {
  song_.lm.unload();
  song_.sound.unload();
  song_.vae.unload();
}

void Engine::register_song() {
  using M = datapath::VramGov::Model;
  vram_.add(M{"song_lm", "YuE2's token half", [this] { return song_.lm.loaded(); }, [this] { return song_.lm.bytes(); },
              [this]() -> datapath::WeightStream* { return song_.lm.loaded() ? &song_.lm.model().weights() : nullptr; }, false, nullptr, [this] { song_.lm.unload(); }});
  vram_.add(M{"song", "YuE2's sound half", [this] { return song_.sound.loaded(); }, [this] { return song_.sound.bytes(); }, [this] { return &song_.sound.stacks()[0]->ws(); }, false, nullptr,
              [this] { song_.sound.unload(); }});
  vram_.add(M{"song_vae", "YuE2's decoder", [this] { return song_.vae.has_decoder() || song_.vae.has_encoder(); }, [this] { return song_.vae.bytes(); }, nullptr, true, nullptr,
              [this] { song_.vae.unload(); }});
}

void Engine::song(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total, t;
  json timings = json::object();
  auto lap = [&](const char* name) {
    timings[name] = timings.value(name, 0.0) + t.ms();
    t.reset();
  };
  auto cancelled = [&] {
    if (cancel) ev({{"event", "cancelled"}});
    return (bool)cancel;
  };
  // ---- the job ----
  const json& models = job.at("models");
  const std::string lm = models.value("lm", std::string()), sound = models.value("sound", lm);
  std::string vae = models.value("vae", std::string());
  if (vae.empty()) vae = lm;
  const json P = job.value("precision", json::object());
  const StagePrec pl = parse_stage(P, "lm", kAutoDefault), ps = parse_stage(P, "sound", kAutoDefault);
  const sched::FreeRounding free_rounds(pl.free || ps.free);
  std::vector<LoraSpec> loras;
  for (auto& l : job.value("loras", json::array())) loras.push_back({l.at("path").get<std::string>(), l.value("strength", 1.f)});
  const std::string mode = job.value("mode", std::string("full")), until = job.value("until", std::string("sound"));
  if (mode != "full" && mode != "melody" && mode != "off") FAIL("unknown mode %s", mode.c_str());
  const int stop = until == "score" ? 0 : until == "codes" ? 1 : until == "latents" ? 2 : until == "sound" ? 3 : -1;
  if (stop < 0) FAIL("unknown \"until\" %s", until.c_str());
  const bool off = mode == "off";
  auto ints = [&](const char* k) { return job.contains(k) && job[k].is_array() ? job[k].get<std::vector<int>>() : std::vector<int>(); };
  const std::vector<int> text = ints("text"), no_words = ints("no_words"), bare = ints("bare"), before = ints("before");
  auto text_only = [](const std::vector<int>& v, const char* what) {
    for (int x : v)
      if (x < 0 || x >= llm::yue2::kEnd) FAIL("%s: token %d is no text", what, x);
  };
  text_only(text, "text"), text_only(no_words, "no_words"), text_only(bare, "bare");
  auto codes_ok = [](const std::vector<int>& v) {
    for (int x : v)
      if (x < 0 || x >= llm::yue2::kCodes) FAIL("code %d of %d", x, llm::yue2::kCodes);
  };
  codes_ok(before);
  const SongSampling how_score = sampling_of(job.value("score_sampling", json()), SongSampling::score());
  SongSampling how = sampling_of(job.value("sampling", json()), SongSampling());
  how.keep = off ? 3 : 1;
  const float guide = job.value("guidance", 1.f), words = job.contains("words") && job["words"].is_number() ? job["words"].get<float>() : guide;
  if (!(guide >= 0.f && guide <= 20.f) || !(words >= 0.f && words <= 20.f)) FAIL("guidance out of range");
  const bool guided = guide != 1.f || words != 1.f;
  const int steps = job.value("steps", 32);
  if (steps < 1 || steps > 1000) FAIL("%d steps", steps);
  const SongSolver solver = song_solver(job.value("solver", std::string("midpoint")));
  std::vector<int> given;
  bool open = false;
  const bool has_score = job.contains("score") && job["score"].is_object();
  if (has_score) {
    if (off) FAIL("a score needs the mode full or melody");
    given = job["score"].value("tokens", std::vector<int>());
    open = job["score"].value("open", false);
    text_only(given, "score");
    if (given.empty()) FAIL("an empty score");
  }
  const json takes = job.contains("takes") && job["takes"].is_array() ? job["takes"] : json::array({json{{"seed", 0}}});
  const size_t B = takes.size();
  if (B < 1 || B > 16) FAIL("%zu takes", B);
  std::vector<Track> tr(B);
  bool write_any = false;
  for (size_t b = 0; b < B; b++) {
    Track& k = tr[b];
    k.seed = takes[b].value("seed", (uint64_t)0);
    k.noise = takes[b].value("noise_seed", k.seed);
    if (takes[b].contains("score") && takes[b]["score"].is_array()) k.score = takes[b]["score"].get<std::vector<int>>(), k.scored = true;
    else if (has_score && !open) k.score = given, k.scored = true;
    text_only(k.score, "score");
    if (off) k.scored = true;
    if (takes[b].contains("codes") && takes[b]["codes"].is_array()) k.codes = takes[b]["codes"].get<std::vector<int>>(), k.coded = true;
    codes_ok(k.codes);
    if (k.coded && k.codes.empty()) FAIL("a take without codes");
    if (takes[b].contains("latents") && takes[b]["latents"].is_string()) {
      k.z = read_floats(takes[b]["latents"].get<std::string>(), -1, "the latents");
      if (k.z.empty() || k.z.size() % kC) FAIL("latents of %zu numbers are no frames of %d", k.z.size(), kC);
    }
    if (k.z.empty()) write_any |= !k.scored || (!k.coded && stop >= 1);
  }
  const bool any_open = std::any_of(tr.begin(), tr.end(), [](const Track& k) { return k.z.empty(); });
  if (any_open && text.empty()) FAIL("no text");
  if (guided && write_any && (bare.empty() || (words != guide && no_words.empty()))) FAIL("guided codes need the prompts without the words");
  const json outs = job.value("outputs", json::array()), latent_outs = job.value("latent_outputs", json::array());
  if (stop == 3 && outs.size() != B) FAIL("%zu outputs for %zu takes", outs.size(), B);

  auto start_of = [&](const std::vector<int>& front, const std::vector<int>& score, bool plain) {  // up to where the codes begin
    std::vector<int> v{llm::yue2::kEnd};
    v.insert(v.end(), front.begin(), front.end());
    if (!(off && plain)) {  // (without a score the makers' other prompt has not even an empty one)
      v.push_back(llm::yue2::kScore);
      v.insert(v.end(), score.begin(), score.end());
      v.push_back(llm::yue2::kScoreEnd);
    }
    v.push_back(llm::yue2::kMusic);
    return v;
  };

  // ---- tokens ----
  const int W = !guided ? 1 : words != guide ? 3 : 2;
  const WConv cl = pl.conv(WT::BF16), cs = ps.conv(WT::BF16);
  auto room_of = [&](const std::string& path, bool nar, const WConv& c) { return half_bytes(SafeTensors(path), nar, c); };
  constexpr size_t kTokenBytes = 28 * 2 * 8 * 128 * 2;  // (of the 3B; more layers: more, below)
  size_t token_bytes = kTokenBytes;
  if (any_open) {
    SafeTensors st(lm);
    if (!yue2_halves(st).tokens) FAIL("%s is no YuE2 checkpoint", lm.c_str());
    yue2_names(st);
    const Yue2Shape s = yue2_shape(st, false);
    token_bytes = (size_t)s.layers * 2 * s.kv_heads * 128 * 2;
  }
  // the token half with room for `each` tokens in each of n sequences
  auto need_lm = [&](int n, int each) {
    SongLm::Load o;
    o.prec = pl;
    o.streams = n;
    o.max_ctx = std::min(llm::yue2::kContext, (each + 64 + 4095) / 4096 * 4096);  // (in steps: songs of about one length do not load it anew)
    o.tokens = (int64_t)n * o.max_ctx;
    o.reserve = ((size_t)1 << 30) + (size_t)n * (48u << 20);
    o.loras = loras;
    if (song_.lm.serves(lm, o)) return;
    song_.lm.unload();
    const size_t weights = room_of(lm, false, cl);
    make_room(weights + (size_t)o.tokens * token_bytes + o.reserve, "song_lm");
    const int64_t room = ((int64_t)device_free_mem() - (int64_t)weights - (int64_t)o.reserve) / (int64_t)token_bytes / 64 * 64;
    if (room < o.tokens) o.most = std::max<int64_t>(room, (int64_t)n * std::min(o.max_ctx, 4096));
    song_.lm.load(lm, o);
  };
  auto stream = [&](const char* stage, const std::vector<int>& who, int budget, int sub) {
    // tokens to whoever listens, some at a time; false: cancelled
    auto held = std::make_shared<std::vector<std::vector<int>>>(who.size());
    auto n = std::make_shared<int>(0);
    return std::make_pair(
        [=, &ev, &cancel](int take, int token) {
          if (cancel) return false;
          (*held)[take].push_back(token - sub);
          if ((*held)[take].size() >= 16) {
            ev({{"event", "tokens"}, {"stage", stage}, {"take", who[take]}, {"tokens", (*held)[take]}});
            (*held)[take].clear();
          }
          if (++*n % 25 == 0) ev({{"event", "step"}, {"stage", stage}, {"step", *n}, {"total", budget * (int)who.size()}});
          return true;
        },
        [=, &ev](bool last) {
          for (size_t i = 0; last && i < who.size(); i++)
            if (!(*held)[i].empty()) ev({{"event", "tokens"}, {"stage", stage}, {"take", who[i]}, {"tokens", (*held)[i]}});
        });
  };
  // takes beside each other: as many as the card holds caches for, were every one as long as it may become
  int side = std::max(1, std::min((int)B, job.value("side", 4)));
  if (write_any) {
    const int64_t longest = std::min<int64_t>(llm::yue2::kContext, (int64_t)text.size() + (open ? given.size() : 0) + (off ? 0 : how_score.max_tokens) + (stop >= 1 ? how.max_tokens : 0) + 4096);
    const int64_t room = ((int64_t)dev().total_mem - ((int64_t)5 << 29) - (int64_t)room_of(lm, false, cl)) / (int64_t)token_bytes;
    side = (int)std::max<int64_t>(1, std::min<int64_t>(side, room / (longest * (stop >= 1 ? W : 1))));
  }
  int64_t written = 0;
  for (size_t b0 = 0; b0 < B && write_any; b0 += side) {
    std::vector<int> who;
    for (size_t b = b0; b < std::min(B, b0 + side); b++)
      if (tr[b].z.empty() && !tr[b].scored) who.push_back((int)b);
    const int budget_codes = stop >= 1 ? how.max_tokens : 0;
    if (!who.empty()) {
      ev({{"event", "stage"}, {"stage", "score"}});
      std::vector<SongLm::Take> q;
      for (int b : who) {
        SongLm::Take k;
        k.prompt = {llm::yue2::kEnd};
        k.prompt.insert(k.prompt.end(), text.begin(), text.end());
        k.prompt.push_back(llm::yue2::kScore);
        if (open) k.prompt.insert(k.prompt.end(), given.begin(), given.end());
        k.seed = tr[b].seed;
        k.given = open ? (int)given.size() : 0;
        q.push_back(std::move(k));
      }
      const int each = std::min(llm::yue2::kContext, (int)q[0].prompt.size() + how_score.max_tokens + 8 + (int)before.size() + budget_codes);
      auto s = how_score;
      s.max_tokens = std::min(s.max_tokens, llm::yue2::kContext - (int)q[0].prompt.size() - 8);
      if (s.max_tokens < 1) FAIL("text and score of %zu tokens leave no room", q[0].prompt.size());
      std::vector<SongLm::Song> r;
      with_room("YuE2's token half", nullptr, [&] {
        need_lm((int)who.size() * (stop >= 1 ? W : 1), each);
        auto [on, end] = stream("score", who, s.max_tokens, 0);
        r = song_.lm.write(SongLm::Score, q, s, 1.f, 1.f, on);
        end(!r.empty());
      });
      if (cancelled()) return;
      for (size_t i = 0; i < who.size(); i++) {
        Track& k = tr[who[i]];
        if (open) k.score = given;
        k.score.insert(k.score.end(), r[i].tokens.begin(), r[i].tokens.end());
        k.scored = true;
        k.score_ended = r[i].ended;
        written += (int64_t)r[i].tokens.size();
      }
      lap("score_ms");
    }
    if (stop < 1) continue;
    who.clear();
    for (size_t b = b0; b < std::min(B, b0 + side); b++)
      if (tr[b].z.empty() && !tr[b].coded) who.push_back((int)b);
    if (who.empty()) continue;
    ev({{"event", "stage"}, {"stage", "codes"}});
    std::vector<SongLm::Take> q;
    size_t longest = 0;
    auto with_before = [&](std::vector<int> v) {
      for (int c : before) v.push_back(llm::yue2::kCode0 + c);
      return v;
    };
    for (int b : who) {
      SongLm::Take k;
      k.prompt = with_before(start_of(text, tr[b].score, false));
      if (W == 3) k.no_words = with_before(start_of(no_words, tr[b].score, false));
      if (W > 1) k.bare = with_before(start_of(bare, tr[b].score, true));
      k.seed = tr[b].seed;
      k.given = (int)before.size();
      longest = std::max(longest, k.prompt.size());
      q.push_back(std::move(k));
    }
    SongSampling s = how;
    s.max_tokens = std::min(s.max_tokens - (int)before.size(), llm::yue2::kContext - (int)longest - 2);
    if (s.max_tokens < 1) FAIL("text, score and beginning of %zu tokens leave no room for music", longest);
    s.min_tokens = std::min(std::max(0, s.min_tokens - (int)before.size()), s.max_tokens);
    std::vector<SongLm::Song> r;
    with_room("YuE2's token half", nullptr, [&] {
      need_lm((int)who.size() * W, (int)longest + s.max_tokens + 2);
      auto [on, end] = stream("codes", who, s.max_tokens, llm::yue2::kCode0);
      r = song_.lm.write(SongLm::Codes, q, s, guide, words, on);
      end(!r.empty());
    });
    if (cancelled()) return;
    timings["prompt_ms"] = timings.value("prompt_ms", 0.0) + song_.lm.stats.prompt_ms;
    timings["steps_ms"] = timings.value("steps_ms", 0.0) + song_.lm.stats.tokens_ms;
    for (size_t i = 0; i < who.size(); i++) {
      Track& k = tr[who[i]];
      k.codes = before;
      for (int c : r[i].tokens) k.codes.push_back(c - llm::yue2::kCode0);
      k.coded = true;
      k.codes_ended = r[i].ended;
      written += (int64_t)r[i].tokens.size();
      if (k.codes.empty()) FAIL("the model ended the song before it began");
    }
    lap("codes_ms");
  }
  if (written) timings["tokens"] = written;

  // ---- latents ----
  std::vector<float> hum;                    // latents of the carrier
  float hum_guide = 1.f;
  int hum_at = 0;
  if (stop >= 2 && any_open && job.contains("hum") && job["hum"].is_object()) {
    const json& h = job["hum"];
    const int64_t n = h.at("samples").get<int64_t>();
    const std::vector<float> x = read_floats(h.at("path").get<std::string>(), n * 2, "the hum");
    std::vector<float> p(x.size());
    for (int64_t i = 0; i < n; i++) p[(size_t)i] = x[(size_t)i * 2], p[(size_t)(n + i)] = x[(size_t)i * 2 + 1];
    hum_guide = h.value("guidance", 1.f);
    hum_at = (int)std::lround(h.value("at", 0.0) * Yue2Vae::kRate / Yue2Vae::kHop);
    ev({{"event", "stage"}, {"stage", "hum"}});
    std::string enc = models.value("encoder", std::string());
    for (const std::string& c : {vae, lm})
      if (enc.empty() && Yue2Vae::has(SafeTensors(c)).encoder) enc = c;
    if (enc.empty()) FAIL("a hum needs an encoder: m-a-p's YuE2-Vae has one");
    bool ok = true;
    with_room("YuE2's encoder", nullptr, [&] {
      if (!(song_.vae.path() == enc && song_.vae.has_encoder())) make_room(size_t(2800) << 20, "song_vae");
      song_.vae.load(enc, true, false);
      const std::vector<float> rows = song_.vae.encode(p.data(), n, 64, [&] { return !cancel; });
      ok = !rows.empty();
      hum.resize(rows.size() / 2);
      for (size_t f = 0; f < rows.size() / (2 * kC); f++) std::copy_n(&rows[f * 2 * kC], kC, &hum[f * kC]);
    });
    if (!ok || cancelled()) return;
    lap("hum_ms");
  }
  if (stop >= 2 && any_open) {
    struct Piece { int take, a, b; std::vector<int> ids; std::shared_ptr<Yue2Sound::Tokens> tok; };
    std::vector<Piece> pieces;
    int frames = 0, most = 0, prompts = 0;
    for (size_t b = 0; b < B; b++) {
      Track& k = tr[b];
      if (!k.z.empty()) continue;
      const std::vector<int> front = start_of(text, k.score, false);
      for (auto [a, e] : Yue2Sound::runs((int)k.codes.size(), (int)front.size())) {
        Piece p{(int)b, a, e, front, nullptr};
        for (int i = a; i < e; i++) p.ids.push_back(llm::yue2::kCode0 + k.codes[i]);
        p.ids.push_back(llm::yue2::kMusicEnd);
        prompts = std::max(prompts, (int)p.ids.size());
        most = std::max(most, e - a);
        frames += e - a;
        pieces.push_back(std::move(p));
      }
      k.z.assign(k.codes.size() * kC, 0.f);
    }
    ev({{"event", "stage"}, {"stage", "sound"}});
    // what a pass takes beside the weights, and the kept keys and values of one piece
    const size_t work = (size_t)(most + 2) * (72u << 10) + (384u << 20), kept = (size_t)(prompts + 64) * token_bytes;
    const std::string skey = sound + "|" + stage_key(ps);
    auto need_sound = [&](size_t extra) {
      Yue2Sound& d = song_.sound;
      if (d.loaded() && (d.path() != sound || !conv_serves(d.conv(), cs, d.weight_type(), d.native_act()) || d.adapters_need_reload(loras))) d.unload();
      if (d.loaded()) {
        vram_.fit(d.stacks()[0]->ws(), work + extra, "song", "YuE2's sound half");
      } else {
        make_room(room_of(sound, true, cs) + work + extra, "song");
        d.load(sound, cs, work + extra, most + 2);
      }
      d.set_act(ps.a ? act_for(d.weight_type(), *ps.a) : d.native_act());
      d.set_attn8(ps.attn8);
      d.set_adapters(loras);
    };
    // The tokens' keys and values of a piece, made when it is its turn; they wait in RAM where the card does not hold them beside the token half
    Yue2Shape shape;
    {
      SafeTensors st(sound);
      if (!yue2_halves(st).sound) FAIL("%s has no sound half of YuE2", sound.c_str());
      yue2_names(st);
      shape = yue2_shape(st, true);
    }
    auto take = [&](Piece& p) {
      Timer tk;
      with_room("YuE2's token half", nullptr, [&] {
        need_lm(1, prompts);
        const int slot = song_.lm.hold(p.ids);
        if (song_.lm.model().cfg().layers != shape.layers) FAIL("a token half of %d layers and a sound half of %d", song_.lm.model().cfg().layers, shape.layers);
        sync();
        const bool park = device_free_mem() < kept + (size_t(512) << 20);
        auto k = std::make_shared<Yue2Sound::Tokens>(shape, (int)p.ids.size(), p.b - p.a, ps.attn8, park);
        for (int l = 0; l < shape.layers; l++) k->take(l, song_.lm.model().kv_pages(l), slot);
        sync();
        p.tok = k;
      });
      timings["tokens_ms"] = timings.value("tokens_ms", 0.0) + tk.ms();
    };
    if (!hum.empty() && !song_.sound.has_hum() && !loras.empty()) LOGW("none of the LoRAs is a hum adapter: the hum has no effect");
    const int evals = steps * (int)pieces.size();
    int done = 0;
    std::vector<std::vector<float>> noise(B);
    for (Piece& p : pieces) {
      Track& k = tr[p.take];
      std::vector<float>& z = noise[p.take];
      if (z.empty()) {  // the whole song's at once, as the makers draw it
        z.resize(std::max<size_t>(k.z.size(), 16));
        TorchCpuGen(k.noise).randn(z.data(), z.size());
      }
      const int T = p.b - p.a;
      const size_t n = (size_t)T * kC;
      bool ok = true;
      take(p);
      with_room("YuE2's sound half", song_.sound.loaded() ? &song_.sound.stacks()[0]->ws() : nullptr, [&] {
        const int done0 = (int)(&p - &pieces[0]) * steps;
        done = done0;
        need_sound(p.tok->parked ? kept : 0);
        p.tok->back();
        std::vector<float> h;
        const bool on = !hum.empty() && song_.sound.has_hum();
        if (on) {
          h.assign(n, 0.f);
          for (int i = 0; i < T; i++) {
            const int64_t f = p.a + i - hum_at;
            if (f >= 0 && f < (int64_t)(hum.size() / kC)) std::copy_n(&hum[(size_t)f * kC], kC, &h[(size_t)i * kC]);
          }
        }
        auto run = song_.sound.run(p.tok, T, on ? &h : nullptr);
        DBuf x = upload(std::vector<float>(z.begin() + (size_t)p.a * kC, z.begin() + (size_t)p.a * kC + n)), v(n * 4), v2, y, u;
        auto eval = [&](const DBuf& at, double tm, DBuf& to) {
          song_.sound.velocity(*run, at.as<float>(), tm, to.as<float>());
          if (!on || hum_guide == 1.f) return;
          if (!u) u = DBuf(n * 4);
          song_.sound.velocity(*run, at.as<float>(), tm, u.as<float>(), true);
          kern::axpby(u.as<float>(), 1.f - hum_guide, to.as<float>(), hum_guide, (int64_t)n, st_main());
        };
        auto moved = [&](const DBuf& from, const DBuf& vel, float dt, DBuf& to) {  // to = from - dt vel
          HIP_CHECK(hipMemcpyAsync(to.get(), from.get(), n * 4, hipMemcpyDeviceToDevice, st_main()));
          kern::axpby(vel.as<float>(), -dt, to.as<float>(), 1.f, (int64_t)n, st_main());
        };
        const float dt = (float)(1.0 / steps);
        if (solver != SongSolver::Euler) v2 = DBuf(n * 4);
        if (song_evals(solver) == 2) y = DBuf(n * 4);
        Timer ts;
        for (int s = 0; s < steps; s++) {
          if (cancel) { ok = false; return; }
          const double tm = 1.0 - (double)s / steps;
          if (solver == SongSolver::Midpoint) {
            eval(x, tm, v);
            moved(x, v, dt / 2, y);
            eval(y, tm - .5 / steps, v2);
            kern::axpby(v2.as<float>(), -dt, x.as<float>(), 1.f, (int64_t)n, st_main());
          } else if (solver == SongSolver::Heun) {
            eval(x, tm, v);
            moved(x, v, dt, y);
            eval(y, tm - 1.0 / steps, v2);
            kern::axpby(v.as<float>(), -dt / 2, x.as<float>(), 1.f, (int64_t)n, st_main());
            kern::axpby(v2.as<float>(), -dt / 2, x.as<float>(), 1.f, (int64_t)n, st_main());
          } else {
            eval(x, tm, v);
            const bool two = solver == SongSolver::Ab2 && s > 0;
            kern::axpby(v.as<float>(), two ? -1.5f * dt : -dt, x.as<float>(), 1.f, (int64_t)n, st_main());
            if (two) kern::axpby(v2.as<float>(), .5f * dt, x.as<float>(), 1.f, (int64_t)n, st_main());
            if (solver == SongSolver::Ab2) std::swap(v, v2);
          }
          sync();
          done++;
          ev({{"event", "step"}, {"stage", "sound"}, {"step", done}, {"total", evals}, {"ms", ts.ms()}});
          ts.reset();
        }
        const std::vector<float> r = download<float>(x.get(), n);
        for (float f : r)
          if (!std::isfinite(f)) FAIL("the sound half gave what is no number");
        std::copy(r.begin(), r.end(), k.z.begin() + (size_t)p.a * kC);
      });
      if (!ok || cancelled()) return;
      p.tok.reset();
    }
    lap("sound_ms");
    timings["sound_ms"] = timings["sound_ms"].get<double>() - timings.value("tokens_ms", 0.0);
  }
  for (size_t b = 0; b < latent_outs.size() && b < B && stop >= 2; b++) {
    if (!latent_outs[b].is_string()) continue;
    const std::string path = latent_outs[b].get<std::string>();
    std::ofstream f(fs::u8path(path), std::ios::binary);
    f.write((const char*)tr[b].z.data(), (std::streamsize)(tr[b].z.size() * 4));
    if (!f.good()) FAIL("cannot write %s", path.c_str());
  }

  // ---- sound ----
  if (stop >= 3) {
    ev({{"event", "stage"}, {"stage", "decode"}});
    int piece = 64;
    with_room("YuE2's decoder", nullptr, [&] {
      if (!(song_.vae.path() == vae && song_.vae.has_decoder())) {
        const SafeTensors st(vae);
        if (!Yue2Vae::has(st).decoder) FAIL("%s has no decoder of YuE2's sound (\"vae\")", vae.c_str());
      }
      device_trim();
      const size_t need = (size_t(1100) << 20) + (size_t(1500) << 20);
      if (!song_.vae.has_decoder() && !vram_.phase_room(need, "song_vae", "YuE2's decoder")) make_room(need, "song_vae");
      song_.vae.load(vae, false, true, models.value("vae_wide", std::string()));
      piece = song_.vae.piece_frames(std::max<size_t>(device_free_mem(), size_t(512) << 20));
    });
    for (size_t b = 0; b < B; b++) {
      Track& k = tr[b];
      const std::string path = outs[b].get<std::string>();
      const int T = (int)(k.z.size() / kC);
      bool ok = true;
      with_room("YuE2's decoder", nullptr, [&] {
        std::ofstream f(fs::u8path(path), std::ios::binary | std::ios::trunc);
        if (!f) FAIL("cannot write %s", path.c_str());
        const int64_t all = song_.vae.samples(T);
        ok = song_.vae.decode(k.z.data(), T, piece, [&](int64_t a, int64_t n, const float* s) {
          std::vector<float> w((size_t)n * 2);
          for (int64_t i = 0; i < n; i++)
            for (int c = 0; c < 2; c++) w[(size_t)i * 2 + c] = std::min(1.f, std::max(-1.f, s[(size_t)c * n + i]));
          f.write((const char*)w.data(), (std::streamsize)(w.size() * 4));
          f.flush();
          if (!f.good()) FAIL("cannot write %s", path.c_str());
          ev({{"event", "sound"}, {"take", b}, {"samples", a + n}, {"of", all}});
          return !cancel;
        });
        k.samples = all;
      });
      if (!ok || cancelled()) return;
    }
    lap("decode_ms");
  }
  json out = json::array();
  for (auto& k : tr) {
    json j{{"score", k.score}, {"score_ended", k.score_ended}, {"codes", k.codes}, {"codes_ended", k.codes_ended}, {"samples", k.samples}, {"frames", k.z.size() / kC}};
    out.push_back(std::move(j));
  }
  timings["total_ms"] = total.ms();
  ev({{"event", "done"}, {"takes", out}, {"sample_rate", Yue2Vae::kRate}, {"timings", timings},
      {"modes", {{"lm", song_.lm.loaded() ? song_.lm.model().desc() : ""}, {"sound", song_.sound.loaded() ? song_.sound.mode_desc() : ""}}}});
}

}  // namespace korat
