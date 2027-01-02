// Objects as masks (SAM 3 / 3.1), of pictures or of a video:
//  segment:  "images": [{path, w, h} (raw RGBA)] | "video": {path, w, h, frames, chunk} (vision_io.h) with "width", "height": the masks' size,
//            "words": [{"tokens": [the CLIP tokenizer's, without start and end]}, ..]: every object each of them names,
//            "marks": [{"object": n, "frame": of a video, "x", "y" | "box": [x0, y0, x1, y1], "keep": false: not this}], places in 0 .. 1: an object
//              for each n, from its points and its box; in a video it is followed from the frame of its first mark on, and later marks correct it,
//            "like": true: the marks' boxes are examples of what to find (with "keep" false: of what not), together with each of the words,
//            "score": the least a found object needs (0.5), "output": path -> the masks as runs (vision_io.h)
//            -> done {"masks": [{"picture" | "frame": from 0, "object": from 1, "score", "box": [x0, y0, x1, y1] in pixels, "word": from 0 | "mark": n, "w", "h", "at", "runs"}]}
//            Of one phrase no two objects of a video share a place; those of several, and marked ones, may. With SAM 3.1 the score of 0.5 stands for the bounds of its
//            official video model (0.4 for a detection, 0.65 for a new object), and an object is given out once it was found on three frames in a row
#include <algorithm>
#include <map>
#include "models/vit_image.h"
#include "pipeline/vision_io.h"
#include "runtime/ops.h"

namespace korat {

namespace {

constexpr size_t kSegmentWork = 2048ull << 20;
constexpr int kPhrases = 8;  // at once: each follows its objects by itself

// A phrase, or the objects of one mark number
struct Marked {
  int object = 1;
  std::map<int, Sam3::Clicks> at;  // by frame
};
struct Asked {
  std::vector<Sam3::Prompt> words;
  std::vector<Marked> marks;
};
Asked asked(const json& job, bool video) {
  Asked r;
  std::vector<Sam3::Box> examples;
  const bool like = job.value("like", false);
  auto in = [](const json& v) {
    const float f = v.get<float>();
    if (!(f >= -0.01f && f <= 1.01f)) FAIL("a mark lies outside the picture (places are 0 to 1)");
    return std::clamp(f, 0.f, 1.f);
  };
  for (auto& m : job.value("marks", json::array())) {
    const bool keep = m.value("keep", true);
    if (m.contains("box")) {
      const json& b = m["box"];
      if (!b.is_array() || b.size() != 4) FAIL("a box is [x0, y0, x1, y1]");
      const float x0 = in(b[0]), y0 = in(b[1]), x1 = in(b[2]), y1 = in(b[3]);
      if (!(x1 > x0 && y1 > y0)) FAIL("an empty box");
      if (like) { examples.push_back({(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, keep}); continue; }
      if (!keep) continue;  // (a box to leave out says something only as an example)
    } else if (like) {
      continue;
    }
    const int n = m.value("object", 1), t = video ? m.value("frame", 0) : 0;
    if (n < 1 || t < 0) FAIL("marks: object %d on frame %d", n, t);
    auto it = std::find_if(r.marks.begin(), r.marks.end(), [&](const Marked& o) { return o.object == n; });
    if (it == r.marks.end()) { r.marks.push_back({n, {}}); it = r.marks.end() - 1; }
    Sam3::Clicks& c = it->at[t];
    if (m.contains("box")) {
      c.has_box = true;
      for (int i = 0; i < 4; i++) c.box[i] = in(m["box"][i]);
    } else {
      c.points.push_back({in(m.at("x")), in(m.at("y")), keep});
    }
  }
  std::sort(r.marks.begin(), r.marks.end(), [](const Marked& a, const Marked& b) { return a.object < b.object; });
  for (auto& o : r.marks)  // what an object begins with has to say where it is
    while (!o.at.empty()) {
      const Sam3::Clicks& c = o.at.begin()->second;
      if (c.has_box || std::any_of(c.points.begin(), c.points.end(), [](const Sam3::Point& p) { return p.positive; })) break;
      o.at.erase(o.at.begin());
    }
  r.marks.erase(std::remove_if(r.marks.begin(), r.marks.end(), [](const Marked& o) { return o.at.empty(); }), r.marks.end());
  for (auto& w : job.value("words", json::array())) {
    Sam3::Prompt p;
    p.tokens = Sam3::tokens_of(w.at("tokens").get<std::vector<int>>());
    p.boxes = examples;
    r.words.push_back(std::move(p));
  }
  if ((int)r.words.size() > kPhrases) FAIL("%zu phrases, %d are the most", r.words.size(), kPhrases);
  if (like && examples.empty()) FAIL("examples are boxes: there is none");
  if (r.words.empty() && r.marks.empty()) FAIL("nothing to look for: no words and no marks that point at something");
  return r;
}

DBuf copied(const DBuf& a) {
  if (!a) return DBuf();
  DBuf b(a.size());
  HIP_CHECK(hipMemcpyDtoDAsync(b.get(), a.get(), a.size(), st_main()));
  return b;
}
void copied(const sam3::Map& a, sam3::Map& b) {
  b.H = a.H; b.W = a.W; b.C = a.C;
  b.x = copied(a.x);
}
Sam3::Picture copied(const Sam3::Picture& p) {
  Sam3::Picture r;
  r.W = p.W; r.H = p.H;
  for (int i = 0; i < 3; i++)
    for (auto part : {&Sam3::Picture::words, &Sam3::Picture::clicks, &Sam3::Picture::follow}) copied((p.*part)[i], (r.*part)[i]);
  copied(p.map, r.map);
  return r;
}

json box_of(const std::vector<uint8_t>& m, int W, int H) {
  int x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      if (m[(size_t)y * W + x]) { x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = y; }
  return x1 < 0 ? json::array({0, 0, 0, 0}) : json::array({x0, y0, x1 + 1, y1 + 1});
}

}  // namespace

void Engine::vision_segment(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", ""), path = job.at("model").get<std::string>();
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const StagePrec prec = parse_stage(job.value("precision", json::object()), "vision", kAutoDefault);
  std::unique_ptr<Frames> video;
  if (job.contains("video")) video = std::make_unique<Frames>(job["video"]);
  std::vector<Rgb> pics;
  if (!video)
    for (auto& I : job.value("images", json::array())) pics.push_back(rgb_of(I));
  if (!video && pics.empty()) FAIL("no picture and no video");
  Asked want = asked(job, video != nullptr);
  const float least = job.value("score", 0.5f);
  if (!(least > 0.f && least < 1.f)) FAIL("score lies between 0 and 1");
  if (vision_kind(path) != VisionKind::Sam3) FAIL("%s makes no masks: that takes SAM 3", path.c_str());

  Exclusive ex(*this);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  Timer t, s;
  const sched::FreeRounding rounds(prec.free);
  if (vision_key_ != path + "|" + stage_key(prec)) ev({{"event", "stage"}, {"stage", "load_vision"}});
  ensure_vision(path, prec, kSegmentWork);
  VisionModels& m = *vision_;
  Sam3& sam = m.sam;
  timings["load_ms"] = t.ms();
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "vision"}});
  s.reset();
  auto step = [&](int i, int n) { ev({{"event", "step"}, {"step", i}, {"total", n}, {"ms", s.ms()}}); s.reset(); };
  Runs out(job.at("output").get<std::string>());
  json masks = json::array();
  auto put = [&](json j, const std::vector<uint8_t>& mask, int W, int H) {
    j["w"] = W; j["h"] = H;
    j.update(out.mask(mask));
    masks.push_back(std::move(j));
  };
  const bool words = !want.words.empty(), marks = !want.marks.empty();

  if (!video) {
    for (size_t i = 0; i < pics.size(); i++) {
      if (cancel) { ev({{"event", "cancelled"}}); return; }
      const Rgb& a = pics[i];
      Sam3::Picture p;
      with_room("SAM 3", nullptr, [&] { p = sam.look(a.px.data(), a.W, a.H, words, marks); });
      int n = 0;
      for (size_t w = 0; w < want.words.size(); w++) {
        std::vector<Sam3::Object> found;
        with_room("SAM 3", nullptr, [&] { found = sam.find(p, want.words[w], least); });
        for (auto& o : found) put({{"picture", i}, {"object", ++n}, {"score", o.score}, {"box", {o.box[0], o.box[1], o.box[2], o.box[3]}}, {"word", w}}, o.mask, a.W, a.H);
      }
      for (auto& o : want.marks) {
        // (one point may mean a part or the whole: the best of the three answers)
        const Sam3::Clicks& c = o.at.begin()->second;
        std::vector<Sam3::Answer> r;
        with_room("SAM 3", nullptr, [&] { r = sam.click(p, c, !c.has_box && c.points.size() == 1); });
        const Sam3::Answer& b = *std::max_element(r.begin(), r.end(), [](const Sam3::Answer& x, const Sam3::Answer& y) { return x.score < y.score; });
        put({{"picture", i}, {"object", ++n}, {"score", std::clamp(b.score, 0.f, 1.f)}, {"box", box_of(b.mask, a.W, a.H)}, {"mark", o.object}}, b.mask, a.W, a.H);
      }
      step((int)i + 1, (int)pics.size());
    }
  } else {
    const int W = job["video"].value("width", video->W), H = job["video"].value("height", video->H);
    if (W < 1 || H < 1) FAIL("masks of %dx%d", W, H);
    // a stream for each phrase, one for the marked objects
    const size_t streams = want.words.size() + marks;
    while (m.tracks.size() < streams) m.tracks.push_back(sam3_tracker(sam));
    struct Clean {  // (their memories go with the job)
      VisionModels& m;
      ~Clean() { for (auto& v : m.tracks) v->start(); }
    } clean{m};
    std::vector<Sam3Follow> follow(want.words.size());
    for (size_t w = 0; w < follow.size(); w++) {
      Sam3Follow::Options o = sam3::Follower::options_for(sam.multiplex());
      o.detect = o.detect == 0.5f ? least : o.detect * (least / 0.5f);
      o.fresh = least < 0.5f ? o.fresh * least / 0.5f : std::max(o.fresh, least);  // (the official 0.5 and 0.7, SAM 3.1's 0.4 and 0.65, moved together)
      if (sam.multiplex()) o.first = o.fresh;
      follow[w].load(sam, *m.tracks[w]);
      follow[w].start(want.words[w], o, video->n);
    }
    Sam3Tracker* clicks = marks ? m.tracks[want.words.size()].get() : nullptr;
    if (clicks) {
      Sam3Tracker::Options o;
      o.frames = video->n;
      clicks->start(o);
    }
    int first = INT32_MAX;
    for (auto& o : want.marks) first = std::min(first, o.at.begin()->first);
    if (marks && !words && first >= video->n && !video->chunk) FAIL("the marks are on frame %d, the video has %d", first, video->n);
    std::map<std::pair<int, int>, int> number;  // (stream, its object) -> object, in the order they appear
    auto object = [&](int stream, int o) { return number.try_emplace({stream, o}, (int)number.size() + 1).first->second; };
    auto give = [&](int w, const std::vector<Sam3Follow::Frame>& fs) {
      for (auto& f : fs)
        for (auto& o : f.objects) put({{"frame", f.at}, {"object", object(w, o.id)}, {"score", o.score}, {"box", {o.box[0], o.box[1], o.box[2] + 1, o.box[3] + 1}}, {"word", w}}, o.mask, W, H);
    };
    Ahead<std::vector<float>> frames([&]() -> std::optional<std::vector<float>> {
      const std::vector<uint8_t> px = video->next(cancel);
      if (px.empty()) return std::nullopt;
      return sam.preprocess(px.data(), video->W, video->H);
    });
    int at = 0;
    for (auto px = frames.next(); px; px = frames.next(), at++) {
      if (cancel) break;
      const bool on = marks && at >= first;
      if (words || on) {
        Sam3::Picture p;
        with_room("SAM 3", nullptr, [&] { p = sam.look(px->data(), words, false, true); });
        p.W = W; p.H = H;
        if (on) {
          std::vector<Sam3Tracker::Result> r = clicks->next(words ? copied(p) : std::move(p));
          for (auto& o : want.marks)
            if (const auto c = o.at.find(at); c != o.at.end()) {
              Sam3Tracker::Result a = clicks->click(o.object, c->second);
              const auto old = std::find_if(r.begin(), r.end(), [&](const Sam3Tracker::Result& b) { return b.id == o.object; });
              if (old == r.end()) r.push_back(std::move(a));
              else *old = std::move(a);
            }
          for (auto& o : r) {
            if (!(o.object > 0.f) || std::none_of(o.mask.begin(), o.mask.end(), [](uint8_t v) { return v; })) continue;  // (not on this frame)
            put({{"frame", at}, {"object", object(-1, o.id)}, {"score", std::clamp(o.overlap, 0.f, 1.f)}, {"box", box_of(o.mask, W, H)}, {"mark", o.id}}, o.mask, W, H);
          }
        }
        for (size_t w = 0; w < follow.size(); w++) give((int)w, follow[w].next(w + 1 < follow.size() ? copied(p) : std::move(p)));
      }
      step(at + 1, std::max(video->n, at + 1));
    }
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    if (!at) FAIL("no frame in the video");
    if (!words && first >= at) FAIL("the marks are on frame %d, the video has %d", first, at);
    for (size_t w = 0; w < follow.size(); w++) give((int)w, follow[w].finish());
    size_t kept = 0;
    for (auto& v : m.tracks) kept += v->kept();
    LOGI("SAM 3: %d frames, %zu objects, %zu masks, memories %.1f MB", at, number.size(), masks.size(), kept / 1e6);
    timings["frames"] = at;
  }
  out.out.done();
  sync();
  json done = {{"event", "done"}, {"masks", masks}};
  timings["run_ms"] = t.ms();
  timings["total_ms"] = total.ms();
  timings["mode"] = m.mode();
  device_trim();
  done["timings"] = timings;
  ev(done);
}

}  // namespace korat
