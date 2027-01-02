#include "pipeline/controls.h"
#include <cmath>
#include <list>

namespace korat {

static const json* lites_of(const json& job) {
  if (!job.contains("controls") || !job["controls"].is_array() || job["controls"].empty()) return nullptr;
  return &job["controls"];
}
static bool is_lite(const json& c) {
  const std::string p = c.at("path").get<std::string>();
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> lk(mu);
  auto it = known.find(p);
  if (it == known.end()) it = known.emplace(p, Lllite::is(SafeTensors(p))).first;
  return it->second;
}
bool has_lites(const json& job) {
  if (const json* l = lites_of(job))
    for (auto& c : *l)
      if (is_lite(c)) return true;
  return false;
}
std::string lites_key(const json& job) {
  std::string k;
  if (const json* l = lites_of(job))
    for (auto& c : *l)
      if (is_lite(c)) k += "|lite:" + c.at("path").get<std::string>();
  return k;
}

LiteInputs lite_inputs(const json& job, int W, int H, float shift) {
  LiteInputs out;
  const json* l = lites_of(job);
  if (!l) return out;
  static std::list<std::pair<std::string, std::shared_ptr<const LiteCond>>> kept;  // (the GPU's thread)
  auto percent = [&](double p) {  // ComfyUI's percent_to_sigma
    if (p <= 0) return 1.0;
    if (p >= 1) return 0.0;
    const double t = 1 - p;
    return shift * t / (1 + (shift - 1) * t);
  };
  for (auto& c : *l) {
    if (!is_lite(c)) continue;
    const std::string path = c.at("path").get<std::string>();
    const std::shared_ptr<const Lllite> f = lllite_file(path);
    if (!c.contains("image") || !c["image"].is_object()) FAIL("%s: a control file without its picture", path.c_str());
    const json& I = c["image"];
    const RGBAImage im = load_rgba(I.at("path").get<std::string>(), I.at("w").get<int>(), I.at("h").get<int>());
    std::vector<uint8_t> mask;
    int mw = 0, mh = 0;
    if (f->channels() == 4 && c.contains("mask") && c["mask"].is_object()) {
      const json& m = c["mask"];
      mw = m.at("w").get<int>(), mh = m.at("h").get<int>();
      mask.resize((size_t)mw * mh);
      const std::string mp = m.at("path").get<std::string>();
      FILE* fp = fopen(mp.c_str(), "rb");
      if (!fp) FAIL("cannot read mask %s", mp.c_str());
      const size_t got = fread(mask.data(), 1, mask.size(), fp);
      fclose(fp);
      if (got != mask.size()) FAIL("mask %s: expected %zu bytes", mp.c_str(), mask.size());
    }
    const std::string key = path + "|" + hex(fnv(im.px.data(), im.px.size(), im.w * 31 + im.h)) + "|" + (mask.empty() ? "" : hex(fnv(mask.data(), mask.size(), mw))) + strf("|%dx%d", W, H);
    auto it = std::find_if(kept.begin(), kept.end(), [&](auto& e) { return e.first == key; });
    if (it == kept.end()) {
      Timer t;
      std::vector<float> rgb((size_t)im.w * im.h * 3);
      for (size_t i = 0; i < (size_t)im.w * im.h; i++)
        for (int k = 0; k < 3; k++) rgb[i * 3 + k] = im.px[i * 4 + k] / 255.f;
      rgb = fit_picture(rgb, im.h, im.w, 3, H, W, false);
      const int C = f->channels();
      if (C != 3 && C != 4) FAIL("%s: a condition of %d channels", path.c_str(), C);
      std::vector<float> m((size_t)W * H, 0.f), x((size_t)W * H * C);
      if (!mask.empty()) {
        std::vector<float> b(mask.size());
        for (size_t i = 0; i < b.size(); i++) b[i] = mask[i] / 255.f;
        m = fit_picture(b, mh, mw, 1, H, W, true);
      }
      for (size_t i = 0; i < (size_t)W * H; i++) {
        const float on = m[i] >= 0.5f ? 1.f : 0.f;
        for (int k = 0; k < 3; k++) {
          const float v = std::min(1.f, std::max(0.f, rgb[i * 3 + k])) * 2.f - 1.f;
          x[i * C + k] = f->masks_picture() && C == 4 && on > 0 ? 0.f : v;
        }
        if (C == 4) x[i * C + 3] = on * 2.f - 1.f;
      }
      const int T = (W / 16) * (H / 16);
      const std::vector<float> emb = f->condition(x, H, W);
      if (const char* dd = getenv("KORAT_DUMP_DIR")) {
        FILE* fp = fopen(strf("%s/lite_%zu.f32", dd, out.paths.size()).c_str(), "wb");
        fwrite(emb.data(), 4, emb.size(), fp);
        fclose(fp);
      }
      kept.push_front({key, lite_condition(*f, emb, T)});
      if (kept.size() > 6) kept.pop_back();
      it = kept.begin();
      LOGI("LLLite: a condition of %d tokens, %.0f ms", T, t.ms());
    }
    LiteJob::One o;
    o.cond = it->second;
    o.strength = c.value("strength", 1.f);
    // (a hair wider: a schedule's sigmas are rounded)
    o.from = (float)percent(c.value("start", 0.0)) + 1e-6f;
    o.to = (float)percent(c.value("end", 1.0)) - 1e-6f;
    out.bytes += o.cond->bytes();
    out.job.files.push_back(std::move(o));
    out.paths.push_back(path);
  }
  out.key = lites_key(job);
  return out;
}

SnapFile snap_file(const std::string& path, const std::string& mode) {
  SnapFile f;
  f.path = path, f.mode = mode;
  const SafeTensors st(path);
  std::string md = st.meta("snapref");
  if (md.empty()) md = st.meta("anima_ref_kv");
  const json m = json::parse(md.empty() ? "{}" : md, nullptr, false);
  if (!m.is_object() || m.value("format", "") != "anima_ref_kv/1") FAIL("%s is not a SnapRef adapter for Anima (anima_ref_kv/1)", path.c_str());
  f.ref_t = m.value("ref_t", 10);
  const std::vector<std::string> modes = m.value("modes", std::vector<std::string>{"cs"});
  // (two characters: the row of the pictures' own mode, the branches of "duo")
  const std::string row = mode == "char_duo" ? "char" : mode, branch = mode == "char_duo" ? "duo" : mode;
  const size_t at = std::find(modes.begin(), modes.end(), row) - modes.begin();
  const bool special = branch == "style" || branch == "duo";
  if (special && (at == modes.size() || std::find(modes.begin(), modes.end(), branch) == modes.end()))
    FAIL("%s has no mode \"%s\"", path.c_str(), branch.c_str());
  if (st.has("anima_ref_kv.mode_embed") && at < modes.size()) {
    const TInfo& t = st.info("anima_ref_kv.mode_embed");
    if (t.shape.size() != 2 || (int64_t)at >= t.shape[0]) FAIL("%s: no row for mode \"%s\"", path.c_str(), row.c_str());
    const std::vector<float> all = st.to_f32("anima_ref_kv.mode_embed");
    f.row.assign(all.begin() + at * t.shape[1], all.begin() + (at + 1) * t.shape[1]);
  } else if (special) {
    FAIL("%s lists the mode \"%s\" but has no row for it", path.c_str(), row.c_str());
  }
  auto part = [&](const std::string& p) {
    LoraSpec s{path, 1.f};
    s.part = p;
    return s;
  };
  f.reads.push_back(part("anima_ref_kv.ref."));
  f.draws.push_back(part("anima_ref_kv.tgt."));
  int found = 0;
  if (m.contains("branches") && m["branches"].is_object())
    for (auto& [name, b] : m["branches"].items()) {
      const std::vector<std::string> in = b.value("modes", std::vector<std::string>{});
      if (std::find(in.begin(), in.end(), branch) == in.end()) continue;
      const std::string stream = b.value("stream", "");
      if ((stream != "ref" && stream != "tgt") || b.value("combine", "add") != "add") FAIL("%s: branch %s (%s) is of a kind that does not run", path.c_str(), name.c_str(), stream.c_str());
      (stream == "ref" ? f.reads : f.draws).push_back(part("anima_ref_kv.branch." + name + "."));
      found++;
    }
  if (special && !found) FAIL("%s has no branch for the mode \"%s\"", path.c_str(), branch.c_str());
  f.key = path + "|" + mode;
  return f;
}

SnapMix snap_mix(const std::string& path, const std::vector<std::string>& roles, const std::vector<float>& strength, bool two) {
  if (roles.empty() || roles.size() > 8 || roles.size() != strength.size()) FAIL("SnapRef Mix: %zu pictures, 1 to 8", roles.size());
  SnapMix m;
  int characters = 0;
  m.all.path = path, m.all.mode = "mix", m.all.key = path + "|mix";
  for (size_t i = 0; i < roles.size(); i++) {
    std::string r = roles[i];
    if (r != "cs" && r != "char" && r != "style") FAIL("SnapRef Mix: a picture is cs, char or style, not %s", r.c_str());
    if (!(strength[i] > 0.f)) FAIL("SnapRef Mix: a picture's strength is above 0");
    characters += r != "style";
    if (two && r != "style") r = r == "char" ? "char_duo" : "duo";
    size_t at = 0;
    while (at < m.modes.size() && m.modes[at].mode != r) at++;
    if (at == m.modes.size()) m.modes.push_back(snap_file(path, r));
    m.of.push_back((int)at);
    m.bias.push_back(std::log(strength[i]));
    m.all.key += "|" + r;
  }
  if (two && characters > 2) FAIL("SnapRef: two characters are two pictures, not %d", characters);
  m.all.ref_t = m.modes[0].ref_t;
  auto join = [](std::vector<LoraSpec>& to, const std::vector<LoraSpec>& from) {
    for (auto& s : from)
      if (std::none_of(to.begin(), to.end(), [&](const LoraSpec& t) { return t.part == s.part; })) to.push_back(s);
  };
  for (auto& f : m.modes) join(m.all.reads, f.reads), join(m.all.draws, f.draws);
  return m;
}
std::vector<float> SnapMix::strengths(size_t picture, const std::vector<float>& own) const {
  std::vector<float> s = own;
  const SnapFile& f = modes[of[picture]];
  for (auto& r : all.reads) s.push_back(std::any_of(f.reads.begin(), f.reads.end(), [&](const LoraSpec& t) { return t.part == r.part; }) ? 1.f : 0.f);
  return s;
}

std::vector<SnapReader> snap_moss(const std::string& path, const std::string& mode_in, int pictures) {
  const SafeTensors st(path);
  const json m = json::parse(st.meta("snapref", "{}"), nullptr, false);
  auto fits = [](const json& m) { const std::string f = m.is_object() ? m.value("format", "") : ""; return (f == "snapref-moss/1" || f == "snapref-moss-train/1") && m.value("wiring", "TA") == "TA"; };
  if (!fits(m)) FAIL("%s is not a SnapRef adapter for MOSS-Image (snapref-moss/1, TA)", path.c_str());
  const bool style = m.value("arm", "") == "v4_style";
  std::string mode = mode_in.empty() || mode_in == "auto" ? (style ? "style" : "char") : mode_in;
  std::vector<int> chars, styles;
  for (int i = 0; i < pictures; i++) {
    if (mode != "style" && !(mode == "mix" && i > 0)) chars.push_back(i);
    if (mode == "style" || mode == "cs" || (mode == "mix" && i > 0)) styles.push_back(i);
  }
  if (mode != "cs" && mode != "char" && mode != "style" && mode != "duo" && mode != "mix") FAIL("SnapRef has no mode \"%s\"", mode.c_str());
  if (!styles.empty() && !style) FAIL("%s reads no styles (SnapRef Moss v4 does)", path.c_str());
  auto reader = [&](const std::string& root, const json& meta, const std::string& lam, int ranks, const std::vector<int>& pics, float gain) {
    SnapReader r;
    const int rank = meta.at("rank").get<int>();
    const float scale = ranks ? 1.f : meta.at("alpha").get<float>() / (float)rank;
    r.read = {path, scale}, r.draw = {path, scale};
    r.read.part = root + "read.", r.draw.part = root + "draw.";
    r.read.ranks = r.draw.ranks = ranks;
    r.lam = st.to_f32(lam);
    for (float& v : r.lam) v *= gain;
    if (st.has(root + "role")) r.role = st.to_f32(root + "role");
    r.step = meta.value("ref_rope_step", 0);
    if (r.step != 0 && r.step != 1) FAIL("%s: a RoPE step of %d", path.c_str(), r.step);
    r.pictures = pics;
    return r;
  };
  std::vector<SnapReader> out;
  const float share = !chars.empty() && !styles.empty() ? 0.5f : 1.f;  // (the makers' default share)
  if (!chars.empty()) {
    if (mode == "duo" && chars.size() > 1) {
      if (!m.contains("multi") || !st.has("multi.lam")) FAIL("%s has no part for separate characters (SnapRef Moss v4 has)", path.c_str());
      if (!fits(m["multi"])) FAIL("%s: its part for separate characters is of another kind", path.c_str());
      out.push_back(reader("multi.", m["multi"], "multi.lam", 0, chars, share));
    } else if (style) {
      const int ranks = m.value("character_rank", 0);
      if (!st.has("character.lam") || ranks < 1) FAIL("%s holds a style alone: the character's adapter it was made from is another file", path.c_str());
      out.push_back(reader("", m, "character.lam", ranks, chars, share));
    } else {
      out.push_back(reader("", m, "lam", 0, chars, share));
    }
  }
  if (!styles.empty()) out.push_back(reader("", m, "lam", 0, styles, share));
  return out;
}

}  // namespace korat
