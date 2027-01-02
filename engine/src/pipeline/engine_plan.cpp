// Execution plans under commands (pipeline/plan.h), and what a model executor needs beside them. Whoever sends these is the backend, for a plugin (docs/kernels.md); keys and sessions are its own.
//   {"cmd": "kernels"} -> the kernel library: {"abi", "card", "ops": {name: {version, fields}}, "weights"}
//   {"cmd": "tensors", "path", "beside", "also": [paths]} -> of a model file in any format the engine reads: {"files": [{"gguf", "meta": {..}, "config", "tensors": {name: shape}}]}
//        A file is what its model's own loader sees (models/model_file.h): the makers' names, with "beside" the second file of a model in two; "FILE#PREFIX" is a network of a package. "config":
//        the config.json it keeps or stands for. The same wherever a file is named below, "files" of plan_model among them
//   {"cmd": "tensor_values", "path", "names": [..], "output"} -> their values in fp32, one behind the other
//   {"cmd": "tensor_rows", "path", "tables": [{"name", "rows": [..]}], "output"} -> rows of tables in fp32, one behind the other
//   {"cmd": "plan_model", "key", "blob", "weights", "data", "files", "matrices", "vectors", "tables", "precision", "rounding"} -> {"bytes"}; without "blob": whether it is there ({"loaded"})
//   {"cmd": "plan_run", "key", "session", "blob", "plan": [byte in it, bytes], "output", "rounding": "free"} -> {"ops", "launches", "fused", "peak_mb", "timings"}
//        A loop's plan is sent once, with "as": a number of the caller's; from then on "made": that number stands for it, and `blob` has the inputs alone, where they lay the first time. (It is
//        the session's; a plan that keeps something cannot be sent so.)
//        Runs of one model that stand in the queue one behind the other follow each other on the card: the next one is launched while this one is still computed, and each is told when it is done.
//   {"cmd": "plan_end", "session"}
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <thread>
#include "core/os.h"
#include "core/safetensors.h"
#include "models/host_rows.h"
#include "models/model_file.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/plan.h"
#include "runtime/datapath/codec/pak/pak.h"

namespace korat {

// (results wait here for whoever writes them out: page-locked memory is dear to get)
struct Staging {
  std::mutex mu;
  std::vector<PinnedBuf> free;
  PinnedBuf take(size_t n) {
    {
      std::lock_guard<std::mutex> g(mu);
      for (auto& b : free) if (b.size() >= n) { PinnedBuf r = std::move(b); b = std::move(free.back()); free.pop_back(); return r; }
    }
    size_t room = 1 << 20;
    while (room < n) room *= 2;
    return PinnedBuf(room);
  }
  void give(PinnedBuf b) {
    std::lock_guard<std::mutex> g(mu);
    if (b && free.size() < 4 && b.size() <= (size_t)64 << 20) free.push_back(std::move(b));
  }
};

// a table of a file, and the file
struct Table {
  std::shared_ptr<const SafeTensors> st;
  HostTable of;
  Table(const std::string& path, const std::string& beside, const std::string& name) : st(open_model_file(path, beside)) { of.open(*st, name); }
};

struct Plans {
  Staging staging;
  std::mutex mu;  // of the maps; what runs holds what it uses
  std::map<std::string, std::shared_ptr<plan::Model>> models;
  std::map<std::string, std::shared_ptr<plan::Session>> sessions;  // by the caller's name for it, a line's end, and the model: each has kept buffers of its own
  std::deque<std::pair<std::string, std::shared_ptr<const Table>>> tables;  // of files, the latest first
};

namespace {
// a file of the job's, as it lies there
struct Mapped {
  int fd = -1;
  const uint8_t* at = nullptr;
  size_t size = 0;
  explicit Mapped(const std::string& path) {
    if (path.empty()) return;
    fd = os::open_read(path);
    if (fd < 0) FAIL("cannot read %s", path.c_str());
    size = os::size(fd);
    if (size && !(at = os::map(fd, size))) FAIL("cannot map %s", path.c_str());
  }
  ~Mapped() {
    if (at) os::unmap(at, size);
    if (fd >= 0) os::close(fd);
  }
  Mapped(const Mapped&) = delete;
  Mapped& operator=(const Mapped&) = delete;
};
void put(const std::string& path, const void* p, size_t n) {
  std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
  f.write((const char*)p, (std::streamsize)n);
  f.close();
  if (!f) FAIL("cannot write %s (is the disk full?)", path.c_str());
}
bool frees(const json& job) { return job.value("rounding", "") == "free"; }
// a file's size and date, whichever part of it a path means; of a compressed one its own
std::string state_of(const std::string& path) {
  std::error_code ec;
  const size_t h = pak::there(path) ? std::string::npos : path.rfind('#');
  const auto at = std::filesystem::u8path(pak::stands_for(path.substr(0, h)));
  return path + "|" + std::to_string((long long)std::filesystem::file_size(at, ec)) + "|" + std::to_string((long long)std::filesystem::last_write_time(at, ec).time_since_epoch().count());
}
}  // namespace

void Engine::register_plans() {
  plans_ = std::make_shared<Plans>();
  using M = datapath::VramGov::Model;
  auto bytes = [this] {
    std::lock_guard<std::mutex> g(plans_->mu);
    size_t n = 0;
    for (auto& [k, m] : plans_->models) n += m->bytes;
    return n;
  };
  vram_.add(M{"plan", "a plugin's models", [bytes] { return bytes() > 0; }, bytes, nullptr, false, nullptr, [this] { unload_plans(); }});
}
void Engine::unload_plans() {
  if (!plans_) return;
  std::lock_guard<std::mutex> g(plans_->mu);
  plans_->models.clear();
}

void Engine::plans(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", ""), cmd = job.at("cmd").get<std::string>();
  auto done = [&](json j) { j["id"] = id; j["event"] = "done"; emit(j); };
  if (cmd == "kernels") {
    json j = plan::describe();
    // (for whoever has to choose how much runs side by side)
    std::lock_guard<std::mutex> g(plans_->mu);
    size_t n = 0;
    for (auto& [k, m] : plans_->models) n += m->bytes;
    j["memory"] = {{"card", dev().total_mem}, {"models", n}};
    return done(std::move(j));
  }
  if (cmd == "tensors") {
    json files = json::array();
    std::vector<std::pair<std::string, std::string>> l{{job.at("path").get<std::string>(), job.value("beside", "")}};
    for (auto& p : job.value("also", json::array())) l.push_back({p.get<std::string>(), ""});
    for (auto& [p, beside] : l) {
      const auto file = open_model_file(p, beside);
      const SafeTensors& st = *file;
      json t = json::object(), meta = json::object();
      for (const auto* of : {&st.all(), &st.more()}) for (auto& [n, x] : *of) t[n] = x.shape;
      for (auto& k : job.value("meta", json::array())) if (const std::string v = st.meta(k.get<std::string>()); !v.empty()) meta[k.get<std::string>()] = v;
      files.push_back({{"gguf", st.is_gguf()}, {"tensors", t}, {"meta", meta}, {"config", model_file_config(st)}});
    }
    return done({{"files", files}});
  }
  if (cmd == "tensor_values") {
    const auto file = open_model_file(job.at("path").get<std::string>(), job.value("beside", ""));
    const SafeTensors& st = *file;
    std::ofstream f(std::filesystem::u8path(job.at("output").get<std::string>()), std::ios::binary);
    json values = json::array();
    for (auto& n : job.at("names")) {
      const std::vector<float> v = st.to_f32(n.get<std::string>());
      f.write((const char*)v.data(), (std::streamsize)(v.size() * 4));
      values.push_back(v.size());
      if (cancel) { emit({{"id", id}, {"event", "cancelled"}}); return; }
    }
    f.close();
    if (!f) FAIL("cannot write %s (is the disk full?)", job.at("output").get<std::string>().c_str());
    return done({{"values", values}});
  }
  if (cmd == "tensor_rows") {
    // (tables of a model's words stay in their files: a text needs few of their rows)
    std::ofstream f(std::filesystem::u8path(job.at("output").get<std::string>()), std::ios::binary);
    std::vector<float> v;
    for (auto& t : job.at("tables")) {
      const std::string path = job.at("path").get<std::string>(), beside = job.value("beside", ""), name = t.at("name").get<std::string>();
      std::shared_ptr<const Table> h;
      {
        const std::string key = name + "|" + state_of(path) + (beside.empty() ? "" : "|" + state_of(beside));
        std::lock_guard<std::mutex> g(plans_->mu);
        for (auto& [k, x] : plans_->tables) if (k == key) h = x;
        if (!h) {
          h = std::make_shared<Table>(path, beside, name);
          plans_->tables.emplace_front(key, h);
          if (plans_->tables.size() > 64) plans_->tables.pop_back();
        }
      }
      const auto rows = t.at("rows").get<std::vector<int64_t>>();
      v.resize(rows.size() * h->of.cols);
      for (size_t i = 0; i < rows.size(); i++) {
        if (rows[i] < 0 || rows[i] >= h->of.rows) FAIL("%s has no row %lld", name.c_str(), (long long)rows[i]);
        h->of.row(rows[i], &v[i * h->of.cols]);
      }
      f.write((const char*)v.data(), (std::streamsize)(v.size() * 4));
    }
    f.close();
    if (!f) FAIL("cannot write %s (is the disk full?)", job.at("output").get<std::string>().c_str());
    return done(json::object());
  }
  if (cmd == "plan_end") {
    std::vector<std::shared_ptr<plan::Session>> gone;
    Exclusive ex(*this);
    std::lock_guard<std::mutex> g(plans_->mu);
    auto& all = plans_->sessions;
    const std::string of = job.at("session").get<std::string>() + "\n";
    for (auto it = all.lower_bound(of); it != all.end() && it->first.compare(0, of.size(), of) == 0; it = all.erase(it)) gone.push_back(std::move(it->second));
    return done(json::object());
  }

  const std::string key = job.at("key").get<std::string>();
  auto model = [&] {
    std::lock_guard<std::mutex> g(plans_->mu);
    const auto it = plans_->models.find(key);
    return it == plans_->models.end() ? nullptr : it->second;
  };
  if (cmd == "plan_model" && !job.contains("blob")) return done({{"loaded", model() != nullptr}});
  if (cmd == "plan_run") return run_plans(job, emit, cancel);
  if (cmd == "plan_model") {
    const Mapped blob(job.value("blob", ""));
    const sched::FreeRounding free_rounds(frees(job));
    Exclusive ex(*this);
    if (cancel) { emit({{"id", id}, {"event", "cancelled"}}); return; }
    Timer t;
    if (!model()) {
      // (the weights as the kernels want them are hardly larger than the plain ones, and a model rarely takes all of its files)
      size_t need = blob.size;
      const json files = job.value("files", json::object());
      for (auto& [n, f] : files.items()) need += model_file_bytes(*open_model_file(f.at("path").get<std::string>(), f.value("beside", "")));
      make_room(need, "plan");
      const auto m = plan::load(job, blob.at, blob.size);
      std::lock_guard<std::mutex> g(plans_->mu);
      plans_->models[key] = m;
    }
    return done({{"bytes", model()->bytes}, {"timings", {{"load_ms", t.ms()}}}});
  }
  FAIL("unknown command %s", cmd.c_str());
}

namespace {
// one run on its way: what it reads stays until it is done
struct Going {
  json job;
  Emit emit;
  const std::atomic<bool>* cancel;
  std::shared_ptr<void> over;  // (who gave it hears of its end)
  std::string id;
  std::unique_ptr<Mapped> blob;
  std::shared_ptr<plan::Model> model;
  std::shared_ptr<plan::Session> session;
  std::shared_ptr<plan::Run> run;
  size_t results = 0;
  plan::Stats stats;  // (the next one may be a run of the same plan)
  PinnedBuf in, out;
  hipEvent_t event = nullptr;
  Timer t;
  double read_ms = 0, sent_ms = 0;  // when the plan was read, when all of it was launched
  void say(json j) { j["id"] = id; emit(j); }
  ~Going() { if (event) (void)hipEventDestroy(event); }
};
}  // namespace

// The first one's errors are its caller's; one that joined on the way says its own.
void Engine::run_plans(const json& first, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string key = first.at("key").get<std::string>();
  Exclusive ex(*this);
  std::deque<std::unique_ptr<Going>> going, over;
  std::function<void()> look;  // (the run before is done while this one is still being launched: a long one takes as long to launch as to compute)
  auto begin = [&](Going& g) {
    if (*g.cancel) return g.say({{"event", "cancelled"}});
    g.t.reset();
    {
      std::lock_guard<std::mutex> l(plans_->mu);
      const auto it = plans_->models.find(key);
      // (something else needed the room since: its caller loads it again)
      if (it == plans_->models.end()) return g.say({{"event", "done"}, {"gone", true}});
      g.model = it->second;
      auto& at = plans_->sessions[g.job.at("session").get<std::string>() + "\n" + key];
      if (!at) { at = std::make_shared<plan::Session>(); at->model = key; }
      g.session = at;
    }
    if (g.session->model != key) FAIL("a session is of one model");
    g.blob = std::make_unique<Mapped>(g.job.value("blob", ""));
    const sched::FreeRounding free_rounds(frees(g.job));
    if (g.job.contains("made")) {
      const auto m = g.session->made.find(g.job["made"].get<int64_t>());
      if (m == g.session->made.end()) FAIL("there is no such plan in this session");
      g.run = m->second;
      g.run->on(g.blob->at, g.blob->size);
    } else {
      const json& where = g.job.at("plan");
      const uint64_t from = where.at(0).get<uint64_t>(), n = where.at(1).get<uint64_t>();
      if (from > g.blob->size || n > g.blob->size - from) FAIL("the plan is not in the data that came with it");
      g.run = std::make_shared<plan::Run>(g.blob->at + from, (size_t)n, *g.model, *g.session, g.blob->at, g.blob->size);
      if (g.job.contains("as")) {
        if (g.run->keeps()) FAIL("a plan that keeps something runs once");
        if (g.session->made.size() >= 256) FAIL("a session has 256 plans at most");
        g.session->made[g.job["as"].get<int64_t>()] = g.run;
      }
    }
    g.read_ms = g.t.ms();
    if (device_free_mem() < g.run->peak()) make_room(g.run->peak(), "plan");
    if (const size_t n = g.run->large()) g.in = plans_->staging.take(n);
    uint8_t* const staging = (uint8_t*)g.in.get();
    bool all = false;
    if (g.run->again()) with_room("a plan", nullptr, [&] { all = g.run->launch(*g.cancel, look, staging); });
    else all = g.run->launch(*g.cancel, look, staging);
    if (!all) { sync(); return g.say({{"event", "cancelled"}}); }
    g.sent_ms = g.t.ms();
    if ((g.results = g.run->results())) g.out = plans_->staging.take(g.results);
    g.run->fetch((uint8_t*)g.out.get());
    g.stats = g.run->stats();
    HIP_CHECK(hipEventCreateWithFlags(&g.event, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(g.event, st_main()));
  };
  auto finish = [&](Going& g) {
    if (g.results) put(g.job.at("output").get<std::string>(), g.out.get(), g.results);
    plans_->staging.give(std::move(g.out));
    plans_->staging.give(std::move(g.in));
    const plan::Stats& st = g.stats;
    g.say({{"event", "done"}, {"ops", st.ops}, {"launches", st.launches}, {"fused", st.fused}, {"peak_mb", (double)st.peak / (1 << 20)}, {"timings", {{"read_ms", g.read_ms}, {"sent_ms", g.sent_ms}, {"total_ms", g.t.ms()}}}});
  };
  auto told = [&](Going& g, auto&& f) {
    try {
      f(g);
      return true;
    } catch (std::exception& e) {
      LOGE("job %s failed: %s", g.id.c_str(), e.what());
      g.say({{"event", "error"}, {"message", e.what()}});
      return false;
    }
  };
  look = [&] {
    if (going.empty() || hipEventQuery(going.front()->event) != hipSuccess) return;
    // (what it holds is given back later: that would cut a step that queues)
    over.push_back(std::move(going.front()));
    going.pop_front();
    told(*over.back(), finish);
  };
  auto add = [&](std::unique_ptr<Going> g) {
    g->id = g->job.value("id", "");
    if (told(*g, begin) && g->event) going.push_back(std::move(g));
    else sync();  // (nothing of it is read any more when it goes)
    over.clear();
  };
  auto g = std::make_unique<Going>();
  g->job = first;
  g->emit = emit;
  g->cancel = &cancel;
  add(std::move(g));
  while (!going.empty()) {
    // (two at once: one is computed, the next stands behind it)
    if (going.size() < 2 && next_plan) {
      if (NextPlan n = next_plan(key); n.over) {
        auto g = std::make_unique<Going>();
        g->job = std::move(n.job);
        g->emit = std::move(n.emit);
        g->cancel = n.cancel;
        g->over = std::move(n.over);
        add(std::move(g));
        continue;
      }
    }
    const hipError_t e = hipEventQuery(going.front()->event);
    if (e == hipErrorNotReady) {
      std::this_thread::sleep_for(std::chrono::microseconds(20));
      continue;
    }
    HIP_CHECK(e);
    told(*going.front(), finish);
    going.pop_front();
  }
  sync();
}

}  // namespace korat
