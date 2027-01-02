// korat-engine: inference process for one GPU. Protocol: one JSON object per line on stdin (commands) and stdout
// (events). Logs go to stderr. Generate jobs run concurrently (up to max_active, see "configure"; their denoising
// steps are batched by the engine); "cancel" is immediate.
//
// commands:
//   {"cmd":"configure", "id":..., "max_active": n, "lora_mode": "merge"|"dynamic", "max_batch_rows": n,
//    "pass_rows": n}
//   {"cmd":"generate", "id":..., ...}   Qwen-Image 2.1 / MOSS-Image / MiniMax H3 generation (pipeline/engine*.cpp)
//   {"cmd":"text" | "vae_encode" | "sample" | "vae_decode" | "latent_convert", ...}   one node of a graph (values
//                                       kept here, engine.h)
//   {"cmd":"samples", "id":..., "jobs": [sample, ...]}   a Sampler node's latents together, as one job (engine.h)
//   {"cmd":"free", "values": [id, ...]}  values let go of
//   {"cmd":"vision", "id":..., "task": "segment", ...}   masks of objects (pipeline/engine_vision.cpp)
//   {"cmd":"speech", "id":..., "pieces": [{tokens, ...}], ...}   speech from text (pipeline/engine_speech.cpp; Qwen3-TTS: engine_speech_qwen.cpp, VoxCPM2: engine_speech_vox.cpp, Drama 3: engine_speech_fish.cpp, Kokoro: engine_speech_kokoro.cpp, Chatterbox: engine_speech_chatter.cpp)
//   {"cmd":"denoise", "id":..., "model", "input", "output"}   a recording without its noise (pipeline/engine_denoise.cpp)
//   {"cmd":"pe", "id":..., ...}         prompt enhancement with a Qwen3-VL / Qwen3.5 LLM, streams token ids
//   {"cmd":"cancel", "target": id}      cancel a queued or running job
//   {"cmd":"song", "id":..., "text": [tokens], "takes": [{seed}], ...}   songs from lyrics, with their score (YuE2; pipeline/engine_song.cpp)
//   {"cmd":"song_hear", "id":..., "what": "score" | "codes", ...}   the score or the codes of a recording (pipeline/engine_song_hear.cpp)
//   {"cmd":"latent_upscale", "id":..., "model", "latent", "format", "value", ...}   a latent made larger (pipeline/engine_steppe.cpp)
//   {"cmd":"music", "id":..., "flash": {..}, "op": "write" | "song" | "listen" | "encode", ...}   songs that sound while they are written (ACE-Music V1 Flash; pipeline/engine_music_flash.cpp)
//   {"cmd":"status"} / {"cmd":"unload","what":"all|te|dit|vae|vision|speech|song|song_hear|music|cache"} / {"cmd":"quit"}
#include <condition_variable>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "pipeline/engine.h"
#include "pipeline/plan.h"
#include "core/parallel.h"
#include "runtime/datapath/codec/pak/pak.h"

using namespace korat;

static std::mutex g_out_mu;
static void emit(const json& j) {
  std::lock_guard<std::mutex> lk(g_out_mu);
  std::cout << j.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
  std::cout.flush();
}

// korat-engine pack make FILE [--drop] | restore FILE.korat FILE | info FILE.korat | check FILE.korat | hash FILE | cost [FILE.korat]
// Compressed model files (runtime/datapath/codec/pak/pak.h). Events on stdout as a job's: progress {"done", "all"}, done, error;
// "cancel" (or the end) on stdin stops it.
static int pack_main(int argc, char** argv) {
  const std::string what = argc > 0 ? argv[0] : "", file = argc > 1 ? argv[1] : "";
  auto head = [](const pak::Head& h, const std::string& name) {
    return json{{"name", name}, {"bytes", h.src_bytes}, {"packed", h.bytes}, {"hash", pak::hex(h.src_hash)}, {"codec", h.codec}, {"version", h.version}};
  };
  try {
    if (what == "info") {
      const auto f = pak::open(file);
      json j = head(f->h, f->name);
      size_t coded = 0;
      for (auto& p : f->parts) coded += p.bytes;
      j["event"] = "done", j["coded"] = coded, j["parts"] = f->parts.size(), j["extents"] = f->raw.size();
      emit(j);
      return 0;
    }
    if (what == "hash") {
      emit({{"event", "done"}, {"hash", pak::hex(pak::hash_file(file))}});
      return 0;
    }
    std::string arch;
    bool drop = false;
    for (int i = 1; i < argc; i++) {
      if (std::string(argv[i]) == "--arch" && i + 1 < argc) arch = argv[++i];
      if (std::string(argv[i]) == "--drop") drop = true;
    }
    device_init(arch);
    if (what == "make" && !file.empty()) {
      pak::Ask ask;
      ask.drop = drop;
      auto stop = std::make_shared<std::atomic<bool>>(false);
      std::thread([stop] {
        std::string l;
        while (std::getline(std::cin, l))
          if (l.find("cancel") != std::string::npos) break;
        if (l.find("cancel") != std::string::npos) *stop = true;
      }).detach();
      ask.stop = [stop] { return stop->load(); };
      double last = -1;
      ask.progress = [&](uint64_t done, uint64_t all) {
        const double p = all ? (double)done / (double)all : 1;
        if (p - last < 0.01 && done != all) return;
        last = p;
        emit({{"event", "progress"}, {"done", done}, {"all", all}});
      };
      const pak::Made m = pak::make(file, ask);
      emit({{"event", "done"}, {"bytes", m.src}, {"packed", m.out}, {"hash", pak::hex(m.hash)}, {"already", m.already}, {"ms", (int64_t)(m.seconds * 1e3)}});
    } else if (what == "restore" && argc > 2) {
      pak::restore(file, argv[2]);
      emit({{"event", "done"}});
    } else if (what == "check") {
      Timer t;
      const auto f = pak::open(file);
      const size_t n = f->h.src_bytes, P = pak::kHashPiece;
      std::vector<pak::Hash> h((n + P - 1) / P);
      parallel_for((int64_t)h.size(), 8, [&](int64_t i) {
        static thread_local std::vector<uint8_t> b;
        b.resize(P);
        const size_t o = (size_t)i * P, k = std::min(P, n - o);
        pak::read(*f, o, k, b.data());
        h[(size_t)i] = pak::hash_piece(b.data(), k);
      });
      const bool ok = pak::hash_all(h, n) == f->h.src_hash;
      emit({{"event", ok ? "done" : "error"}, {"message", ok ? "every byte is the original's" : "other bytes than the original's"}, {"ms", t.ms()}});
      if (!ok) std::_Exit(1);
    } else if (what == "cost") {
      const auto c = file.empty() || file[0] == '-' ? pak::decode_cost() : pak::measure(file);
      emit({{"event", "done"}, {"latency_us", c.latency * 1e6}, {"gb_s", c.rate / 1e9}, {"measured", c.measured}});
    } else {
      emit({{"event", "error"}, {"message", "pack make FILE [--drop] | restore FILE.korat FILE | info FILE.korat | check FILE.korat | hash FILE | cost [FILE.korat]"}});
      return 2;
    }
  } catch (std::exception& e) {
    emit({{"event", "error"}, {"message", e.what()}});
    std::cout.flush();
    std::_Exit(1);
  }
  std::cout.flush();
  std::_Exit(0);  // (the thread at stdin, HIP's own at their work)
}

int main(int argc, char** argv) {
  korat::os::init();
  std::ios::sync_with_stdio(false);
  // (tied, reading a command flushes std::cout, behind the back of g_out_mu: now and then an event came twice, or not at all)
  std::cin.tie(nullptr);
  if (argc > 1 && std::string(argv[1]) == "pack") return pack_main(argc - 2, argv + 2);
  // what the kernel library offers to plugins, without opening a card (backend/src/kernels.rs)
  if (argc > 1 && std::string(argv[1]) == "kernels") {
    try {
      std::cout << korat::plan::describe().dump() << std::endl;
    } catch (std::exception& e) {
      std::cerr << e.what() << std::endl;
      std::_Exit(1);
    }
    std::_Exit(0);
  }
  std::string arch;  // empty: the first GPU of a target this build has code for
  for (int i = 1; i + 1 < argc; i++)
    if (std::string(argv[i]) == "--arch") arch = argv[i + 1];
  try {
    device_init(arch);
  } catch (std::exception& e) {
    emit({{"event", "fatal"}, {"message", e.what()}});
    return 1;
  }
  Engine engine;
  std::mutex mu;
  std::condition_variable cv;
  using Flag = std::shared_ptr<std::atomic<bool>>;
  struct Queued {
    json job;
    Flag cancel;
  };
  std::deque<Queued> queue;          // generate jobs waiting for a slot
  std::map<std::string, Flag> live;  // queued + running jobs by id
  int active = 0, threads = 0, max_active = 1;
  bool quit = false;

  // a job on its own thread; `slot`: counts against max_active
  auto start = [&](json job, Flag cancel, bool slot) {
    threads++;
    std::thread([&, job = std::move(job), cancel, slot] {
      (void)hipSetDevice(dev().id);
      const std::string id = job.value("id", "");
      const std::string cmd = job.value("cmd", "");
      if (cancel->load()) {
        emit({{"id", id}, {"event", "cancelled"}});
      } else {
        // time the driver kept our queues off the card meanwhile (os.h; normally none)
        const int64_t stopped0 = os::gpu_stopped_ms();
        const auto emit = [stopped0](json j) {
          if (j.value("event", "") == "done")
            if (const int64_t ms = os::gpu_stopped_ms() - stopped0; ms > 0) {
              LOGW("the driver stopped the GPU's queues for %lld ms during job %s", (long long)ms, j.value("id", "").c_str());
              if (j.contains("timings")) j["timings"]["gpu_stopped_ms"] = ms;
            }
          ::emit(j);
        };
        try {
          if (cmd == "generate" || cmd == "sample") engine.generate(job, emit, *cancel);
          else if (cmd == "samples") engine.samples(job, emit, *cancel);
          else if (cmd == "text") engine.text(job, emit, *cancel);
          else if (cmd == "vae_encode") engine.vae_encode(job, emit);
          else if (cmd == "vae_decode") engine.vae_decode(job, emit);
          else if (cmd == "latent_convert") engine.latent_convert(job, emit);
          else if (cmd == "pe") engine.prompt_enhance(job, emit, *cancel);
          else if (cmd == "vision") engine.vision(job, emit, *cancel);
          else if (cmd == "speech") engine.speech(job, emit, *cancel);
          else if (cmd == "song") engine.song(job, emit, *cancel);
          else if (cmd == "song_hear") engine.song_hear(job, emit, *cancel);
          else if (cmd == "music") engine.music_flash(job, emit, *cancel);
          else if (cmd == "denoise") engine.denoise(job, emit, *cancel);
          else if (cmd == "latent_upscale") engine.latent_upscale(job, emit, *cancel);
          else if (cmd == "kernels" || cmd == "tensors" || cmd == "tensor_values" || cmd == "tensor_rows" || cmd == "plan_model" || cmd == "plan_run" || cmd == "plan_end") engine.plans(job, emit, *cancel);
          else if (cmd == "unload") { engine.unload(job.value("what", "all")); emit({{"id", id}, {"event", "done"}}); }
          else if (cmd == "status") { json s = engine.status(); s["id"] = id; s["max_active"] = max_active; emit(s); }
          else if (cmd == "configure") {
            engine.configure(job);
            emit({{"id", id}, {"event", "done"}, {"options", engine.options()}, {"max_active", max_active}});
          } else emit({{"id", id}, {"event", "error"}, {"message", "unknown command " + cmd}});
        } catch (std::exception& e) {
          LOGE("job %s failed: %s", id.c_str(), e.what());
          emit({{"id", id}, {"event", "error"}, {"message", e.what()}});
        }
      }
      std::lock_guard<std::mutex> lk(mu);
      if (slot) active--;
      threads--;
      if (!id.empty()) live.erase(id);
      cv.notify_all();
    }).detach();
  };

  // (a plan at work asks for the one behind it: pipeline/engine_plan.cpp)
  engine.next_plan = [&](const std::string& key) {
    Engine::NextPlan n;
    std::lock_guard<std::mutex> lk(mu);
    if (queue.empty() || queue.front().job.value("cmd", "") != "plan_run" || queue.front().job.value("key", "") != key) return n;
    Queued q = std::move(queue.front());
    queue.pop_front();
    const std::string id = q.job.value("id", "");
    n.job = std::move(q.job);
    n.emit = ::emit;
    n.cancel = q.cancel.get();
    n.over = std::shared_ptr<void>(&queue, [&, id, flag = q.cancel](void*) {
      std::lock_guard<std::mutex> lk(mu);
      if (!id.empty()) live.erase(id);
      cv.notify_all();
    });
    return n;
  };

  // dispatcher: queued generate jobs into free slots, in order
  std::thread dispatcher([&] {
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      cv.wait(lk, [&] { return quit || (!queue.empty() && active < max_active); });
      if (quit) return;
      Queued q = std::move(queue.front());
      queue.pop_front();
      active++;
      start(std::move(q.job), q.cancel, true);
    }
  });

  emit({{"event", "ready"}, {"device", dev().name}, {"arch", dev().arch}, {"vram_total", dev().total_mem},
        {"samplers", list_samplers()}, {"schedulers", list_schedulers()}});
  std::string line;
  bool quit_cmd = false;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    json j;
    std::string cmd, id, target;
    try {
      j = json::parse(line);
      cmd = j.value("cmd", "");  // (a line that is no object, a name that is no string: an error too)
      id = j.value("id", "");
      target = j.value("target", "");
    } catch (std::exception& e) {
      emit({{"event", "error"}, {"message", std::string("bad json: ") + e.what()}});
      continue;
    }
    if (cmd == "cancel") {
      std::lock_guard<std::mutex> lk(mu);
      auto it = live.find(target);
      if (it != live.end()) it->second->store(true);
      // a queued job reports "cancelled" when its turn comes (immediately: the flag is checked first)
      for (auto qi = queue.begin(); qi != queue.end(); ++qi)
        if (qi->job.value("id", "") == target) {
          json job = std::move(qi->job);
          Flag f = qi->cancel;
          queue.erase(qi);
          start(std::move(job), f, false);
          break;
        }
      continue;
    }
    if (cmd == "quit") { quit_cmd = true; break; }
    if (cmd == "ping") { emit({{"id", id}, {"event", "pong"}}); continue; }
    if (cmd == "free") {
      try {
        engine.free_values(j);
        emit({{"id", id}, {"event", "done"}});
      } catch (std::exception& e) {
        emit({{"id", id}, {"event", "error"}, {"message", e.what()}});
      }
      continue;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (cmd == "configure" && j.contains("max_active") && j["max_active"].is_number_integer()) max_active = std::max(1, j["max_active"].get<int>());
    Flag f = std::make_shared<std::atomic<bool>>(false);
    if (!id.empty()) live[id] = f;
    if (cmd == "generate" || cmd == "sample" || cmd == "samples" || cmd == "text" || cmd == "vae_encode" || cmd == "vae_decode" || cmd == "latent_convert" || cmd == "vision" || cmd == "speech" || cmd == "denoise" || cmd == "plan_model" || cmd == "plan_run" || cmd == "song" || cmd == "song_hear" || cmd == "music") {
      queue.push_back({std::move(j), f});
      cv.notify_all();
    } else {
      start(std::move(j), f, false);
    }
    cv.notify_all();
  }
  if (const char* e = getenv("KORAT_OWNED"); e && *e) quit_cmd = true;
  {
    std::unique_lock<std::mutex> lk(mu);
    if (quit_cmd) {  // "quit": cancel everything; end of input: finish what was sent (KORAT_OWNED: whoever owns this process is gone, as "quit")
      for (auto& kv : live) kv.second->store(true);
      for (auto& q : queue) emit({{"id", q.job.value("id", "")}, {"event", "cancelled"}});
      queue.clear();
    } else {
      cv.wait(lk, [&] { return queue.empty(); });
    }
    quit = true;
    cv.notify_all();
  }
  dispatcher.join();
  {
    std::unique_lock<std::mutex> lk(mu);
    if (quit_cmd) cv.wait_for(lk, std::chrono::seconds(30), [&] { return threads == 0; });
    else cv.wait(lk, [&] { return threads == 0; });
  }
  SafeTensors::audit_open();
  std::_Exit(0);  // job threads still running (if any) hold the GPU; the process ends with them
}
