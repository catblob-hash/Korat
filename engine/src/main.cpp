// korat-engine: inference process for one GPU. Protocol: one JSON object per line on stdin (commands) and stdout
// (events). Logs go to stderr. Generate jobs run concurrently (up to max_active, see "configure"; their denoising
// steps are batched by the engine); "cancel" is immediate.
//
// commands:
//   {"cmd":"configure", "id":..., "max_active": n, "lora_mode": "merge"|"dynamic", "max_batch_rows": n}
//   {"cmd":"generate", "id":..., ...}   Qwen-Image 2.1 / MOSS-Image / MiniMax H3 generation (pipeline/engine*.cpp)
//   {"cmd":"text" | "vae_encode" | "sample" | "vae_decode" | "latent_convert", ...}   one node of a graph (values
//                                       kept here, engine.h)
//   {"cmd":"samples", "id":..., "jobs": [sample, ...]}   a Sampler node's latents together, as one job (engine.h)
//   {"cmd":"free", "values": [id, ...]}  values let go of
//   {"cmd":"pe", "id":..., ...}         prompt enhancement with a Qwen3-VL / Qwen3.5 LLM, streams token ids
//   {"cmd":"cancel", "target": id}      cancel a queued or running job
//   {"cmd":"status"} / {"cmd":"unload","what":"all|te|dit|vae|cache"} / {"cmd":"quit"}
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

using namespace korat;

static std::mutex g_out_mu;
static void emit(const json& j) {
  std::lock_guard<std::mutex> lk(g_out_mu);
  std::cout << j.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
  std::cout.flush();
}

int main(int argc, char** argv) {
  korat::os::init();
  std::ios::sync_with_stdio(false);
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
        try {
          if (cmd == "generate" || cmd == "sample") engine.generate(job, emit, *cancel);
          else if (cmd == "samples") engine.samples(job, emit, *cancel);
          else if (cmd == "text") engine.text(job, emit, *cancel);
          else if (cmd == "vae_encode") engine.vae_encode(job, emit);
          else if (cmd == "vae_decode") engine.vae_decode(job, emit);
          else if (cmd == "latent_convert") engine.latent_convert(job, emit);
          else if (cmd == "pe") engine.prompt_enhance(job, emit, *cancel);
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
    try {
      j = json::parse(line);
    } catch (std::exception& e) {
      emit({{"event", "error"}, {"message", std::string("bad json: ") + e.what()}});
      continue;
    }
    const std::string cmd = j.value("cmd", "");
    const std::string id = j.value("id", "");
    if (cmd == "cancel") {
      const std::string target = j.value("target", "");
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
    if (cmd == "configure" && j.contains("max_active")) max_active = std::max(1, j["max_active"].get<int>());
    Flag f = std::make_shared<std::atomic<bool>>(false);
    if (!id.empty()) live[id] = f;
    if (cmd == "generate" || cmd == "sample" || cmd == "samples" || cmd == "text" || cmd == "vae_encode" || cmd == "vae_decode" || cmd == "latent_convert") {
      queue.push_back({std::move(j), f});
      cv.notify_all();
    } else {
      start(std::move(j), f, false);
    }
    cv.notify_all();
  }
  {
    std::unique_lock<std::mutex> lk(mu);
    if (quit_cmd) {  // "quit": cancel everything; end of input: finish what was sent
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
  std::_Exit(0);  // job threads still running (if any) hold the GPU; the process ends with them
}
