// korat-llm-convert: Hugging Face checkpoint -> Korat LLM store, shard by shard (so a checkpoint larger than the
// free disk can be converted while it downloads).
//   korat-llm-convert <hf_dir> <out_dir> [--wait] [--delete] [--threads N]
//     experts (fused bf16 gate_up_proj / down_proj) and n-gram embedding shards -> x16 files (lossless, ~66%);
//     everything else -> dense-<shard>.safetensors (bit copies). Every x16 file is decoded and compared with the
//     source before the shard is marked done (and, with --delete, removed). --wait keeps polling for shards still
//     being downloaded (complete = file present without ".part").
//   korat-llm-convert test <file.x16>     GPU decode vs CPU decode, timing
#include <cinttypes>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <thread>
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "core/safetensors.h"
#include "core/os.h"
#include "arch/llm_kernels.h"
#include "runtime/datapath/codec/x16.h"
#include "runtime/datapath/codec/x16_gpu.h"

using namespace korat;
using json = nlohmann::json;
namespace x16 = korat::x16;

static bool exists(const std::string& p) {
  std::error_code ec;
  return std::filesystem::exists(p, ec);
}
static void mkdir_(const std::string& p) {
  std::error_code ec;
  std::filesystem::create_directory(p, ec);
}
static const char* dt_str(korat::DT d) {
  switch (d) {
    case korat::DT::F32: return "F32";
    case korat::DT::F16: return "F16";
    case korat::DT::BF16: return "BF16";
    case korat::DT::I8: return "I8";
    case korat::DT::U8: return "U8";
    case korat::DT::I32: return "I32";
    case korat::DT::I64: return "I64";
    case korat::DT::F8E4M3: return "F8_E4M3";
    default: FAIL("unsupported dtype");
  }
}
static bool ends_with(const std::string& s, const std::string& e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

// write a safetensors file with the given tensors copied from `st`
static void write_safetensors(const std::string& path, const SafeTensors& st, const std::vector<std::string>& names) {
  json h = json::object();
  size_t off = 0;
  for (auto& n : names) {
    const TInfo& t = st.info(n);
    h[n] = {{"dtype", dt_str(t.dt)}, {"shape", t.shape}, {"data_offsets", {off, off + t.nbytes}}};
    off += t.nbytes;
  }
  h["__metadata__"] = {{"format", "pt"}};
  std::string hs = h.dump();
  while (hs.size() % 8) hs += ' ';
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) FAIL("cannot create %s", tmp.c_str());
  uint64_t hl = hs.size();
  fwrite(&hl, 8, 1, f);
  fwrite(hs.data(), 1, hs.size(), f);
  for (auto& n : names) {
    const TInfo& t = st.info(n);
    if (fwrite(st.data(t), 1, t.nbytes, f) != t.nbytes) FAIL("write %s", tmp.c_str());
  }
  if (fflush(f) || !os::flush(f) || fclose(f)) FAIL("write %s", tmp.c_str());
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) FAIL("rename %s", path.c_str());
}

static void verify_x16(const std::string& path, const uint16_t* src, size_t n) {
  x16::File f;
  f.open(path);
  if (f.h.n_elems != n) FAIL("%s: %" PRIu64 " elements, expected %zu", path.c_str(), (uint64_t)f.h.n_elems, n);
  auto d = x16::decode_file(f);
  if (memcmp(d.data(), src, n * 2)) FAIL("%s: decoded data differs from the source", path.c_str());
}

static int test(const std::string& path) {
  device_init();
  x16::File f;
  f.open(path);
  Timer tc;
  auto ref = x16::decode_file(f);
  const double cpu_ms = tc.ms();
  std::vector<uint8_t> data(f.boff.back());
  if (!datapath::read_full(f.fd, data.data(), data.size(), f.h.data_off)) FAIL("read");
  auto lut = x16::make_lut(f.tables[0]);
  std::vector<x16::Blk> b;
  for (uint32_t i = 0; i < f.h.n_blocks; i++) b.push_back({f.boff[i], (uint64_t)i * f.h.block_elems, (uint32_t)f.block_n(i), 0});
  while (b.size() % 4) b.push_back({0, 0, 0, 0});
  DBuf ds = upload(data), dl = upload(lut), dout((size_t)f.h.n_elems * 2);
  DBuf db = upload(b);
  x16::decode_gpu(ds.as<uint8_t>(), db.as<x16::Blk>(), (int)b.size(), dl.as<uint32_t>(), dout.as<bf16_t>(), st_main());
  korat::sync();
  Timer tg;
  const int reps = 10;
  for (int r = 0; r < reps; r++)
    x16::decode_gpu(ds.as<uint8_t>(), db.as<x16::Blk>(), (int)b.size(), dl.as<uint32_t>(), dout.as<bf16_t>(), st_main());
  korat::sync();
  const double gpu_ms = tg.ms() / reps;
  auto g = download<uint16_t>(dout.get(), f.h.n_elems);
  const bool ok = !memcmp(g.data(), ref.data(), ref.size() * 2);
  printf("%s: %" PRIu64 " elems, %.1f MB -> %.1f MB (%.1f%%), %u blocks; CPU decode %.1f ms (%.2f GB/s out), GPU %.3f ms (%.1f GB/s out) %s\n",
         path.c_str(), (uint64_t)f.h.n_elems, f.h.n_elems * 2 / 1e6, (f.h.data_off + f.boff.back()) / 1e6,
         100.0 * (f.h.data_off + f.boff.back()) / (f.h.n_elems * 2.0), f.h.n_blocks, cpu_ms, f.h.n_elems * 2 / cpu_ms / 1e6,
         gpu_ms, f.h.n_elems * 2 / gpu_ms / 1e6, ok ? "MATCH" : "MISMATCH");
  return ok ? 0 : 1;
}

// full decode to a raw file, or selected rows (row = shape[1] elements) to a raw file
static int decode_cmd(int argc, char** argv) {
  x16::File f;
  f.open(argv[2]);
  FILE* o = fopen(argv[3], "wb");
  if (!o) FAIL("cannot write %s", argv[3]);
  if (!strcmp(argv[1], "decode")) {
    auto d = x16::decode_file(f);
    fwrite(d.data(), 2, d.size(), o);
  } else {
    const int64_t rl = f.h.shape[1];
    const int rpb = (int)(f.h.block_elems / rl);
    auto lut = x16::make_lut(f.tables[0]);
    std::vector<uint16_t> dec(f.h.block_elems);
    std::vector<uint8_t> buf;
    int64_t cur = -1;
    for (int i = 4; i < argc; i++) {
      const int64_t r = atoll(argv[i]), b = r / rpb;
      if (b != cur) {
        buf.resize(f.boff[b + 1] - f.boff[b]);
        if (!datapath::read_full(f.fd, buf.data(), buf.size(), f.h.data_off + f.boff[b])) FAIL("read");
        x16::decode_block_lut(buf.data(), f.block_n((int)b), lut.data(), dec.data());
        cur = b;
      }
      fwrite(dec.data() + (r % rpb) * rl, 2, rl, o);
    }
  }
  fclose(o);
  return 0;
}

int main(int argc, char** argv) {
  korat::os::init();
  try {
    if (argc >= 3 && !strcmp(argv[1], "test")) return test(argv[2]);
    if (argc >= 4 && (!strcmp(argv[1], "decode") || !strcmp(argv[1], "rows"))) return decode_cmd(argc, argv);
    if (argc < 3) {
      fprintf(stderr, "usage: korat-llm-convert <hf_dir> <out_dir> [--wait] [--delete] [--threads N]\n");
      return 2;
    }
    std::string in = argv[1], out = argv[2];
    bool wait = false, del = false;
    int threads = (int)std::thread::hardware_concurrency();
    for (int i = 3; i < argc; i++) {
      if (!strcmp(argv[i], "--wait")) wait = true;
      else if (!strcmp(argv[i], "--delete")) del = true;
      else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
      else FAIL("unknown option %s", argv[i]);
    }
    mkdir_(out);
    mkdir_(out + "/x16");
    mkdir_(out + "/.done");
    std::ifstream fi(in + "/model.safetensors.index.json");
    if (!fi) FAIL("%s: no index", in.c_str());
    json ix = json::parse(fi);
    std::map<std::string, std::vector<std::string>> shards;
    for (auto& [k, v] : ix["weight_map"].items()) shards[v.get<std::string>()].push_back(k);
    // small files
    for (const char* f : {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
                          "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                          "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py",
                          "README-tokenizer.md", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
                          "tokenizer-compat/chat_template.jinja", "tokenizer-compat/vocab.json", "tokenizer-compat/merges.txt"}) {
      const std::string s = in + "/" + f, d = out + "/" + f;
      if (!exists(s) || exists(d)) continue;
      if (strchr(f, '/')) mkdir_(out + "/" + std::string(f).substr(0, std::string(f).find('/')));
      std::ifstream a(s, std::ios::binary);
      std::ofstream b(d, std::ios::binary);
      b << a.rdbuf();
    }
    for (;;) {
      int pending = 0;
      for (auto& [shard, names] : shards) {
        const std::string done = out + "/.done/" + shard;
        if (exists(done)) continue;
        const std::string sp = in + "/" + shard;
        if (!exists(sp)) {
          pending++;
          continue;
        }
        Timer t;
        SafeTensors st(sp);
        std::vector<std::string> dense;
        size_t raw = 0, comp = 0;
        for (auto& n : names) {
          const TInfo& ti = st.info(n);
          const bool expert = ti.dt == korat::DT::BF16 && ti.shape.size() == 3 &&
                              (ends_with(n, ".mlp.experts.gate_up_proj") || ends_with(n, ".mlp.experts.down_proj"));
          const bool ngram = ti.dt == korat::DT::BF16 && n.find(".ngram_embedding.shard_") != std::string::npos;
          if (!expert && !ngram) {
            dense.push_back(n);
            continue;
          }
          const std::string xp = out + "/x16/" + n + ".x16";
          const uint16_t* src = (const uint16_t*)st.data(ti);
          const size_t ne = (size_t)ti.numel();
          int gb = 0, blk = x16::kBlock;
          if (expert) gb = (int)((ti.shape[1] * ti.shape[2] + x16::kBlock - 1) / x16::kBlock);
          else blk = 32 * (int)ti.shape[1];  // 32 embedding rows per block
          const size_t c = x16::write_file(xp, src, ne, ti.shape, gb, threads, blk);
          verify_x16(xp, src, ne);
          raw += ne * 2;
          comp += c;
        }
        std::string base = shard.substr(0, shard.size() - strlen(".safetensors"));
        if (!dense.empty()) write_safetensors(out + "/dense-" + base + ".safetensors", st, dense);
        { std::ofstream(done) << "ok\n"; }
        fprintf(stderr, "%s: %zu dense, x16 %.2f GB -> %.2f GB (%.1f%%) in %.1f s%s\n", shard.c_str(), dense.size(), raw / 1e9,
                comp / 1e9, raw ? 100.0 * comp / raw : 0.0, t.ms() / 1000, del ? ", source deleted" : "");
        if (del) {
          std::error_code ec;
          std::filesystem::remove(sp, ec);
        }
      }
      if (!pending || !wait) break;
      std::this_thread::sleep_for(std::chrono::seconds(20));
    }
    // indexes (complete only when every shard is done)
    json wm = json::object(), xm = json::object();
    bool all = true;
    for (auto& [shard, names] : shards) {
      if (!exists(out + "/.done/" + shard)) { all = false; continue; }
      const std::string base = shard.substr(0, shard.size() - strlen(".safetensors"));
      for (auto& n : names) {
        const std::string xp = "x16/" + n + ".x16";
        if (exists(out + "/" + xp)) xm[n] = xp;
        else wm[n] = "dense-" + base + ".safetensors";
      }
    }
    std::ofstream(out + "/model.safetensors.index.json") << json{{"metadata", json::object()}, {"weight_map", wm}}.dump(1);
    std::ofstream(out + "/x16.json") << xm.dump(1);
    fprintf(stderr, "%s: %zu dense tensors, %zu x16 tensors%s\n", out.c_str(), wm.size(), xm.size(),
            all ? "" : " (incomplete: shards missing)");
    return all ? 0 : 3;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
