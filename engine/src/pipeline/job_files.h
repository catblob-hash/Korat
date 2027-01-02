// Files of jobs, written whole
#pragma once
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "core/common.h"

namespace korat {

// a file that is there once all of it is
inline void write_whole(const std::string& path, const void* p, size_t n) {
  namespace fs = std::filesystem;
  const fs::path to = fs::u8path(path), tmp = fs::u8path(path + ".tmp");
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write((const char*)p, (std::streamsize)n);
    f.close();
    if (!f) {
      std::error_code ec;
      fs::remove(tmp, ec);
      FAIL("cannot write %s (is the disk full?)", path.c_str());
    }
  }
  fs::rename(tmp, to);
}
template <class T>
void write_whole(const std::string& path, const T& v) { write_whole(path, v.data(), v.size() * sizeof(v[0])); }


}  // namespace korat
