#pragma once

#include <atomic>
#include <cstdio>
#include <set>
#include <memory>
#include <mutex>
#include <string>

struct OpenMXMemoryLog {
  struct Close {
    void operator()(std::FILE* f) const noexcept { std::fclose(f); }
  };

  // Calculations on one context run sequentially. Workers can record
  // different allocations concurrently between begin and finish.
  std::mutex mutex;
  std::unique_ptr<std::FILE, Close> file;
  std::string path;
  long double total = 0;
  std::set<std::string, std::less<>> sections;
  std::atomic<int> error{0};
  bool enabled = false;
};
