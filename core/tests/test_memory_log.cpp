#include <openmx_core.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace fs = std::filesystem;
void check(bool value, const std::string& message)
{
  if (!value) throw std::runtime_error(message);
}
struct Scratch {
  fs::path root = fs::current_path()/("memory-log-" + std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  Scratch() { check(fs::create_directory(root), "cannot create test directory"); }
  ~Scratch() { fs::remove_all(root); }
};

std::string read(const fs::path& file)
{
  std::ifstream stream(file);
  check(stream.good(), "missing memory report");
  return {std::istreambuf_iterator<char>(stream), {}};
}

void run()
{
  Scratch scratch;
  const std::string prefix = scratch.root.string() + "/";
  using Context = std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
  char error[256];
  Context a(openmx_core_create_host(error, sizeof(error)), openmx_core_destroy);
  Context b(openmx_core_create_host(error, sizeof(error)), openmx_core_destroy);
  auto* first = openmx_core_memory_log(a.get());
  auto* other = openmx_core_memory_log(b.get());
  check(first && other && first != other, "independent memory reports");
  check(!openmx_memory_enabled(first) && !openmx_memory_enabled(nullptr), "default is off");
  openmx_memory_begin(first, 0, prefix.c_str(), "off", 0);
  check(!openmx_memory_first(first, "test"), "disabled report must ignore sections");
  openmx_memory_record(first, "off", 100);
  check(openmx_memory_finish(first, error, sizeof(error)) && !fs::exists(prefix+"off.memory0"),
        "disabled report");

  const auto blocked = prefix+"blocked.memory4";
  fs::create_directory(blocked);
  openmx_memory_begin(first, 1, prefix.c_str(), std::string("blocked").c_str(), 4);
  openmx_memory_record(first, "failed", 1);
  openmx_memory_begin(other, 1, prefix.c_str(), "other", 2);
  openmx_memory_record(other, "one", 1048576);
  check(!openmx_memory_finish(first, error, sizeof(error)) &&
        std::string(error).find(blocked) != std::string::npos && fs::is_directory(blocked),
        "report an open failure without touching other contexts");

  openmx_memory_begin(first, 1, prefix.c_str(), "x", 0);
  check(openmx_memory_first(first, std::string("test").c_str()) &&
        !openmx_memory_first(first, "test") && openmx_memory_first(other, "test"),
        "first use belongs to each report");
  std::vector<std::thread> workers;
  for (int j=0; j<4; ++j) workers.emplace_back([first] {
    for (int k=0; k<32; ++k) openmx_memory_record(first, "item", 4096);
  });
  for (auto& worker : workers) worker.join();
  const auto partial = read(prefix+"x.memory0");
  check(std::count(partial.begin(),partial.end(),'\n') == 128, "records available during calculation");
  check(openmx_memory_finish(first, error, sizeof(error)) && !*error, "finish");
  check(openmx_memory_finish(first, error, sizeof(error)), "idempotent finish");
  check(read(prefix+"x.memory0") == partial + "Memory: total                                               0.50 MBytes\n",
        "sum unrounded records exactly once");
  openmx_core_finish(b.get());
  check(read(prefix+"other.memory2").find("total                                               1.00 MBytes") !=
        std::string::npos, "context closes unfinished report");

  openmx_memory_begin(first, 1, prefix.c_str(), "x", 0);
  check(openmx_memory_first(first, "test"), "new calculation must reset first use");
  openmx_memory_record(first, "large", std::size_t(1) << 33);
  check(openmx_memory_finish(first, error, sizeof(error)), "reuse");
  const auto repeated = read(prefix+"x.memory0");
  check(std::count(repeated.begin(),repeated.end(),'\n') == 2 &&
        repeated.find("8192.00 MBytes") != std::string::npos, "new run resets total and uses size_t");

#ifdef __linux__
  if (fs::is_character_file("/dev/full")) {
    fs::create_symlink("/dev/full", prefix+"full.memory0");
    openmx_memory_begin(first, 1, prefix.c_str(), "full", 0);
    openmx_memory_record(first, "full", 1);
    openmx_memory_record(first, "later", 2);
    check(!openmx_memory_finish(first, error, sizeof(error)) && *error, "deferred write failure");
  }
#endif
}
} // namespace

int main()
{
  try {
    run();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
