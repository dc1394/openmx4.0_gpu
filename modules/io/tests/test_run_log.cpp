#include <openmx/io/run_log.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;

void check(bool ok, const std::string& message)
{
  if (!ok) throw std::runtime_error(message);
}

struct Scratch {
  fs::path root = fs::current_path()/("io-run-log-" + std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  Scratch() { check(fs::create_directory(root), "scratch directory"); }
  ~Scratch() { fs::remove_all(root); }
};

std::string read(const fs::path& file)
{
  std::ifstream input(file, std::ios::binary);
  check(input.good(), "missing " + file.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

void run()
{
  Scratch scratch;
  const auto& root = scratch.root;
  const auto directory = root.string() + "/";
  const auto input = directory + "sample.dat";
  std::ofstream(input) << "data\n";
  const std::string large(190000, 'z');
  std::ofstream(root/"test.out") << "old";
  std::ofstream(root/"test.EV") << "eigenvalues\n";
  std::ofstream(root/"test.DFTSCF") << large << "\n";
  std::ofstream(root/"test.wfinfo") << "wave functions\n";
  std::ofstream(root/"test.CompTime") << "stale";
  std::ofstream(root/"test.ccs1") << "temporary";
  std::ofstream(root/"test.ccs2") << "unrelated";

  OpenMXTimeReport report{};
  report.maximum[OPENMX_TIME_TOTAL] = {15.5, 2};
  report.minimum[OPENMX_TIME_TOTAL] = {12.0, 1};
  report.maximum[OPENMX_TIME_VNA] = {0.75, 1};
  report.minimum[OPENMX_TIME_OTHERS] = {-123.0, 2};
  OpenMXIoRunLog log{directory.c_str(), "test", input.c_str(), "test-version", 3, 4, 1, &report};
  char error[1024];
  const auto target = root/"test.out", stage = root/"test.out.tmp";
  const auto check_unchanged = [&] {
    check(read(target) == "old" && read(root/"test.ccs1") == "temporary" &&
          read(root/"test.DFTSCF") == large + "\n", "failed merge lost data");
  };

  const auto saved_input = log.input;
  const auto alias = target.string();
  log.input = alias.c_str();
  check(!openmx_io_write_run_log(&log, nullptr, error, sizeof(error)) && *error, "input alias");
  log.input = saved_input;
  check_unchanged();
  std::ofstream(stage) << "busy";
  check(!openmx_io_write_run_log(&log, nullptr, error, sizeof(error)) && *error, "stage collision");
  check(read(stage) == "busy", "removed somebody else's temporary file");
  check_unchanged();
  fs::remove(stage);
  fs::create_directory(root/"test.frac");
  check(!openmx_io_write_run_log(&log, nullptr, error, sizeof(error)) && *error, "unreadable fragment");
  check_unchanged();
  check(!fs::exists(stage), "stage leaked");
  fs::remove(root/"test.frac");
  fs::rename(target, root/"backup");
  fs::create_directory(target);
  check(!openmx_io_write_run_log(&log, nullptr, error, sizeof(error)) && *error, "blocked install");
  check(fs::is_directory(target) && !fs::exists(stage), "removed destination or leaked stage");
  fs::remove(target);
  fs::rename(root/"backup", target);
  check_unchanged();

  const auto close = [](std::FILE* f) { std::fclose(f); };
  std::unique_ptr<std::FILE, decltype(close)> messages(std::tmpfile(), close);
  check(bool(messages), "console file");
  const int ok = openmx_io_write_run_log(&log, messages.get(), error, sizeof(error));
  check(ok == 1 && !*error, error);
  const auto text = read(target);
  check(text.find("OpenMX Ver. test-version\n  using 3 MPI processes and 4 OpenMP threads.") != text.npos &&
        text.find("data\n" + large + "\neigenvalues\nwave functions\n") != text.npos, "log layout");
  check(text.find("   Elapsed.Time.        15.500\n\n") != text.npos, "elapsed time");
  check(text.find("Total Computational Time =     1       12.000          2       15.500") != text.npos,
        "formatted extrema");
  check(text.find("Set_Nonlocal") < text.find("Set_ProExpn_VNA") &&
        text.find("Set_ProExpn_VNA") < text.find("Set_Hamiltonian") &&
        text.find("-123.000") != text.npos, "DFT breakdown");
  check(text.find("stale") == text.npos && read(root/"test.CompTime") == "stale", "stale timing");
  check(!fs::exists(root/"test.EV") && !fs::exists(root/"test.DFTSCF") &&
        !fs::exists(root/"test.wfinfo") && !fs::exists(root/"test.ccs1") &&
        fs::exists(root/"test.ccs2") && !fs::exists(stage), "fragment cleanup");
  std::rewind(messages.get());
  char buffer[4096];
  const auto count = std::fread(buffer, 1, sizeof(buffer), messages.get());
  const std::string console(buffer, count);
  check(console.find("Elapsed.Time.") == console.npos && console.find("Min_ID") != console.npos &&
        console.substr(console.find("Min_ID")) == text.substr(text.find("Min_ID")), "console table");

  log.times = nullptr;
  check(openmx_io_write_run_log(&log, nullptr, error, sizeof(error)) == 1, "force check");
  check(read(target).ends_with("data\n"), "force check must omit timings");
  check(!openmx_io_write_run_log(nullptr, nullptr, nullptr, 0), "invalid input");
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
