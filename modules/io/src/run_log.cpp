#include <openmx/io/run_log.h>
#include "staged_file.hpp"

#include <array>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace openmx::io {
namespace {
using namespace detail;

constexpr char rule[] = "***********************************************************\n";

struct Row {
  OpenMXTimeSlot slot;
  const char* label;
};

// Keep the display order independent of the order used to sum DFT times.
constexpr Row rows[] = {
    {OPENMX_TIME_TOTAL, "Total Computational Time"},
    {OPENMX_TIME_READ, "readfile"},
    {OPENMX_TIME_TRUNCATION, "truncation"},
    {OPENMX_TIME_MD, "MD_pac"},
    {OPENMX_TIME_OUTPUT, "OutData"},
    {OPENMX_TIME_HWF, "HWF"},
    {OPENMX_TIME_DFT, "DFT"},
    {OPENMX_TIME_OLP_KIN, "Set_OLP_Kin"},
    {OPENMX_TIME_NONLOCAL, "Set_Nonlocal"},
    {OPENMX_TIME_VNA, "Set_ProExpn_VNA"},
    {OPENMX_TIME_HAMILTONIAN, "Set_Hamiltonian"},
    {OPENMX_TIME_POISSON, "Poisson"},
    {OPENMX_TIME_DIAGONALIZATION, "Diagonalization"},
    {OPENMX_TIME_MIXING, "Mixing_DM"},
    {OPENMX_TIME_FORCE, "Force"},
    {OPENMX_TIME_ENERGY, "Total_Energy"},
    {OPENMX_TIME_ADEN, "Set_Aden_Grid"},
    {OPENMX_TIME_ORBITALS, "Set_Orbitals_Grid"},
    {OPENMX_TIME_DENSITY, "Set_Density_Grid"},
    {OPENMX_TIME_RESTART, "RestartFileDFT"},
    {OPENMX_TIME_MULLIKEN, "Mulliken_Charge"},
    {OPENMX_TIME_FFT, "FFT(2D)_Density"},
    {OPENMX_TIME_OTHERS, "Others"}};
static_assert(std::size(rows) == OPENMX_TIME_COUNT);

void timing_table(std::FILE* out, const OpenMXTimeReport& report, bool file)
{
  std::fprintf(out, "\n%s%s               Computational Time (second)                 \n%s%s\n",
               rule, rule, rule, rule);
  if (file)
    std::fprintf(out, "   Elapsed.Time.  %12.3f\n\n", report.maximum[OPENMX_TIME_TOTAL].seconds);
  std::fputs("                               Min_ID   Min_Time       Max_ID   Max_Time\n", out);
  for (const auto& [slot, label] : rows) {
    if (slot == OPENMX_TIME_OLP_KIN) std::fputs("\n*** In DFT ***\n\n", out);
    const auto& low = report.minimum[slot];
    const auto& high = report.maximum[slot];
    std::fprintf(out, "   %-24s = %5d %12.3f      %5d %12.3f\n",
                 label, low.rank, low.seconds, high.rank, high.seconds);
  }
}

void header(std::FILE* out, const OpenMXIoRunLog& log)
{
  const auto now = std::time(nullptr);
  char date[32];
#ifdef _WIN32
  if (ctime_s(date, sizeof(date), &now))
#else
  if (!ctime_r(&now, date))
#endif
    throw std::runtime_error("cannot format the calculation date");
  std::fprintf(out, "%s%s\n  This calculation was performed by OpenMX Ver. %s\n"
                    "  using %d MPI processes and %d OpenMP threads.\n\n  %s\n%s%s\n",
               rule, rule, log.version, log.ranks, log.threads, date, rule, rule);
}

bool append(std::FILE* out, const std::string& destination, const std::string& path, bool optional)
{
  File input(std::fopen(path.c_str(), "rb"));
  if (!input) {
    if (optional && errno == ENOENT) return false;
    io_error("cannot open", path);
  }
  std::array<char, 64 * 1024> buffer;
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), input.get())) {
    if (std::fwrite(buffer.data(), 1, n, out) != n) io_error("cannot write", destination);
  }
  if (std::ferror(input.get())) io_error("cannot read", path);
  return true;
}

void cleanup(const std::string& path)
{
  // std::remove would also remove an empty directory on POSIX systems.
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(path, ec);
  if (status.type() == std::filesystem::file_type::not_found) return;
  if (ec || std::filesystem::is_directory(status) || std::remove(path.c_str()))
    std::fprintf(stderr, "OpenMX: could not remove log fragment %s\n", path.c_str());
}

void write_log(const OpenMXIoRunLog& log, std::FILE* messages)
{
  constexpr const char* fragments[] = {
      "UCell", "TRN", "rcn", "DFTSCF", "paranegf", "EV", "OrbOpt", "SD", "MC",
      "CWF_Charge", "CWF_Energy", "OM", "VC", "DM_onsite", "LNAO", "LNBO", "dpm",
      "DecE", "crd", "frac", "wfinfo"};
  const std::string prefix = std::string(log.directory) + log.name + ".";
  const auto target = prefix + "out";
  std::error_code ec;
  if (std::filesystem::equivalent(log.input, target, ec))
    throw std::invalid_argument("input and calculation output refer to the same file");
  StagedFile output(target + ".tmp");
  header(output.stream(), log);
  append(output.stream(), target, log.input, false);
  std::vector<std::string> merged;
  for (const char* suffix : fragments) {
    auto path = prefix + suffix;
    if (append(output.stream(), target, path, true)) {
      if (std::filesystem::equivalent(log.input, path, ec))
        throw std::invalid_argument("input and log fragment refer to the same file");
      merged.push_back(std::move(path));
    }
  }
  if (log.times) timing_table(output.stream(), *log.times, true);
  output.close();
  output.install(target);

  // Publish before consuming the intermediates. Timing is appended in memory,
  // so an interrupted older run's .CompTime can never enter the new output.
  if (log.times && messages) timing_table(messages, *log.times, false);
  for (const auto& path : merged) cleanup(path);
  for (int i = 0; i < log.contracted_atoms; ++i) {
    const auto path = prefix + "ccs" + std::to_string(i + 1);
    if (!std::filesystem::equivalent(log.input, path, ec)) cleanup(path);
  }
}
} // namespace
} // namespace openmx::io

extern "C" int openmx_io_write_run_log(const OpenMXIoRunLog* log, std::FILE* messages,
                                       char* error, std::size_t capacity)
{
  if (error && capacity) *error = '\0';
  try {
    if (!log || !log->directory || !log->name || !*log->name || !log->input ||
        !*log->input || !log->version || log->ranks < 1 || log->threads < 1 ||
        log->contracted_atoms < 0)
      throw std::invalid_argument("invalid calculation log parameters");
    openmx::io::write_log(*log, messages);
    return 1;
  } catch (const std::exception& issue) {
    if (error && capacity) std::snprintf(error, capacity, "%s", issue.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error, capacity, "unexpected calculation log failure");
  }
  return 0;
}
