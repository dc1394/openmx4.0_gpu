#pragma once
#include "unfolding_output.h"
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace openmx::io {
namespace detail { class StagedFile; }
struct UnfoldingReport {
  std::span<const double,3> origin;
  std::span<const OpenMXIoUnfoldingOrbital> orbitals;
  std::span<const OpenMXIoUnfoldingSample> points;
  std::span<const OpenMXIoUnfoldingInterval> segments;
  double lower_bound, upper_bound; // Hartree
};

// One writer per rank. Keep every writer alive until all ranks have closed
// their fragments and the host has returned from publish(). No MPI required.
class UnfoldingOutput {
 public:
  UnfoldingOutput(const char* directory, const char* name, int spin, int rank, int ranks, int orbitals);
  ~UnfoldingOutput();
  UnfoldingOutput(const UnfoldingOutput&) = delete;
  UnfoldingOutput& operator=(const UnfoldingOutput&) = delete;

  // Write errors are reported at close, so no worker leaves a collective
  // loop early. Each eigenvalue has its own row with the group's weights.
  void write(int channel, double distance, std::span<const double> energies, double mu,
             double total, std::span<const double> weights) noexcept;
  void close();
  void publish(const UnfoldingReport& report);

 private:
  using Fragment = detail::StagedFile;
  std::string part_name(const std::string& target, int rank) const;
  void plot(std::FILE* file, const UnfoldingReport& report) const;
  void summary(std::FILE* file, const UnfoldingReport& report) const;

  std::string name_, prefix_;
  int spin_, ranks_, orbitals_;
  std::vector<std::string> targets_;
  std::vector<std::unique_ptr<Fragment>> parts_;
  bool closed_ = false, failed_ = false, published_ = false;
};
} // namespace openmx::io
