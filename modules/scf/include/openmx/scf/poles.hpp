#pragma once

#include "poles.h"
#include <span>
#include <vector>

namespace openmx::scf {

// The constructor calls solve once, synchronously. Invalid dimensions or
// missing services throw invalid_argument, failed solves throw runtime_error.
// The spans borrow this value until destruction, move or assignment.
// See poles.h for physical units, normalization and pole ordering.
class PoleExpansion {
 public:
  PoleExpansion(OpenMXScfContour contour, int count, double beta,
                OpenMXScfEigenSolve solve, void* user = nullptr);
  [[nodiscard]] std::span<const OpenMXScfPole> density() const noexcept { return density_; }
  [[nodiscard]] std::span<const OpenMXScfPole> energy() const noexcept { return energy_; }

 private:
  std::vector<OpenMXScfPole> density_, energy_;
};

}  // namespace openmx::scf
