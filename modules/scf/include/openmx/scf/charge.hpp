#pragma once

#include <span>
#include <vector>

namespace openmx::scf {

// Overwrite the symmetric column-major matrix with orthonormal eigenvectors
// in columns. Write the corresponding eigenvalues to values[n]. Return zero
// on success. The callback must finish before returning.
using ChargeSolve = int (*)(int n, double* matrix, double* values, void* user);
using ChargeNoise = double (*)(double width);

// Reuse one workspace per independent sequence of fits. Returned weights
// borrow from this object until its next use, move or destruction.
class ChargeExtrapolator {
 public:
  [[nodiscard]] std::span<const double> latest(int depth);

  // history contains depth full coordinate vectors, newest first. Omit
  // noise for an unperturbed Gram matrix. A poorly conditioned prediction
  // falls back to the latest density. Invalid inputs and solve errors throw.
  [[nodiscard]] std::span<const double> fit(std::span<const double> history,
      std::span<const double> current, ChargeSolve solve, void* user = nullptr,
      ChargeNoise noise = nullptr);

 private:
  std::vector<double> matrix_, inverse_eigenvalues_, rhs_, weights_;
};

}  // namespace openmx::scf
