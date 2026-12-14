// Coordinate-based charge extrapolation from OpenMX RestartFileDFT.c.
#include <openmx/scf/charge.hpp>

#include <climits>
#include <cmath>
#include <stdexcept>

namespace openmx::scf {

std::span<const double> ChargeExtrapolator::latest(int depth)
{
  if (depth < 1) throw std::invalid_argument("empty charge history");
  weights_.assign(depth, 0.0);
  weights_[0] = 1.0;
  return weights_;
}

std::span<const double> ChargeExtrapolator::fit(std::span<const double> history,
    std::span<const double> current, ChargeSolve solve, void* user, ChargeNoise noise)
{
  const auto width = current.size();
  if (!width || history.empty() || history.size() % width)
    throw std::invalid_argument("inconsistent charge history dimensions");
  const auto n = history.size() / width;
  if (n == 1) return latest(1);
  if (!solve || n > INT_MAX || n > matrix_.max_size() / n)
    throw std::invalid_argument("invalid charge eigensolve");

  matrix_.resize(n*n);
  inverse_eigenvalues_.resize(n);
  rhs_.resize(n);
  weights_.resize(n);

  // Preserve the perturbation order, including diagonal elements.
  bool finite = true;
  for (std::size_t i = 0; i < n; ++i) {
    const auto a = history.subspan(i*width, width);
    for (std::size_t j = i; j < n; ++j) {
      const auto b = history.subspan(j*width, width);
      double sum = noise ? noise(1.e-16) : 0.0;
      for (std::size_t k = 0; k < width; ++k) sum += a[k]*b[k];
      finite = finite && std::isfinite(sum);
      matrix_[i+j*n] = matrix_[j+i*n] = sum;
    }
    double sum = 0.0;
    for (std::size_t k = 0; k < width; ++k) sum += a[k]*current[k];
    finite = finite && std::isfinite(sum);
    rhs_[i] = sum;
  }

  // Never submit invalid or overflowing coordinate products to LAPACK.
  const int depth = static_cast<int>(n);
  if (!finite) return latest(depth);
  if (solve(depth, matrix_.data(), inverse_eigenvalues_.data(), user))
    throw std::runtime_error("charge history eigensolve failed");
  for (double& value : inverse_eigenvalues_) {
    if (!std::isfinite(value)) return latest(depth);
    value = std::abs(value) < 1.e-15 ? 0.0 : 1.0/value;
  }

  // Contract each pseudoinverse element immediately. Forming Q^T*b first
  // changes rounding near the small-eigenvalue cutoff.
  double total = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double weight = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      double element = 0.0;
      for (std::size_t k = 0; k < n; ++k)
        element += matrix_[i+k*n]*inverse_eigenvalues_[k]*matrix_[j+k*n];
      weight += element*rhs_[j];
    }
    if (!std::isfinite(weight) || std::abs(weight) > 10.0) return latest(depth);
    weights_[i] = weight;
    total += weight;
  }
  if (std::abs(total-1.0) > 0.001) return latest(depth);
  return weights_;
}

}  // namespace openmx::scf
