#pragma once

#include <openmx/core/tensor.hpp>
#include <openmx/core/product_storage.hpp>
#include <Kokkos_Core.hpp>
#include <openmx_accelerator.h>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace openmx::core {

struct RadialGrid {
  int lmax;
  int intervals;
  int k_count;
  double rmin;
  double radial_step;
  double k_step;
};

struct Orbital {
  int angular;
  int multiplicity;
};

enum class RadialWeighting { trapezoid, gauss };

// Trapezoidal integration in a parameter t: radii=r(t), measures=r^2 dr/dt.
// Gauss integration uses measures=r^2*w and does not halve the endpoint nodes.
// Keeping the measure separate preserves the original order of multiplication
// and endpoint weighting for both uniform-r and uniform-sqrt(r) meshes.
struct RadialQuadrature {
  int lmax;
  std::vector<double> radii;
  std::vector<double> measures;
  std::vector<double> wavevectors;
  double step;
  RadialWeighting weighting = RadialWeighting::trapezoid;
};

struct RadialSamples {
  RadialQuadrature grid;
  std::vector<Orbital> orbitals;
  Tensor<double, 2> values; // [orbital, radial point]
  // Empty for ordinary radial transforms; otherwise output rows are products
  // of two sampled orbitals. Keep factors separate to preserve summation order.
  std::vector<ProductChannel> products;
};

RadialQuadrature uniform_quadrature(RadialGrid grid);
RadialQuadrature squared_radius_quadrature(int intervals, double rmin, double rmax,
    double kmin, double kmax, std::span<const double> gauss_nodes);
RadialQuadrature gauss_quadrature(int lmax, double rmin, double rmax,
    double kmin, double kmax, std::span<const double> radial_nodes,
    std::span<const double> radial_weights, std::span<const double> wavevector_nodes);

using Sampler = std::function<double(int angular, int multiplicity, double radius)>;
RadialSamples sample_radial(RadialGrid grid, std::span<const int> multiplicities,
                           const Sampler& sample);

enum class HostFallback { none, external_runtime, device_changed, fp64_unavailable, device_memory };

class Context {
 public:
  // Library calls may own calculation storage without owning a Kokkos
  // runtime. This mode supports repeated create/transform/destroy calls.
  explicit Context(bool host_only = false) : host_only_(host_only) {}
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context() { finish(); }

  // device < 0 selects a host path that also works without a GPU driver.
  Tensor<double, 2> transform(const RadialSamples& samples, int device = -1);
  void set_host_simd(int mode) noexcept { std::lock_guard lock(mutex_); host_simd_ = mode; }
  void finish() noexcept;
  bool finished() const noexcept { std::lock_guard lock(mutex_); return finished_; }
  HostFallback last_fallback() const noexcept { std::lock_guard lock(mutex_); return last_fallback_; }
  OpenMXAcceleratorCapabilities capabilities() const noexcept { std::lock_guard lock(mutex_); return capabilities_; }

 private:
  mutable std::mutex mutex_;
  bool start(int device);
  void fallback(HostFallback reason);
  std::unique_ptr<Kokkos::ScopeGuard> runtime_;
  OpenMXAcceleratorCapabilities capabilities_{
      OPENMX_ACCELERATOR_HOST, OPENMX_FP64_NATIVE_HIGH_THROUGHPUT, OPENMX_MEMORY_SHARED, 1};
  HostFallback last_fallback_ = HostFallback::none;
  unsigned reported_fallbacks_ = 0;
  int device_ = -1;
  std::optional<int> host_simd_;
  bool finished_ = false;
  const bool host_only_;
};

bool has_accelerator() noexcept;
Tensor<double, 2> transform_host(const RadialSamples& samples);

} // namespace openmx::core
