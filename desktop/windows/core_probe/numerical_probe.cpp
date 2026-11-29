// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <openmx_core.h>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance = 5e-13) {
  if (!std::isfinite(value) || std::abs(value - expected) >= tolerance)
    std::fprintf(stderr, "got=%.17g expected=%.17g error=%.4g tolerance=%.4g\n",
                 value, expected, std::abs(value - expected), tolerance);
  require(
      std::isfinite(value) && std::abs(value - expected) < tolerance,
      "Spherical Bessel value or derivative differs from its analytic value.");
}
} // namespace
int main() {
  try {
    char error[512]{};
    std::unique_ptr<OpenMXCoreContext, decltype(&openmx_core_destroy)> context(
        openmx_core_create(error, sizeof(error)), openmx_core_destroy);
    require(bool(context), error);
    require(openmx_core_has_accelerator() == 0,
            "Unexpected accelerator dependency.");
    require(openmx_core_version() && *openmx_core_version(),
            "No core version.");
    require(openmx_core_fft_grid_supported(120) != 0,
            "Smooth FFT grid rejected.");
    for (double x : {0.0, 0.0001, 0.8, 2.0, 10.0}) {
      double values[8]{}, derivative[7]{};
      require(openmx_core_spherical_bessel(x, 6, values, derivative) != 0,
              "Native spherical Bessel call failed.");
      const auto j0 = x == 0 ? 1.0 : std::sin(x) / x;
      const auto j1 = x < .01 ? x / 3 - x * x * x / 30 + x * x * x * x * x / 840
                              : std::sin(x) / (x * x) - std::cos(x) / x;
      near(values[0], j0);
      near(values[1], j1);
      // The unchanged legacy derivative subtracts terms of size O(1/x).
      // At small x its absolute roundoff therefore scales as epsilon/x.
      // Compare with the independent Taylor reference above using that
      // conditioning bound; retain the strict check at ordinary arguments.
      const double derivativeTolerance =
          x > 0
              ? std::max(5e-13, 8 * std::numeric_limits<double>::epsilon() / x)
              : 5e-13;
      std::printf("x=%.5g derivative absolute error=%.4g bound=%.4g\n", x,
                  std::abs(derivative[0] + j1), derivativeTolerance);
      near(derivative[0], -j1, derivativeTolerance);
      if (x == 0)
        near(derivative[1], 1.0 / 3);
    }
    openmx_core_finish(context.get());
    openmx_core_finish(context.get());
    std::puts("PASS native Windows core: C ABI, runtime ownership and analytic "
              "Bessel checks.");
    std::puts(
        "This checks the numerical core only; it is not an OpenMX SCF engine.");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
