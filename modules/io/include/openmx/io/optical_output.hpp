#pragma once
#include <array>
#include <cstddef>
#include <functional>
#include <string>

namespace openmx::io {
// Each tensor is row-major, from xx through zz. The caller supplies the
// trace divided by three so its summation order is independent of formatting.
using OpticalComponents = std::array<double, 9>;
struct OpticalTensor {
  OpticalComponents total{};
  double mean{};
  std::array<OpticalComponents, 2> spin{};
};

struct OpticalRow {
  double energy_ev{};
  OpticalTensor conductivity_real, conductivity_imag;
  OpticalTensor dielectric_real, dielectric_imag;
  OpticalComponents refractive_index{}, extinction{}, absorption{}, reflection{}, transmission{};
};

// Produce one row at a time, starting at zero energy. A single channel
// writes totals only. No file is replaced until all nine streams have
// closed successfully. Publication uses one rename per file.
void write_optical_spectrum(const std::string& prefix, int channels, std::size_t samples,
                            const std::function<OpticalRow(std::size_t)>& row);
} // namespace openmx::io
