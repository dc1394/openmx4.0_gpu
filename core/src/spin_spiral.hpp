#pragma once
#include <openmx_core_spin_spiral.h>
#include <openmx/core/overwrite_tensor.hpp>
#include <vector>

namespace openmx::core {
class SpinSpiralOverlap {
 public:
  SpinSpiralOverlap(int orbitals, bool report_memory);
  SpinSpiralOverlap(const SpinSpiralOverlap&)=delete;
  SpinSpiralOverlap& operator=(const SpinSpiralOverlap&)=delete;
  OpenMXSpinSpiralOverlap* view() noexcept { return &view_; }

 private:
  OverwriteTensor<dcomplex,3> matrices_;
  OverwriteTensor<double,2> eigenvalues_;
  std::vector<dcomplex*> rows_;
  OpenMXSpinSpiralOverlap view_;
};
}
