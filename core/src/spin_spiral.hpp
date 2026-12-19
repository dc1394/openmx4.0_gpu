#pragma once
#include <openmx_core_spin_spiral.h>
#include <openmx/core/overwrite_tensor.hpp>
#include <array>
#include <vector>

namespace openmx::core {
struct KPointMesh {
  enum class Reduction { none, inversion };
  explicit KPointMesh(const OpenMXSpinSpiralMeshInput& mesh, Reduction reduction = Reduction::none);
  KPointMesh(const KPointMesh&)=delete;
  KPointMesh& operator=(const KPointMesh&)=delete;
  OpenMXSpinSpiralMesh view() const noexcept { return view_; }

 private:
  std::array<std::vector<double>,3> axes_;
  openmx::core::OverwriteTensor<double,2> points_;
  std::vector<int> weights_;
  OpenMXSpinSpiralMesh view_{};
};

class SpinSpiralOverlap {
 public:
  SpinSpiralOverlap(int orbitals, bool report_memory, const OpenMXSpinSpiralMeshInput& mesh);
  SpinSpiralOverlap(const SpinSpiralOverlap&)=delete;
  SpinSpiralOverlap& operator=(const SpinSpiralOverlap&)=delete;
  OpenMXSpinSpiralOverlap* view() noexcept { return &view_; }

 private:
  KPointMesh mesh_;
  OverwriteTensor<dcomplex,3> matrices_;
  OverwriteTensor<double,2> eigenvalues_;
  std::vector<dcomplex*> rows_;
  OpenMXSpinSpiralOverlap view_;
};
}
