#pragma once
#include "openmx_core_unfolding_plan.h"
#include <openmx/core/overwrite_tensor.hpp>
#include <span>
#include <vector>

namespace openmx::core {
class UnfoldingPlan {
 public:
  UnfoldingPlan(const OpenMXUnfoldingInput&, const OpenMXUnfoldingCrystal&);
  OpenMXUnfoldingPlanView view() const noexcept;
  std::span<const OpenMXUnfoldingCell> cells() const noexcept { return cells_; }

 private:
  void group_sites(const OpenMXUnfoldingInput&, const OpenMXUnfoldingCrystal&);
  void assign_cells(const OpenMXIoUnfolding&, const OpenMXUnfoldingCrystal&, const double reciprocal[3][3]);
  void sample_path(const OpenMXUnfoldingInput&, const OpenMXUnfoldingCrystal&, const double reciprocal[3][3]);

  OverwriteTensor<std::size_t,2> translation_ids_;
  std::vector<OpenMXUnfoldingVector> translations_;
  std::vector<OpenMXUnfoldingCell> cells_;
  std::vector<int> orbitals_, groups_, offsets_, images_;
  std::vector<OpenMXUnfoldingPoint> points_;
  std::vector<OpenMXUnfoldingSegment> segments_;
  int orbital_count_ = 0;
  double volume_ratio_, origin_[3];
  bool near_boundary_ = false;
};
} // namespace openmx::core
