#pragma once
#include "openmx_core_unfolding_plan.h"
#include <span>
#include <vector>

namespace openmx::core {
// A solver invocation keeps both the geometry and the packed overlap alive.
// Only select_point updates the phase cache. Worker calls read it concurrently.
class UnfoldingProjector {
 public:
  UnfoldingProjector(OpenMXUnfoldingPlanView, std::span<const OpenMXUnfoldingRow>,
                     std::span<const double> overlap);
  bool select_point(int point) noexcept;
  bool project(int row, const OpenMXUnfoldingGroup&, double* weights, std::size_t capacity) const noexcept;

 private:
  struct Row {
    int atom;
    std::size_t begin, end, offset;
  };
  struct Block {
    int neighbor, cell;
    std::size_t phase;
  };
  OpenMXUnfoldingPlanView plan_;
  std::span<const double> overlap_;
  std::vector<Row> rows_;
  std::vector<Block> blocks_;
  std::vector<int> first_;
  std::vector<std::size_t> active_, central_;
  std::vector<dcomplex> phases_;
  int point_ = -1;
};
} // namespace openmx::core
