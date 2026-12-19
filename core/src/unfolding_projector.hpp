#pragma once
#include "openmx_core_unfolding_plan.h"
#include <span>
#include <vector>

namespace openmx::core {
// A solver invocation keeps both the geometry and the packed overlap alive.
// Only select_point updates the phase cache. Worker calls read it concurrently.
class UnfoldingProjector {
 public:
  UnfoldingProjector(OpenMXUnfoldingPlanView, std::span<const OpenMXUnfoldingCell>,
                     std::span<const OpenMXUnfoldingRow>, std::span<const double> overlap);
  bool select_point(int point) noexcept;
  bool scalar_row(int row, const double* packed, std::size_t count,
                  dcomplex* result, std::size_t capacity) const noexcept;
  bool spinor_row(int row, const OpenMXUnfoldingSpinor&) const noexcept;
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
  template<bool Imaginary>
  void fill_spinor(const Row&, const OpenMXUnfoldingSpinor&) const noexcept;

  OpenMXUnfoldingPlanView plan_;
  std::span<const OpenMXUnfoldingCell> cells_;
  std::vector<int> active_cells_;
  std::vector<dcomplex> bloch_;
  std::span<const double> overlap_;
  std::vector<Row> rows_;
  std::vector<Block> blocks_;
  std::vector<int> first_;
  std::vector<std::size_t> active_, central_;
  std::vector<dcomplex> phases_;
  int point_ = -1;
};
} // namespace openmx::core
