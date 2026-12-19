#include "unfolding_projector.hpp"
#include <openmx/core/tensor.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace openmx::core {
namespace {
dcomplex conjugate_product(dcomplex a, dcomplex b) noexcept
{
  return {a.r*b.r - (-a.i)*b.i, (-a.i)*b.r + a.r*b.i};
}
} // namespace

UnfoldingProjector::UnfoldingProjector(OpenMXUnfoldingPlanView plan,
    std::span<const OpenMXUnfoldingRow> rows, std::span<const double> overlap)
    : plan_(plan), overlap_(overlap)
{
  if (rows.size() != std::size_t(plan.atom_count))
    throw std::invalid_argument("incorrect unfolding row count");

  // Keep only translations used by a packed neighbor or its central images.
  // The geometry may contain many more translations than the orbital cutoff.
  std::vector<std::size_t> index(plan.translation_count, plan.translation_count);
  const auto phase_id = [&](int atom, int cell) {
    const auto id = plan.translation_ids[std::size_t(atom)*plan.cell_count + cell];
    if (index[id] == plan.translation_count) {
      index[id] = active_.size();
      active_.push_back(id);
    }
    return index[id];
  };
  int start = 1;
  for (int a = 0; a < plan.atom_count; ++a) {
    first_.push_back(start);
    start += plan.orbitals[a];
    central_.push_back(phase_id(a, 0));
  }

  std::vector<unsigned char> seen(rows.size());
  std::size_t offset = 0;
  rows_.reserve(rows.size());
  for (const auto& row : rows) {
    if (row.atom < 1 || row.atom > plan.atom_count || seen[row.atom-1] ||
        row.count < 1 || !row.neighbors || !row.cells ||
        std::size_t(row.count) > overlap.size() - offset)
      throw std::invalid_argument("invalid atom or neighbors in unfolding row");
    const int a = row.atom - 1;
    seen[a] = 1;
    const auto begin = blocks_.size();
    const auto row_offset = offset;
    for (int h = 0; h < row.count; ++h) {
      const int atom = row.neighbors[h], cell = row.cells[h];
      if (atom < 1 || atom > plan.atom_count || cell < 0 || std::size_t(cell) >= plan.cell_count)
        throw std::invalid_argument("invalid unfolding neighbor or cell");
      const int b = atom - 1;
      const std::size_t na = plan.orbitals[a], nb = plan.orbitals[b];
      if (na > (overlap.size()-offset)/nb)
        throw std::invalid_argument("truncated unfolding overlap block");
      blocks_.push_back({b, cell, phase_id(b, cell)});
      offset += na * nb;
    }
    rows_.push_back({a, begin, blocks_.size(), row_offset});
  }
  if (offset != overlap.size())
    throw std::invalid_argument("inconsistent unfolding overlap size");
  phases_.resize(active_.size());
}

bool UnfoldingProjector::select_point(int point) noexcept
{
  if (point < 0 || point >= plan_.point_count) {
    point_ = -1;
    return false;
  }
  if (point == point_) return true;
  const auto& k = plan_.points[point].cartesian;
  for (std::size_t i = 0; i < active_.size(); ++i) {
    const auto& v = plan_.translations[active_[i]].v;
    const double angle = k[0]*v[0] + k[1]*v[1] + k[2]*v[2];
    phases_[i] = {std::cos(angle), std::sin(angle)};
  }
  point_ = point;
  return true;
}

bool UnfoldingProjector::project(int row, const OpenMXUnfoldingGroup& group,
                                  double* weights, std::size_t capacity) const noexcept
{
  const int n = plan_.orbital_count;
  if (point_ < 0 || row < 0 || row >= plan_.atom_count || !weights || capacity < std::size_t(n) ||
      !group.vectors || (group.spinor != 0 && group.spinor != 1)) return false;
  const int spin = group.spinor ? n : 0;
  const std::size_t stride = n + spin + 1;
  if (group.first < 1 || group.last < group.first || group.last > n + spin ||
      group.elements/stride < stride) return false;

  using Matrix = Tensor<dcomplex,2>::const_view_type;
  const Matrix vectors(group.vectors, stride, stride);
  const auto& source = rows_[row];
  const int na = plan_.orbitals[source.atom], start_a = first_[source.atom];
  std::size_t offset = source.offset;
  for (auto h = source.begin; h < source.end; ++h) {
    const auto& block = blocks_[h];
    const int b = block.neighbor, nb = plan_.orbitals[b];
    const int ref = plan_.groups[b];
    for (int image = plan_.offsets[ref]; image < plan_.offsets[ref+1]; ++image) {
      const int mb = plan_.images[image], start_b = first_[mb];
      // Images need not have the same basis. Keep the stored block's stride.
      const int common = std::min(nb, plan_.orbitals[mb]);
      const auto phase = phases_[block.phase], origin = phases_[central_[mb]];
      const dcomplex factor{phase.r*origin.r - phase.i*(-origin.i),
                            phase.i*origin.r + phase.r*(-origin.i)};
      // Retain the trace order within the complete degenerate subspace. Both
      // spins contribute before scaling with the real overlap and the phase.
      for (int i = group.first; i <= group.last; ++i) {
        const auto* left = &element(vectors, i, start_a);
        const auto* right = &element(vectors, i, start_b);
        for (int m = 0; m < na; ++m) {
          const auto* s = overlap_.data() + offset + std::size_t(m)*nb;
          for (int l = 0; l < common; ++l) {
            auto pair = conjugate_product(left[m], right[l]);
            if (spin) {
              const auto lower = conjugate_product(left[m+spin], right[l+spin]);
              pair.r += lower.r;
              pair.i += lower.i;
            }
            weights[start_b-1+l] += factor.r*(s[l]*pair.r) - factor.i*(s[l]*pair.i);
          }
        }
      }
    }
    offset += std::size_t(na)*nb;
  }
  return true;
}
} // namespace openmx::core
