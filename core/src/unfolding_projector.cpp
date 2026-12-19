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
    std::span<const OpenMXUnfoldingCell> cells, std::span<const OpenMXUnfoldingRow> rows,
    std::span<const double> overlap)
    : plan_(plan), cells_(cells), bloch_(cells.size()), overlap_(overlap)
{
  if (cells.size() != plan.cell_count || rows.size() != std::size_t(plan.atom_count))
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

  std::vector<unsigned char> seen(rows.size()), used(cells.size());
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
      if (!used[cell]) {
        active_cells_.push_back(cell);
        used[cell] = 1;
      }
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
  // Bloch phases use fractional supercell coordinates. Projection phases
  // above use Cartesian wave vectors and reference-cell translations.
  const auto& q = plan_.points[point].supercell;
  constexpr double two_pi = 6.2831853071795864769252;
  for (int c : active_cells_) {
    const auto& v = cells_[c].index;
    const double angle = two_pi*(q[0]*v[0] + q[1]*v[1] + q[2]*v[2]);
    bloch_[c] = {std::cos(angle), std::sin(angle)};
  }
  point_ = point;
  return true;
}

// Every packed row owns disjoint matrix rows. The order of image additions
// within a row matches the real-space packed stream.
bool UnfoldingProjector::scalar_row(int row, const double* packed, std::size_t count,
                                     dcomplex* result, std::size_t capacity) const noexcept
{
  const std::size_t n = plan_.orbital_count;
  if (point_ < 0 || row < 0 || row >= plan_.atom_count || !packed || count != overlap_.size() ||
      !result || capacity/(n+1) < n+1) return false;
  Tensor<dcomplex,2>::view_type matrix(result,n+1,n+1);
  const auto& source = rows_[row];
  const int na = plan_.orbitals[source.atom], start = first_[source.atom];
  for (int m = 0; m < na; ++m)
    std::fill_n(&element(matrix,start+m,1), n, dcomplex{});
  std::size_t offset = source.offset;
  for (auto h = source.begin; h < source.end; ++h) {
    const auto& block = blocks_[h];
    const int nb = plan_.orbitals[block.neighbor], column = first_[block.neighbor];
    const auto phase = bloch_[block.cell];
    for (int m = 0; m < na; ++m) {
      auto* out = &element(matrix,start+m,column);
      for (int l = 0; l < nb; ++l, ++offset) {
        out[l].r += packed[offset]*phase.r;
        out[l].i += packed[offset]*phase.i;
      }
    }
  }
  return true;
}

bool UnfoldingProjector::spinor_row(int row, const OpenMXUnfoldingSpinor& matrices) const noexcept
{
  const std::size_t n = plan_.orbital_count, width = overlap_.size();
  if (point_ < 0 || row < 0 || row >= plan_.atom_count || !matrices.channels ||
      !matrices.overlap || matrices.overlap_size/(n+1) < n+1 ||
      !matrices.hamiltonian || matrices.hamiltonian_size/(2*n+1) < 2*n+1 ||
      matrices.hamiltonian == matrices.overlap || matrices.count%width) return false;
  const auto count = matrices.count/width;
  if (count == 4) fill_spinor<false>(rows_[row], matrices);
  else if (count == 7) fill_spinor<true>(rows_[row], matrices);
  else return false;
  return true;
}

template<bool Imaginary>
void UnfoldingProjector::fill_spinor(const Row& source, const OpenMXUnfoldingSpinor& matrices) const noexcept
{
  const int n = plan_.orbital_count;
  const int na = plan_.orbitals[source.atom], start = first_[source.atom];
  const auto width = overlap_.size();
  Tensor<double,2>::const_view_type v(matrices.channels, Imaginary ? 7 : 4, width);
  Tensor<dcomplex,2>::view_type s(matrices.overlap,n+1,n+1);
  Tensor<dcomplex,2>::view_type h(matrices.hamiltonian,2*n+1,2*n+1);
  for (int m = 0; m < na; ++m) {
    std::fill_n(&element(s,start+m,1), n, dcomplex{});
    std::fill_n(&element(h,start+m,1), 2*n, dcomplex{});
    // The conjugate block belongs to the worker writing its upper counterpart.
    std::fill_n(&element(h,start+m+n,n+1), n, dcomplex{});
  }
  std::size_t offset = source.offset;
  for (auto p = source.begin; p < source.end; ++p) {
    const auto& block = blocks_[p];
    const int nb = plan_.orbitals[block.neighbor], column = first_[block.neighbor];
    const auto phase = bloch_[block.cell];
    const double c = phase.r, t = phase.i;
    for (int m = 0; m < na; ++m) {
      auto* overlap = &element(s,start+m,column);
      auto* up = &element(h,start+m,column);
      auto* down = &element(h,start+m+n,column+n);
      auto* cross = up+n;
      for (int l = 0; l < nb; ++l, ++offset) {
        const auto a = element(v,0,offset), b = element(v,1,offset);
        const auto x = element(v,2,offset);
        double y = element(v,3,offset);
        if constexpr (Imaginary) {
          const auto ai = element(v,4,offset), bi = element(v,5,offset);
          up[l].r += c*a - t*ai;
          up[l].i += t*a + c*ai;
          down[l].r += c*b - t*bi;
          down[l].i += t*b + c*bi;
          y += element(v,6,offset);
        } else {
          up[l].r += c*a;
          up[l].i += t*a;
          down[l].r += c*b;
          down[l].i += t*b;
        }
        cross[l].r += c*x - t*y;
        cross[l].i += t*x + c*y;
        overlap[l].r += c*overlap_[offset];
        overlap[l].i += t*overlap_[offset];
      }
    }
  }
  for (int i = start; i < start + na; ++i)
    for (int j = 1; j <= n; ++j) {
      const auto z = element(h,i,j+n);
      element(h,j+n,i) = dcomplex{z.r, -z.i};
    }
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
