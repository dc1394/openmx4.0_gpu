#include "openmx_core_optical.h"
#include <openmx/core/tensor.hpp>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <span>

extern "C" int openmx_optical_block_offsets(int ranks, int atoms, int blocks,
    const int *atom_rank, const int *block_start, int *pairs, int *first, int *last)
{
  if (ranks <= 0 || atoms < 0 || blocks < 0 || (atoms && !atom_rank) ||
      !block_start || (blocks && !pairs) || !first || !last || first == last ||
      block_start[0] != 0 || block_start[atoms] != blocks) return -1;

  // Every rank knows the global topology. Group by owner, preserving the
  // global atom order within each rank, even if local numbering is permuted.
  std::fill_n(last,ranks,0);
  int total = 0;
  for (int a=0; a<atoms; ++a) {
    const int rank = atom_rank[a];
    if (rank < 0 || rank >= ranks || block_start[a+1] < block_start[a] ||
        block_start[a+1] > blocks) return -1;
    for (int b=block_start[a]; b<block_start[a+1]; ++b) {
      if (pairs[b] < 0 || pairs[b] > INT_MAX-total) return -1;
      total += pairs[b];
      last[rank] += pairs[b];
    }
  }
  for (int r=0; r<ranks; ++r) {
    first[r] = r ? last[r-1] : 0;
    last[r] += first[r];
  }
  for (int a=0; a<atoms; ++a) {
    int &cursor = first[atom_rank[a]];
    for (int b=block_start[a]; b<block_start[a+1]; ++b) {
      const int count = pairs[b];
      pairs[b] = cursor;
      cursor += count;
    }
  }
  // Walk backwards so empty ranks (including after pair INT_MAX) can
  // use the canonical empty interval without changing the next start.
  for (int r=ranks-1; r>=0; --r) {
    const int begin = r ? last[r-1] : 0;
    if (begin == last[r]) {
      first[r] = 1;
      last[r] = 0;
    } else {
      first[r] = begin+1;
    }
  }
  return total;
}

namespace {
// Preserve grid summation order. The two operators differ only in the
// three left-hand factors, and share the same right-hand and halo layout.
template<bool position>
int integrate(const OpenMXOpticalGridBlock *block, const OpenMXOpticalPositionGrid *grid)
{
  using openmx::core::Tensor;
  using openmx::core::element;
  if (!block) return 0;
  const auto &b = *block;
  if (b.rows <= 0 || b.columns <= 0 || b.samples < 0 || !b.result ||
      !std::isfinite(b.volume) || b.volume <= 0.0 ||
      std::size_t(b.rows) > SIZE_MAX/sizeof(double)/3/b.columns) return 0;
  const auto elements = std::size_t(b.rows)*3*b.columns;
  if (b.result_size < elements) return 0;
  std::span<double> output(b.result,elements);
  if (!b.samples) {
    std::fill(output.begin(),output.end(),0.0);
    return 1;
  }

  if (b.left_points <= 0 || b.right_points <= 0 || b.stride < b.columns ||
      std::size_t(b.right_points) > SIZE_MAX/sizeof(float)/b.stride ||
      !b.left_index || !b.orbitals ||
      (!b.right_index && b.samples > b.right_points)) return 0;
  if constexpr (position) {
    if (!grid || !grid->displacements || !grid->orbitals || b.gradient ||
        grid->stride < b.rows || std::size_t(b.left_points) > SIZE_MAX/sizeof(float)/grid->stride ||
        std::size_t(b.left_points) > SIZE_MAX/sizeof(double)/3 ||
        grid->displacement_size < std::size_t(b.left_points)*3) return 0;
  } else if (!b.gradient || std::size_t(b.left_points) > SIZE_MAX/sizeof(float)/3/b.rows) {
    return 0;
  }
  for (int p=0; p<b.samples; ++p) {
    if (b.left_index[p] < 0 || b.left_index[p] >= b.left_points ||
        (b.right_index && (b.right_index[p] < 0 || b.right_index[p] >= b.right_points)))
      return 0;
  }
  const auto left_values = [&] {
    if constexpr (position) {
      const Tensor<float,2>::const_view_type orbitals(grid->orbitals,b.left_points,grid->stride);
      const Tensor<double,2>::const_view_type r(grid->displacements,b.left_points,3);
      return [=](int p, int i) {
        const double value = element(orbitals,p,i);
        return std::array{element(r,p,0)*value,element(r,p,1)*value,element(r,p,2)*value};
      };
    } else {
      const Tensor<float,3>::const_view_type gradient(b.gradient,b.left_points,3,b.rows);
      return [=](int p, int i) {
        return std::array<double,3>{element(gradient,p,0,i),element(gradient,p,1,i),
                                    element(gradient,p,2,i)};
      };
    }
  }();
  const Tensor<float,2>::const_view_type orbitals(b.orbitals,b.right_points,b.stride);
  const Tensor<double,3>::view_type sum(output.data(),b.rows,3,b.columns);
  std::fill(output.begin(),output.end(),0.0);
  for (int p=0; p<b.samples; ++p) {
    const int left = b.left_index[p];
    const float *right = &element(orbitals,b.right_index ? b.right_index[p] : p,0);
    for (int i=0; i<b.rows; ++i) {
      const auto [x,y,z] = left_values(left,i);
      double *sx = &element(sum,i,0,0);
      double *sy = &element(sum,i,1,0);
      double *sz = &element(sum,i,2,0);
      for (int j=0; j<b.columns; ++j) {
        const double value = right[j];
        sx[j] += x*value;
        sy[j] += y*value;
        sz[j] += z*value;
      }
    }
  }
  for (double &v : output) v *= b.volume;
  return 1;
}

} // namespace

extern "C" int openmx_optical_gradient_block(const OpenMXOpticalGradientBlock *block)
{
  return integrate<false>(block,nullptr);
}

extern "C" int openmx_optical_position_block(const OpenMXOpticalGridBlock *block,
                                             const OpenMXOpticalPositionGrid *position)
{
  return integrate<true>(block,position);
}
