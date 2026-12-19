#include "openmx_core_optical.h"
#include "openmx_core_solver_workspace.h"
#include "cyclic_axis.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>

namespace {
using openmx::core::CyclicAxis;
using std::size_t;

struct Layout {
  const OpenMXOpticalDistribution &g;
  const CyclicAxis rows{g.block,g.process_rows}, columns{g.block,g.process_columns};
};

bool valid(const OpenMXOpticalTile *tile) noexcept
{
  if (!tile || tile->orbitals <= 0) return false;
  const auto &g = tile->grid;
  if (g.block <= 0 || g.row < 0 || g.row >= g.process_rows ||
      g.column < 0 || g.column >= g.process_columns ||
      g.process_rows > INT_MAX/g.process_columns) return false;
  const Layout layout{g};
  const int n = tile->orbitals;
  return g.local_rows == layout.rows.count(n,g.row) &&
         g.local_columns == layout.columns.count(n,g.column) &&
         tile->elements <= SIZE_MAX/sizeof(dcomplex) &&
         (!g.local_rows || size_t(g.local_columns) <= tile->elements/g.local_rows);
}

// Copy the requested columns straight from process order into one contiguous
// vector per state. Each process row contributes whole blocks except the last.
void unpack(const Layout &layout, int n, int first, int end, const int *offsets,
            const dcomplex *packed, dcomplex *out) noexcept
{
  const auto &g = layout.g;
  for (int state=first; state<end; ++state) {
    const int col = layout.columns.owner(state);
    const int j = layout.columns.local(state,col)-layout.columns.count(first,col);
    for (int row=0; row<g.process_rows; ++row) {
      const int rank = row*g.process_columns+col;
      const int rows = layout.rows.count(n,row);
      const dcomplex *src = packed+offsets[rank]/2+size_t(j)*rows;
      for (int i=0; i<rows; ) {
        const int block = std::min(g.block,rows-i);
        std::copy_n(src+i,block,out+size_t(state)*n+layout.rows.global(i,row));
        i += block;
      }
    }
  }
}
} // namespace

extern "C" int openmx_optical_collinear_states(int n, double electrons)
{
  if (n <= 0 || !std::isfinite(electrons) || electrons < 0.0) return 0;
  const double extra = 0.4*electrons/2;
  const double states = electrons/2+(extra < 50.0 ? 100.0 : std::trunc(extra));
  return states >= n ? n : int(states);
}

extern "C" int openmx_optical_scale_overlap(const OpenMXOpticalTile *tile, double *spectrum,
    dcomplex *x)
{
  if (!valid(tile) || !spectrum || !x) return 0;
  for (int i=0; i<tile->orbitals; ++i) if (!std::isfinite(spectrum[i])) return 0;
  // Keep the regularized eigenvalues for the penalty after X^H H X.
  for (int i=0; i<tile->orbitals; ++i) if (spectrum[i] <= 0.) spectrum[i] = 1.e-14;
  const auto &g = tile->grid;
  const Layout layout{g};
  for (int j=0; j<g.local_columns; ++j) {
    const double factor = 1./std::sqrt(spectrum[layout.columns.global(j,g.column)]);
    dcomplex *col = x+size_t(j)*g.local_rows;
    for (int i=0; i<g.local_rows; ++i) {
      col[i].r *= factor;
      col[i].i *= factor;
    }
  }
  return 1;
}

extern "C" int openmx_optical_shift_diagonal(const OpenMXOpticalTile *tile,
    const double *spectrum, double cutoff, dcomplex *h, double *diagonal)
{
  if (!valid(tile) || !spectrum || !h || !diagonal || !std::isfinite(cutoff)) return 0;
  const auto &g = tile->grid;
  const Layout layout{g};
  for (int i=0; i<tile->orbitals; ++i) {
    const int row = layout.rows.local(i,g.row);
    const int col = layout.columns.local(i,g.column);
    diagonal[i] = 0.;
    if (row < 0 || col < 0) continue;
    auto &value = h[size_t(col)*g.local_rows+row].r;
    if (spectrum[i] < cutoff) value += std::pow(spectrum[i]/cutoff,-2.)-1.;
    diagonal[i] = value;
  }
  return 1;
}

extern "C" int openmx_optical_decouple(const OpenMXOpticalTile *tile,
    const double *diagonal, dcomplex *h)
{
  if (!valid(tile) || !diagonal || !h) return 0;
  const auto &g = tile->grid;
  const Layout layout{g};
  for (int i=0; i<tile->orbitals; ++i) {
    if (!(diagonal[i] > 1.e3)) continue;
    const int row = layout.rows.local(i,g.row);
    const int col = layout.columns.local(i,g.column);
    if (row >= 0) {
      for (int j=0; j<g.local_columns; ++j) h[size_t(j)*g.local_rows+row] = {};
    }
    if (col >= 0) {
      auto *column = h+size_t(col)*g.local_rows;
      std::fill_n(column,g.local_rows,dcomplex{});
      if (row >= 0) column[row].r = 1.e4;
    }
  }
  return 1;
}

extern "C" int openmx_optical_gather_coefficients(OpenMXSolverInvocation *owner,
    const OpenMXOpticalTile *tile, int states, const dcomplex *local, OpenMXOpticalGather gather,
    void *context, OpenMXOpticalCoefficients *out, char *error, size_t capacity)
{
  static_assert(sizeof(dcomplex) == 2*sizeof(double));
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!valid(tile) || !owner || !out || !local || states < 1 || states > tile->orbitals ||
      size_t(states) > SIZE_MAX/sizeof(dcomplex)/tile->orbitals)
    return fail("invalid optical eigenvector extent");
  const int n = tile->orbitals;
  const auto &g = tile->grid;
  const int ranks = g.process_rows*g.process_columns;
  const size_t count = size_t(states)*n;
  if (ranks == 1) {
    *out = {local,count,1,size_t(n)};
    return 1;
  }
  if (!gather || n > INT_MAX/2) return fail("invalid optical eigenvector collective");

  // Keep the receive window within 4 MiB or a single column, whichever is
  // larger. Thus even displacements in doubles fit the signed MPI count.
  constexpr int limit = 4*1024*1024/sizeof(dcomplex);
  const int width = std::min(states,std::max(1,limit/n));
  const size_t dst_shape[] = {size_t(states),size_t(n),1,1};
  const size_t recv_shape[] = {size_t(width),size_t(n),1,1};
  OpenMXSolverComplexTensor dst, receive;
  int *counts;
  if (!openmx_core_solver_complex_overwrite(owner,0,"opt:coeff",dst_shape,&dst,error,capacity) ||
      !openmx_core_solver_complex_overwrite(owner,0,"opt:recv",recv_shape,&receive,error,capacity) ||
      !openmx_core_solver_int(owner,0,"opt:collect",size_t(2)*ranks,&counts,error,capacity)) return 0;

  int *offsets = counts+ranks;
  const Layout layout{g};
  const int rank = g.row*g.process_columns+g.column;
  for (int first=0; first<states; ) {
    const int end = first+std::min(width,states-first);
    int offset = 0;
    for (int row=0; row<g.process_rows; ++row) {
      const int rows = layout.rows.count(n,row);
      for (int col=0; col<g.process_columns; ++col) {
        const int r = row*g.process_columns+col;
        const int columns = layout.columns.count(end,col)-layout.columns.count(first,col);
        offsets[r] = offset;
        counts[r] = 2*rows*columns;
        offset += counts[r];
      }
    }
    const auto *send = local+size_t(layout.columns.count(first,g.column))*g.local_rows;
    if (!gather(context,send,counts[rank],receive.values,counts,offsets))
      return fail("cannot gather optical eigenvectors");
    unpack(layout,n,first,end,offsets,receive.values,dst.values);
    first = end;
  }
  *out = {dst.values,count,1,size_t(n)};
  return 1;
}
