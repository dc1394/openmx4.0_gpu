#include "bloch_spinor.hpp"
#include "partition.hpp"
#include "optical_detail.hpp"
#include "cyclic_axis.hpp"
#include "openmx_core_solver_workspace.h"
#include <openmx/core/tensor.hpp>

#include <climits>
#include <cstdio>

extern "C" OpenMXOpticalBandPlan openmx_optical_band_plan(int points, int mode, int ranks, int rank)
{
  using namespace openmx::core::partition;
  if (points <= 0 || rank < 0 || rank >= ranks || (mode != 0 && mode != 1 && mode != 3)) return {};
  const int channels = mode == 1 ? 2 : 1;
  const int groups = std::min(channels,ranks);
  const int spin = owner(rank,ranks,groups);
  const int start = boundary(spin,ranks,groups);
  const int size = boundary(spin+1,ranks,groups)-start;
  const int local = rank-start;
  if (size < points) {
    const int first = boundary(local,points,size);
    return {spin,first,boundary(local+1,points,size)-first,rank,0};
  }
  const int point = owner(local,size,points);
  // Testing the smallest spin group avoids multiplying all rank counts.
  return {spin,point,1,start+point,ranks/channels >= points};
}

extern "C" int openmx_optical_band_root(int points, int mode, int ranks, int spin, int point)
{
  using namespace openmx::core::partition;
  const int channels = mode == 1 ? 2 : 1;
  if (point < 0 || point >= points || ranks <= 0 || spin < 0 || spin >= channels ||
      (mode != 0 && mode != 1 && mode != 3)) return -1;
  if (ranks == 1) return 0;
  const int start = boundary(spin,ranks,channels);
  const int size = boundary(spin+1,ranks,channels)-start;
  return start+(size < points ? owner(point,points,size) : boundary(point,size,points));
}

extern "C" int openmx_optical_fields(int mode, int approach, OpenMXOpticalPacking packing)
{
  if ((approach != 0 && approach != 1) ||
      (packing != OPENMX_OPTICAL_CLUSTER && packing != OPENMX_OPTICAL_BAND &&
       packing != OPENMX_OPTICAL_BAND_COMPLEX)) return 0;
  if (mode == 3) {
    if (!approach) return 0;
    if (packing == OPENMX_OPTICAL_CLUSTER) return 8;
    return packing == OPENMX_OPTICAL_BAND ? 10 : 11;
  }
  if ((mode != 0 && mode != 1) || packing == OPENMX_OPTICAL_BAND_COMPLEX) return 0;
  return !approach && packing == OPENMX_OPTICAL_CLUSTER ? 3 : 5+mode;
}

namespace {
using openmx::core::element;
using openmx::core::optical::phase;
using Matrix = openmx::core::Tensor<dcomplex,2>::view_type;
using std::size_t;

// The work is partitioned by central atom. Validate every row range,
// including contiguity, before any worker can touch the destinations.
bool valid_rows(const OpenMXOpticalOperators &ops, const OpenMXOpticalBandPoint &p) noexcept
{
  if (p.atoms <= 0 || p.atoms > ops.orbitals || !p.start || p.start[0] != 0 ||
      size_t(p.start[p.atoms]) != ops.blocks || !p.overlap || !p.hamiltonian ||
      p.overlap == p.hamiltonian) return false;
  int first = 0;
  for (int a=0; a<p.atoms; ++a) {
    const int i = p.start[a], end = p.start[a+1];
    if (end <= i || size_t(end) > ops.blocks) return false;
    const int length = ops.neighbors[i].rows;
    for (int b=i; b<end; ++b) {
      const auto &block = ops.neighbors[b];
      if (block.left != first || block.rows != length) return false;
    }
    first += length;
  }
  return first == ops.orbitals;
}

// Map a single block-cyclic dimension from global orbitals to the local
// ScaLAPACK tile. A foreign orbital never indexes the local matrix.
int local_indices(int n, int block, int processes, int rank, int *indices) noexcept
{
  const openmx::core::CyclicAxis axis{block,processes};
  for (int i=0; i<n; ++i) indices[i] = axis.local(i,rank);
  return axis.count(n,rank);
}

struct Assembly {
  const OpenMXOpticalOperators &ops;
  const OpenMXOpticalBandPoint &point;
  size_t fields;
  const int *rows = nullptr, *columns = nullptr;
  int leading = 0;
};

void collinear(void *context, int atom) noexcept
{
  const auto &work = *static_cast<const Assembly *>(context);
  const auto &ops = work.ops;
  const auto &p = work.point;
  for (int b=p.start[atom]; b<p.start[atom+1]; ++b) {
    const auto &a = ops.neighbors[b];
    const auto z = phase(p.k,a.cell);
    const size_t count = size_t(a.rows)*a.columns;
    const double *s = ops.data+work.fields*a.pair_offset+3*count;
    const double *h = s+(1+p.spin)*count;
    for (int j=0; j<a.columns; ++j) {
      const int col = work.columns[a.right+j];
      if (col < 0) continue;
      const size_t start = size_t(col)*work.leading;
      for (int i=0; i<a.rows; ++i) {
        const int row = work.rows[a.left+i];
        if (row < 0) continue;
        const size_t index = size_t(i)*a.columns+j;
        auto &overlap = p.overlap[start+row];
        auto &hamiltonian = p.hamiltonian[start+row];
        overlap.r += s[index]*z.r;
        overlap.i += s[index]*z.i;
        hamiltonian.r += h[index]*z.r;
        hamiltonian.i += h[index]*z.i;
      }
    }
  }
}

template<bool imaginary>
void spinor(void *context, int atom) noexcept
{
  const auto &work = *static_cast<const Assembly *>(context);
  const auto &ops = work.ops;
  const auto &p = work.point;
  const int n = ops.orbitals;
  Matrix s(p.overlap,n+1,n+1), h(p.hamiltonian,2*n+2,2*n+2);
  const auto &central = ops.neighbors[p.start[atom]];
  const int first = central.left+1;
  for (int i=first; i<first+central.rows; ++i) {
    std::fill_n(&element(s,i,1),n,dcomplex{});
    std::fill_n(&element(h,i,1),2*n,dcomplex{});
    std::fill_n(&element(h,i+n,1+n),n,dcomplex{});
  }
  for (int b=p.start[atom]; b<p.start[atom+1]; ++b) {
    const auto &a = ops.neighbors[b];
    const auto z = phase(p.k,a.cell);
    const size_t count = size_t(a.rows)*a.columns;
    const double *data = ops.data+work.fields*a.pair_offset;
    const int col = a.right+1;
    for (int i=0; i<a.rows; ++i) {
      const auto plane = [&](int field) { return data+field*count+size_t(i)*a.columns; };
      openmx::core::bloch::add_spinor_row<imaginary>(a.columns,z,&element(s,first+i,col),
          &element(h,first+i,col),&element(h,first+i+n,col+n),&element(h,first+i,col+n),
          plane(3),plane(4),plane(5),plane(8),plane(9),plane(6),plane(7),
          imaginary ? plane(10) : nullptr);
    }
  }
  // The worker that owns the upper block writes its conjugate transpose.
  for (int i=first; i<first+central.rows; ++i)
    for (int j=1; j<=n; ++j) {
      const auto v = element(h,i,j+n);
      element(h,j+n,i) = {v.r,-v.i};
    }
}
} // namespace

extern "C" int openmx_optical_bloch(OpenMXSolverInvocation *owner, const OpenMXOpticalOperators *ops,
    const OpenMXOpticalBandPoint *point, const OpenMXOpticalDistribution *grid,
    OpenMXOpticalDispatch dispatch, char *error, size_t capacity)
{
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!owner || !ops || !point || ops->packing == OPENMX_OPTICAL_CLUSTER)
    return fail("missing optical band operators");
  const int fields = openmx_optical_fields(ops->spin_mode,ops->approach,ops->packing);
  if (!openmx::core::optical::valid_blocks(*ops,fields) || !valid_rows(*ops,*point))
    return fail("invalid optical band blocks");
  const auto &p = *point;
  const int n = ops->orbitals;
  Assembly assembly{*ops,p,size_t(fields)};
  auto compute = collinear;
  if (ops->spin_mode == 3) {
    if (grid || p.spin != 0 || n > (INT_MAX-2)/2 ||
        size_t(2*n+2) > SIZE_MAX/sizeof(dcomplex)/(2*n+2) ||
        p.overlap_size/size_t(n+1) < size_t(n+1) ||
        p.hamiltonian_size/size_t(2*n+2) < size_t(2*n+2))
      return fail("invalid spinor optical band matrices");
    compute = ops->packing == OPENMX_OPTICAL_BAND_COMPLEX ? spinor<true> : spinor<false>;
  } else {
    if (!grid || p.spin < 0 || p.spin > ops->spin_mode || grid->block <= 0 ||
        grid->row < 0 || grid->row >= grid->process_rows ||
        grid->column < 0 || grid->column >= grid->process_columns)
      return fail("invalid optical ScaLAPACK distribution");
    int *indices;
    if (!openmx_core_solver_int(owner,0,"opt:bloch-indices",2*size_t(n),&indices,error,capacity))
      return 0;
    const int rows = local_indices(n,grid->block,grid->process_rows,grid->row,indices);
    const int cols = local_indices(n,grid->block,grid->process_columns,grid->column,indices+n);
    if (grid->local_rows != rows || grid->local_columns != cols ||
        (rows && size_t(cols) > SIZE_MAX/sizeof(dcomplex)/rows))
      return fail("inconsistent optical ScaLAPACK extents");
    const size_t count = size_t(rows)*cols;
    if (p.overlap_size < count || p.hamiltonian_size < count)
      return fail("short optical ScaLAPACK matrices");
    assembly.rows = indices;
    assembly.columns = indices+n;
    assembly.leading = rows;
    std::fill_n(p.overlap,count,dcomplex{});
    std::fill_n(p.hamiltonian,count,dcomplex{});
  }
  if (dispatch) dispatch(p.atoms,compute,&assembly);
  else for (int a=0; a<p.atoms; ++a) compute(&assembly,a);
  return 1;
}
