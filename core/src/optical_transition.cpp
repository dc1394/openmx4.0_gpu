#include "optical_detail.hpp"
#include "openmx_core_solver_workspace.h"
#include <openmx/core/tensor.hpp>

#include <array>
#include <climits>
#include <cstdio>

namespace {
using openmx::core::Tensor;
using openmx::core::element;
using openmx::core::optical::derivative;
using std::size_t;
using Phases = Tensor<dcomplex,2>::view_type;
using Moments = Tensor<double,2>::view_type;

// Share each operator times a final state between at most 32 initial
// states. Bound the rank's temporary momentum array independently of N.
constexpr int batch = 32;
constexpr uint64_t max_pairs = 65536;

bool fits(const OpenMXOpticalCoefficients &c, size_t orbitals, size_t states) noexcept
{
  if (!c.values || c.size > SIZE_MAX/sizeof(dcomplex)) return false;
  const auto matrix = [&](size_t rows, size_t columns, size_t stride) {
    return stride >= columns && c.size >= columns && rows-1 <= (c.size-columns)/stride;
  };
  return (c.state_stride == 1 && matrix(orbitals,states,c.orbital_stride)) ||
         (c.orbital_stride == 1 && matrix(states,orbitals,c.state_stride));
}

bool valid_blocks(const OpenMXOpticalOperators &ops, size_t fields) noexcept
{
  if (!ops.neighbors || !ops.blocks || !ops.data || ops.elements > SIZE_MAX/sizeof(double) ||
      ops.blocks > SIZE_MAX/sizeof(OpenMXOpticalNeighbor)) return false;
  const size_t pairs = ops.elements/fields;
  for (size_t b=0; b<ops.blocks; ++b) {
    const auto &a = ops.neighbors[b];
    if (a.rows <= 0 || a.columns <= 0 || a.left < 0 || a.right < 0 ||
        a.left > ops.orbitals-a.rows || a.right > ops.orbitals-a.columns ||
        a.pair_offset > pairs || size_t(a.rows) > (pairs-a.pair_offset)/a.columns) return false;
  }
  return true;
}

inline dcomplex multiply(dcomplex a, dcomplex b) noexcept
{
  return {a.r*b.r-a.i*b.i,a.i*b.r+a.r*b.i};
}

inline void add(dcomplex &sum, dcomplex z) noexcept
{
  sum.r += z.r;
  sum.i += z.i;
}

inline dcomplex scale(double x, dcomplex z) noexcept
{
  return {x*z.r,x*z.i};
}

struct Tile {
  const OpenMXOpticalOperators &ops;
  const OpenMXOpticalTransitions &input;
  Phases phases;
  Moments moments;
  size_t fields;
  int spin;
  uint64_t first, end;

  dcomplex coefficient(int orbital, int state) const noexcept
  {
    const auto &c = input.coeff;
    return c.values[orbital*c.orbital_stride+state*c.state_stride];
  }

  bool active(int m, int n) const noexcept
  {
    // The collinear solver skips equal occupations even at degeneracy.
    // The spinor solver includes the derivative there, including m == n.
    return input.occupation[n] != input.occupation[m] ||
        (ops.spin_mode == 3 && derivative(input.energy[m]-input.energy[n],m == n));
  }
};

// Each task owns one final state n. Preserve the original inner orbital,
// outer orbital, then neighbor summation order for every individual pair.
template<bool position, bool spinor>
void column(void *context, int task) noexcept
{
  const Tile &t = *static_cast<const Tile *>(context);
  const auto &ops = t.ops;
  const uint64_t states = t.input.pairs.states;
  const int n = int((t.first+task)%states);
  const int shift = spinor ? t.spin*ops.orbitals : 0;
  std::array<int,batch> initial;
  int count = 0;
  for (auto m=t.first/states; m<=(t.end-1)/states; ++m) {
    const auto pair = m*states+n;
    if (pair >= t.first && pair < t.end && t.active(int(m),n)) initial[count++] = int(m);
  }
  if (!count) return;

  constexpr int components = position ? 9 : 3;
  using Batch = std::array<std::array<dcomplex,batch>,components>;
  Batch total{};
  for (size_t b=0; b<ops.blocks; ++b) {
    const auto &a = ops.neighbors[b];
    const size_t width = a.columns, area = width*a.rows;
    const double *values = ops.data+t.fields*a.pair_offset;
    const auto phase = element(t.phases,b,0);
    Batch block;
    for (auto &v : block) std::fill_n(v.begin(),count,dcomplex{});
    for (int i=0; i<a.rows; ++i) {
      std::array<dcomplex,components> right{};
      for (int j=0; j<a.columns; ++j) {
        const auto c = t.coefficient(shift+a.right+j,n);
        const auto wave = multiply(c,phase);
        const double *xyz = values+3*width*i+j;
        if constexpr (position) {
          const size_t index = width*i+j;
          const double overlap = values[3*area+index];
          const double h = values[(4+t.spin)*area+index];
          for (int d=0; d<3; ++d) {
            const auto translated = multiply(c,element(t.phases,b,1+d));
            if constexpr (spinor)
              add(right[d],multiply({h,values[(6+t.spin)*area+index]},translated));
            else
              add(right[d],scale(h,translated));
            add(right[3+d],scale(overlap,translated));
            add(right[6+d],scale(xyz[d*width],wave));
          }
        } else {
          for (int d=0; d<3; ++d) add(right[d],scale(xyz[d*width],wave));
        }
      }
      std::array<dcomplex,batch> left;
      for (int k=0; k<count; ++k) {
        const auto c = t.coefficient(shift+a.left+i,initial[k]);
        left[k] = {c.r,-c.i};
      }
      for (int d=0; d<components; ++d)
        for (int k=0; k<count; ++k) add(block[d][k],multiply(left[k],right[d]));
    }
    for (int d=0; d<components; ++d)
      for (int k=0; k<count; ++k) add(total[d][k],block[d][k]);
  }

  for (int k=0; k<count; ++k) {
    const int m = initial[k];
    const auto slot = m*states+n-t.first;
    const double energy = t.input.energy[m], gap = energy-t.input.energy[n];
    for (int d=0; d<3; ++d) {
      auto z = total[d][k];
      if constexpr (position) {
        const auto s = total[3+d][k], x = total[6+d][k];
        z = {z.r-energy*s.r+gap*x.r,z.i-energy*s.i+gap*x.i};
      }
      // Collinear Bloch phases include i. The gradient and spinor
      // conventions apply -i to the resulting matrix element.
      if constexpr (!position || spinor) z = {z.i,-z.r};
      element(t.moments,slot,d) = z.r;
      element(t.moments,slot,3+d) = z.i;
    }
  }
}

void accumulate(Tile &tile, const OpenMXOpticalResponse &response,
                OpenMXOpticalDispatch dispatch) noexcept
{
  const auto &in = tile.input;
  const auto range = in.pairs;
  const uint64_t states = range.states;
  const auto compute = tile.ops.spin_mode == 3 ? column<true,true> :
                       tile.ops.approach ? column<true,false> : column<false,false>;
  for (tile.first=range.first; tile.first<range.end; tile.first=tile.end) {
    tile.end = std::min({range.end,(tile.first/states+batch)*states,tile.first+max_pairs});
    const int tasks = int(std::min(states,tile.end-tile.first));
    if (dispatch) dispatch(tasks,compute,&tile);
    else for (int j=0; j<tasks; ++j) compute(&tile,j);

    // Commit the independent columns in the original MPI row order. No
    // atomics, thread-local spectra or changes to the frequency reduction.
    for (auto p=tile.first; p<tile.end; ++p) {
      const int m = int(p/states), n = int(p%states);
      if (!tile.active(m,n)) continue;
      const auto *momentum = &element(tile.moments,p-tile.first,0);
      openmx_optical_add(&response,tile.spin,momentum,in.energy[m]-in.energy[n],
          in.occupation[n]-in.occupation[m],in.energy[m]-in.mu,in.beta,m == n);
    }
  }
}
} // namespace

extern "C" int openmx_optical_accumulate(OpenMXSolverInvocation *owner, const OpenMXOpticalOperators *ops,
    const OpenMXOpticalTransitions *in, const OpenMXOpticalResponse *response,
    OpenMXOpticalDispatch dispatch, char *error, size_t capacity)
{
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!owner || !ops || !in || !openmx::core::optical::valid(response))
    return fail("invalid optical workspace or response");
  const bool spinor = ops->spin_mode == 3;
  const int channels = ops->spin_mode == 0 ? 1 : 2;
  if ((!spinor && ops->spin_mode != 0 && ops->spin_mode != 1) ||
      (ops->approach != 1 && (spinor || ops->approach != 0)) ||
      channels != response->channels || in->spin < 0 || in->spin >= (spinor ? 1 : channels))
    return fail("inconsistent optical spin or operator type");
  const auto range = in->pairs;
  if (range.states < 0 || range.first > range.end || range.end > uint64_t(range.states)*range.states)
    return fail("invalid optical transition interval");
  if (range.first == range.end) return 1;
  const auto states = size_t(range.states);
  if (ops->orbitals <= 0 || ops->orbitals > INT_MAX/(spinor ? 2 : 1) ||
      !in->energy || !in->occupation || states > in->levels ||
      states > size_t(ops->orbitals)*(spinor ? 2 : 1) ||
      !fits(in->coeff,size_t(ops->orbitals)*(spinor ? 2 : 1),states))
    return fail("invalid optical eigenvectors or energy levels");
  const size_t fields = ops->approach ? 4+channels*(spinor ? 2 : 1) : 3;
  if (!valid_blocks(*ops,fields)) return fail("invalid optical operator extent");

  const size_t phase_count = ops->approach ? 4 : 1;
  const size_t slots = std::min({range.end-range.first,max_pairs,uint64_t(batch)*states});
  const size_t shape[4] = {ops->blocks,phase_count,1,1}, scratch[4] = {slots,6,1,1};
  OpenMXSolverComplexTensor phase;
  OpenMXSolverRealTensor momentum;
  if (!openmx_core_solver_complex_overwrite(owner,0,"opt:phase",shape,&phase,error,capacity) ||
      !openmx_core_solver_real_overwrite(owner,0,"opt:momentum",scratch,&momentum,error,capacity))
    return 0;
  Tile tile{*ops,*in,Phases(phase.values,ops->blocks,phase_count),Moments(momentum.values,slots,6),
            fields,in->spin,0,0};
  constexpr double two_pi = 6.2831853071795864769252;
  for (size_t b=0; b<ops->blocks; ++b) {
    const auto &a = ops->neighbors[b];
    const double angle = (in->k[0]*a.cell[0]+in->k[1]*a.cell[1]+in->k[2]*a.cell[2])*two_pi;
    const double co = std::cos(angle), si = std::sin(angle);
    const auto z = spinor ? dcomplex{co,si} : dcomplex{-si,co};
    element(tile.phases,b,0) = z;
    if (ops->approach)
      for (int d=0; d<3; ++d) element(tile.phases,b,1+d) = scale(a.translation[d],z);
  }
  for (; tile.spin<(spinor ? channels : in->spin+1); ++tile.spin)
    accumulate(tile,*response,dispatch);
  return 1;
}
