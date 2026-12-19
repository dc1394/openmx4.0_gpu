#include "openmx_core_optical.h"
#include <openmx/core/tensor.hpp>
#include <algorithm>
#include <climits>
#include <cmath>
#include <span>

namespace {
using openmx::core::Tensor;
using openmx::core::element;

bool valid(const OpenMXOpticalSpinor *b, int index, int spins) noexcept
{
  if (!b || !b->transform || !b->matrix || !b->work || b->matrix == b->work ||
      b->orbitals <= 0 || b->orbitals > (INT_MAX-1)/2 ||
      index < 1 || index > spins*b->orbitals) return false;
  const std::size_t n = b->orbitals;
  return b->transform_size/(n+1) >= n+1 && b->matrix_size/(2*n+1) >= 2*n+1 &&
         b->work_size/(2*n+1) >= 2*n+1;
}

struct Views {
  explicit Views(const OpenMXOpticalSpinor &b) noexcept
      : n(b.orbitals), x(b.transform,n+1,n+1), h(b.matrix,2*n+1,2*n+1),
        work(b.work,2*n+1,2*n+1) {}
  const int n;
  Tensor<double,2>::const_view_type x;
  Tensor<dcomplex,2>::view_type h, work;
};

inline void add_product(dcomplex &sum, dcomplex z, double factor) noexcept
{
  sum.r += z.r*factor;
  sum.i += z.i*factor;
}
} // namespace

extern "C" int openmx_optical_spinor_right(const OpenMXOpticalSpinor *buffers, int j)
{
  if (!valid(buffers,j,1)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= 2*v.n; ++i) {
    dcomplex up{}, down{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,j,k);
      add_product(up,element(v.h,i,k),x);
      add_product(down,element(v.h,i,k+v.n),x);
    }
    element(v.work,2*j-1,i) = up;
    element(v.work,2*j,i) = down;
  }
  return 1;
}

extern "C" int openmx_optical_spinor_left(const OpenMXOpticalSpinor *buffers, int j)
{
  if (!valid(buffers,j,1)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= v.n; ++i) {
    dcomplex uu{}, du{}, ud{}, dd{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,i,k);
      add_product(uu,element(v.work,2*j-1,k),x);
      add_product(du,element(v.work,2*j-1,k+v.n),x);
      add_product(ud,element(v.work,2*j,k),x);
      add_product(dd,element(v.work,2*j,k+v.n),x);
    }
    element(v.h,2*j-1,2*i-1) = uu;
    element(v.h,2*j-1,2*i) = du;
    element(v.h,2*j,2*i-1) = ud;
    element(v.h,2*j,2*i) = dd;
  }
  return 1;
}

extern "C" int openmx_optical_spinor_back(const OpenMXOpticalSpinor *buffers, int state)
{
  if (!valid(buffers,state,2)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= v.n; ++i) {
    dcomplex up{}, down{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,i,k);
      add_product(up,element(v.h,state,2*k-1),x);
      add_product(down,element(v.h,state,2*k),x);
    }
    element(v.work,state,i) = up;
    element(v.work,state,i+v.n) = down;
  }
  return 1;
}

extern "C" int openmx_optical_active_states(const double *energies, int states, double mu,
                                             double beta, double window)
{
  if (states < 0 || (states && !energies) || !std::isfinite(mu) ||
      !std::isfinite(beta) || !std::isfinite(window)) return -1;
  if (!states) return 0;
  const std::span<const double> e(energies,static_cast<std::size_t>(states));
  for (double value : e) if (!std::isfinite(value)) return -1;
  if (window < 0.0) return 0;
  const auto occupation = [=](double energy) {
    const double x = (energy-mu)*beta;
    return x < -30.0 ? 1.0 : x > 30.0 ? 0.0 : 1.0/(1.0+std::exp(x));
  };

  // The eigensolver normally sorts its output. In each energy window the
  // extreme occupations suffice, even across a plateau of equal occupations.
  if (std::is_sorted(e.begin(),e.end())) {
    int count = 0;
    for (int i=0, j=1; j<states; ++j) {
      while (i < j && e[j]-e[i] > window) ++i;
      if (i < j && occupation(e[i]) != occupation(e[j])) count = j+1;
    }
    return count;
  }

  // Keep the original state numbering if levels arrive out of order.
  for (int j=states-1; j>0; --j) {
    const double f = occupation(e[j]);
    for (int i=0; i<j; ++i)
      if (std::abs(e[j]-e[i]) <= window && f != occupation(e[i])) return j+1;
  }
  return 0;
}

extern "C" int openmx_optical_pairs(int states, int rank, int ranks, OpenMXOpticalPairs *range)
{
  if (states < 0 || rank < 0 || rank >= ranks || !range) return 0;
  const uint64_t pairs = uint64_t(states)*states;
  const uint64_t block = pairs/ranks, extra = pairs%ranks;
  range->states = states;
  range->first = rank*block + std::min(uint64_t(rank),extra);
  range->end = range->first + block + (uint64_t(rank)<extra);
  return 1;
}
