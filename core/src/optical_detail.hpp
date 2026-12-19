#pragma once

#include "openmx_core_optical.h"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace openmx::core::optical {
inline bool derivative(double gap, bool same_state) noexcept
{
  return same_state || std::abs(gap) < 1.e-6;
}

inline bool positive(double value) noexcept
{
  return std::isfinite(value) && value > 0.0;
}

inline bool valid(const OpenMXOpticalResponse *r) noexcept
{
  return r && r->values && (r->channels == 1 || r->channels == 2) &&
         r->points > 0 && r->stride == std::size_t(std::max(2,r->points))+1 &&
         r->stride <= SIZE_MAX/(18*r->channels*sizeof(dcomplex)) &&
         r->size == 18*r->channels*r->stride && positive(r->step) && positive(r->width);
}

inline dcomplex phase(const double k[3], const int cell[3]) noexcept
{
  constexpr double two_pi = 6.2831853071795864769252;
  const double angle = (k[0]*cell[0]+k[1]*cell[1]+k[2]*cell[2])*two_pi;
  return {std::cos(angle),std::sin(angle)};
}

inline bool valid_blocks(const OpenMXOpticalOperators &ops, int fields) noexcept
{
  if (fields <= 0 || ops.orbitals <= 0 || !ops.neighbors || !ops.blocks || !ops.data ||
      ops.elements > SIZE_MAX/sizeof(double) || ops.blocks > SIZE_MAX/sizeof(OpenMXOpticalNeighbor)) return false;
  const std::size_t pairs = ops.elements/fields;
  for (std::size_t b=0; b<ops.blocks; ++b) {
    const auto &a = ops.neighbors[b];
    if (a.rows <= 0 || a.columns <= 0 || a.left < 0 || a.right < 0 ||
        a.left > ops.orbitals-a.rows || a.right > ops.orbitals-a.columns ||
        a.pair_offset > pairs || std::size_t(a.rows) > (pairs-a.pair_offset)/a.columns) return false;
  }
  return true;
}

} // namespace openmx::core::optical
