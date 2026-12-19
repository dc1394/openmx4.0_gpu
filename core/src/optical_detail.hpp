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

} // namespace openmx::core::optical
