#pragma once

#include "openmx_complex.h"

namespace openmx::core::bloch {
// One real-space neighbor row contributes to S and the three independent
// spin blocks of H. The caller forms H_du = H_ud^* after the neighbor sum.
template<bool imaginary>
inline void add_spinor_row(int columns, dcomplex phase, dcomplex *overlap,
    dcomplex *up, dcomplex *down, dcomplex *cross, const double *s,
    const double *h0, const double *h1, const double *h2, const double *h3,
    const double *im0, const double *im1, const double *im2) noexcept
{
  const double c = phase.r, t = phase.i;
  for (int j=0; j<columns; ++j) {
    const double a = h0[j], b = h1[j], x = h2[j];
    double y = h3[j];
    if constexpr (imaginary) {
      up[j].r += c*a-t*im0[j];
      up[j].i += t*a+c*im0[j];
      down[j].r += c*b-t*im1[j];
      down[j].i += t*b+c*im1[j];
      y += im2[j];
    } else {
      up[j].r += c*a;
      up[j].i += t*a;
      down[j].r += c*b;
      down[j].i += t*b;
    }
    cross[j].r += c*x-t*y;
    cross[j].i += t*x+c*y;
    overlap[j].r += c*s[j];
    overlap[j].i += t*s[j];
  }
}
} // namespace openmx::core::bloch
