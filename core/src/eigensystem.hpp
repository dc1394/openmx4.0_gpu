#pragma once
#include "openmx_complex.h"
#include <cmath>
#include <cstddef>
#include <limits>

namespace openmx::core::eigen {
// LAPACK eigenvectors are columns with a possibly padded leading dimension.
// A values-only solve has no vector buffer to inspect.
inline bool valid_spectrum(const double* w, const dcomplex* vectors, int ld, int n, int count)
{
    for (int col=0; col<count; ++col) {
        if (!std::isfinite(w[col]) || (col && w[col]<w[col-1])) return false;
        if (!vectors) continue;
        const auto* q = vectors+static_cast<std::size_t>(col)*ld;
        double norm = 0;
        for (int row=0; row<n; ++row)
            norm += q[row].r*q[row].r + q[row].i*q[row].i;
        // Allow roundoff in the reduction over n complex entries.
        if (!std::isfinite(norm) || std::abs(norm-1) > 64.0*n*std::numeric_limits<double>::epsilon())
            return false;
    }
    return true;
}
} // namespace openmx::core::eigen
