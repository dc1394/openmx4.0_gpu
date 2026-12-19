#pragma once
#include "openmx_core_tridiagonal.h"
#include <openmx/core/overwrite_tensor.hpp>

namespace openmx::core::eigen {
// The three n-element buffers are private scratch. The solver may destroy
// the diagonal and off-diagonal, and writes the selected spectrum to w.
// Returned storage is indexed (state, row), or a dummy for values only.
OverwriteTensor<double,2> tridiagonal(const OpenMXTridiagonalOps&, int n, int wanted,
    bool vectors, double tolerance, double* diagonal, double* off_diagonal, double* w);
} // namespace openmx::core::eigen
