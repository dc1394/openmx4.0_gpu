#pragma once
#include "openmx_core_tridiagonal.h"
#include <openmx/core/overwrite_tensor.hpp>

namespace openmx::core::eigen {
// The three n-element buffers are private scratch. The solver may destroy
// the diagonal and off-diagonal, and writes the selected spectrum to w.
// Returned storage is indexed (state, row), or a dummy for values only.
// DC and QR always return all columns. The range solvers start at first.
OverwriteTensor<double,2> tridiagonal(const OpenMXTridiagonalOps&, int n, int wanted,
    bool vectors, double tolerance, double* diagonal, double* off_diagonal, double* w,
    int first=1);
} // namespace openmx::core::eigen
