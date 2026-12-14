#pragma once
#include <cmath>
#include <cstddef>

namespace openmx::band {
inline constexpr int jacobi_max_order=32;
/* One block owns a Jacobi overlap (n <= 32). Validate all eigenvalues
   before scaling any column. Return one status per point to the existing
   retry path and retain the spectrum on the device for the penalty step. */
template<class Complex>
__global__ void check_and_scale_overlap(int n, double cutoff, Complex *vectors,
                                        const double *values, int *info)
{
    __shared__ double scale[jacobi_max_order];
    __shared__ int rejected;
    const int k = blockIdx.x, lane = threadIdx.x;
    values += (size_t)k * n;
    vectors += (size_t)k * n * n;
    if (info[k] != 0) return;
    // A wavefront-wide shift from __syncthreads_or is illegal on RDNA
    // with some ROCm builds. Only failing lanes need an atomic operation.
    if (!lane) rejected = 0;
    __syncthreads();
    if (lane < n) {
        const double v = values[lane];
        if (!isfinite(v) || v <= 0.0 || (lane && v < values[lane-1]) ||
            (!lane && (v <= cutoff || v <= values[n-1] * 1.0e-5)))
            atomicExch(&rejected, 1);
        else
            scale[lane] = 1.0 / sqrt(v);
    }
    __syncthreads();
    if (rejected) {
        if (!lane) info[k] = 1;
        return;
    }
    for (int i = lane; i < n*n; i += blockDim.x) {
        const double factor = scale[i/n];
        vectors[i].x *= factor;
        vectors[i].y *= factor;
    }
}
} // namespace openmx::band
