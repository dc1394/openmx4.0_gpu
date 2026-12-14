#ifndef OPENMX_CORE_GRID_ELEMENT_H
#define OPENMX_CORE_GRID_ELEMENT_H
#include <stddef.h>

/* One packed quadrature element. These addresses belong to the caller's
   execution space. The caller distributes elements, never the point sum.
   Keep the ascending k order and the two rounding points of the FP64 weight. */
#if defined(KOKKOS_INLINE_FUNCTION)
KOKKOS_INLINE_FUNCTION static
#elif defined(_OPENACC)
#pragma acc routine seq
static inline
#elif defined(_OPENMP) && defined(OPENMX_GPU_HIP) && OPENMX_GPU_HIP
#pragma omp declare target
static inline
#else
static inline
#endif
double openmx_grid_hamiltonian_element(
    int rows,int columns,int points,int spins,double volume,
    const double *left,const double *right,const double *potential,
    int spin,int i,int j)
{
    if (i>=rows || j>=columns) return 0.0;
    double sum=0.0;
    for (int k=0;k<points;++k) {
        const double weight=volume*potential[(size_t)k*spins+spin];
        sum+=(weight*left[(size_t)k*rows+i])*right[(size_t)k*columns+j];
    }
    return sum;
}
#if !defined(KOKKOS_INLINE_FUNCTION) && !defined(_OPENACC) && defined(_OPENMP) && defined(OPENMX_GPU_HIP) && OPENMX_GPU_HIP
#pragma omp end declare target
#endif
#endif
