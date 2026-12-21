#ifndef OPENMX_EIGEN_REFINE_MATH_H
#define OPENMX_EIGEN_REFINE_MATH_H

#include <math.h>
#include <stddef.h>

/* One thread owns (i,j) of G = X^H Xr and S = X^H (A Xr), n by kc.
   For i in the complement, the same thread owns (j,i-kc) of E_rc.
   Xr^H Xc and (A Xr)^H Xc are the adjoints of the lower blocks of G
   and S even when X is not orthogonal. Read both before replacing G.
   Column-major storage, width 1 for real or 2 for interleaved complex. */
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#elif defined(_OPENACC)
#pragma acc routine seq
#endif
static inline void openmx_eigen_refine_pair(double *g, const double *s, double *erc,
        const double *lam, const double *occ, int n, int kc, int width, double delta,
        int i, int j)
{
    const size_t at = ((size_t)j * n + i) * width;
    const double rr = (i == j ? 1.0 : 0.0) - g[at];
    const double ri = width == 2 ? -g[at + 1] : 0.0;
    const double gap = lam[j] - lam[i];
    const int rotate = i != j && delta < fabs(gap) && 1.0e-12 <= fabs(occ[i] - occ[j]);

    if (erc != NULL && i >= kc) {
        const size_t rc = ((size_t)(i - kc) * kc + j) * width;
        /* Exchanging the two indices also swaps the eigenvalue in the
           numerator and reverses the gap. Conjugate both S and R. */
        erc[rc] = rotate ? (s[at] + lam[i] * rr) / (-gap) : 0.5 * rr;
        if (width == 2)
            erc[rc + 1] = rotate ? (-s[at + 1] - lam[i] * ri) / (-gap) : -0.5 * ri;
    }

    g[at] = rotate ? (s[at] + lam[j] * rr) / gap : 0.5 * rr;
    if (width == 2)
        g[at + 1] = rotate ? (s[at + 1] + lam[j] * ri) / gap : 0.5 * ri;
}

/* Seven-product reference. Here G_rc and S_rc were evaluated directly,
   with kc rows. Consume them with the same ordered pair (i,j). */
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#elif defined(_OPENACC)
#pragma acc routine seq
#endif
static inline void openmx_eigen_refine_complement(double *g, const double *s,
        const double *lam, const double *occ, int kc, int width, double delta, int i, int jc)
{
    const size_t at = ((size_t)jc * kc + i) * width;
    const int j = kc + jc;
    const double gap = lam[j] - lam[i];
    const int rotate = delta < fabs(gap) && 1.0e-12 <= fabs(occ[i] - occ[j]);
    for (int part = 0; part < width; ++part) {
        const double r = -g[at + part];
        g[at + part] = rotate ? (s[at + part] + lam[j] * r) / gap : 0.5 * r;
    }
}

/* Collect Rayleigh-Ritz clusters on the host. For a partial solve lam also
   contains the first excluded estimate. If the cutoff splits an occupied
   cluster, its retained vectors alone cannot span the invariant subspace.
   Return -1 so the caller can solve the preserved matrix in FP64. */
static inline int openmx_eigen_refine_clusters(const double *lam, const double *occ,
        int n, int kc, double chain, int *starts, int *sizes, int *largest)
{
    int count = 0;
    *largest = 0;
    for (int first = 0; first < kc;) {
        int last = first;
        double low = occ[first], high = occ[first];
        while (last + 1 < kc && fabs(lam[last + 1] - lam[last]) <= chain) {
            ++last;
            low = fmin(low, occ[last]);
            high = fmax(high, occ[last]);
        }
        if (last + 1 == kc && kc < n && 1.0e-12 <= high && fabs(lam[kc] - lam[last]) <= chain)
            return -1;
        if (first < last && 1.0e-12 <= high - low) {
            starts[count] = first;
            sizes[count] = last - first + 1;
            if (*largest < sizes[count]) *largest = sizes[count];
            ++count;
        }
        first = last + 1;
    }
    return count;
}

#endif
