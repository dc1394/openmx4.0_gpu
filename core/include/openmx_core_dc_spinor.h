#ifndef OPENMX_CORE_DC_SPINOR_H
#define OPENMX_CORE_DC_SPINOR_H
#include "openmx_complex.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The native DC buffers are contiguous, one-based and padded. The scalar
   orthogonalizer T occupies an (n+2)^2 array. H and C occupy (2*n+3)^2
   complex elements each. All three buffers are distinct and borrowed.
   first is the first retained column of T, in [1,n]. */
typedef struct {
    int n, first;
    const double *transform;
    size_t transform_count;
    dcomplex *h;
    size_t h_count;
    dcomplex *c;
    size_t c_count;
} OpenMXDCSpinor;

/* Column-major product C = A op(B). A and C are complex, B is real.
   Rows and leading dimensions count entries of the corresponding matrix.
   The caller supplies the BLAS implementation and its threading policy. */
typedef void (*OpenMXDCProduct)(int transpose_b, int rows, int columns, int inner,
                                const dcomplex *a, int lda, const double *b, int ldb,
                                dcomplex *c, int ldc);

/* Project H to the active subspace in place, using C as scratch. Diagonalize
   the leading returned square of H in row-major order with eigenvectors in
   columns. Expand those vectors from H to C in the original PAO basis.
   Both calls return 2*(n-first+1) or 0 for an invalid layout. */
int openmx_dc_spinor_project(const OpenMXDCSpinor *problem, OpenMXDCProduct product);
int openmx_dc_spinor_expand(const OpenMXDCSpinor *problem, OpenMXDCProduct product);

/* LP64 LAPACK ZHEEVD, supplied by the application. No provider is stored. */
typedef void OpenMXDCZheevd(char *vectors, char *triangle, int *n, dcomplex *matrix,
                            int *ld, double *values, dcomplex *work, int *lwork,
                            double *rwork, int *lrwork, int *iwork, int *liwork,
                            int *info);
struct OpenMXSolverInvocation;
/* Between project and expand, use the worker's reusable workspace for a
   full Hermitian solve. On success H holds eigenvectors in columns and
   values[1..2*(n-first+1)] holds the spectrum. On failure H and values
   are unchanged for a CPU retry. C is disposable scratch in either case. */
int openmx_dc_spinor_diagonalize(struct OpenMXSolverInvocation *owner, int worker,
                                 const OpenMXDCSpinor *problem, double *values,
                                 size_t count, OpenMXDCZheevd *solve,
                                 char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
