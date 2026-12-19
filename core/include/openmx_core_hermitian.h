#ifndef OPENMX_CORE_HERMITIAN_H
#define OPENMX_CORE_HERMITIAN_H
#include "openmx_complex.h"
#include "openmx_core_tridiagonal.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void OpenMXZheevx(char*, char*, char*, int*, dcomplex*, int*, double*, double*, int*, int*,
                          double*, int*, double*, dcomplex*, int*, dcomplex*, int*, double*, int*, int*, int*);
typedef void OpenMXZhetrd(char*, int*, dcomplex*, int*, double*, double*, dcomplex*, dcomplex*, int*, int*);
typedef void OpenMXZunmtr(char*, char*, char*, int*, int*, dcomplex*, int*, dcomplex*, dcomplex*, int*,
                          dcomplex*, int*, int*);
typedef int OpenMXHermitianDevice(dcomplex *matrix, double *values, int n, int wanted);

typedef struct {
    OpenMXZheevx *select;
    /* Optional. Consumes a dense column-major copy, returning 0 on success.
       The first wanted columns contain eigenvectors on return. */
    OpenMXHermitianDevice *device;
    OpenMXZhetrd *reduce;
    OpenMXZunmtr *transform;
    OpenMXTridiagonalOps retry;
} OpenMXHermitianOps;

typedef struct {
    int n, wanted, vectors;
    double tolerance;
    void *matrix;
    /* Supply n disjoint writable rows, each of length n. The callback uses
       zero-based indices. Rows remain valid for this call only. */
    dcomplex *(*row)(void *matrix, int index);
    double *values; /* wanted entries, disjoint from the matrix */
} OpenMXHermitianProblem;

/* Return 1 on success, 0 on error. Only the requested eigenvalues and,
   when vectors=1, the first wanted columns are published. Errors preserve
   the input and output. A failed primary solver is retried on a fresh copy
   using Householder reduction and the specified tridiagonal algorithm. */
int openmx_core_hermitian_lowest(const OpenMXHermitianProblem*, const OpenMXHermitianOps*,
                                char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
