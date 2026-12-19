#ifndef OPENMX_CORE_SYMMETRIC_H
#define OPENMX_CORE_SYMMETRIC_H
#include "openmx_core_tridiagonal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void OpenMXDsyevx(char*, char*, char*, int*, double*, int*, double*, double*, int*, int*,
                          double*, int*, double*, double*, int*, double*, int*, int*, int*, int*);
typedef void OpenMXDsyevd(char*, char*, int*, double*, int*, double*, double*, int*, int*, int*, int*);
typedef void OpenMXDsytrd(char*, int*, double*, int*, double*, double*, double*, double*, int*, int*);
typedef void OpenMXDormtr(char*, char*, char*, int*, int*, double*, int*, double*, double*, int*,
                          double*, int*, int*);
typedef int OpenMXSymmetricDevice(double *matrix, double *values, int n, int wanted);

typedef struct {
    OpenMXDsyevx *select;
    /* Optional host-to-device adapter. Returns 0 on success and places
       vectors in the first wanted columns of its private matrix. */
    OpenMXSymmetricDevice *device;
    OpenMXDsytrd *reduce;
    OpenMXDormtr *transform;
    OpenMXTridiagonalOps retry;
    /* Optional divide-and-conquer driver for a complete host spectrum. */
    OpenMXDsyevd *full;
} OpenMXSymmetricOps;

typedef struct {
    int n, wanted;
    double tolerance;
    void *matrix;
    /* Zero-based rows, length n. The upper triangle in native row order is
       the lower triangle for LAPACK. Only this triangle is read. */
    double *(*row)(void *matrix, int index);
    double *values; /* wanted entries, disjoint from the matrix and vectors */
    /* Optional column-major output of n*wanted doubles, allowed to overlap
       the input. If NULL, write the first wanted columns of the native rows. */
    double *packed;
} OpenMXSymmetricProblem;

/* Returns 1 on success, 0 on error. Results are written only after validation.
   A device solve takes precedence. On the host DSYEVD may be tried before
   DSYEVX when all columns are needed. Failed primary solves retry on the
   original matrix with DSYTRD, the selected tridiagonal solver and DORMTR.
   Omitting all primary operations selects this Householder path directly. */
int openmx_core_symmetric_lowest(const OpenMXSymmetricProblem*, const OpenMXSymmetricOps*,
                                char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
