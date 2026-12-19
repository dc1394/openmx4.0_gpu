#ifndef OPENMX_CORE_TRIDIAGONAL_H
#define OPENMX_CORE_TRIDIAGONAL_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Synchronous LP64 Fortran subroutines supplied by the application. */
typedef void OpenMXDstegr(char*, char*, int*, double*, double*, double*, double*, int*, int*,
                          double*, int*, double*, double*, int*, int*, double*, int*, int*, int*, int*);
typedef void OpenMXDstedc(char*, int*, double*, double*, double*, int*, double*, int*, int*, int*, int*);
typedef void OpenMXDstevx(char*, char*, int*, double*, double*, double*, double*, int*, int*,
                          double*, int*, double*, double*, int*, double*, int*, int*, int*);
typedef void OpenMXDsteqr(char*, int*, double*, double*, double*, int*, double*, int*);

/* Matches the values of scf.lapack.dste at the legacy C boundary. */
enum {
    OPENMX_DSTEGR = 0,
    OPENMX_DSTEDC = 1,
    OPENMX_DSTEVX = 2,
    OPENMX_DSTEQR = 3
};
typedef struct {
    int method;
    OpenMXDstegr *gr;
    OpenMXDstedc *dc;
    OpenMXDstevx *vx;
    OpenMXDsteqr *qr;
} OpenMXTridiagonalOps;

typedef struct {
    int n, first, last; /* LAPACK's one-based inclusive state range */
    double tolerance;
    const double *diagonal;     /* n entries */
    const double *off_diagonal; /* n-1 entries, may be NULL when n=1 */
    double *values;             /* last-first+1 entries */
    void *context;
    /* Called once with a borrowed row-major [count][n] block, after all
       selected eigenpairs have passed validation and values are available. */
    void (*store)(void *context, int first, int count, const double *vectors, int n);
} OpenMXTridiagonalRange;

/* Returns 1 on success. On failure returns 0 without publishing any output.
   The original diagonal and off-diagonal remain available to the caller. */
int openmx_core_tridiagonal_range(const OpenMXTridiagonalRange*, const OpenMXTridiagonalOps*,
                                  char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
