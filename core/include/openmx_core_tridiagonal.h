#ifndef OPENMX_CORE_TRIDIAGONAL_H
#define OPENMX_CORE_TRIDIAGONAL_H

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

#ifdef __cplusplus
}
#endif
#endif
