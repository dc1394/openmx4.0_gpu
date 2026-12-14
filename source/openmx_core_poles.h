#include "../core/include/openmx_core_poles.h"

/* Native LAPACK service, using the application's configured Fortran ABI. */
int OpenMX_PoleEigenSolve(int n, double *a, double *b, double *w, double *work, void *user);
