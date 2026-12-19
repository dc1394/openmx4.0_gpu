#ifndef OPENMX_TRIDIAGONAL_H
#define OPENMX_TRIDIAGONAL_H
#include "openmx_core_tridiagonal.h"
#include "openmx_complex.h"

/* One-based native eigenvector storage before the Householder back-transform.
   Supply exactly one layout. Rows are states, columns are components. */
typedef struct {
  double **real_rows;
  dcomplex **complex_rows;
  double *flat;
  int stride;
} OpenMXTridiagonalRows;

void OpenMX_Tridiagonal(int method, int n, int first, int last, const double *d,
                        const double *e, double *values, OpenMXTridiagonalRows rows);
#endif
