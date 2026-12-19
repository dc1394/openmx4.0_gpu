#ifndef OPENMX_TRIDIAGONAL_H
#define OPENMX_TRIDIAGONAL_H
#include "openmx_core_tridiagonal.h"
#include "openmx_complex.h"

/* One-based native eigenvector storage before the Householder back-transform.
   Supply exactly one layout. Rows are states, columns are components. */
typedef struct {
  double **real_rows;
  dcomplex **complex_rows;
} OpenMXTridiagonalRows;

OpenMXTridiagonalOps OpenMX_TridiagonalOperations(int method);
#endif
