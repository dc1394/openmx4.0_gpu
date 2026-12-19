#ifndef OPENMX_CORE_OPTICAL_H
#define OPENMX_CORE_OPTICAL_H
#include "openmx_complex.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* energies points to the first physical eigenvalue, in Hartree. Return the
   length of the smallest prefix containing every transition with different
   occupations and a separation <= window. Zero means no such transition.
   Invalid input returns -1. */
int openmx_optical_active_states(const double *energies, int states, double chemical_potential,
                                 double beta, double window);

/* Distribute the square of the active prefix in row-major order. The first
   ranks receive any remainder. The returned interval is half-open. */
typedef struct { uint64_t first, end; int states; } OpenMXOpticalPairs;
int openmx_optical_pairs(int states, int rank, int ranks, OpenMXOpticalPairs *range);

/* Contiguous row-major views with one unused leading row and column.
   The real transform X is (n+1)^2. The two disjoint complex arrays are
   (2n+1)^2 each. Lengths include padding and count elements, not bytes.
   All calls return 1 on success, 0 before writing on invalid input. */
typedef struct {
  int orbitals;
  const double *transform;
  size_t transform_size;
  dcomplex *matrix;
  size_t matrix_size;
  dcomplex *work;
  size_t work_size;
} OpenMXOpticalSpinor;

/* The caller supplies X^T for the first two steps. For orbital j, first
   form columns (2j-1,2j) of H X in transposed work. After every worker
   finishes reading H, overwrite the corresponding rows of matrix with
   (X^T H X)^T. H has blocked spin indices. X maps interleaved spins to
   blocked spins. Calls for different j in the same step are independent. */
int openmx_optical_spinor_right(const OpenMXOpticalSpinor *buffers, int j);
int openmx_optical_spinor_left(const OpenMXOpticalSpinor *buffers, int j);

/* With X in its original orientation, transform one interleaved eigenvector
   (row of matrix) to a spin-blocked vector in the same row of work. */
int openmx_optical_spinor_back(const OpenMXOpticalSpinor *buffers, int state);

#ifdef __cplusplus
}
#endif
#endif
