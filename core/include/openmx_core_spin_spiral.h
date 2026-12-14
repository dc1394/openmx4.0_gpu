#ifndef OPENMX_CORE_SPIN_SPIRAL_H
#define OPENMX_CORE_SPIN_SPIRAL_H
#include "openmx_core.h"
#include "openmx_complex.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The two spin channels retain their overlap eigensystems between SCF
   iterations at fixed geometry. Each matrix is row-major with pitch n+1.
   The row tables alias the same data for legacy eigensolver calls only. */
typedef struct {
  int orbitals, report_memory;
  double *ko_upper, *ko_lower;
  dcomplex *upper, *lower;
  dcomplex **upper_rows, **lower_rows;
} OpenMXSpinSpiralOverlap;

/* Borrowed until the next successful prepare, release or calculation clear.
   Preparation leaves numeric storage uninitialized. The first SCF iteration
   writes it. Failure preserves the previous view and its data. */
OpenMXSpinSpiralOverlap *openmx_core_prepare_spin_spiral(OpenMXCoreContext *context,
    int orbitals, char *error, size_t capacity);
void openmx_core_release_spin_spiral(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
