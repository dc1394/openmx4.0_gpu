#ifndef OPENMX_HOUSEHOLDER_H
#define OPENMX_HOUSEHOLDER_H
#include "openmx_core_partition.h"
#include "openmx_solver_workspace.h"
#include "openmx_tridiagonal.h"

/* One invocation owns the reduction and the row-distributed back-transform.
   Rank ranges are one-based, as in the optical and band matrix consumers. */
typedef struct {
  MPI_Comm comm;
  int n, wanted, broadcast, method;
  double *values;
  OpenMXTridiagonalRows rows;
} OpenMXHouseholder;

static inline void OpenMX_HouseholderRanges(int n, int ranks, int *first, int *last)
{
  if (!openmx_eigenvector_ranges(n,ranks,first,last,ranks))
    openmx_gpu_fatal("Invalid Householder partition",__FILE__,__LINE__);
}

/* Row 1 is already replicated. Reduction rows 2..n are nonempty on every
   rank. The native dispatch uses the local solver if ranks >= n. */
static inline void OpenMX_HouseholderRows(int n, int ranks, int *first, int *last, int *owner)
{
  OpenMX_HouseholderRanges(n-1,ranks,first,last);
  owner[1]=0;
  for (int r=0; r<ranks; ++r) {
    ++first[r];
    ++last[r];
    for (int i=first[r]; i<=last[r]; ++i) owner[i]=r;
  }
}

void OpenMX_HouseholderSpectrum(OpenMXSolverInvocation *scope,
    const OpenMXHouseholder *job, int rank, int ranks, const int *first, const int *last,
    const double *d, const double *e);
#endif
