#ifndef OPENMX_CORE_ATOM_PARTITION_H
#define OPENMX_CORE_ATOM_PARTITION_H
#include "openmx_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Owned by the calculation until the next successful redistribution, release
   or finish. Atoms are one-based, ranks zero-based. The maps are read-only
   for callers, including those still using the native int* declarations.
   local_to_global has zero padding at both ends, even on idle ranks. */
typedef struct {
  int atoms, ranks, rank, local, max_local;
  int *owners, *local_to_global;
  double *elapsed;
} OpenMXAtomPartition;

typedef struct {
  int atoms, ranks, rank, group_roots, use_times;
  void *data;
  /* Only rank zero runs the bisection. Position returns three coordinates
     valid for the entire call. The eigensolver may overwrite the row-major
     moment matrix and returns its largest-eigenvalue eigenvector in axis. */
  const double *(*position)(void *data, int atom);
  int (*principal_axis)(void *data, double moment[9], double axis[3]);
  /* Collective operations on dense buffers starting at atom 1. Sum owner
     times into rank zero's buffer and broadcast the resulting owner map.
     Nonzero means success. Both callbacks are skipped on one rank. */
  int (*reduce_times)(void *data, double *seconds, int count);
  int (*broadcast)(void *data, int *owners, int count);
  /* Optional rank-zero report. Arrays have one entry per rank. */
  void (*report)(void *data, int ranks, const int *counts, const double *weights);
} OpenMXAtomPartitionInput;

/* Failure preserves the previous partition and timings. In a parallel run
   the caller must abort on a local failure, including before a collective.
   A weighted update requires a matching previous partition. */
int openmx_core_atom_distribute(OpenMXCoreContext *context, const OpenMXAtomPartitionInput *input,
    char *error, size_t capacity);
const OpenMXAtomPartition *openmx_core_atom_partition(const OpenMXCoreContext *context);
void openmx_core_atom_partition_release(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
