#ifndef OPENMX_CORE_CLUSTER2_H
#define OPENMX_CORE_CLUSTER2_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One synchronous Cluster2 density or energy-density solve. The callback
   borrows all arrays until it returns. Never cache them between SCF steps.
   No MPI, LAPACK, GPU or default calculation state is accessed by the owner. */
typedef struct {
  int atoms, order, entries, spins, poles, ranks;
} OpenMXCluster2Shape;

typedef struct {
  OpenMXCluster2Shape shape;
  int depth, divisions;
  int *atom_offset;           /* [atoms+1], one-based orbital offsets */
  int *counts, *offsets;      /* [ranks], in packed orbital pairs */
  double *h, *s, *dm, *wrg;   /* [spins,entries], [entries], [spins,entries], [spins,poles] */
  int *permutation;           /* [depth+1,order], identity on entry */
  int *first_b, *last_b, *first_c, *last_c; /* [depth+1,divisions], inclusive */
  int *row, *column;          /* [entries], zero-based input in MPI packing order */
  /* Populated by index() after gathering COO and completing the permutation.
     Column offsets [order+1], inverse permutation [order], packed-to-CSC slots
     [entries], unique rows and transposed slots [column_offsets[order]]. */
  int *column_offsets, *inverse, *slots, *rows, *transpose;
} OpenMXCluster2View;

typedef int (*OpenMXCluster2Operation)(OpenMXCluster2View*, void*);
int openmx_core_cluster2_run(OpenMXCluster2Shape shape, OpenMXCluster2Operation operation,
    void *arguments, char *error, size_t capacity);
/* Bisection uses atom indices (1..atoms), unlike the zero-based CSC.
   These temporary arrays expire before sparse indexing or the pole loop.
   Both callbacks return 1 for success, 0 for failure.
   width includes the central atom, i.e. max(first-neighbour count)+1. */
typedef struct {
  int stride, width;
  int *order, *first_b, *last_b, *first_c, *last_c;
  int *local, *orbital, *degree, *neighbors, *cells;
  double *coordinates;
  int *forward, *reverse, *minimum, *maximum, *long_tail;
} OpenMXCluster2Partition;
typedef int (*OpenMXCluster2Dissect)(OpenMXCluster2View*, OpenMXCluster2Partition*, void*);
int openmx_core_cluster2_partition(OpenMXCluster2View*, int width,
    OpenMXCluster2Dissect, void *arguments, char *error, size_t capacity);

/* Called once inside the callback. Rejects invalid permutations, out-of-range
   indices and asymmetric sparsity. Duplicated positions share a slot. */
int openmx_core_cluster2_index(OpenMXCluster2View*, char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
