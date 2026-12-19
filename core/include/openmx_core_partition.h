#ifndef OPENMX_CORE_PARTITION_H
#define OPENMX_CORE_PARTITION_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Split ranks into nonempty contiguous groups. Group g covers the half-open
   interval [floor(g*ranks/groups), floor((g+1)*ranks/groups)). All numbers
   are zero-based. Invalid sizes or indices return a zero size or root -1.
   These functions do not allocate memory or call MPI. */
typedef struct {
  int index, root, size;
} OpenMXRankGroup;
OpenMXRankGroup openmx_rank_group(int ranks, int groups, int rank);
int openmx_rank_group_root(int ranks, int groups, int group);

/* Fill the caller's disjoint per-rank (ranks entries) and per-group
   (groups entries) tables. Return 1 on success, 0 on invalid dimensions
   or missing storage, with no writes on failure. For more contiguous
   groups than ranks the solver runs every group on the parent communicator:
   ranks belong to group 0 and every group has root 0 and size ranks.
   Cyclic groups require at least one rank each. */
int openmx_contiguous_rank_layout(int ranks, int groups, int *rank_sizes,
                                  int *rank_groups, int *group_sizes, int *group_roots);
int openmx_cyclic_rank_layout(int ranks, int groups, int *rank_groups, int *group_sizes);

/* Exclusive starts of nonnegative counts. base is zero for packed matrix
   elements or one for native atom and orbital indices. The output may
   replace counts in place. Return the sum (excluding base), or -1 without
   writing if an input or the end of the last interval is outside int. */
int openmx_packed_offsets(int length, const int *counts, int base, int *offsets);

/* One-based, inclusive row ranges for the distributed eigensolvers. With
   fewer rows than ranks, rank r owns row r+1 if it exists, else [1,-2].
   Arrays must be distinct and both have at least capacity entries.
   Returns zero for invalid inputs without modifying either array. */
int openmx_eigenvector_ranges(int rows, int ranks, int *first, int *last, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
