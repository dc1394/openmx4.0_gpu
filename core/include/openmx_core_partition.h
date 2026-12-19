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

/* One-based, inclusive row ranges for the distributed eigensolvers. With
   fewer rows than ranks, rank r owns row r+1 if it exists, else [1,-2].
   Arrays must be distinct and both have at least capacity entries.
   Returns zero for invalid inputs without modifying either array. */
int openmx_eigenvector_ranges(int rows, int ranks, int *first, int *last, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
