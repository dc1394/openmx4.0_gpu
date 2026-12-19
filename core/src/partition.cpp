#include "openmx_core_partition.h"
#include "partition.hpp"

using openmx::core::partition::boundary;
using openmx::core::partition::owner;

extern "C" OpenMXRankGroup openmx_rank_group(int ranks, int groups, int rank) {
  if (groups <= 0 || groups > ranks || rank < 0 || rank >= ranks) return {-1, -1, 0};
  const int group = owner(rank, ranks, groups);
  const int root = boundary(group, ranks, groups);
  return {group, root, boundary(group + 1, ranks, groups) - root};
}

extern "C" int openmx_rank_group_root(int ranks, int groups, int group) {
  if (groups > ranks || group < 0 || group >= groups) return -1;
  return boundary(group, ranks, groups);
}

extern "C" int openmx_eigenvector_ranges(int rows, int ranks, int *first, int *last,
                                           size_t capacity) {
  if (rows < 0 || ranks <= 0 || !first || !last || first == last || capacity < size_t(ranks))
    return 0;
  if (rows >= ranks) {
    for (int r = 0; r < ranks; ++r) {
      first[r] = boundary(r, rows, ranks) + 1;
      last[r] = boundary(r + 1, rows, ranks);
    }
  } else {
    for (int r = 0; r < rows; ++r) first[r] = last[r] = r + 1;
    for (int r = rows; r < ranks; ++r) {
      first[r] = 1;
      last[r] = -2;
    }
  }
  return 1;
}
