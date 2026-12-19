#include "openmx_core_partition.h"
#include "partition.hpp"
#include <algorithm>
#include <climits>
#include <span>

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

extern "C" int openmx_contiguous_rank_layout(int ranks, int groups, int *rank_sizes,
                                             int *rank_groups, int *group_sizes, int *group_roots) {
  if (ranks <= 0 || groups <= 0 || !rank_sizes || !rank_groups || !group_sizes || !group_roots)
    return 0;
  if (groups > ranks) {
    std::fill_n(rank_sizes, ranks, ranks);
    std::fill_n(rank_groups, ranks, 0);
    std::fill_n(group_sizes, groups, ranks);
    std::fill_n(group_roots, groups, 0);
    return 1;
  }
  int start = 0;
  for (int g = 0; g < groups; ++g) {
    const int end = boundary(g + 1, ranks, groups);
    group_roots[g] = start;
    group_sizes[g] = end - start;
    std::fill(rank_sizes + start, rank_sizes + end, end - start);
    std::fill(rank_groups + start, rank_groups + end, g);
    start = end;
  }
  return 1;
}

extern "C" int openmx_cyclic_rank_layout(int ranks, int groups, int *rank_groups, int *group_sizes) {
  if (groups <= 0 || groups > ranks || !rank_groups || !group_sizes) return 0;
  std::fill_n(group_sizes, groups, 0);
  for (int r = 0; r < ranks; ++r) {
    const int g = r % groups;
    rank_groups[r] = g;
    ++group_sizes[g];
  }
  return 1;
}

extern "C" int openmx_packed_offsets(int length, const int *counts, int base, int *offsets) {
  if (length < 0 || (base != 0 && base != 1) || (length && (!counts || !offsets))) return -1;
  if (!length) return 0;
  const std::span<const int> input(counts, static_cast<size_t>(length));
  int end = base;
  for (const int count : input) {
    if (count < 0 || count > INT_MAX - end) return -1;
    end += count;
  }
  int start = base;
  for (int i = 0; i < length; ++i) {
    const int count = input[i];
    offsets[i] = start;
    start += count;
  }
  return end - base;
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
