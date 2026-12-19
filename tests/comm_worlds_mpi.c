/* Exercise the production split functions on reordered and nested parents. */
#include "openmx_comm_worlds.h"
#include <assert.h>

static void check_members(MPI_Comm child, int rank, int first, int stride, int count)
{
  int local, size;
  assert(child != MPI_COMM_NULL);
  MPI_Comm_rank(child, &local);
  MPI_Comm_size(child, &size);
  assert(size == count && first + stride * local == rank);
  int members[size];
  MPI_Allgather(&rank, 1, MPI_INT, members, 1, MPI_INT, child);
  for (int i = 0; i < count; ++i) assert(members[i] == first + stride * i);
}

static void check_prefixes(MPI_Comm parent)
{
  int rank, ranks;
  MPI_Comm_rank(parent, &rank);
  MPI_Comm_size(parent, &ranks);
  for (int count = 0; count <= ranks; ++count) {
    MPI_Comm prefix = parent;
    Make_Comm_Worlds3(parent, rank, ranks, count, &prefix);
    if (rank < count) {
      assert(prefix != parent);
      check_members(prefix, rank, 0, 1, count);
      MPI_Comm_free(&prefix);
    }
    assert(prefix == MPI_COMM_NULL);
  }
}

static void check_groups(MPI_Comm parent, int cyclic)
{
  int rank, ranks;
  MPI_Comm_rank(parent, &rank);
  MPI_Comm_size(parent, &ranks);
  int ids[ranks], sizes[ranks], counts[ranks + 1], roots[ranks + 1];
  MPI_Comm worlds[ranks + 1];
  for (int groups = 1; groups <= ranks + !cyclic; ++groups) {
    int mine = -1;
    for (int g = 0; g < groups; ++g) worlds[g] = parent;
    if (cyclic)
      Make_Comm_Worlds2(parent, rank, ranks, groups, &mine, worlds, ids, counts);
    else
      Make_Comm_Worlds(parent, rank, ranks, groups, &mine, worlds, sizes, ids, counts, roots);

    assert(mine >= 0 && mine < groups && mine == ids[rank]);
    if (groups > ranks) {
      /* In particular, one rank must be able to run both spin channels. */
      for (int r = 0; r < ranks; ++r) assert(ids[r] == 0 && sizes[r] == ranks);
      for (int g = 0; g < groups; ++g)
        assert(worlds[g] == parent && roots[g] == 0 && counts[g] == ranks);
      continue;
    }
    const int stride = cyclic ? groups : 1;
    for (int g = 0; g < groups; ++g) {
      const int first = cyclic ? g : ranks * g / groups;
      const int end = cyclic ? ranks : ranks * (g + 1) / groups;
      int count = 0;
      for (int r = first; r < end; r += stride) {
        assert(ids[r] == g);
        if (!cyclic) assert(sizes[r] == end - first);
        ++count;
      }
      assert(counts[g] == count);
      if (!cyclic) assert(roots[g] == first);
      if (g == mine) {
        assert(worlds[g] != parent);
        check_members(worlds[g], rank, first, stride, count);
        check_prefixes(worlds[g]);
      } else {
        assert(worlds[g] == MPI_COMM_NULL);
      }
    }
    MPI_Comm_free(&worlds[mine]);
  }
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm parent;
  MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - rank, &parent);
  check_groups(parent, 0);
  check_groups(parent, 1);
  check_prefixes(parent);
  MPI_Comm_free(&parent);
  MPI_Finalize();
  return 0;
}
