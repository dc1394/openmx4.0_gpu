/**********************************************************************
  Make_Comm_Worlds.c:

   Make_Comm_Worlds.c is a subroutine to make new COMM worlds.

  Log of Make_Comm_Worlds.c:

     16/Dec/2006  Released by T.Ozaki

***********************************************************************/

#include "openmx_comm_worlds.h"
#include "openmx_core_partition.h"
#include <stdio.h>
#include <stdlib.h>

static void world_failure(MPI_Comm parent, const char *operation, int rank, int ranks, int groups)
{
  fprintf(stderr, "%s failed (parent rank %d of %d, requested %d)\n",
          operation, rank, ranks, groups);
  MPI_Abort(parent, EXIT_FAILURE);
  abort();
}

/* The parent rank is the split key, so the local ordering matches the
   old explicit rank lists for both contiguous and cyclic groups. */
static void split_worlds(MPI_Comm parent, int rank, int ranks, int groups,
                         int my_group, MPI_Comm *worlds)
{
  for (int g = 0; g < groups; ++g) worlds[g] = MPI_COMM_NULL;
  if (MPI_Comm_split(parent, my_group, rank, &worlds[my_group]) != MPI_SUCCESS)
    world_failure(parent, "MPI_Comm_split", rank, ranks, groups);
}

void Make_Comm_Worlds(MPI_Comm parent, int rank, int ranks, int groups,
                      int *my_group, MPI_Comm *worlds, int *rank_sizes,
                      int *rank_groups, int *group_sizes, int *group_roots)
{
  if (rank < 0 || rank >= ranks || !my_group || !worlds ||
      !openmx_contiguous_rank_layout(ranks, groups, rank_sizes, rank_groups, group_sizes, group_roots))
    world_failure(parent, "Make_Comm_Worlds", rank, ranks, groups);

  *my_group = rank_groups[rank];
  if (groups > ranks) {
    for (int g = 0; g < groups; ++g) worlds[g] = parent;
    return;
  }
  split_worlds(parent, rank, ranks, groups, *my_group, worlds);
}

void Make_Comm_Worlds2(MPI_Comm parent, int rank, int ranks, int groups,
                       int *my_group, MPI_Comm *worlds, int *rank_groups,
                       int *group_sizes)
{
  if (rank < 0 || rank >= ranks || !my_group || !worlds ||
      !openmx_cyclic_rank_layout(ranks, groups, rank_groups, group_sizes))
    world_failure(parent, "Make_Comm_Worlds2", rank, ranks, groups);

  *my_group = rank_groups[rank];
  split_worlds(parent, rank, ranks, groups, *my_group, worlds);
}

void Make_Comm_Worlds3(MPI_Comm parent, int rank, int ranks, int count, MPI_Comm *world)
{
  if (rank < 0 || rank >= ranks || count < 0 || count > ranks || !world)
    world_failure(parent, "Make_Comm_Worlds3", rank, ranks, count);

  if (MPI_Comm_split(parent, rank < count ? 0 : MPI_UNDEFINED, rank, world) != MPI_SUCCESS)
    world_failure(parent, "MPI_Comm_split", rank, ranks, count);
}
