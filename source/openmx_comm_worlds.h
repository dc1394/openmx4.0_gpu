#ifndef OPENMX_COMM_WORLDS_H
#define OPENMX_COMM_WORLDS_H

#ifndef nompi
#include <mpi.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Rank and size refer to parent, including for nested splits. Only
   worlds[*my_group] is owned by the caller. Other entries are MPI_COMM_NULL.
   Exception for contiguous groups > ranks: every entry borrows parent.
   The rank_* arrays have ranks entries, worlds and group_* have groups. */
void Make_Comm_Worlds(MPI_Comm parent, int rank, int ranks, int groups,
                      int *my_group, MPI_Comm *worlds, int *rank_sizes,
                      int *rank_groups, int *group_sizes, int *group_roots);
void Make_Comm_Worlds2(MPI_Comm parent, int rank, int ranks, int groups,
                       int *my_group, MPI_Comm *worlds, int *rank_groups,
                       int *group_sizes);

/* Members of [0, count) own a new communicator in parent rank order.
   Other ranks receive MPI_COMM_NULL, including all ranks for count == 0. */
void Make_Comm_Worlds3(MPI_Comm parent, int rank, int ranks, int count, MPI_Comm *world);

#ifdef __cplusplus
}
#endif
#endif
