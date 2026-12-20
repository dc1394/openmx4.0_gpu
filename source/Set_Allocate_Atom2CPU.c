/* MPI adapter to the modified recursive bisection in core/atom_partition.
   Original OpenMX atom distribution by T. Ozaki (2001). */
#include <stdio.h>
#include "openmx_common.h"
#include "openmx_gpu_error.h"

typedef struct {
  MPI_Comm comm;
  int rank, iteration;
  double **coordinates;
} PartitionTeam;

static const double *position(void *data, int atom)
{
  const PartitionTeam *team = data;
  return team->coordinates[atom]+1;
}

static int principal_axis(void *data, double moment[9], double axis[3])
{
  double eigenvalues[3];
  (void)data;
  Eigen_lapack3(moment,eigenvalues,3,3);
  /* Eigen_lapack3 replaces the row-major input with packed columns. */
  for (int i=0; i<3; ++i) axis[i] = moment[6+i];
  return 1;
}

static int reduce_times(void *data, double *seconds, int count)
{
  const PartitionTeam *team = data;
  return MPI_Reduce(team->rank == 0 ? MPI_IN_PLACE : seconds,
                    team->rank == 0 ? seconds : NULL,count,MPI_DOUBLE,MPI_SUM,
                    0,team->comm) == MPI_SUCCESS;
}

static int broadcast_owners(void *data, int *owners, int count)
{
  const PartitionTeam *team = data;
  return MPI_Bcast(owners,count,MPI_INT,0,team->comm) == MPI_SUCCESS;
}

static void report(void *data, int ranks, const int *counts, const double *weights)
{
  const PartitionTeam *team = data;
  printf("\n*******************************************************\n");
  printf("  Allocation of atoms to processors at MD_iter=%5d     \n",team->iteration);
  printf("*******************************************************\n\n");
  for (int i=0; i<ranks; ++i)
    printf(" proc = %3d  # of atoms=%4d  estimated weight=%16.5f\n",i,counts[i],weights[i]);
  printf("\n\n\n");
}

void Set_Allocate_Atom2CPU(OpenMXCoreContext *core, int MD_iter, int weight_flag)
{
  PartitionTeam team = {mpi_comm_level1,0,MD_iter,Gxyz};
  int ranks;
  if (MPI_Comm_size(team.comm,&ranks) != MPI_SUCCESS ||
      MPI_Comm_rank(team.comm,&team.rank) != MPI_SUCCESS)
    openmx_gpu_fatal("Cannot query atom partition communicator",__FILE__,__LINE__);
  const OpenMXAtomPartitionInput input = {
    atomnum,ranks,team.rank,Solver==8 || Solver==11,weight_flag,&team,
    position,principal_axis,reduce_times,broadcast_owners,
    MYID_MPI_COMM_WORLD==Host_ID && MD_iter>=1 && level_stdout>0 ? report : NULL
  };
  char error[256];
  if (!openmx_core_atom_distribute(core,&input,error,sizeof(error)))
    openmx_gpu_fatal(error,__FILE__,__LINE__);

  /* Temporary native aliases. All storage belongs to this calculation. */
  const OpenMXAtomPartition *partition = openmx_core_atom_partition(core);
  Matomnum = partition->local;
  G2ID = partition->owners;
  M2G = partition->local_to_global;
  time_per_atom = partition->elapsed;
}
