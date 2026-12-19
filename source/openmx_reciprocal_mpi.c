#include "openmx_reciprocal_mpi.h"

static int reciprocal_minimum(void *user, int *ready)
{
  return MPI_Allreduce(MPI_IN_PLACE,ready,1,MPI_INT,MPI_MIN,*(MPI_Comm *)user)==MPI_SUCCESS;
}

static int reciprocal_allgather(void *user,double *packet,const int *counts,const int *offsets)
{
  return MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DOUBLE,packet,counts,offsets,MPI_DOUBLE,
                        *(MPI_Comm *)user)==MPI_SUCCESS;
}

OpenMXReciprocalTeam OpenMX_ReciprocalTeam(MPI_Comm *comm,int host)
{
  OpenMXReciprocalTeam team={-1,0,host,comm,reciprocal_minimum,reciprocal_allgather};
  if (comm && *comm!=MPI_COMM_NULL) {
    MPI_Comm_rank(*comm,&team.rank);
    MPI_Comm_size(*comm,&team.ranks);
  }
  return team;
}
