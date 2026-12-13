/* Shared CLI and library initialization. The host application owns MPI. */
#ifndef OPENMX_STARTUP_H
#define OPENMX_STARTUP_H
#include <limits.h>
#include <mpi.h>
#include <stdlib.h>
#include <sys/resource.h>
#include "openmx_env.h"
#include "elpa_cosma_bridge.h"

static void Raise_Stack_Limit(void)
{
#ifdef RLIMIT_STACK
  struct rlimit limit;

  if (getrlimit(RLIMIT_STACK,&limit)!=0) return;
  if (limit.rlim_cur==RLIM_INFINITY) return;
  if (limit.rlim_max==0 || limit.rlim_cur==limit.rlim_max) return;

  limit.rlim_cur = limit.rlim_max;
  setrlimit(RLIMIT_STACK,&limit);
#endif
}

static int openmx_all_ok(MPI_Comm comm, int local)
{
    int ok=0;
    return MPI_Allreduce(&local,&ok,1,MPI_INT,MPI_MIN,comm)==MPI_SUCCESS && ok;
}

/* This includes all global refinement controls (UNTIL, MIN_N, FIRST_ALL).
   No caller may start a solver if any rank failed to obtain the snapshot. */
static int openmx_start_environment(MPI_Comm comm, int rank)
{
    int changed=0, count=0;
    char *packed=NULL;
    openmx_env_init();
    if (!openmx_all_ok(comm,openmx_env_initialized())) return -1;
    if (rank==0) {
        const size_t bytes=openmx_env_pack(&packed);
        if (bytes<=INT_MAX) count=(int)bytes;
    }
    if (MPI_Bcast(&count,1,MPI_INT,0,comm)!=MPI_SUCCESS || !count) {
        free(packed);
        return -1;
    }
    if (rank!=0) packed=(char*)malloc((size_t)count);
    if (!openmx_all_ok(comm,packed!=NULL)) {
        free(packed);
        return -1;
    }
    if (MPI_Bcast(packed,count,MPI_CHAR,0,comm)!=MPI_SUCCESS) changed=-1;
    else if (rank!=0) changed=openmx_env_unpack(packed,(size_t)count);
    free(packed);
    if (!openmx_all_ok(comm,changed>=0)) return -1;
    if (rank==0) openmx_env_report(stderr,1);
#if OPENMX_GPU_HIP
    extern void openmx_magma_init_environment(void);
    if (openmx_env_flag_at(OPENMX_ENV_GPU,1)) openmx_magma_init_environment();
#endif
    return changed;
}
#endif
