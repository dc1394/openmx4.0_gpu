#ifndef OPENMX_FAILURE_H
#define OPENMX_FAILURE_H

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* A failed rank cannot wait in MPI_Finalize for its peers to finish.
   Do not call MPI from an OpenMP region with a funneled MPI runtime. */
#ifdef __cplusplus
[[noreturn]] static inline void openmx_fatal_exit(void)
#else
_Noreturn static inline void openmx_fatal_exit(void)
#endif
{
  int initialized=0,finalized=0;
  fflush(stdout);
  fflush(stderr);
#ifdef _OPENMP
  if (omp_in_parallel()) _Exit(EXIT_FAILURE);
#endif
  MPI_Initialized(&initialized);
  if (initialized) MPI_Finalized(&finalized);
  if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD,EXIT_FAILURE);
  exit(EXIT_FAILURE);
}
#endif
