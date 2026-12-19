#ifndef OPENMX_TEST_SOLVER_FAILURE_H
#define OPENMX_TEST_SOLVER_FAILURE_H
#include "openmx_gpu_error.h"
#include <stdio.h>
#include <stdlib.h>

/* Standalone solver fixtures do not link the device runtime. Preserve their
   existing failure oracles (exit status or injected allocation exception)
   at the common fatal boundary. */
#ifdef __cplusplus
extern "C" [[noreturn]]
#else
_Noreturn
#endif
void openmx_gpu_fatal(const char *message, const char *source, int line)
{
  fprintf(stderr,"%s (%s:%d)\n",message,source,line);
  fflush(stderr);
  MPI_Abort(mpi_comm_level1,1);
  abort();
}
#endif
