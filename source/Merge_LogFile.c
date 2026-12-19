/**********************************************************************
  Merge_LogFile.c
  Assemble the calculation log. Originally by T. Ozaki, 2001.
***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include "openmx_common.h"

int Merge_LogFile(const char *file, const OpenMXTimings *timings, OpenMXMemoryLog *memory_log)
{
  OpenMXTimeReport report;
  int ranks, rank, show = 0, ok = 1;
  MPI_Comm_size(mpi_comm_level1,&ranks);
  MPI_Comm_rank(mpi_comm_level1,&rank);

  /* Wait for every rank to finish its fragments before opening them. */
  if (timings)
    show = Output_CompTime(timings,&report,rank,mpi_comm_level1);
  else
    MPI_Barrier(mpi_comm_level1);

  if (rank==Host_ID) {
    char error[1024];
    const OpenMXIoRunLog log = {
      filepath, filename, file, openmx_core_version(), ranks, openmp_threads_num,
      Cnt_switch==1 ? atomnum : 0, timings ? &report : NULL
    };
    ok = openmx_io_write_run_log(&log,show ? stdout : NULL,error,sizeof(error));
    if (!ok) fprintf(stderr,"OpenMX calculation log: %s\n",error);
  }
  /* A failed optional memory report still leaves the calculation log.
     Return the same failure on every participant, including NEB images. */
  if (!PrintMemory_Finish(memory_log)) ok = 0;
  MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,mpi_comm_level1);
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
