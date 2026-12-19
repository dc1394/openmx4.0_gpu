/**********************************************************************
  Output_CompTime.c
  Collective computational timing summary. Originally by T. Ozaki, 2001.
***********************************************************************/

#include "openmx_common.h"

/* Only the host receives the extrema. MPI_MINLOC and MPI_MAXLOC both
   select the smallest rank on a tie, as did the ascending rank scan. */
int Output_CompTime(const OpenMXTimings *timings, OpenMXTimeReport *report,
                    int rank, MPI_Comm comm)
{
  OpenMXTimeLocation local[OPENMX_TIME_COUNT];
  for (int i=0; i<OPENMX_TIME_OTHERS; ++i) {
    local[i].seconds = timings->seconds[i];
    local[i].rank = rank;
  }

  /* Extremizing the components separately and then subtracting would
     combine measurements from different processes. */
  double accounted = 0.0;
  for (int i=OPENMX_TIME_OLP_KIN; i<=OPENMX_TIME_FFT; ++i)
    accounted += timings->seconds[i];
  local[OPENMX_TIME_OTHERS].seconds = timings->seconds[OPENMX_TIME_DFT] - accounted;
  local[OPENMX_TIME_OTHERS].rank = rank;

  MPI_Reduce(local, report->minimum, OPENMX_TIME_COUNT, MPI_DOUBLE_INT, MPI_MINLOC, Host_ID, comm);
  MPI_Reduce(local, report->maximum, OPENMX_TIME_COUNT, MPI_DOUBLE_INT, MPI_MAXLOC, Host_ID, comm);
  return rank==Host_ID && MYID_MPI_COMM_WORLD==Host_ID && level_stdout>0;
}
