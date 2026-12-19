#ifndef OPENMX_RECIPROCAL_H
#define OPENMX_RECIPROCAL_H
#include "openmx_core_reciprocal.h"
#include <stdio.h>
#include <stdlib.h>

/* Application boundary: context and lifetime are always explicit. */
static inline OpenMXReciprocalViews OpenMX_ReciprocalTables(OpenMXCoreContext *core)
{
  OpenMXReciprocalViews views;
  char error[256];
  if (!openmx_core_reciprocal_get(core,&views,error,sizeof(error))) {
    fprintf(stderr,"OpenMX reciprocal tables: %s\n",error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }
  return views;
}
#endif
