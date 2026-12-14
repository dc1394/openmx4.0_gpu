#ifndef OPENMX_GPU_BILINEAR_H
#define OPENMX_GPU_BILINEAR_H
#include <mpi.h>
#include "openmx_gpu_bilinear_types.h"

#ifdef __cplusplus
extern "C" {
#endif
/* All ranks enter, including ones with completed work. Returns 0 with
   untouched outputs when capacity is exhausted; the caller runs its
   existing CPU quadrature. local_done < 0 explicitly disables GPU work. */
int openmx_gpu_bilinear_execute(MPI_Comm,OpenMXBilinearSource *,int local_done,int enabled,const char *label);
#ifdef __cplusplus
}
#endif
#endif
