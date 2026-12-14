#ifndef OPENMX_GPU_VECTOR_H
#define OPENMX_GPU_VECTOR_H
#include <mpi.h>
#include "openmx_gpu_vector_types.h"

#ifdef __cplusplus
extern "C" {
#endif
int openmx_gpu_vector_execute(MPI_Comm comm,OpenMXGpuVector *job,int enabled,const char *label);
#ifdef __cplusplus
}
#endif
#endif
