#ifndef OPENMX_GPU_TASK_H
#define OPENMX_GPU_TASK_H
#include <mpi.h>
#include "openmx_gpu_task_types.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Returns 1 when GPU work completed, 0 after CPU completion. GPU capacity
   is always checked before allocation; unsuccessful GPU attempts leave
   the original outputs untouched. Outputs may not alias the inputs. */
int openmx_gpu_task_execute(MPI_Comm comm,OpenMXGpuTask *task,int enabled,const char *label);
#ifdef __cplusplus
}
#endif
#endif
