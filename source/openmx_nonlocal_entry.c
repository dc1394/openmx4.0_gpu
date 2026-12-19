#include "openmx_nonlocal_entry.h"
#include "openmx_gpu_error.h"
#include <omp.h>

void dtime(double *time);

static int SetNonlocal_Operation(OpenMXSolverInvocation *scratch, void *opaque, double *elapsed)
{
  double begin, end;
  dtime(&begin);
  OpenMX_NonlocalEvaluate(opaque, scratch);
  dtime(&end);
  *elapsed = end - begin;
  return 1;
}

double OpenMX_SetNonlocalWithStatus(OpenMXMemoryLog *memory_log, const OpenMXAtomicViews *atomic,const OpenMXReciprocalViews *reciprocal,
    double *****HNL,double ******DS_NL,const OpenMXElectronicViews *electronic, int *used_gpu)
{
  SetNonlocalArguments args = {memory_log, atomic, reciprocal, HNL, DS_NL, electronic, 0};
  double elapsed;
  char error[256];
  if (!openmx_core_solver_run(omp_get_max_threads(), SetNonlocal_Operation, &args,
                              &elapsed, error, sizeof(error)))
    openmx_gpu_fatal(error, __FILE__, __LINE__);
  if (used_gpu) *used_gpu = args.used_gpu;
  return elapsed;
}

double Set_Nonlocal(OpenMXMemoryLog *memory_log, const OpenMXAtomicViews *atomic,const OpenMXReciprocalViews *reciprocal,
    double *****HNL,double ******DS_NL,const OpenMXElectronicViews *electronic)
{
  return OpenMX_SetNonlocalWithStatus(memory_log, atomic, reciprocal, HNL, DS_NL, electronic, NULL);
}
