#ifndef OPENMX_NONLOCAL_ENTRY_H
#define OPENMX_NONLOCAL_ENTRY_H

#include "openmx_core_atomic.h"
#include "openmx_core_solver_workspace.h"

typedef struct {
  OpenMXMemoryLog *memory_log;
  const OpenMXAtomicViews *atomic;
  const OpenMXReciprocalViews *reciprocal;
  double *****hamiltonian, ******projectors;
  const OpenMXElectronicViews *electronic;
  int used_gpu;
} SetNonlocalArguments;

void OpenMX_NonlocalEvaluate(SetNonlocalArguments *args, OpenMXSolverInvocation *scratch);
double Set_Nonlocal(OpenMXMemoryLog *memory_log, const OpenMXAtomicViews *atomic,const OpenMXReciprocalViews *reciprocal,
    double *****HNL,double ******DS_NL,const OpenMXElectronicViews *electronic);
double OpenMX_SetNonlocalWithStatus(OpenMXMemoryLog *memory_log, const OpenMXAtomicViews *atomic,const OpenMXReciprocalViews *reciprocal,
    double *****HNL,double ******DS_NL,const OpenMXElectronicViews *electronic, int *used_gpu);

#endif
