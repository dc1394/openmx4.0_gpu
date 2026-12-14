#ifndef OPENMX_MIXING_RHOK_WORKSPACE_H
#define OPENMX_MIXING_RHOK_WORKSPACE_H
#include "openmx_mixing_rhok_internal.h"
#include "openmx_solver_workspace.h"

/* The native grid routines borrow scratch from one C++ invocation. The
   opaque calculation state separately owns persistent density history. */
typedef void (*MixRhok_NumericalOperation)(OpenMXSolverInvocation*,MixingRhokState*,
    int,double,OpenMXDFTGrid*);
typedef struct {
  MixRhok_NumericalOperation operation;
  MixingRhokState *state;
  int control;
  double weight;
  OpenMXDFTGrid *grid;
} MixRhok_ScratchArguments;

static int MixRhok_ScratchOperation(OpenMXSolverInvocation *scratch,void *opaque,double *result)
{
  const MixRhok_ScratchArguments *a=(const MixRhok_ScratchArguments*)opaque;
  a->operation(scratch,a->state,a->control,a->weight,a->grid);
  *result=0.0;
  return 1;
}

static inline void MixRhok_WithScratch(MixRhok_NumericalOperation operation,MixingRhokState *state,
    int control,double weight,OpenMXDFTGrid *grid)
{
  MixRhok_ScratchArguments arguments={operation,state,control,weight,grid};
  (void)OpenMX_Solver_Run(MixRhok_ScratchOperation,&arguments);
}
#endif
