#ifndef OPENMX_MIXING_GRAM_H
#define OPENMX_MIXING_GRAM_H

/* The native translation unit supplies its MPI and Fortran declarations.
   The core owns the reduced result and the workspace, never the communicator. */
#include "openmx_core_mixing.h"
#include "openmx_core_solver_workspace.h"

void F77_NAME(dgemv,DGEMV)(const char *trans, const int *m, const int *n,
                           const double *alpha, const double *a, const int *lda,
                           const double *x, const int *incx, const double *beta,
                           double *y, const int *incy);

static inline void OpenMX_GramProduct(void *context,int row,int points,int columns,
                                      const double *x,double *out)
{
  double one=1.0;
  int inc=1;
  (void)context;
  if (row) {
    F77_NAME(dgemv,DGEMV)("T",&points,&columns,&one,x,&points,x+points,&inc,&one,out,&inc);
  } else {
    /* The legacy DGEMM declaration lacks const on its two input arrays. */
    F77_NAME(dgemm,DGEMM)("T","N",&columns,&columns,&points,&one,
                          (double*)x,&points,(double*)x,&points,&one,out,&columns);
  }
}

static inline int OpenMX_GramSum(void *context,const double *local,double *global,int count)
{
  return MPI_Allreduce(local,global,count,MPI_DOUBLE,MPI_SUM,*(MPI_Comm*)context)==MPI_SUCCESS;
}

static inline void OpenMX_Mixing_Gram(const OpenMXReciprocalHistory *history,
    int iteration,int active,int fast,const OpenMXSolverRealTensor *matrix,MPI_Comm comm)
{
  const OpenMXGramOperations ops={&comm,OpenMX_GramProduct,OpenMX_GramSum};
  char error[256]="expected a square Gram matrix";
  if (matrix->extent[0]!=matrix->extent[1] ||
      !openmx_core_reciprocal_gram(history,iteration,active,fast,matrix->values,matrix->extent[0],
                                   &ops,error,sizeof(error))) {
    fprintf(stderr,"OpenMX mixing: %s\n",error);
    MPI_Abort(comm,1);
    abort();
  }
}
#endif
