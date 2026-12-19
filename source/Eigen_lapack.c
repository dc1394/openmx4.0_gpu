/* Real symmetric eigensolver entry points.
   Original OpenMX drivers by H. Kino (2002) and T. Ozaki (2004, 2014).
   Strided Krylov interface modified by A. M. Ito (2013). */
#include "openmx_gpu_backend.h"
#include "openmx_common.h"
#include "openmx_core_symmetric.h"
#include "openmx_tridiagonal.h"
#include <limits.h>
#include <stdio.h>

extern OpenMXDsyevx F77_NAME(dsyevx,DSYEVX);
extern OpenMXDsyevd F77_NAME(dsyevd,DSYEVD);
extern OpenMXDsytrd F77_NAME(dsytrd,DSYTRD);
extern OpenMXDormtr F77_NAME(dormtr,DORMTR);

static double *native_row(void *context, int index)
{
    double *row=((double **)context)[index+1];
    return row ? row+1 : NULL;
}

typedef struct {
    double *base;
    size_t stride;
} StridedMatrix;

static double *strided_row(void *context, int index)
{
    const StridedMatrix *a=context;
    return a->base+(size_t)index*a->stride;
}

static void symmetric_lowest(const OpenMXSymmetricProblem *problem,
                             OpenMXSymmetricDevice *device, int householder, int method)
{
    OpenMXSymmetricOps ops = {
        householder ? NULL : F77_NAME(dsyevx,DSYEVX),device,
        F77_NAME(dsytrd,DSYTRD),F77_NAME(dormtr,DORMTR),
        OpenMX_TridiagonalOperations(method<0 ? dste_flag : method),
        householder || problem->n<32 ? NULL : F77_NAME(dsyevd,DSYEVD)
    };
    char error[256];
    if (!openmx_core_symmetric_lowest(problem,&ops,error,sizeof(error)))
        openmx_gpu_fatal(error,__FILE__,__LINE__);
}

static void solve_rows(double **a, double *values, int n, int wanted,
                       OpenMXSymmetricDevice *device, int divide_and_conquer)
{
    if (wanted==0 && n>=0) return;
    const OpenMXSymmetricProblem problem = {
        n,wanted,LAPACK_ABSTOL,a,native_row,values ? values+1 : NULL,NULL
    };
    symmetric_lowest(&problem,device,divide_and_conquer,divide_and_conquer ? OPENMX_DSTEDC : -1);
}

void Eigen_lapack_cpu(double **a, double *values, int n, int wanted)
{
    solve_rows(a,values,n,wanted,NULL,0);
}

void Eigen_lapack(double **a, double *values, int n, int wanted)
{
    const int gpu=!OPENMX_GPU_HOST && scf_eigen_lib_flag==GPUSOLVER && n>=GPU_CPU_SWITCH_NUM;
    solve_rows(a,values,n,wanted,gpu ? gpusolver_Syevdx : NULL,0);
}

void Eigen_lapack_d(double **a, double *values, int n, int wanted)
{
    solve_rows(a,values,n,wanted,NULL,1);
}

void Eigen_gpusolver_d(double **a, double *values, int n, int wanted)
{
    solve_rows(a,values,n,wanted,OPENMX_GPU_HOST ? NULL : gpusolver_Syevdx,0);
}

/* Krylov reads a one-based, padded matrix and consumes packed columns
   starting at a[0]. Preserve the original rows until the solve succeeds. */
void Eigen_lapack2(double *a, int stride, double *values, int n, int wanted)
{
    if (wanted==0 && n>=0) return;
    if (!a || !values || n<1 || wanted<1 || wanted>n || stride<=n)
        openmx_gpu_fatal("Invalid strided symmetric eigenproblem",__FILE__,__LINE__);
    StridedMatrix source={a+(size_t)stride+1,(size_t)stride};
    const OpenMXSymmetricProblem problem = {
        n,wanted,LAPACK_ABSTOL,&source,strided_row,values+1,a
    };
#ifdef kcomp
    symmetric_lowest(&problem,NULL,1,-1);
#else
    symmetric_lowest(&problem,NULL,0,-1);
#endif
}

/* Mixing and quadrature use zero-based input, values and packed output. */
void Eigen_lapack3(double *a, double *values, int n, int wanted)
{
    if (wanted==0 && n>=0) return;
    StridedMatrix source={a,(size_t)n};
    const OpenMXSymmetricProblem problem = {
        n,wanted,LAPACK_ABSTOL,a ? &source : NULL,strided_row,values,a
    };
    symmetric_lowest(&problem,NULL,0,-1);
}

/* The caller owns a mapped, column-major matrix. No host copy is available
   for a retry. Leave slot zero and the unrequested eigenvalue tail alone. */
#if OPENMX_GPU_HIP
void Eigen_gpusolver_x_openmp2(double *a, double *values, int n, int wanted)
#else
void Eigen_gpusolver_x_openacc2(double *a, double *values, int n, int wanted)
#endif
{
    if (n<0 || n==INT_MAX || wanted<0 || wanted>n || (wanted && (!a || !values)))
        openmx_gpu_fatal("Invalid mapped symmetric eigenproblem",__FILE__,__LINE__);
    if (!wanted) return;
#if OPENMX_GPU_HIP
    const int info=gpusolver_Syevdx_openmp(a,values+1,n,wanted);
#else
    const int info=gpusolver_Syevdx_openacc(a,values+1,n,wanted);
#endif
    if (info) {
        char message[160];
        snprintf(message,sizeof(message),"Real GPU eigensolver failed, info=%d",info);
        openmx_gpu_fatal(message,__FILE__,__LINE__);
    }
}
