#include "openmx_gpu_backend.h"
#include "openmx_common.h"
#include "openmx_core_hermitian.h"
#include "f77func.h"
#include <stdio.h>
#include <limits.h>
#include "openmx_core_solver_workspace.h"

extern OpenMXZheevx F77_NAME(zheevx,ZHEEVX);
extern OpenMXZhetrd F77_NAME(zhetrd,ZHETRD);
extern OpenMXZunmtr F77_NAME(zunmtr,ZUNMTR);
extern OpenMXDstegr F77_NAME(dstegr,DSTEGR);
extern OpenMXDstedc F77_NAME(dstedc,DSTEDC);
extern OpenMXDstevx F77_NAME(dstevx,DSTEVX);
extern OpenMXDsteqr F77_NAME(dsteqr,DSTEQR);

/* Adapt the one-based, potentially disjoint native rows at the C boundary. */
static dcomplex *band_row(void *context, int row)
{
    dcomplex *data = ((dcomplex **)context)[row+1];
    return data ? data+1 : NULL;
}

static void band_lowest(dcomplex **a, double *values, int n, int wanted, int ev_flag,
                        OpenMXHermitianDevice *device)
{
    if (wanted==0 && n>=0) return;
    OpenMXHermitianProblem problem = {
        n, wanted, ev_flag==1, LAPACK_ABSTOL, a, band_row, values ? values+1 : NULL
    };
    OpenMXHermitianOps ops = {
        F77_NAME(zheevx,ZHEEVX), device,
        F77_NAME(zhetrd,ZHETRD), F77_NAME(zunmtr,ZUNMTR),
        {dste_flag, F77_NAME(dstegr,DSTEGR), F77_NAME(dstedc,DSTEDC),
         F77_NAME(dstevx,DSTEVX), F77_NAME(dsteqr,DSTEQR)}
    };
    char error[256];
    if (!openmx_core_hermitian_lowest(&problem,&ops,error,sizeof(error)))
        openmx_gpu_fatal(error,__FILE__,__LINE__);
}

void EigenBand_lapack_cpu(dcomplex **a, double *values, int n, int wanted, int ev_flag)
{
    band_lowest(a,values,n,wanted,ev_flag,NULL);
}

void EigenBand_lapack(dcomplex **a, double *values, int n, int wanted, int ev_flag)
{
    const int gpu = !OPENMX_GPU_HOST && scf_eigen_lib_flag==GPUSOLVER && n>=GPU_CPU_SWITCH_NUM;
    band_lowest(a,values,n,wanted,ev_flag,gpu ? gpusolver_Syevdx_Complex : NULL);
}

/* These mapped entry points have no host copy to retry. Keep the one-based
   eigenvalue array on the device and let the solver write the selected range
   directly. In particular, never shift the uncomputed tail. */
static int solve_mapped(dcomplex *matrix, double *values, int n, int wanted)
{
#if OPENMX_GPU_HIP
    return gpusolver_Syevdx_Complex_openmp(matrix,values+1,n,wanted);
#else
    return gpusolver_Syevdx_Complex_openacc(matrix,values+1,n,wanted);
#endif
}

static void check_mapped(int status)
{
    if (status) {
        char message[160];
        snprintf(message,sizeof(message),"Complex GPU eigensolver failed, info=%d",status);
        openmx_gpu_fatal(message,__FILE__,__LINE__);
    }
}

static int mapped_request(const void *matrix, double *values, int n, int wanted)
{
    if (n<0 || n==INT_MAX || wanted<0 || wanted>n || (wanted && (!matrix || !values)))
        openmx_gpu_fatal("Invalid mapped Hermitian eigenproblem",__FILE__,__LINE__);
    return wanted>0;
}

#if OPENMX_GPU_HIP
void EigenBand_lapack_openmp(dcomplex *a, double *values, int n, int wanted)
#else
void EigenBand_lapack_openacc(dcomplex *a, double *values, int n, int wanted)
#endif
{
    if (mapped_request(a,values,n,wanted))
        check_mapped(solve_mapped(a,values,n,wanted));
}

typedef struct {
    dcomplex **rows;
    double *values;
    int n, wanted, status;
    char error[256];
} MappedRows;

static int mapped_rows(OpenMXSolverInvocation *owner, void *context, double *result)
{
    MappedRows *request = context;
    const int n=request->n, wanted=request->wanted;
    dcomplex **rows=request->rows;
    double *values=request->values;
    const size_t shape[4]={(size_t)n,(size_t)n,1,1};
    OpenMXSolverComplexTensor scratch;
    if (!openmx_core_solver_complex_overwrite(owner,0,"mapped",shape,&scratch,
                                               request->error,sizeof(request->error)))
        return 0;
    dcomplex *flat=scratch.values;

#if !OPENMX_GPU_HIP
#pragma acc data present(rows[0:n+1][0:n+1],values[0:wanted+1]) create(flat[0:(size_t)n*n])
#endif
    {
#if OPENMX_GPU_HIP
#pragma omp parallel for collapse(2)
#else
#pragma acc parallel loop collapse(2) present(flat,rows)
#endif
        for (int j=0; j<n; ++j)
            for (int i=0; i<n; ++i)
                flat[(size_t)j*n+i] = rows[i+1][j+1];

        request->status = solve_mapped(flat,values,n,wanted);
        if (!request->status) {
#if OPENMX_GPU_HIP
#pragma omp parallel for collapse(2)
#else
#pragma acc parallel loop collapse(2) present(flat,rows)
#endif
            for (int j=0; j<wanted; ++j)
                for (int i=0; i<n; ++i)
                    rows[i+1][j+1] = flat[(size_t)j*n+i];
        }
    }
    *result=0;
    return 1;
}

#if OPENMX_GPU_HIP
void Eigen_gpusolver_x_complex_openmp(dcomplex **a, double *values, int n, int wanted)
#else
void Eigen_gpusolver_x_complex_openacc(dcomplex **a, double *values, int n, int wanted)
#endif
{
    if (!mapped_request(a,values,n,wanted)) return;
    MappedRows request={a,values,n,wanted,0,{0}};
    double result;
    char error[256];
    if (!openmx_core_solver_run(1,mapped_rows,&request,&result,error,sizeof(error)))
        openmx_gpu_fatal(*request.error ? request.error : error,__FILE__,__LINE__);
    check_mapped(request.status);
}
