#include "openmx_common.h"
#include "openmx_householder.h"
#include "openmx_mpi_rows.h"
#include <string.h>

extern OpenMXDstegr F77_NAME(dstegr,DSTEGR);
extern OpenMXDstedc F77_NAME(dstedc,DSTEDC);
extern OpenMXDstevx F77_NAME(dstevx,DSTEVX);
extern OpenMXDsteqr F77_NAME(dsteqr,DSTEQR);

static void solve(int method, const OpenMXTridiagonalRange *problem)
{
  const OpenMXTridiagonalOps ops = {
    method, F77_NAME(dstegr,DSTEGR), F77_NAME(dstedc,DSTEDC),
    F77_NAME(dstevx,DSTEVX), F77_NAME(dsteqr,DSTEQR)
  };
  char error[256];
  if (!openmx_core_tridiagonal_range(problem,&ops,error,sizeof(error)))
    openmx_gpu_fatal(error,__FILE__,__LINE__);
}

static void store_rows(void *context, int first, int count, const double *vectors, int n)
{
  const OpenMXTridiagonalRows *rows = context;
  for (int j=0; j<count; ++j) {
    const int state=first+j;
    const double *v=vectors+(size_t)j*n;
    if (rows->complex_rows) {
      dcomplex *row=rows->complex_rows[state]+1;
      for (int i=0; i<n; ++i) {
        row[i].r=v[i];
        row[i].i=0;
      }
    }
    else {
      double *row=rows->flat ? rows->flat+(size_t)state*rows->stride : rows->real_rows[state];
      memcpy(row+1,v,(size_t)n*sizeof(*v));
    }
  }
}

void OpenMX_Tridiagonal(int method, int n, int first, int last, const double *d,
                        const double *e, double *values, OpenMXTridiagonalRows rows)
{
  if (first<1 || last<first || last>n || !values ||
      (!!rows.real_rows + !!rows.complex_rows + !!rows.flat)!=1 ||
      (rows.flat && rows.stride<=n))
    openmx_gpu_fatal("Invalid tridiagonal output range",__FILE__,__LINE__);
  const OpenMXTridiagonalRange problem = {
    n,first,last,LAPACK_ABSTOL,d,e,values+first,&rows,store_rows
  };
  solve(method,&problem);
}

typedef struct {
  const OpenMXHouseholder *job;
  int rank, ranks;
  const int *first, *last;
  int *counts, *offsets;
  double *local;
} SpectrumExchange;

static void distribute(void *context, int start, int count, const double *vectors, int n)
{
  SpectrumExchange *x=context;
  const int r=x->rank;
  const MPI_Comm comm=x->job->comm;
  /* Even an empty rank consumes the complete spectrum. Only the rank's
     own vectors are needed for the parallel back-transformation. */
  if (MPI_Bcast(x->job->values+start,count,MPI_DOUBLE,0,comm)!=MPI_SUCCESS ||
      OpenMX_ScatterRows(vectors,x->local,count,(size_t)n*sizeof(double),x->first,x->last,
                         r,x->ranks,x->counts,x->offsets,INT_MAX,comm)!=MPI_SUCCESS)
    openmx_gpu_fatal("Cannot distribute tridiagonal eigenpairs",__FILE__,__LINE__);
  if (x->last[r]>=x->first[r]) {
    OpenMXTridiagonalRows rows=x->job->rows;
    store_rows(&rows,x->first[r],x->last[r]-x->first[r]+1,r ? x->local : vectors,n);
  }
}

void OpenMX_HouseholderSpectrum(OpenMXSolverInvocation *scope,
    const OpenMXHouseholder *job, int rank, int ranks, const int *first, const int *last,
    const double *d, const double *e)
{
  if (ranks==1) {
    OpenMX_Tridiagonal(job->method,job->n,1,job->wanted,d,e,job->values,job->rows);
    return;
  }
  int *counts=OpenMX_Solver_Int(scope,"spectrum exchange",2*(size_t)ranks);
  SpectrumExchange x={job,rank,ranks,first,last,counts,counts+ranks,NULL};
  if (rank==0) {
    /* Separate DSTEVX calls cannot reorthogonalize a degenerate eigenspace
       split across rank boundaries. Solve it once, and scatter directly
       from LAPACK's validated column-major buffer while the core owns it. */
    const OpenMXTridiagonalRange problem = {
      job->n,1,job->wanted,LAPACK_ABSTOL,d,e,job->values+1,&x,distribute
    };
    solve(job->method,&problem);
  }
  else {
    if (last[rank]>=first[rank])
      x.local=OpenMX_Solver_OverwriteView(scope,"local eigenvectors",
          last[rank]-first[rank]+1,job->n).values;
    distribute(&x,1,job->wanted,NULL,job->n);
  }
}
