// SPDX-License-Identifier: GPL-3.0-or-later
#define WIN32_LEAN_AND_MEAN
#include "cuda_library.h"
#include "windows_matrix_stage.h"
#include <stdio.h>

typedef int (*Product)(int,int,int,int,const double *,int,const double *,int,double *,int,char *,size_t);
typedef void (*ReleaseProducts)(void);
static struct {
    enum OpenMXWindowsStage kind;
    MPI_Comm comm;
    int rank,host,device,md,verbosity;
    const char *label;
    Product product;
    ReleaseProducts release;
    volatile LONG used,reported,failed;
} stage;

static void progress(int used) {
    const char *suffix=used ? " (GPU-accelerated)" : "";
    if(stage.kind==OMX_EIGEN)
        printf("<%s>  Solving the eigenvalue problem%s...\n",stage.label,suffix);
    else
        printf("<MD=%2d>  Calculation of the %s%s\n",stage.md,stage.label,suffix);
    fflush(stdout);
}
void openmx_windows_stage_begin(enum OpenMXWindowsStage kind,MPI_Comm comm,int host,
                                int md,int verbosity,int enabled,const char *label) {
    stage.kind=kind; stage.comm=comm; stage.host=host; stage.md=md;
    stage.verbosity=verbosity; stage.label=label;
    stage.used=0; stage.reported=0; stage.failed=0;
    stage.product=NULL; stage.release=NULL;
    MPI_Comm_rank(comm,&stage.rank);
    const int count=openmx_windows_gpu_count();
    if(kind!=OMX_EIGEN && enabled && count>0) {
        /* The local desktop launcher gives each worker the same ordered
           CUDA_VISIBLE_DEVICES list. Assign disjoint atom pairs by MPI rank. */
        stage.device=stage.rank%count;
        char error[256];
        stage.product=(Product)(void*)openmx_windows_cuda_symbol("openmx_cuda_product_v1",error,sizeof error);
        stage.release=(ReleaseProducts)(void*)openmx_windows_cuda_symbol("openmx_cuda_release_products_v1",error,sizeof error);
        if(!stage.release) stage.product=NULL;
        if(!stage.product && stage.rank==host && verbosity>=2) fprintf(stderr,"<OpenMX> %s\n",error);
    }
}
int openmx_windows_stage_enabled(enum OpenMXWindowsStage kind) {
    return stage.kind==kind && stage.product && !InterlockedCompareExchange(&stage.failed,0,0);
}
void openmx_windows_stage_used(enum OpenMXWindowsStage kind) {
    if(stage.kind!=kind) return;
    InterlockedExchange(&stage.used,1);
    /* OpenMP workers never enter MPI. The host can print during a long
       stage, as soon as its first completed batch has supplied real data. */
    if(stage.verbosity>0 && stage.rank==stage.host && !InterlockedCompareExchange(&stage.reported,1,0))
        progress(1);
}
int openmx_windows_product(enum OpenMXWindowsStage kind,int m,int n,int k,
                           const double *a,int lda,const double *b,int ldb,double *c,int ldc) {
    if(!openmx_windows_stage_enabled(kind)) return 0;
    char error[256]="";
    if(stage.product(stage.device,m,n,k,a,lda,b,ldb,c,ldc,error,sizeof error)) {
        if(!InterlockedExchange(&stage.failed,1) && stage.verbosity>=2)
            fprintf(stderr,"<OpenMX> %s on rank %d: %s; continuing these integrals on the CPU.\n",stage.label,stage.rank,error);
        return 0;
    }
    return 1;
}
void openmx_windows_stage_end(void) {
    /* The caller has joined all workers in this stage. Subcommunicator
       roots can be other ranks, and the host may own no numerical work. */
    if(stage.release) stage.release();
    if(stage.verbosity>0) {
        int local=stage.used!=0,any=0;
        MPI_Reduce(&local,&any,1,MPI_INT,MPI_MAX,stage.host,stage.comm);
        if(stage.rank==stage.host && !stage.reported) progress(any);
    }
    stage.kind=OMX_STAGE_NONE; stage.product=NULL; stage.release=NULL;
}
