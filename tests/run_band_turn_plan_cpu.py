#!/usr/bin/env python3
"""Check the memory plan of the CUDA and HIP band solvers' k-point turns on the CPU.

The turn planners of both band solvers, the phase-need registry and the
refined eigensolver's workspace handling are extracted unchanged and run on
a modelled device that identical ranks share.  Checked against a separate
account of what a solve holds at any one time:
  - the planned wave, the eigenvectors of the owners that wait for the
    density matrix and the reserve fit the device, unless not even one solve
    with the capped product workspace does; an FP64 solve counts with what
    the eigensolver takes without declaring it;
  - no larger wave would have fitted; the full product workspace is given up
    only when it leaves no room for a single rank; eigenvectors wait on the
    host only when they do not fit beside the wave;
  - the registered plan is what Mixing_H keeps free, and is no need of a
    phase at full concurrency (Set_Hamiltonian's caches), which leaves the
    undeclared part out;
  - on a shared device the FP32 solve never holds its workspace beside the
    full product workspace, falls back to the smaller one-stage workspace and
    returns it after the solve;
  - the FP64 workspace is waited for, but not for ever.
The HIP model checks the dense admission budget, the selected noncollinear
wave and a rejected GPU solve. No MPI, GPU or eigensolver runs.
"""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from native_source import native_source
from run_cluster_col_state_cpu import function, pod

ROOT = Path(__file__).resolve().parents[1]

PREFIX = r'''
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "openmx_env.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); exit(2); } } while (0)
#define MIB ((size_t)1048576)
typedef struct OpenMXNativeResources OpenMXNativeResources;
'''

CUDA_PREFIX = r'''
typedef int cudaError_t;
enum { cudaSuccess=0 };
static void *openmx_core_native_malloc(OpenMXNativeResources *r,size_t count,size_t bytes,int zero) {
    (void)r;return zero ? calloc(count,bytes) : malloc(count*bytes);
}
static void openmx_core_native_free(OpenMXNativeResources *r,void *p) { (void)r;free(p); }
'''

PLAN_COMMON = r'''
#include "openmx_core_gpu_phase_needs.h"
static OpenMXGpuPhaseNeeds needs;
typedef struct { double r,i; } dcomplex;
typedef int MPI_Comm;
enum { MPI_COMM_NULL=-1, mpi_comm_level1=0, node_group=1, device_group=2, MPI_COMM_TYPE_SHARED=0, MPI_INFO_NULL=0,
       MPI_UNDEFINED=-32766, MPI_BYTE=1, MPI_INT=4, MPI_UNSIGNED_LONG_LONG=8, MPI_MIN=0, MPI_SUM=1 };
/* One device and what one k-point owner needs on it, in bytes.  base is the
   production estimate of a plain FP64 solve; it holds fp64 and capped, not
   what such a solve takes without declaring it. */
static struct {
    size_t free,total,base,density,fp64,fp32,capped,full,blocks,undeclared;
    int ranks,order;
} model;
static int MPI_Comm_split_type(int c,int t,int k,int i,int *out) { (void)c;(void)t;(void)k;(void)i;*out=node_group;return 0; }
static int openmx_gpu_device_group(int c,int device,int k) { (void)c;(void)k;CHECK(!device);return device_group; }
static int MPI_Comm_free(int *c) { *c=MPI_COMM_NULL;return 0; }
static int MPI_Comm_rank(int c,int *rank) { (void)c;*rank=0;return 0; }
static int MPI_Comm_size(int c,int *size) { (void)c;*size=model.ranks;return 0; }
static int MPI_Barrier(int c) { (void)c;return 0; }
static int MPI_Allreduce(const void *in,void *out,int count,int type,int op,int c) {
    (void)c;memcpy(out,in,(size_t)count*(size_t)type);
    if (op==MPI_SUM) {
        CHECK(type==MPI_UNSIGNED_LONG_LONG);
        for (int i=0;i<count;i++) ((unsigned long long*)out)[i]*=(unsigned long long)model.ranks;
    }
    return 0;
}
static int OpenMX_GpuMemGetInfo(size_t *f,size_t *t) { *f=model.free;*t=model.total;return 0; }
'''

PLAN_MODEL = r'''
struct cudaDeviceProp { struct { char bytes[16]; } uuid; };
static int level_stdout=0;
static size_t openmx_gemmul8UnblockedWorkspaceSize(int z,int m,int n,int k) {
    CHECK(z && n==model.order && k==n);
    return model.capped+(size_t)m*100u;
}
static size_t openmx_cusolver_zheev_hidden_bytes(int64_t n) { CHECK(n==model.order);return model.undeclared; }
static int MPI_Comm_split(int c,int color,int k,int *out) { (void)c;(void)k;CHECK(0<color);*out=device_group;return 0; }
static int MPI_Allgather(const void *in,int count,int type,void *out,int count2,int type2,int c) {
    const size_t bytes=(size_t)count*(size_t)type;
    (void)c;CHECK(count==count2 && type==type2);
    for (int r=0;r<model.ranks;r++) memcpy((char*)out+(size_t)r*bytes,in,bytes);
    return 0;
}
static int cudaGetDevice(int *d) { *d=0;return 0; }
static int cudaGetDeviceCount(int *n) { *n=1;return 0; }
static int cudaGetDeviceProperties(struct cudaDeviceProp *p,int d) { (void)d;memset(p,7,sizeof(*p));return 0; }
static int cudaDeviceSynchronize(void) { return 0; }
static void acc_wait_all(void) {}
static void acc_clear_freelists(void) {}
static size_t openmx_gemmul8ZWorkspaceSize(int m,int n,int k) { (void)m;(void)n;(void)k;return model.capped; }
static size_t openmx_eigen_refine_fp32_work_bytes(OpenMXNativeResources *r,int cplx,int n) { (void)r;(void)n;CHECK(cplx);return model.fp32; }
static size_t openmx_eigen_refine_product_bytes(int cplx,int n,int m) { (void)n;(void)m;CHECK(cplx);return model.blocks; }
static size_t openmx_eigen_refine_gemm_bytes(int cplx,int n,int m,int blocked) {
    (void)n;(void)m;CHECK(cplx);return blocked ? model.capped : model.full;
}
typedef struct {
    OpenMXGpuPhaseNeeds *phase_needs;
    OpenMXNativeResources *resources;
    int mgpu_host_dense,refine_x_n,RefineWorkBytes_n,plan_blocked_products,plan_host_vectors,plan_verbose;
    size_t RefineWorkBytes_bytes;
    dcomplex *refine_x;
    int AutoGpuTurnLimit_last_limit[3],AutoGpuTurnLimit_last_device_ranks[3];
} BandNonColState;
typedef struct {
    OpenMXGpuPhaseNeeds *phase_needs;
    OpenMXNativeResources *resources;
    int mgpu_host_dense,refine_x_n,RefineWorkBytes_n,plan_blocked_products,plan_verbose,plan_forward_full,plan_back_rows;
    size_t RefineWorkBytes_bytes;
    dcomplex *refine_x;
    int AutoGpuTurnLimit_last_limit,AutoGpuTurnLimit_last_device_ranks;
} BandColState;
static void BandNonCol_AbortWithMessage(const char *m) { fprintf(stderr,"%s\n",m);exit(3); }
static void BandCol_BasisPlan(BandColState *s,MPI_Comm node,int owner,int n) {
    (void)s; CHECK(node==node_group && owner && n>0);
}
static void BandCol_AbortWithMessage(const char *m) { fprintf(stderr,"%s\n",m);exit(3); }
static size_t BandNonCol_QueryGpuSolverWorkBytes(BandNonColState *s,int n,int m) { (void)s;(void)n;(void)m;return model.fp64; }
static size_t BandCol_QueryGpuSolverWorkBytes(BandColState *s,int n,int m) { (void)s;(void)n;(void)m;return model.fp64; }
static size_t BandNonCol_RootDenseDeviceBytes_Cuda(BandNonColState *s,int n,int n2,int m,int h,int v) {
    (void)s;(void)n;(void)n2;(void)m;(void)h;(void)v;return model.base;
}
static size_t BandNonCol_RootDenseDMDeviceBytes(int n,int n2,int m,int h) { (void)n;(void)n2;(void)m;(void)h;return model.density; }
static size_t BandCol_GpuTurnRequiredBytes(BandColState *s,int n,int m,int h) { (void)s;(void)n;(void)m;(void)h;return model.base; }
'''

PLAN_HARNESS = r'''
static unsigned long long random_state=88172645463325252ULL;
static size_t uniform(size_t low,size_t high) {   /* xorshift, low..high */
    random_state^=random_state<<13;random_state^=random_state>>7;random_state^=random_state<<17;
    return low+(size_t)(random_state%(unsigned long long)(high-low+1));
}
static size_t reserve(void) { return model.total/10<1536*MIB ? 1536*MIB : model.total/10; }

/* The most one owner holds at any time of its turn: its matrices and the
   largest of what the FP64 solve, the FP32 solve and the refinement's
   products take beside them.  The products take a buffer of their own when
   their blocks do not fit the n x n scratch. */
static size_t held_by_one(int refined,size_t undeclared,int blocked,size_t scratch) {
    const size_t matrices=model.base-model.fp64-model.capped;
    size_t work=model.fp64+model.capped+undeclared;
    if (refined) {
        const size_t solve=model.fp32+model.capped;
        const size_t products=(scratch<model.blocks ? model.blocks : 0)+(blocked ? model.capped : model.full);
        if (work<solve) work=solve;
        if (work<products) work=products;
    }
    return matrices+work;
}

typedef struct { int ranks,blocked,host; size_t peak; } Plan;

/* The preferred plan of all that fit into room: full products, then as many
   ranks as possible, then eigenvectors on the device. */
static Plan preferred(int most,int refined,size_t undeclared,size_t kept,size_t scratch,size_t room) {
    Plan best={0,0,0,0};
    for (int host=1;0<=host;host--) for (int c=1;c<=most;c++) for (int blocked=1;0<=blocked;blocked--) {
        const size_t peak=(size_t)c*held_by_one(refined,undeclared,blocked,scratch)+(host ? 0 : (size_t)(model.ranks-c)*kept);
        if (room<peak+reserve()) continue;
        if (!best.ranks || blocked<best.blocked ||
            (blocked==best.blocked && (best.ranks<c || (best.ranks==c && host<=best.host))))
            best=(Plan){c,blocked,host,peak};
    }
    if (!best.ranks) best=(Plan){1,1,0<kept && 1<model.ranks,held_by_one(refined,undeclared,1,scratch)};
    return best;
}

static void random_model(int order,size_t scratch) {
    model.ranks=(int)uniform(1,20);model.order=order;
    model.undeclared=uniform(0,1) ? 64*MIB+uniform(1,6)*scratch : 0;   /* 0: a device with fast FP64 */
    model.fp64=uniform(scratch,3*scratch);model.capped=uniform(0,256)*MIB;
    model.base=uniform(2*scratch,8*scratch)+model.fp64+model.capped;
    model.density=uniform(scratch,3*scratch);
    model.fp32=uniform(scratch,3*scratch);model.full=model.capped+uniform(0,6*scratch);
    model.blocks=uniform(0,2*scratch);
    model.free=uniform(0,uniform(4,(size_t)model.ranks*16+16)*scratch);model.total=model.free+uniform(0,2048)*MIB;
}

static void withdraw(void) {
    static const char *const names[]={"band_col","band_noncol_ev","band_noncol_vec","band_noncol_dm","plan_band_col","plan_band_noncol"};
    for (size_t i=0;i<sizeof(names)/sizeof(*names);i++) OpenMX_GpuPhaseNeed_Register(&needs, names[i],0);
    CHECK(!OpenMX_GpuPhaseNeed_Max(&needs) && !OpenMX_GpuPhaseNeed_Plan(&needs));
}

static void compare(const char *solver,int trial,Plan want,int most,int turns,int got,int blocked,int host,int refined,size_t scratch) {
    /* every owner fits: all turns run as one group */
    const int group=(want.ranks==model.ranks && model.ranks<=most && want.ranks<turns) ? turns : want.ranks;
    if (got!=group || blocked!=want.blocked || host!=want.host || OpenMX_GpuPhaseNeed_Plan(&needs)!=want.peak+reserve()) {
        fprintf(stderr,"%s trial %d: group %d (want %d), blocked %d (%d), host %d (%d), plan %zu (%zu); %d ranks, refined %d\n",
                solver,trial,got,group,blocked,want.blocked,host,want.host,OpenMX_GpuPhaseNeed_Plan(&needs),want.peak+reserve(),
                model.ranks,refined);
        exit(2);
    }
    /* the full-concurrency need is separate from the plan */
    CHECK(OpenMX_GpuPhaseNeed_Max(&needs)==OpenMX_GpuPhaseNeed_MaxPrefixed(&needs, "band_"));
    CHECK(OpenMX_GpuPhaseNeed_Max(&needs)==(size_t)(most<model.ranks ? most : model.ranks)*held_by_one(refined,0,0,scratch)+reserve());
}

static int seen[2][2][2];   /* blocked, host, all owners at once */

static void noncollinear(void) {
    const int n2=4096;
    const size_t scratch=sizeof(dcomplex)*(size_t)n2*(size_t)n2;
    for (int trial=0;trial<40000;trial++) {
        BandNonColState s={.phase_needs=&needs};
        random_model(n2,scratch);withdraw();
        const int refined=(int)uniform(0,1),most=(int)uniform(1,24),turns=(int)uniform(1,30);
        const int mode=uniform(0,3) ? BANDNONCOL_GPU_TURN_EIGVECS : BANDNONCOL_GPU_TURN_EIGVALS;
        const size_t undeclared=refined ? 0 : model.undeclared;
        const size_t kept=uniform(0,1) ? scratch : 0;
        size_t room=model.free;
        if (refined && uniform(0,1)) {        /* the bases of the last step are still on the device */
            s.refine_x=(dcomplex*)&s;s.refine_x_n=n2;room+=(size_t)model.ranks*scratch;
        }
        const Plan want=preferred(most<model.ranks ? most : model.ranks,refined,undeclared,kept,scratch,room);
        const int got=BandNonCol_AutoGpuTurnLimit(&s,most,n2/2,n2,n2/3,1,mode,1,0,turns,kept,refined);
        /* without a refinement both estimates are the same */
        compare("noncollinear",trial,want,most,turns,got,s.plan_blocked_products,s.plan_host_vectors,refined,scratch);
        seen[want.blocked][want.host][want.ranks==model.ranks]++;
        /* the density matrix has a turn plan of its own and keeps the solves' choice */
        const int blocked=s.plan_blocked_products,host=s.plan_host_vectors;
        (void)BandNonCol_AutoGpuTurnLimit(&s,most,n2/2,n2,n2/3,1,BANDNONCOL_GPU_TURN_DM,1,0,turns,0U,0);
        CHECK(s.plan_blocked_products==blocked && s.plan_host_vectors==host);
    }
    CHECK(seen[0][0][1] && seen[0][0][0] && seen[0][1][0] && seen[1][0][0] && seen[1][1][0]);
}

static void collinear(void) {
    const int n=4096;
    const size_t scratch=sizeof(dcomplex)*(size_t)n*(size_t)n;
    int reduced=0;
    for (int trial=0;trial<40000;trial++) {
        BandColState s={.phase_needs=&needs};
        random_model(n,scratch);withdraw();
        const int refined=(int)uniform(0,1),most=(int)uniform(1,24),turns=(int)uniform(1,30);
        const int fp64=!refined || uniform(0,1);          /* a refined call may diagonalize the overlap in FP64 */
        size_t room=model.free;
        if (refined && uniform(0,1)) { s.refine_x=(dcomplex*)&s;s.refine_x_n=n;room+=(size_t)model.ranks*scratch; }
        const Plan want=preferred(most<model.ranks ? most : model.ranks,refined,fp64 ? model.undeclared : 0,0,scratch,room);
        const int got=BandCol_AutoGpuTurnLimit(&s,most,n,n/3,1,1,0,turns,refined,fp64);
        compare("collinear",trial,want,most,turns,got,s.plan_blocked_products,0,refined,scratch);
        CHECK(!s.plan_forward_full && !s.plan_back_rows);
        CHECK(!openmx_env_set("OPENMX_BAND_RECT_BACK","1"));
        CHECK(!openmx_env_set("OPENMX_BAND_GEMM_UNBLOCKED","1"));
        const int again=BandCol_AutoGpuTurnLimit(&s,most,n,n/3,1,1,0,turns,refined,fp64);
        CHECK(got==again);
        CHECK(s.plan_back_rows==0 || s.plan_back_rows==n/3);
        CHECK(!s.plan_forward_full || s.plan_back_rows);
        CHECK(!openmx_env_set("OPENMX_BAND_GEMM_UNBLOCKED","0"));
        reduced+=want.blocked;
    }
    CHECK(reduced);
    CHECK(BandCol_TransformAllowance(41,5,100,20,8,2)==36);
    CHECK(BandCol_TransformAllowance(42,5,100,20,8,2)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(41,5,100,101,0,1)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(41,5,100,99,2,1)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(41,5,100,20,8,0)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(5,5,100,20,8,1)==0);
    CHECK(BandCol_TransformAllowance(49,50,100,100,0,2)==0);
    CHECK(BandCol_TransformAllowance(51,50,100,100,0,2)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(48,50,100,95,0,2)==SIZE_MAX);
    CHECK(BandCol_TransformAllowance(SIZE_MAX,5,SIZE_MAX,0,0,1)==SIZE_MAX);
    /* ranks with different needs, largest first */
    for (int trial=0;trial<20000;trial++) {
        unsigned long long need[12],peak=1,sum=0,next=uniform(1,100000);
        const int count=(int)uniform(1,12);
        const unsigned long long room=uniform(0,600000),margin=uniform(0,50000);
        int want=0;
        for (int i=0;i<count;i++) { need[i]=next;next=uniform(1,(size_t)next); }
        const int got=BandCol_LargestFittingWave(need,count,room,margin,&peak);
        for (int i=0;i<count && sum+need[i]+margin<=room;i++) { sum+=need[i];want=i+1; }
        CHECK(got==want && peak==sum);
    }
}

/* The abort that led to this plan: 96-atom WSe2 with spin-orbit coupling,
   n2 = 4672, 8 k-point owners on a 16 GB RTX 5080, in the second SCF step.
   Three ranks were planned at the 2412 MiB of an FP64 solve; each held
   3698 MiB with the FP32 workspace beside the full product workspace. */
static void reported_case(void) {
    const size_t scratch=sizeof(dcomplex)*(size_t)4672*(size_t)4672;
    BandNonColState s={.phase_needs=&needs};
    model.ranks=8;model.total=15830*MIB;model.free=9429*MIB;
    model.base=2412*MIB;model.fp64=671*MIB;model.capped=256*MIB;model.fp32=710*MIB;model.full=1259*MIB;model.blocks=scratch;
    withdraw();
    CHECK(BandNonCol_AutoGpuTurnLimit(&s,8,2336,4672,1500,1,BANDNONCOL_GPU_TURN_EIGVECS,1,0,8,scratch,1)==2);
    CHECK(!s.plan_blocked_products && !s.plan_host_vectors);
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==2*2744*MIB+6*scratch+reserve());
    /* with the vectors of the finished owners on the host a third one fits */
    model.free=9900*MIB;
    CHECK(BandNonCol_AutoGpuTurnLimit(&s,8,2336,4672,1500,1,BANDNONCOL_GPU_TURN_EIGVECS,1,0,8,scratch,1)==3);
    CHECK(!s.plan_blocked_products && s.plan_host_vectors);
    /* The FP64 steps at the end of the same run on a finer grid: five ranks
       were planned at 2079 MiB, but emulated FP64 took up to 2426 MiB each
       and left 66 MiB of the device. */
    model.free=12207*MIB;model.total=15834*MIB;model.base=2079*MIB;model.order=4672;
    model.undeclared=64*MIB+4*scratch;
    CHECK(BandNonCol_AutoGpuTurnLimit(&s,8,2336,4672,1500,1,BANDNONCOL_GPU_TURN_EIGVECS,1,0,8,scratch,0)==3);
    CHECK(s.plan_host_vectors);
}

int main(void) {
    noncollinear();collinear();reported_case();
    printf("PASS band turn plans: 80000 modelled devices, full/capped products, waiting eigenvectors, resident bases\n");
    return 0;
}
'''

WORK_MODEL = r'''
typedef int cusolverStatus_t,cudaDataType,cudaStream_t,cublasHandle_t,cusolverEigMode_t,cublasFillMode_t;
typedef void *cusolverDnHandle_t;
typedef int *cusolverDnParams_t;
enum { CUSOLVER_STATUS_SUCCESS=0, CUSOLVER_STATUS_NOT_SUPPORTED=9, CUSOLVER_EIG_MODE_VECTOR=1, CUBLAS_FILL_MODE_LOWER=0,
       CUDA_C_32F=8, CUDA_R_32F=4, CUSOLVERDN_SYEVD=1, CUSOLVER_ALG_2=2, CUSOLVER_EIG_RANGE_ALL=3, cudaMemcpyDeviceToHost=2 };
#define CUSOLVER_VERSION 12304
#define OPENMX_STDOUT_LEVEL(level) 0
/* Memory of the device: this rank's allocations (live), its GEMMul8
   workspaces and OpenACC pool, and another rank's solve. */
static struct {
    size_t capacity,live,full,capped,pool,other,two_stage,one_stage;
    double now,other_ends;
    int refused,consumed,two_stage_info,two_stage_solves,one_stage_solves,shared,params;
} device;
static size_t used(void) { return device.live+device.full+device.capped+device.pool+device.other; }
static int OpenMX_Resource_GpuMalloc(OpenMXNativeResources *r,void **p,size_t bytes) {
    (void)r;
    if (device.other_ends<=device.now) device.other=0;
    if (device.capacity<used()+bytes) { *p=NULL;device.refused++;return 2; }
    size_t *block=malloc(64);CHECK(block);*block=bytes;device.live+=bytes;*p=block;return 0;
}
static int OpenMX_Resource_GpuFree(OpenMXNativeResources *r,void *p) { (void)r;CHECK(p);device.live-=*(size_t*)p;free(p);return 0; }
static int try_malloc(void *context,void **p,size_t bytes) {
    CHECK(context==&device);
    const int status=OpenMX_Resource_GpuMalloc(NULL,p,bytes);
    if (status) device.consumed++;       /* the solvers' callbacks clear the error themselves */
    return status;
}
static void *host_malloc(void *context,size_t count,size_t bytes,const char *label) {
    CHECK(context==&device && label);return openmx_core_native_malloc(NULL,count,bytes,0);
}
static void openmx_gpu_consume_oom(void) { device.consumed++; }
static void openmx_gemmul8TrimWorkspaces(void) { device.full=0; }
static void openmx_gemmul8ReleaseWorkspaces(void) { device.full=device.capped=0; }
static void acc_wait_all(void) {}
static void acc_clear_freelists(void) { device.pool=0; }
static double MPI_Wtime(void) { return device.now; }
static int test_nanosleep(const struct timespec *t,void *rest) { CHECK(!rest);device.now+=(double)t->tv_sec+1e-9*(double)t->tv_nsec;return 0; }
#define nanosleep test_nanosleep
static void refine_check(int status,const char *what) { (void)what;CHECK(!status); }
static int cudaMemcpyAsync(void *to,const void *from,size_t bytes,int kind,int stream) { (void)kind;(void)stream;memcpy(to,from,bytes);return 0; }
static int cudaStreamSynchronize(int stream) { (void)stream;return 0; }
static int parameter_block;
static int cusolverDnCreateParams(cusolverDnParams_t *p) { *p=&parameter_block;device.params++;return 0; }
static int cusolverDnDestroyParams(cusolverDnParams_t p) { CHECK(p==&parameter_block);device.params--;return 0; }
static int cusolverDnSetAdvOptions(cusolverDnParams_t p,int f,int a) { CHECK(p && f==CUSOLVERDN_SYEVD && a==CUSOLVER_ALG_2);return 0; }
static int OpenMX_Resource_SolverCreate(OpenMXNativeResources *r,cusolverDnHandle_t *h) { (void)r;*h=&device;return 0; }
static int OpenMX_Resource_SolverDestroy(OpenMXNativeResources *r,cusolverDnHandle_t h) { (void)r;CHECK(h==&device);return 0; }
static int cusolverDnXsyevd_bufferSize(cusolverDnHandle_t h,cusolverDnParams_t p,int j,int u,int64_t n,int t,const void *a,int64_t lda,
    int tw,const void *w,int tb,size_t *d,size_t *host) {
    (void)j;(void)u;(void)n;(void)t;(void)a;(void)lda;(void)tw;(void)w;(void)tb;CHECK(h && p);*d=device.two_stage;*host=32;return 0;
}
static int cusolverDnXsyevdx_bufferSize(cusolverDnHandle_t h,cusolverDnParams_t p,int j,int range,int u,int64_t n,int t,const void *a,
    int64_t lda,float *vl,float *vu,int64_t il,int64_t iu,int64_t *m,int tw,const void *w,int tb,size_t *d,size_t *host) {
    (void)j;(void)range;(void)u;(void)n;(void)t;(void)a;(void)lda;(void)vl;(void)vu;(void)il;(void)iu;(void)m;(void)tw;(void)w;(void)tb;
    CHECK(h && !p);*d=device.one_stage;*host=16;return 0;
}
static void solving(const void *work,size_t bytes,size_t need,const void *host) {
    CHECK(work && need<=bytes && bytes==*(const size_t*)work && host);
    CHECK(used()<=device.capacity && (!device.shared || !device.full));
}
static int cusolverDnXsyevd(cusolverDnHandle_t h,cusolverDnParams_t p,int j,int u,int64_t n,int t,void *a,int64_t lda,int tw,void *w,
    int tb,void *d,size_t db,void *host,size_t hb,int32_t *info) {
    (void)j;(void)u;(void)t;(void)a;(void)lda;(void)tw;(void)tb;(void)hb;CHECK(h && p);solving(d,db,device.two_stage,host);
    for (int64_t i=0;i<n;i++) ((float*)w)[i]=2;
    device.two_stage_solves++;*info=device.two_stage_info;return 0;
}
static int cusolverDnXsyevdx(cusolverDnHandle_t h,cusolverDnParams_t p,int j,int range,int u,int64_t n,int t,void *a,int64_t lda,
    float *vl,float *vu,int64_t il,int64_t iu,int64_t *m,int tw,void *w,int tb,void *d,size_t db,void *host,size_t hb,int32_t *info) {
    (void)j;(void)range;(void)u;(void)t;(void)a;(void)lda;(void)vl;(void)vu;(void)tw;(void)tb;(void)hb;
    CHECK(h && !p && il==1 && iu==n);solving(d,db,device.one_stage,host);
    for (int64_t i=0;i<n;i++) ((float*)w)[i]=1;
    device.one_stage_solves++;*m=n;*info=0;return 0;
}
'''

WORK_HARNESS = r'''
static void start(size_t capacity,int shared) {
    CHECK(!device.live && !device.params && device.refused==device.consumed);
    memset(&device,0,sizeof(device));
    device.capacity=capacity*MIB;device.shared=shared;device.two_stage=710*MIB;device.one_stage=335*MIB;
}
/* one FP32 solve of a 3 x 3 problem; the number of the algorithm's stages, 0 for no solution */
static int solve(void) {
    double a[9]={1,2,3,2,4,5,3,5,6};float af[9],w[3]={0,0,0};
    void *work=NULL,*host=NULL;size_t bytes=0,host_bytes=0;int32_t info=0;
    EigenRefineDevice dev;memset(&dev,0,sizeof(dev));
    dev.cusolver=&device;dev.d_work=&work;dev.d_work_bytes=&bytes;dev.h_work=&host;dev.h_work_bytes=&host_bytes;dev.d_info=&info;
    dev.allocation_context=&device;dev.try_malloc_owned=try_malloc;dev.host_malloc_owned=host_malloc;dev.shared=device.shared;
    const int solved=refine_fp32_solve(&dev,0,3,a,af,w);
    if (solved) for (int i=0;i<9;i++) CHECK(af[i]==(float)a[i]);
    /* a shared device gets the workspace back at once, a solver of its own keeps it */
    if (device.shared) CHECK(!work && !bytes && !device.live);
    else CHECK(bytes==device.live && !work==!bytes);
    if (work) CHECK(!OpenMX_Resource_GpuFree(NULL,work));
    free(host);if (dev.params32) (void)cusolverDnDestroyParams(dev.params32);
    return solved ? (int)w[0] : 0;
}
static void fp32_workspace(void) {
    /* a rejected warm start left the full product workspace behind */
    start(2000,1);device.full=1259*MIB;device.capped=0;CHECK(solve()==2 && !device.full);
    start(2000,0);device.full=1259*MIB;CHECK(solve()==2 && device.full);
    /* no room for the two-stage workspace, then for neither */
    for (int shared=0;shared<2;shared++) {
        start(600,shared);CHECK(solve()==1 && !device.two_stage_solves && device.one_stage_solves==1);
        start(300,shared);CHECK(solve()==0 && !device.two_stage_solves && !device.one_stage_solves);
        /* a two-stage solve that does not converge */
        start(2000,shared);device.two_stage_info=297;
        CHECK(solve()==1 && device.two_stage_solves==1 && device.one_stage_solves==1);
        CHECK(!openmx_env_set("OPENMX_EIGEN_FP32_TWO_STAGE","0"));
        start(2000,shared);CHECK(solve()==1 && !device.two_stage_solves);
        CHECK(!openmx_env_set("OPENMX_EIGEN_FP32_TWO_STAGE","1"));
    }
    start(2000,1);CHECK(openmx_eigen_refine_fp32_work_bytes(NULL,1,3)==710*MIB);
    CHECK(!openmx_env_set("OPENMX_EIGEN_FP32_TWO_STAGE","0"));
    CHECK(openmx_eigen_refine_fp32_work_bytes(NULL,1,3)==335*MIB && !openmx_eigen_refine_fp32_work_bytes(NULL,1,0));
    CHECK(!openmx_env_set("OPENMX_EIGEN_FP32_TWO_STAGE","1"));
}
static void fp64_workspace(void) {
    void *work;
    start(3000,1);device.full=1259*MIB;device.capped=256*MIB;device.pool=300*MIB;
    work=openmx_eigen_refine_fp64_work(NULL,671*MIB,0);
    CHECK(work && !device.full && device.capped && device.pool && !device.now && !OpenMX_Resource_GpuFree(NULL,work));
    /* what this rank holds without need goes before it waits */
    start(1000,1);device.capped=256*MIB;device.pool=300*MIB;
    work=openmx_eigen_refine_fp64_work(NULL,671*MIB,0);
    CHECK(work && !device.capped && !device.pool && !device.now && !OpenMX_Resource_GpuFree(NULL,work));
    /* another rank's solve ends after 37 s, or never */
    start(1000,1);device.other=700*MIB;device.other_ends=37;
    work=openmx_eigen_refine_fp64_work(NULL,671*MIB,0);
    CHECK(work && 37<=device.now && device.now<37.2 && !OpenMX_Resource_GpuFree(NULL,work));
    start(1000,1);device.other=700*MIB;device.other_ends=1e9;
    CHECK(!openmx_eigen_refine_fp64_work(NULL,671*MIB,0) && 120<=device.now && device.now<120.2);
}
int main(void) {
    fp32_workspace();fp64_workspace();start(0,0);
    printf("PASS refinement workspaces: shared and own device, one-stage fallback, bounded wait for the FP64 workspace\n");
    return 0;
}
'''


def planners():
    noncol = native_source(ROOT / 'source/Band_DFT_NonCol.c')
    col = native_source(ROOT / 'source/Band_DFT_Col.c')
    record = pod(col, 'BandColGpuUuidRecord')
    return '\n'.join([
        PREFIX, CUDA_PREFIX, PLAN_COMMON, PLAN_MODEL,
        record,
        *re.findall(r'^#define BANDNONCOL_GPU_TURN_\w+ +\d+$', noncol, re.M),
        *(function(noncol, name) for name in (
            'BandNonCol_CheckedAdd', 'BandNonCol_CheckedMul', 'BandNonCol_MaxBytes',
            'BandNonCol_RootDenseReserveBytes_Cuda', 'BandNonCol_GpuTurnMemoryFits',
            'BandNonCol_RefineExtraBytes', 'BandNonCol_AutoGpuTurnLimit')),
        *(function(col, name) for name in (
            'BandCol_SaturatingAdd', 'BandCol_SaturatingMul', 'BandCol_MaxSize', 'BandCol_RefineExtraBytes',
            'BandCol_GpuReserveBytes', 'BandCol_CompareUllDesc', 'BandCol_LargestFittingWave', 'BandCol_TransformAllowance', 'BandCol_AutoGpuTurnLimit')),
        PLAN_HARNESS])


HIP_MODEL = r'''
typedef int hipError_t;
typedef struct { OpenMXGpuPhaseNeeds *phase_needs; int mgpu_host_dense,mi300a_k_enabled,mi300a_k_rank_limit,gpu_dense_refused; } BandNonColState;
typedef struct { OpenMXGpuPhaseNeeds *phase_needs; int mgpu_host_dense,refine_x_n; dcomplex *refine_x; void *density_state,*hamiltonian_state; } BandColState;
static int BandCol_RefineIterations(BandColState *s) { return 1; }
static size_t openmx_eigen_refine_fp32_work_bytes(int cplx,int n) { CHECK(cplx);return model.fp32; }
enum { hipSuccess=0, MPI_MAX=2, Host_ID=0 };
static int hipGetDevice(int *device) { *device=0;return hipSuccess; }
static int OpenMXGpuMemGetInfo(size_t *f,size_t *t) { return OpenMX_GpuMemGetInfo(f,t); }
static int BandCol_DeviceRanks(BandColState *s) { return model.ranks; }
static int BandNonCol_DeviceRanks(BandNonColState *s) { return model.ranks; }
static int BandCol_MaxConcurrentKGpuTurns(int n) { return 2; }
static size_t BandNonCol_RootDenseDeviceBytes_Hip(BandNonColState *s,int n,int n2,int maxn,int size) { return model.base; }
static int BandCol_ReleaseDMDeviceWorkspace_HIP(void) { return 0; }
static void BandCol_ConstructCache_Reset(BandColState *s) {}
static void BandCol_RefineDropBasis(BandColState *s) {}
static void Set_Density_Grid_GPU_Release_Device_Caches(void *s) {}
static void Set_Hamiltonian_DemoteResidency(void *s) {}
static void openmx_gemmul8ReleaseWorkspaces(void) {}
static void openmx_magma_release_z_workspace(void) {}
static void openmx_hipsolver_release_workspace(void) {}
'''

HIP_HARNESS = r'''
int main(void)
{
    BandColState c={.phase_needs=&needs};
    BandNonColState nc={.phase_needs=&needs};
    BandNonColHipPlan plan={0};
    model.total=10000*MIB;model.free=8000*MIB;model.ranks=4;model.base=1200*MIB;
    CHECK(BandCol_NativeGpuDenseFits(&c,1024,1));
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==(1024+4*512+2*80)*MIB+2*1024*sizeof(double));
    model.fp32=1800*MIB;
    CHECK(BandCol_RefineFits(&c,1,1024,256,2,1));
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==(512+2*(1800+6*16))*MIB);
    CHECK(!BandCol_RefineFits(&c,1,1024,256,4,1));
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==(512+2*(1800+6*16))*MIB);
    OpenMX_GpuPhaseNeed_Register(&needs, "plan_band_col",0);
    CHECK(BandNonCol_NativeGpuDiagFits(&nc,512,1024,256,1,1,&plan));
    BandNonCol_PublishHipPlan(&nc,&plan,1);
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==(1200+1000+4*512)*MIB);
    /* Four owners need 9600 MiB, two need 4800 MiB. Only the latter
       must remain free for the next solve after mixing. */
    int turns=BandNonCol_AutoGpuTurnLimit(&nc,4,512,1024,256,1,1,0);
    CHECK(turns==2);
    BandNonCol_PublishHipPlan(&nc,&plan,turns);
    CHECK(OpenMX_GpuPhaseNeed_Plan(&needs)==4800*MIB);
    CHECK(OpenMX_GpuPhaseNeed_Max(&needs)==9600*MIB);
    OpenMX_GpuPhaseNeed_Register(&needs, "plan_band_noncol",0);
    plan=(BandNonColHipPlan){0};
    model.free=1;
    CHECK(!BandCol_NativeGpuDenseFits(&c,1024,1));
    CHECK(!BandNonCol_NativeGpuDiagFits(&nc,512,1024,256,1,1,&plan));
    BandNonCol_PublishHipPlan(&nc,&plan,2);
    CHECK(!OpenMX_GpuPhaseNeed_Plan(&needs));
    puts("PASS HIP band memory reserved for mixing");
    return 0;
}
'''


def hip_planners():
    noncol = native_source(ROOT / 'source/Band_DFT_NonCol.c', 'hip')
    col = native_source(ROOT / 'source/Band_DFT_Col.c', 'hip')
    return '\n'.join([
        PREFIX, PLAN_COMMON, HIP_MODEL, pod(noncol, 'BandNonColHipPlan'),
        *(function(col, name) for name in ('BandCol_GpuLibraryReserveBytes', 'BandCol_NativeGpuDenseFits',
                                          'BandCol_RefineFits')),
        *(function(noncol, name) for name in (
            'BandNonCol_GpuLibraryReserveBytes', 'BandNonCol_RootDenseReserveBytes_Hip',
            'BandNonCol_GpuTurnMemoryFits', 'BandNonCol_PublishHipPlan',
            'BandNonCol_NativeGpuDiagFits', 'BandNonCol_AutoGpuTurnLimit')),
        HIP_HARNESS])


def workspaces():
    source = (ROOT / 'source/eigen_refine_gpu.c').read_text()
    header = (ROOT / 'source/eigen_refine_gpu.h').read_text()
    return '\n'.join([
        PREFIX, CUDA_PREFIX, WORK_MODEL, pod(header, 'EigenRefineDevice'),
        *(function(header, name) for name in ('openmx_eigen_refine_malloc', 'openmx_eigen_refine_host_malloc')),
        *(function(source, name) for name in (
            'refine_two_stage_params', 'refine_fp32_buffer_size', 'refine_fp32_attempt', 'refine_fp32_solve',
            'openmx_eigen_refine_fp32_work_bytes', 'openmx_eigen_refine_fp64_work')),
        WORK_HARNESS])


def main():
    compiler = shlex.split(os.environ.get('CC', 'cc'))
    environment = {k: v for k, v in os.environ.items() if not k.startswith(('OPENMX_', 'GEMMUL8_'))}
    with tempfile.TemporaryDirectory(prefix='openmx-band-turn-plan-') as directory:
        for name, text in (('plan', planners()), ('hip', hip_planners()), ('workspace', workspaces()),
                           ('retention', (ROOT / 'tests/test_band_pass.c').read_text()),
                           ('quota', (ROOT / 'tests/test_band_basis_budget.c').read_text())):
            source, program = Path(directory) / (name + '.c'), Path(directory) / name
            source.write_text(text)
            subprocess.run(compiler + ['-std=gnu11', '-O1', '-Wall', '-Wextra', '-Wno-unused-parameter',
                '-Wno-unknown-pragmas', '-I' + str(ROOT / 'source'), '-I' + str(ROOT / 'core/include'), str(source), str(ROOT / 'source/openmx_env.c'),
                '-o', str(program)], check=True)
            subprocess.run([str(program)], check=True, env=environment, timeout=120)


if __name__ == '__main__':
    main()
