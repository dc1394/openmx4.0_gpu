#!/usr/bin/env python3
"""CPU tests for partial eigenvector refinement, guards and cuSOLVER retry.

The production functions are extracted verbatim; CUDA/cuSOLVER are host stubs.
An independent seven-product reference checks both blocks of the updated basis.
Fault cases check fallback input preservation and error propagation.
With --core-library, the real C++ owner tracks callback allocations, including
repeated release and reuse. --sanitize adds ASan/UBSan.
"""
from native_source import native_source
import argparse
import os
from pathlib import Path
import re
import resource
import shlex
import subprocess
import tempfile


def bounded_stack():
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (8 * 1024 * 1024, hard))


def function(source, name):
    match = re.search(r"^(?:static )?(?:int|void|cusolverStatus_t) \b" + re.escape(name) +
                      r"\([^;]*?\)\s*\{", source, re.MULTILINE)
    if match is None:
        raise ValueError(f"Cannot find production function {name}")
    brace = source.index("{", match.start())
    depth, end = 1, brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[match.start():end]


PREFIX = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "openmx_precision.h"
#include "openmx_core_native_resources.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); exit(2); } } while (0)
typedef int cudaError_t;
typedef int cusolverStatus_t;
typedef int cudaDataType;
typedef int cudaStream_t;
typedef int cusolverDnHandle_t;
typedef int cusolverMathMode_t;
typedef struct { double x,y; } cuDoubleComplex;
enum { cudaSuccess=0, cudaDevAttrMemoryPoolsSupported=99, cudaErrorMemoryAllocation=2,
       CUSOLVER_STATUS_ALLOC_FAILED=2, CUSOLVER_STATUS_SUCCESS=0, CUSOLVER_STATUS_INVALID_VALUE=3,
       CUSOLVER_STATUS_INTERNAL_ERROR=7, CUSOLVER_STATUS_EXECUTION_FAILED=8,
       CUDA_R_64F=10, CUDA_C_64F=11, cudaMemcpyHostToDevice=12,
       cudaMemcpyDeviceToHost=13, cudaMemcpyDeviceToDevice=14,
       CUSOLVER_DEFAULT_MATH=15, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH=16 };
#define CUSOLVER_VERSION 12304
#define OPENMX_STDOUT_LEVEL(level) 1
'''

RETRY_PREFIX = PREFIX + r'''
typedef cusolverStatus_t (*openmx_solver_once_fn)(void *);
static int mode, malloc_fail, getstream_fail, sync_fail, sync_calls, copy_fail,
           native_mode_fail, restore_mode_fail, copy_calls, allocations,
           forced, solve_calls, emulated_info, native_info, native_fail,
           query_fail, matrix_reports, checks;
static void *pending_dst;
static const void *pending_src;
static size_t pending_bytes;
static int cusolverDnGetMathMode(int h,int *m) { *m=mode; return 0; }
static int cusolverDnGetStream(int h,int *s) { *s=23; return getstream_fail ? 7 : 0; }
static int cusolverDnSetMathMode(int h,int m) {
    if (m==CUSOLVER_DEFAULT_MATH && native_mode_fail) return 7;
    if (m==CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH && restore_mode_fail) return 7;
    mode=m; return 0;
}
static int cudaMalloc(void **p,size_t n) {
    if (malloc_fail) { *p=NULL; return 2; }
    *p=malloc(n); CHECK(*p); allocations++; return 0;
}
static int cudaFree(void *p) { free(p); allocations--; return 0; }
#define OpenMXGpuMalloc cudaMalloc
static void openmx_gpu_consume_oom(void) {}
static int cudaStreamSynchronize(int s) {
    if (pending_dst) { memcpy(pending_dst,pending_src,pending_bytes); pending_dst=NULL; }
    sync_calls++; return sync_calls==sync_fail ? 1 : 0;
}
static int cudaMemcpy(void *d,const void *s,size_t n,int kind) {
    copy_calls++; if (copy_calls==copy_fail) return 1;
    memcpy(d,s,n); return 0;
}
static int cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,int stream) {
    copy_calls++; if (copy_calls==copy_fail) return 1;
    if (kind==cudaMemcpyHostToDevice) {
        CHECK(!pending_dst); pending_dst=d; pending_src=s; pending_bytes=n;
    } else memcpy(d,s,n);
    return 0;
}
static int pools;
static int cudaGetDevice(int *dev) { *dev=0; return 0; }
static int cudaDeviceGetAttribute(int *value,int which,int device) {
    CHECK(which==cudaDevAttrMemoryPoolsSupported); *value=pools; return 0;
}
static int cudaMallocAsync(void **p,size_t n,int stream) { CHECK(stream==23); return cudaMalloc(p,n); }
static int cudaFreeAsync(void *p,int stream) { CHECK(stream==23); return cudaFree(p); }
static int cudaMemcpy2D(void *d,size_t dp,const void *s,size_t sp,size_t width,size_t n,int kind) {
    CHECK(dp==width && sp==width);return cudaMemcpy(d,s,n*width,kind);
}
static int cudaMemcpy2DAsync(void *d,size_t dp,const void *s,size_t sp,size_t width,size_t n,int kind,int stream) {
    CHECK(dp==width && sp==width);return cudaMemcpyAsync(d,s,n*width,kind,stream);
}
static int openmx_solver_retry_test(void) { return forced; }
static void openmx_solver_report_matrix(const void *p,int host,int type,int64_t lda,int64_t n,int info) {
    matrix_reports++;
}
typedef struct { double *a; int *info; size_t *db,*hb; int width; } TestContext;
static int solve(void *v) {
    TestContext *c=v; solve_calls++;
    if (pending_dst) { /* a CUDA launch is ordered after its stream's restore */
        memcpy(pending_dst,pending_src,pending_bytes); pending_dst=NULL;
    }
    for (int i=0;i<4*c->width;i++) CHECK(c->a[i]==i+0.25);
    for (int i=0;i<4*c->width;i++) c->a[i]=-123.0;
    *c->info=mode==CUSOLVER_DEFAULT_MATH ? native_info : emulated_info;
    return mode==CUSOLVER_DEFAULT_MATH && native_fail ? 7 : 0;
}
static int query(void *v) {
    TestContext *c=v; CHECK(mode==CUSOLVER_DEFAULT_MATH);
    *c->db=128; *c->hb=64; return query_fail ? 7 : 0;
}
static void reset(void) {
    CHECK(!allocations && !pending_dst);
    mode=CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH;
    malloc_fail=getstream_fail=sync_fail=sync_calls=copy_fail=copy_calls=0;
    native_mode_fail=restore_mode_fail=forced=solve_calls=emulated_info=native_info=native_fail=0;
    query_fail=matrix_reports=0;
}
'''

RETRY_HARNESS = r'''
static void one(int width,int host,int fault) {
    double a[8]; int info=-99, expect=0, expected_calls=1;
    TestContext c={a,&info,NULL,NULL,width};
    reset(); malloc_fail=host;
    for (int i=0;i<4*width;i++) a[i]=i+0.25;
    switch(fault) {
    case 0: break;
    case 1: emulated_info=122; expected_calls=2; break;
    case 2: emulated_info=-7; break; /* invalid arguments are not nonconvergence */
    case 3: forced=1; expected_calls=2; break;
    case 4: getstream_fail=1; expect=7; expected_calls=0; break;
    case 5: copy_fail=host?2:2; expect=8; break; /* INFO download */
    case 6: sync_fail=host?2:1; expect=8; break;
    case 7: emulated_info=122; copy_fail=3; expect=8; break; /* restore */
    case 8: emulated_info=122; native_mode_fail=1; expect=7; break;
    case 9: emulated_info=122; restore_mode_fail=1; expect=7; expected_calls=2; break;
    case 10: emulated_info=122; native_fail=1; expect=7; expected_calls=2; break;
    case 11: emulated_info=122; native_info=9; expected_calls=2; break;
    case 12: emulated_info=122; copy_fail=4; expect=8; expected_calls=2; break;
    case 13: copy_fail=1; expect=8; expected_calls=0; break;
    case 14: forced=1; emulated_info=-3; break;
    }
    CHECK(openmx_solver_retry(1,width==2?CUDA_C_64F:CUDA_R_64F,a,2,2,&info,solve,&c)==expect);
    CHECK(solve_calls==expected_calls && !allocations && !pending_dst);
    if (!restore_mode_fail) CHECK(mode==CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH);
    if (fault==11) CHECK(matrix_reports==1);
    if (fault==2 || fault==14) CHECK(info<0);
    checks++;
}
int main(void) {
    for (pools=0;pools<=1;pools++)
    for (int w=1;w<=2;w++) for (int h=0;h<=1;h++) for(int f=0;f<=14;f++) one(w,h,f);
    for (int f=0;f<4;f++) {
        size_t db=64,hb=128;
        TestContext c={NULL,NULL,&db,&hb,1};
        reset(); native_mode_fail=f==1; restore_mode_fail=f==2; query_fail=f==3;
        CHECK(openmx_solver_both_modes(1,CUDA_R_64F,query,&c,&db,&hb)==(f?7:0));
        if (!f) CHECK(db==128 && hb==128);
        if (f==3) CHECK(db==64 && hb==128);
        if (f!=2) CHECK(mode==CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH);
        checks++;
    }
    reset();
    CHECK(openmx_solver_retry(1,CUDA_R_64F,NULL,INT64_MAX,INT64_MAX,&emulated_info,solve,NULL)==3);
    CHECK(!solve_calls); checks++;
    printf("PASS cuSOLVER retry: %d fault/control checks\n",checks);
    return 0;
}
'''

REFINE_PREFIX = PREFIX + r'''
#include "openmx_scf_accuracy_gpu.h"
#include "openmx_eigen_refine_math.h"
static double MPI_Wtime(void) { return 0; }
static int postcheck_count, postcheck_fail;
int openmx_gpu_scf_moments(const double *g,const double *b,const double *lam,int width,
    int n,int m,double *w,double *levels,const OpenMXScfTrial *trial,double *v,void *queue) {
    /* Inspect the actual post-update products, not just the policy. */
    CHECK(n==m && g[0]==1 && b[0]==lam[0] && (width==1 || width==2));
    for(int i=0;i<OPENMX_OA_MOMENTS;++i) v[i]=0;
    if(++postcheck_count<=postcheck_fail) v[OPENMX_OA_P2]=0.25;
    return 0;
}
typedef struct {
    double *b1,*b2,*b3,*lam,*occ; void *own; int products_ready,basis_valid,basis_n;
    double delta_cold,anorm;
    int cplx,capacity;
    OpenMXNativeResources *resources;
} EigenRefineState;
typedef struct {
    int unused; void *(*host_malloc)(size_t,size_t,const char *);
    int (*try_malloc)(void **,size_t);
    OpenMXNativeResources *resources;
    void *allocation_context;
    int (*try_malloc_owned)(void *,void **,size_t);
    void *(*host_malloc_owned)(void *,size_t,size_t,const char *);
} EigenRefineDevice;
typedef struct {
    int cplx,n,maxn,iterations,transient,warm,defaulted;
    void *a,*x,*fp32; double *w; size_t region;
    double (*occupation)(double,int,void *); void *occupation_ctx;
    OpenMXScfTrial *trial;
    int trace_prepare;
} EigenRefineProblem;
typedef struct {
    int persistent,columns,rr_clusters,rr_largest; double max_r,max_s,delta,chain;
    int fp32_solved,products,corrections;
    double prior_wait_s,transfer_s,submit_s,product_wait_s;
} EigenRefineReport;
enum { CUBLAS_OP_N,CUBLAS_OP_C };
static int gemm_calls, fault_call, fault_component, rr_fault, checks, synchronize_calls;
static double fault_value;
static void refine_check(int s,const char *what) { CHECK(!s); }
static void refine_check_blas(int s,const char *what) { CHECK(!s); }
static int cudaFree(void *p) { free(p); return 0; }
static int cudaMemcpy(void *d,const void *s,size_t n,int k) { memcpy(d,s,n); return 0; }
static int cudaDeviceSynchronize(void) { synchronize_calls++; return 0; }
static void refine_products_wait(const EigenRefineDevice *dev) { (void)dev; synchronize_calls++; }
static int native_after;
static long long openmx_gemmul8NativeCalls(int c) { return native_after && gemm_calls>=native_after; }
static int refine_blocks_ensure(EigenRefineState *s,EigenRefineDevice *d,const EigenRefineProblem *p,EigenRefineReport *r) {
    CHECK(0); return 0;
}
void openmx_eigen_refine_state_release(EigenRefineState *s);
static int refine_fp32_solve(EigenRefineDevice *d,int c,int n,double *a,float *af,float *wf) {
    CHECK(0); return 0;
}
static OpenMXNativeResources *resources;
#ifdef TEST_NATIVE_RESOURCES
static int release_device(void *p,int device) { return cudaFree(p); }
static int OpenMX_Resource_GpuFree(OpenMXNativeResources *owner,void *p) {
    int status;
    return openmx_core_native_release(owner,1,p,&status)?status:cudaFree(p);
}
#else
#define openmx_core_native_free(owner,pointer) free(pointer)
#define OpenMX_Resource_GpuFree(owner,pointer) cudaFree(pointer)
#endif
static void *hmalloc(size_t n,size_t w,const char *label) {
#ifdef TEST_NATIVE_RESOURCES
    void *p=openmx_core_native_malloc(resources,n,w,0);
#else
    void *p=malloc(n*w);
#endif
    CHECK(p); return p;
}
static int refine_gemm(const EigenRefineDevice *dev,int cplx,int ta,int tb,int m,int n,int k,
    const void *av,int lda,const void *bv,int ldb,double beta,void *cv,int ldc) {
    const double *a=av,*b=bv; double *c=cv; int w=cplx?2:1;
    for(int j=0;j<n;j++) for(int i=0;i<m;i++) {
        double re=0,im=0;
        for(int q=0;q<k;q++) {
            size_t ia=w*(ta==CUBLAS_OP_N ? i+(size_t)q*lda : q+(size_t)i*lda);
            size_t ib=w*(tb==CUBLAS_OP_N ? q+(size_t)j*ldb : j+(size_t)q*ldb);
            double ar=a[ia],ai=cplx?a[ia+1]*(ta==CUBLAS_OP_N?1:-1):0;
            double br=b[ib],bi=cplx?b[ib+1]*(tb==CUBLAS_OP_N?1:-1):0;
            re+=ar*br-ai*bi; im+=ar*bi+ai*br;
        }
        size_t ix=w*(i+(size_t)j*ldc);
        c[ix]=re+(beta?beta*c[ix]:0); if(cplx)c[ix+1]=im+(beta?beta*c[ix+1]:0);
    }
    if (++gemm_calls==fault_call) c[fault_component]=fault_value;
    return 0;
}
static int native_gemm(const EigenRefineDevice *d,int c,int ta,int tb,int m,int n,int k,
    const void *a,int lda,const void *b,int ldb,void *out,int ldc) {
    return refine_gemm(d,c,ta,tb,m,n,k,a,lda,b,ldb,0,out,ldc);
}
static int refine_rayleigh_ritz(EigenRefineDevice *d,int c,const void *a,double *x,int n,int m,
    double *z,double *small,double *wd,double *w) {
    CHECK(rr_fault); x[0]=NAN; return 1;
}
static double occupation(double e,int i,void *ctx) { return i==1?1.0:0.0; }
'''

REFINE_HARNESS = r'''
#include "eigen_refine_partial.h"

static void prepare_disabled(int cplx,int warm) {
    double a[32],saved[32],x[32],e0[4];
    EigenRefineState st={0}; EigenRefineDevice dev={0};
    EigenRefineReport rep,zero;
    EigenRefineProblem pb={0};
    for(int i=0;i<32;i++) a[i]=saved[i]=i+0.25,x[i]=-888;
    for(int i=0;i<4;i++) e0[i]=-999;
    memset(&rep,1,sizeof(rep)); memset(&zero,0,sizeof(zero)); st.basis_valid=1;
    /* The caller need not allocate any FP32 workspace when FP32 is off. */
    pb.cplx=cplx; pb.n=4; pb.maxn=4; pb.a=a; pb.x=x; pb.fp32=NULL; pb.warm=warm;
    gemm_calls=synchronize_calls=0;
    openmx_set_fp32_enabled(0);
    CHECK(openmx_eigen_refine_prepare(&st,&dev,&pb,e0,&rep)==0);
    CHECK(!st.basis_valid && !memcmp(&rep,&zero,sizeof(rep)));
    CHECK(!memcmp(a,saved,sizeof(a)) && !gemm_calls && !synchronize_calls);
    for(int i=0;i<32;i++) CHECK(x[i]==-888);
    for(int i=0;i<4;i++) CHECK(e0[i]==-999);
    openmx_set_fp32_enabled(1);
    checks++;
}

static void one(int cplx,int fault) {
    int n=4,width=cplx?2:1;
    double a[32]={0},saved[32],x[32]={0},lam[4]={1,2,3,4},occ[4],f[4]={1,0,0,0},out[4];
    EigenRefineState st={0}; EigenRefineReport rep={0};
    st.anorm=4.0;
    EigenRefineDevice dev={.host_malloc=hmalloc,.resources=resources};
    EigenRefineProblem pb={cplx,n,n,2,0,0,0,a,x,NULL,out,0,occupation,NULL,NULL};
    gemm_calls=0; fault_call=0; rr_fault=0; fault_component=0; fault_value=NAN;
    for(int i=0;i<n;i++) { a[width*(i+i*n)]=lam[i]; x[width*(i+i*n)]=1; out[i]=-999; }
    if(fault==1) { fault_call=2; fault_component=width; }
    if(fault==2) { fault_call=3; fault_component=cplx?1:0; fault_value=INFINITY; }
    if(fault==3) { fault_call=8; fault_component=cplx?1:0; }
    if(fault==4) f[2]=NAN;
    if(fault==5) { fault_call=3; fault_value=0; }
    if(fault==6) { fault_call=8; fault_value=INFINITY; }
    native_after=fault==8 ? 8 : 0;
    pb.defaulted=(fault==8);
    OpenMXScfTrial trial={0};
    if(fault>=9) {
        pb.trial=&trial; pb.iterations=1;
        trial.enforce=1; trial.requested=1; trial.tolerance=1e-5; trial.scale=1;
        postcheck_count=0; postcheck_fail=fault-9;
    }
    if(fault==7) {
        a[width*5]=lam[1]=1; x[0]=1.00000001; rr_fault=1;
    }
    memcpy(saved,a,sizeof(a)); st.lam=lam; st.occ=occ; st.basis_valid=1;
    st.own=calloc(64,sizeof(double)); CHECK(st.own); st.b1=st.own; st.b2=st.b1+32;
#ifdef TEST_NATIVE_RESOURCES
    char error[256]; st.resources=resources;
    CHECK(openmx_core_native_adopt(resources,1,st.own,3,release_device,NULL,error,sizeof(error)));
#endif
    int ok=openmx_eigen_refine_finish(&st,&dev,&pb,f,&rep);
    CHECK(!st.own && !st.b1 && !st.b2);
    if(fault>=9) {
        CHECK(trial.checked && trial.completed==(fault==9?1:2) && postcheck_count==trial.completed);
        CHECK(trial.retry==(fault>=10) && trial.rejected==(fault==11));
        CHECK(gemm_calls==(fault==9?7:11));  /* failed check's products reused */
        CHECK(ok==(fault!=11) && st.basis_valid==ok && !rep.persistent);
        if(!ok) CHECK(!memcmp(a,saved,sizeof(a)));
    } else if(fault) {
        CHECK(!ok);
        CHECK(!st.basis_valid && rep.persistent==(fault==8?2:1));
        CHECK(!memcmp(a,saved,sizeof(a)));
        for(int i=0;i<n;i++) CHECK(out[i]==-999);
    } else {
        CHECK(ok && st.basis_valid);
        for(int i=0;i<n;i++) CHECK(fabs(out[i]-(i+1))<1e-14);
    }
#ifdef TEST_NATIVE_RESOURCES
    CHECK(!openmx_core_native_resource_count(resources));
#endif
    checks++;
}
int main(void) {
#ifdef TEST_NATIVE_RESOURCES
    char error[256];
    OpenMXCoreContext *core=openmx_core_create_host(error,sizeof(error)); CHECK(core);
    CHECK(openmx_core_native_resources(core,"refinement",NULL,&resources,error,sizeof(error)));
    // Exercise the production state cleanup repeatedly with the real owner.
    // Reusing addresses must never leave stale entries or cause double release.
    for(int iteration=0;iteration<1000;iteration++) {
        EigenRefineState st={0}; st.resources=resources;
        st.own=malloc(64);st.lam=malloc(32);st.occ=malloc(32);
        CHECK(st.own && st.lam && st.occ);
        CHECK(openmx_core_native_adopt(resources,1,st.own,2,release_device,NULL,error,sizeof(error)));
        CHECK(openmx_core_native_adopt(resources,1,st.lam,2,release_device,NULL,error,sizeof(error)));
        CHECK(openmx_core_native_adopt(resources,1,st.occ,2,release_device,NULL,error,sizeof(error)));
        openmx_eigen_refine_state_release(&st);openmx_eigen_refine_state_release(&st);
        CHECK(!st.resources && !openmx_core_native_resource_count(resources));
    }
#endif
    for(int c=0;c<=1;c++) for(int w=0;w<=1;w++) prepare_disabled(c,w);
    for(int c=0;c<=1;c++) for(int w=0;w<=1;w++) for(int rotate=0;rotate<=1;rotate++) {
        partial(c,1,w,rotate);
        partial(c,3,w,rotate);
        partial(c,6,w,rotate);
    }
    for(int c=0;c<=1;c++) for(int t=0;t<=1;t++) split_occupied(c,t);
    for(int c=0;c<=1;c++) for(int f=0;f<=11;f++) one(c,f);
#ifdef TEST_NATIVE_RESOURCES
    CHECK(!openmx_core_native_resource_count(resources));
    openmx_core_destroy(core);
    printf("PASS refinement ownership: 1000 state lifecycles and callback scratch released\n");
#endif
    printf("PASS refinement: %d real/complex success and fallback-preservation checks\n",checks);
    return 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--core-library", type=Path, default=os.environ.get("OPENMX_CORE_LIBRARY"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    retry = (root / "source/openmx_cusolver_compat.c").read_text()
    refine = (root / "source/eigen_refine_gpu.c").read_text()
    from run_cluster_col_state_cpu import function as allocation_function
    allocation = "\n".join(allocation_function((root / "source/eigen_refine_gpu.h").read_text(), n)
        for n in ("openmx_eigen_refine_malloc", "openmx_eigen_refine_host_malloc"))
    bodies = {
        "retry": RETRY_PREFIX + "\n".join(function(retry, name) for name in
             ("openmx_solver_emulated", "openmx_solver_retry", "openmx_solver_both_modes")) + RETRY_HARNESS,
        "refine": REFINE_PREFIX + allocation + "\n".join(function(refine, name) for name in
             ("refine_blocks_release", "openmx_eigen_refine_state_release", "refine_maxima", "refine_nonfinite", "refine_result_finite",
              "openmx_eigen_refine_prepare", "refine_project", "openmx_eigen_refine_finish")) + REFINE_HARNESS,
    }
    if args.core_library:
        hip = (root / "source/backends/hip/src/eigen_refine_gpu.cu").read_text()
        hip = hip.replace('extern "C" ', "")
        lifecycle = REFINE_HARNESS.split("int main(void) {\n#ifdef TEST_NATIVE_RESOURCES\n", 1)[1]
        lifecycle = lifecycle.split("#endif\n    for(int c=", 1)[0]
        bodies["hip-lifetime"] = (REFINE_PREFIX + "\n".join(function(hip, name) for name in
            ("refine_blocks_release", "openmx_eigen_refine_state_release")) +
            "\nint main(void) {\n" + lifecycle +
            '\nopenmx_core_destroy(core); puts("PASS HIP refinement ownership: 1000 state lifecycles"); return 0; }\n')
    if args.core_library:
        band = native_source(root / "source/Band_DFT_NonCol.c")
        end = band.index("} BandNonColRefineState;") + len("} BandNonColRefineState;")
        state_type = band[band.rfind("typedef struct", 0, end):end]
        boundary_prefix = r'''
typedef cuDoubleComplex dcomplex;
typedef struct {
    OpenMXNativeResources *resources;
    int mgpu_host_dense;
    EigenRefineState refine_state;
    EigenRefineDevice refine_dev;
    dcomplex *refine_x;
    double *refine_e0;
    int refine_x_n,refine_e0_n;
    struct { double *occ,*eig_occ; } dm_occ_workspace;
    BandNonColRefineState refine;
} BandNonColState;
static BandNonColState fixture;
static int boundary_releases;
#define wait_cudafunc(status) refine_check(status,"cache cleanup")
static void BandNonCol_KRefReset(BandNonColState *state) {}
void openmx_eigen_refine_device_release(EigenRefineDevice *dev) { boundary_releases++; }
static void BandNonCol_KOverlapReset(BandNonColState *state) {}
static void BandNonCol_ConstructCache_Reset(BandNonColState *state) {}
static void BandNonCol_DMEntryCache_Reset(BandNonColState *state) {}
static void BandNonCol_RootDenseWorkspace_Reset(BandNonColState *state) {}
static void BandNonCol_GpuSolver_Destroy(BandNonColState *state) {
    CHECK(!state->refine_state.lam && !state->refine_state.occ);
    CHECK(!state->refine_state.resources && !state->refine_x && !state->refine_e0);
}
static void BandNonCol_DMGpu_Destroy(BandNonColState *state) {}
'''
        boundary_harness = r'''
static void *device_buffer(void) {
    void *p=calloc(8,sizeof(double));char error[256]; CHECK(p);
    CHECK(openmx_core_native_adopt(resources,1,p,3,release_device,NULL,error,sizeof(error)));
    return p;
}
int main(void) {
    char error[256];OpenMXCoreContext *core=openmx_core_create_host(error,sizeof(error)); CHECK(core);
    CHECK(openmx_core_native_resources(core,"band-boundary",NULL,&resources,error,sizeof(error)));
    fixture.resources=resources;
    for(int iteration=0;iteration<100;iteration++) {
        fixture.refine_state.resources=resources;
        fixture.refine_state.lam=device_buffer();fixture.refine_state.occ=device_buffer();
        fixture.refine_state.own=device_buffer();fixture.refine_state.capacity=8;
        fixture.refine_x=device_buffer();fixture.refine_x_n=8;
        fixture.refine_e0=hmalloc(8,sizeof(double),"estimates");fixture.refine_e0_n=8;
        fixture.dm_occ_workspace.occ=hmalloc(8,sizeof(double),"occupation");
        fixture.dm_occ_workspace.eig_occ=hmalloc(8,sizeof(double),"weighted occupation");
        fixture.refine.iterations=8;fixture.refine.force_fp64=1;fixture.refine.kdense=1;
        BandNonCol_ReleaseCaches(&fixture);BandNonCol_ReleaseCaches(&fixture);
        CHECK(!openmx_core_native_resource_count(resources));
        CHECK(!fixture.refine_x_n && !fixture.refine_e0_n);
        CHECK(fixture.refine.iterations==-1 && !fixture.refine.force_fp64 && !fixture.refine.kdense);
        CHECK(boundary_releases==2*(iteration+1));
    }
    openmx_core_destroy(core);puts("PASS native band boundary: 100 cases, policy/aliases reset before solver teardown");
    return 0;
}
'''
        bodies["band-boundary"] = (REFINE_PREFIX + state_type +
            boundary_prefix +
            "\n".join(function(refine, name) for name in
                ("refine_blocks_release", "openmx_eigen_refine_state_release")) +
            "\n".join(function(band, name) for name in
                ("BandNonCol_RefineDropBasis", "BandNonCol_RefineRelease", "BandNonCol_ReleaseCaches")) +
            boundary_harness)
    cc = shlex.split(os.environ.get("CC", "cc"))
    flags = shlex.split(os.environ.get("CFLAGS", "-O2"))
    if args.sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie"]
    # External refinement overrides can change the dimensions of the test panels.
    test_env = {k: v for k, v in os.environ.items() if not k.startswith("OPENMX_EIGEN_REFINE")}
    with tempfile.TemporaryDirectory(prefix="openmx-refine-faults-") as tmp:
        for name, body in bodies.items():
            source = Path(tmp) / f"{name}.c"
            exe = Path(tmp) / name
            source.write_text(body)
            linkage=[]
            if name!="retry" and args.core_library:
                library=Path(args.core_library).resolve(strict=True)
                linkage=["-DTEST_NATIVE_RESOURCES",str(library),"-Wl,-rpath,"+str(library.parent)]
            subprocess.run(cc + flags + ["-std=c11", "-D_POSIX_C_SOURCE=200809L", "-Wall", "-Wextra", "-Wno-unused-parameter",
                "-Wno-unknown-pragmas", "-I" + str(root / "source"), "-I" + str(root / "tests"), str(source),
                str(root / "source/openmx_precision.c"), str(root / "source/openmx_env.c"), "-include", str(root / "source/openmx_env.h"), *linkage, "-lm", "-o", str(exe)], check=True)
            for products in (7, 5) if name == "refine" else (7,):
                subprocess.run([str(exe)], check=True, preexec_fn=bounded_stack,
                               env=dict(test_env, OPENMX_EIGEN_REFINE_PRODUCTS=str(products)))


if __name__ == "__main__":
    main()
