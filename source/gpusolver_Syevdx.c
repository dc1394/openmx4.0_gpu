/* OpenMX symmetric and Hermitian eigensolver adapter.
 *
 * CUDA API reference: NVIDIA/CUDALibrarySamples, cuSOLVER/Xsyevd and Xsyevdx
 * https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuSOLVER
 * Samples copyright (c) 2020 NVIDIA CORPORATION & AFFILIATES.
 * Licensed under the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt).
 * OpenMX uses its own rank selection, buffer ownership and backend policies.
 */
#include "openmx_gpu_runtime.h"
#include "openmx_common.h"
#include "openmx_env.h"
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#if OPENMX_GPU_HIP
#include "openmx_stdout_level.h"
#else
#include <openacc.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* One per calling thread. Device allocations belong to device, even if
   another rank-local operation has changed the current device since then. */
typedef struct {
    OpenMXSolverHandle handle;
    OpenMXGpuStream stream;
    int device;
    int *info;
    void *a, *work, *host;
    double *w;
    size_t a_bytes, work_bytes, host_bytes, w_bytes;
    int query_n, query_maxn, query_kind;
#if OPENMX_GPU_HIP
    int query_lwork, retry_announced;
#else
    size_t device_required, host_required;
#endif
} GpusolverContext;

static _Thread_local GpusolverContext solver_ctx;

static int solver_error(const char *operation, int status)
{
#if OPENMX_GPU_HIP
    openmx_gpu_consume_oom();
#endif
    fprintf(stderr, "OpenMX GPU eigensolver: %s failed (status=%d).\n", operation, status);
    fflush(stderr);
    return -1000 - status;
}

#define SOLVER_CHECK(call) do { \
    const int code_ = (int)(call); \
    if (code_) return solver_error(#call, code_); \
} while (0)

static void solver_clear_buffers(GpusolverContext *c)
{
    if (c->a) (void)OpenMXGpuFree(c->a);
    if (c->w) (void)OpenMXGpuFree(c->w);
    if (c->work) (void)OpenMXGpuFree(c->work);
    free(c->host);
    c->host = c->work = c->a = NULL;
    c->w = NULL;
    c->a_bytes = c->work_bytes = c->host_bytes = c->w_bytes = 0;
    c->query_n = 0; /* invalidate both workspace queries */
}

static void solver_close(GpusolverContext *c)
{
    if (c->stream) (void)OpenMXGpuStreamSynchronize(c->stream);
    solver_clear_buffers(c);
    if (c->info) (void)OpenMXGpuFree(c->info);
    if (c->handle) (void)OpenMXSolverDestroy(c->handle);
    if (c->stream) (void)OpenMXGpuStreamDestroy(c->stream);
    *c = (GpusolverContext){0};
}

static int solver_release(GpusolverContext *c)
{
    int current;
    if (!c->handle) return 0;
    SOLVER_CHECK(OpenMXGpuGetDevice(&current));
    const int change = current != c->device;
    if (change) SOLVER_CHECK(OpenMXGpuSetDevice(c->device));
    solver_close(c);
    if (change) SOLVER_CHECK(OpenMXGpuSetDevice(current));
#if OPENMX_GPU_HIP
    openmx_gpu_consume_oom();
#endif
    return 0;
}

void openmx_gpusolver_cache_release(void)
{
    (void)solver_release(&solver_ctx);
}

static int solver_bind(GpusolverContext *c)
{
    int device;
    SOLVER_CHECK(OpenMXGpuGetDevice(&device));
    if (c->handle && c->device == device) return 0;
    int status = solver_release(c);
    if (status) return status;

    c->device = device;
    status = (int)OpenMXSolverCreate(&c->handle);
    if (!status) status = (int)OpenMXGpuStreamCreateWithFlags(&c->stream, OPENMX_GPU_STREAM_NONBLOCKING);
    if (!status) status = (int)OpenMXSolverSetStream(c->handle, c->stream);
    /* HIP also reports non-finite input or output in the second word. */
    if (!status) status = (int)OpenMXGpuMalloc((void **)&c->info, (1 + OPENMX_GPU_HIP) * sizeof(int));
    if (status) {
        solver_close(c);
        return solver_error("context initialization", status);
    }
    return 0;
}

static int solver_reserve(void **buffer, size_t *capacity, size_t bytes)
{
    if (*capacity >= bytes) return 0;
    if (*buffer) SOLVER_CHECK(OpenMXGpuFree(*buffer));
    *buffer = NULL;
    *capacity = 0;
    SOLVER_CHECK(OpenMXGpuMalloc(buffer, bytes));
    *capacity = bytes;
    return 0;
}

#if OPENMX_GPU_HIP
#include "openmx_syevdx_hip.h"
#else
#include "openmx_syevdx_cuda.h"
#endif

/* Compute the first wanted eigenpairs. Staged operations only write those
   columns back. CUDA OpenACC uses the caller's matrix in place. On HIP the
   original must survive for a possible MAGMA retry, even on the device. */
static int solve_request(GpusolverContext *c, void *a, double *w, int n, int wanted,
                         int cplx, int mapped, size_t width)
{
    const size_t matrix_bytes = width * (size_t)n * n;
    const size_t vector_bytes = width * (size_t)n * wanted;
    int result = solver_reserve((void **)&c->w, &c->w_bytes, sizeof(double) * (size_t)n);
    if (result) return result;
#if OPENMX_GPU_HIP
    if (mapped) {
        a = solver_device_view(a);
        w = solver_device_view(w);
    }
#else
    if (mapped) return solve_cuda(c, a, w, NULL, n, wanted, cplx, vector_bytes);
#endif
    result = solver_reserve(&c->a, &c->a_bytes, matrix_bytes);
    if (result) return result;
#if OPENMX_GPU_HIP
    SOLVER_CHECK(hipMemcpyAsync(c->a, a, matrix_bytes, hipMemcpyDefault, c->stream));
    result = solve_staged(c, a, n, wanted, cplx);
    if (result) return result;
    SOLVER_CHECK(hipMemcpyAsync(w, c->w, sizeof(double) * (size_t)wanted, hipMemcpyDefault, c->stream));
    SOLVER_CHECK(hipMemcpyAsync(a, c->a, vector_bytes, hipMemcpyDefault, c->stream));
    SOLVER_CHECK(hipStreamSynchronize(c->stream));
    return 0;
#else
    SOLVER_CHECK(cudaMemcpyAsync(c->a, a, matrix_bytes, cudaMemcpyHostToDevice, c->stream));
    return solve_cuda(c, c->a, w, a, n, wanted, cplx, vector_bytes);
#endif
}

static int solver_solve(void *a, double *w, int n, int wanted, int cplx, int mapped)
{
    GpusolverContext *c = &solver_ctx;
    const size_t width = cplx ? sizeof(OpenMXGpuComplex) : sizeof(double);
    if (n < 0 || wanted < 0 || wanted > n) return -1;
    if (!wanted) return 0;
    if (!a || !w || (size_t)n > SIZE_MAX / width / (size_t)n) return -1;
    int result = solver_bind(c);
    if (result) return result;
    result = solve_request(c, a, w, n, wanted, cplx, mapped, width);
    /* A serial end-of-calculation hook cannot drain a worker's cache. */
    if (result
#ifdef _OPENMP
        || omp_in_parallel()
#endif
    ) {
        (void)solver_release(c);
#if OPENMX_GPU_CUDA
        openmx_cusolver_policy_release();
#endif
        return result;
    }
#if OPENMX_GPU_HIP
    const size_t limit = openmx_gpusolver_cache_limit();
#else
    const size_t limit = openmx_env_mib_bytes_at(OPENMX_ENV_CUSOLVER_CACHE_MB, 64);
#endif
    if (c->a_bytes + c->w_bytes + c->work_bytes + c->host_bytes > limit) solver_clear_buffers(c);
    return 0;
}

int gpusolver_Syevdx(double *a, double *w, int n, int wanted)
{
    return solver_solve(a, w, n, wanted, 0, 0);
}

int gpusolver_Syevdx_Complex(dcomplex *a, double *w, int n, int wanted)
{
    return solver_solve(a, w, n, wanted, 1, 0);
}

#if OPENMX_GPU_HIP
int gpusolver_Syevdx_openmp(double *a, double *w, int n, int wanted)
{
    return solver_solve(a, w, n, wanted, 0, 1);
}

int gpusolver_Syevdx_Complex_openmp(dcomplex *a, double *w, int n, int wanted)
{
    return solver_solve(a, w, n, wanted, 1, 1);
}
#else
int gpusolver_Syevdx_openacc(double *a, double *w, int n, int wanted)
{
    if (n < 0 || wanted < 0 || wanted > n) return -1;
    if (!wanted) return 0;
    if (!a || !w) return -1;
    int result;
    acc_wait_all();
#pragma acc data present(a[0:(size_t)n*n], w[0:wanted])
#pragma acc host_data use_device(a, w)
    {
        result = solver_solve(a, w, n, wanted, 0, 1);
    }
    return result;
}

int gpusolver_Syevdx_Complex_openacc(dcomplex *a, double *w, int n, int wanted)
{
    if (n < 0 || wanted < 0 || wanted > n) return -1;
    if (!wanted) return 0;
    if (!a || !w) return -1;
    int result;
    acc_wait_all();
#pragma acc data present(a[0:(size_t)n*n], w[0:wanted])
#pragma acc host_data use_device(a, w)
    {
        result = solver_solve(a, w, n, wanted, 1, 1);
    }
    return result;
}

int gpusolver_Syevdx_Complex_openacc_cached(dcomplex *a, double *w, int n, int wanted)
{
    return gpusolver_Syevdx_Complex_openacc(a, w, n, wanted);
}
#endif
