/* Refined FP32 eigensolver of the dense GPU paths (see eigen_refine_gpu.h).

   Algorithm (Ogita and Aishima, RefSyEv, with clusters): A is made symmetric
   or Hermitian from its lower triangle, the part the eigensolver reads; all
   n eigenpairs are solved in FP32 (the full solve is what the refinement
   needs as its correction basis), X = the n vectors in FP64 and X1 = the
   maxn wanted ones.  K times

       Y = A X1,  S = X^H Y,  G = X^H X1,  R = I - G,
       lambda_j = s_jj / g_jj for the wanted j (the rest keep their FP32
       eigenvalues),
       E_ij = (s_ij + lambda_j r_ij) / (lambda_j - lambda_i) when
       |lambda_j - lambda_i| > delta and the occupations of i and j differ,
       else E_ij = r_ij / 2 (the pair is only orthonormalized),
       X1 <- X1 + X E,

   delta = 2 (max_{i != j} |s_ij| + spectral radius * max |r_ij|) of the
   first step, kept for every step: recomputed later it only grows (the
   pairs left as clusters keep their residuals), while the estimates of the
   states left as clusters are off by at most the width of their cluster.
   Pairs of equal occupation are left alone because the density matrix needs
   the occupied subspace, not the rotations inside it (rotating them breaks
   the orthonormality of nearly degenerate pairs), and nearly degenerate
   pairs inside it are where one Newton step fails.  Afterwards every
   cluster of consecutive estimates closer than 30 delta whose occupations
   differ gets a Rayleigh-Ritz step (its H and overlap, the small generalized
   problem, the rotation): pairs with a gap of at least 30 delta start with
   mixings of at most max |s_ij| / gap, which two Newton steps take below
   1e-10, those just above delta start near 0.1 and do not.  The products
   go through the GEMMul8 bridge (15 moduli match FP64) with the full
   workspace when the device has room.

   On sidia333_nc_cluster (2n = 5616) the refined density matrix is within
   2e-11 of FP64, the SCF takes the FP64 path; the energy density matrix
   of the refined vectors is off by up to 2e-6 (the vectors inside the
   fully occupied clusters stay FP32 mixtures), which is why the solvers
   solve the step that ends the SCF in FP64.

   When fewer than n columns are refined (the band solvers: maxn of n), the
   unrefined columns are rotated against the refined ones with the same
   formula every step: left alone, their FP32-level components along the
   occupied subspace and the first-order mixing inside the occupied block
   tilt the refined columns' fixed point out of the occupied subspace by
   about 1e-8 (sidia333: an SCF floor of 1e-7, 2-5 more SCF steps, and a
   bias of 2e-10 Ha across warm starts; OPENMX_EIGEN_REFINE_COMPLEMENT).
*/
#include "eigen_refine_gpu.h"
#include "openmx_env.h"
#include "openmx_gpu_error.h"
#include "openmx_native_resources.h"
#include "openmx_precision.h"
#include "openmx_stdout_level.h"

#include <mpi.h>

#include <math.h>
#include <openacc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <limits.h>
#include <cuComplex.h>

/* the GEMMul8 bridge (gemmul8_bridge.cu) */
cublasStatus_t openmx_gemmul8Dgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const double *,
                                   const double *, int, const double *, int, const double *, double *, int);
cublasStatus_t openmx_gemmul8Zgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                   const cuDoubleComplex *, const cuDoubleComplex *, int, const cuDoubleComplex *, int,
                                   const cuDoubleComplex *, cuDoubleComplex *, int);
cublasStatus_t openmx_gemmul8DgemmUnblocked(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                            const double *, const double *, int, const double *, int, const double *,
                                            double *, int);
cublasStatus_t openmx_gemmul8ZgemmUnblocked(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                            const cuDoubleComplex *, const cuDoubleComplex *, int,
                                            const cuDoubleComplex *, int, const cuDoubleComplex *, cuDoubleComplex *,
                                            int);
int       openmx_gemmul8DgemmEnabled(void);
int       openmx_gemmul8ZgemmEnabled(void);
long long openmx_gemmul8NativeCalls(int is_complex);
size_t    openmx_gemmul8ZWorkspaceSize(int m, int n, int k);
size_t    openmx_gemmul8DWorkspaceSize(int m, int n, int k);
size_t    openmx_gemmul8UnblockedWorkspaceSize(int is_complex, int m, int n, int k);
void      openmx_gemmul8TrimWorkspaces(void);
void      openmx_gemmul8ReleaseWorkspaces(void);
extern void acc_clear_freelists(void);

/* LAPACK, with interleaved complex arrays */
void dsygv_(int *itype, char *jobz, char *uplo, int *n, double *a, int *lda, double *b, int *ldb, double *w,
            double *work, int *lwork, int *info);
void zhegv_(int *itype, char *jobz, char *uplo, int *n, double *a, int *lda, double *b, int *ldb, double *w,
            double *work, int *lwork, double *rwork, int *info);

static void refine_check(cudaError_t status, const char *what)
{
    if (status != cudaSuccess) {
        char message[512];
        snprintf(message, sizeof(message), "eigen_refine_gpu: %s: %s", what, cudaGetErrorString(status));
        openmx_gpu_fatal(message, __FILE__, __LINE__);
    }
}

static void refine_check_blas(cublasStatus_t status, const char *what)
{
    if (status != CUBLAS_STATUS_SUCCESS) {
        char message[512];
        snprintf(message, sizeof(message), "eigen_refine_gpu: %s: cuBLAS status %d", what, (int)status);
        openmx_gpu_fatal(message, __FILE__, __LINE__);
    }
}

/* ------------------------------------------------------------------ */

int openmx_eigen_refine_size_ok(int n)
{
    const long minimum = openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE_MIN_N, 0);
    return n >= (minimum < 0 ? 0 : minimum);
}

int openmx_eigen_refine_configure(int cplx, int verbose, int *ratio)
{
    const char *value = openmx_env_at(OPENMX_ENV_EIGEN_REFINE);
    int iterations = 0;

    *ratio = 0;
    if (!openmx_fp32_enabled()) return 0;
    if (value != NULL && value[0] != '\0') {
        const long requested = openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE, 0);

        iterations = (0 < requested && requested <= INT_MAX) ? (int)requested : 0;
        if (verbose) {
            printf("<eigen_refine_gpu> OPENMX_EIGEN_REFINE=%s: refined FP32 eigensolver %s\n", value,
                   iterations ? "on" : "off");
            fflush(stdout);
        }
        return iterations;
    }
    {
        int device = 0, perf_ratio = 0;

        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&perf_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device) == cudaSuccess) {
            if (8 <= perf_ratio && (cplx ? openmx_gemmul8ZgemmEnabled() : openmx_gemmul8DgemmEnabled())) {
                iterations = 2;
                *ratio = perf_ratio;
                if (verbose) {
                    printf("<eigen_refine_gpu> refined FP32 eigensolver on by default (FP32:FP64 throughput ratio %d); "
                           "OPENMX_EIGEN_REFINE=0 turns it off\n", perf_ratio);
                    fflush(stdout);
                }
            }
            else if (8 <= perf_ratio && verbose) {
                printf("<eigen_refine_gpu> the refined FP32 eigensolver is not used: the %s GEMMul8 products are off "
                       "(FP32:FP64 throughput ratio %d)\n", cplx ? "complex" : "real", perf_ratio);
                fflush(stdout);
            }
            else if (0 < perf_ratio && verbose) {
                printf("<eigen_refine_gpu> native FP64 eigensolver on by default "
                       "(FP32:FP64 throughput ratio %d); OPENMX_EIGEN_REFINE overrides this choice\n", perf_ratio);
                fflush(stdout);
            }
        }
    }
    return iterations;
}

double openmx_eigen_refine_until(void)
{
    const double until = openmx_env_double_at(OPENMX_ENV_EIGEN_REFINE_UNTIL, 0.0);

    return 0.0 < until ? until : 0.0;
}

int openmx_eigen_refine_warm_enabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_WARM, 1);
}

int openmx_eigen_refine_warm_band_enabled(void)
{
    return openmx_eigen_refine_warm_enabled() && openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_WARM_BAND, 1);
}

int openmx_eigen_refine_warm_band_period(void)
{
    const long period = openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE_WARM_PERIOD, 0);

    return (0 < period && period <= INT_MAX) ? (int)period : 0;
}

int openmx_eigen_refine_warm_band_step(int scf_iter)
{
    int const period = openmx_eigen_refine_warm_band_period();

    return openmx_eigen_refine_warm_band_enabled() && !(0 < period && scf_iter % period == 0);
}

static void refine_blocks_release(EigenRefineState *st)
{
    if (st->own != NULL) refine_check(OpenMX_Resource_GpuFree(st->resources,st->own), "cudaFree blocks");
    st->own = NULL;
    st->b1 = st->b2 = st->b3 = NULL;
    st->products_ready = 0;
}

/* the number and size of the product blocks */
static void refine_blocks_layout(int cplx, int n, int maxn, int *blocks, size_t *block_bytes)
{
    int const    kc = openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_ALL, 0) ? n : maxn;
    size_t const nk = (size_t)n * (size_t)kc;

    *blocks = (kc < n && openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_COMPLEMENT, 1)) ? 3 : 2;
    *block_bytes = (nk * (cplx ? 2 : 1) * sizeof(double) + 511u) / 512u * 512u;
}

/* the product blocks: the FP32 scratch once the solve is done, else a
   buffer of their own; 0 when there is no room */
static int refine_blocks_ensure(EigenRefineState *st, EigenRefineDevice *dev, const EigenRefineProblem *pb,
                                EigenRefineReport *report)
{
    int    blocks;
    size_t block_bytes;

    refine_blocks_layout(pb->cplx, pb->n, pb->maxn, &blocks, &block_bytes);
    refine_blocks_release(st);
    if ((size_t)blocks * block_bytes <= pb->region) {
        st->b1 = (double *)pb->fp32;
    }
    else {
        if (openmx_eigen_refine_malloc(dev, &st->own, (size_t)blocks * block_bytes) != cudaSuccess) {
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> no room for the %.1f MiB of refinement products; FP64 eigensolver%s\n",
                       (double)blocks * (double)block_bytes / (1024.0 * 1024.0),
                       pb->transient ? "" : " for the rest of the SCF cycle");
                fflush(stdout);
            }
            report->persistent = pb->transient ? 0 : 1;
            return 0;
        }
        st->b1 = (double *)st->own;
    }
    st->b2 = (double *)((unsigned char *)st->b1 + block_bytes);
    st->b3 = (blocks == 3) ? (double *)((unsigned char *)st->b2 + block_bytes) : NULL;
    return 1;
}

void openmx_eigen_refine_abandon(EigenRefineState *st)
{
    refine_blocks_release(st);
}

void openmx_eigen_refine_state_release(EigenRefineState *st)
{
    refine_blocks_release(st);
    if (st->lam != NULL) refine_check(OpenMX_Resource_GpuFree(st->resources,st->lam), "cudaFree lam");
    if (st->occ != NULL) refine_check(OpenMX_Resource_GpuFree(st->resources,st->occ), "cudaFree occ");
    st->lam = st->occ = NULL;
    st->capacity = 0;
    st->basis_valid = 0;
    st->resources = NULL;
}

void openmx_eigen_refine_device_release(EigenRefineDevice *dev)
{
    if (dev->params32 != NULL) (void)cusolverDnDestroyParams(dev->params32);
    dev->params32 = NULL;
    dev->params32_tried = 0;
}

/* ------------------------------------------------------------------ */

/* The products: GEMMul8 with the full workspace when the device has room
   for it, else the blocked product; OPENMX_EIGEN_REFINE_UNBLOCKED=0 and
   dev->blocked take the blocked product always.  C = op(A) op(B) + beta C. */
/* GEMMul8 returns its result to the caller's BLAS stream. Wait for that
   stream before the synchronous OpenACC consumer, not unrelated work. */
static void refine_products_wait(const EigenRefineDevice *dev)
{
    cudaStream_t stream;
    refine_check_blas(cublasGetStream(dev->cublas,&stream),"query product stream");
    refine_check(cudaStreamSynchronize(stream),"wait for products");
}

static cublasStatus_t refine_gemm(const EigenRefineDevice *dev, int cplx, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k, const void *A, int lda, const void *B,
                                  int ldb, double beta, void *C, int ldc)
{
    const int unblocked = !dev->blocked && openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_UNBLOCKED, 1);

    if (cplx) {
        cuDoubleComplex const one = make_cuDoubleComplex(1.0, 0.0), b = make_cuDoubleComplex(beta, 0.0);

        if (unblocked)
            return openmx_gemmul8ZgemmUnblocked(dev->cublas, transa, transb, m, n, k, &one, (const cuDoubleComplex *)A,
                                                lda, (const cuDoubleComplex *)B, ldb, &b, (cuDoubleComplex *)C, ldc);
        return openmx_gemmul8Zgemm(dev->cublas, transa, transb, m, n, k, &one, (const cuDoubleComplex *)A, lda,
                                   (const cuDoubleComplex *)B, ldb, &b, (cuDoubleComplex *)C, ldc);
    }
    else {
        double const one = 1.0;
        cublasOperation_t const ta = (transa == CUBLAS_OP_C) ? CUBLAS_OP_T : transa;
        cublasOperation_t const tb = (transb == CUBLAS_OP_C) ? CUBLAS_OP_T : transb;

        if (unblocked)
            return openmx_gemmul8DgemmUnblocked(dev->cublas, ta, tb, m, n, k, &one, (const double *)A, lda,
                                                (const double *)B, ldb, &beta, (double *)C, ldc);
        return openmx_gemmul8Dgemm(dev->cublas, ta, tb, m, n, k, &one, (const double *)A, lda, (const double *)B, ldb,
                                   &beta, (double *)C, ldc);
    }
}

/* plain cuBLAS FP64, for the small products of the Rayleigh-Ritz step */
static cublasStatus_t native_gemm(const EigenRefineDevice *dev, int cplx, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k, const void *A, int lda, const void *B,
                                  int ldb, void *C, int ldc)
{
    if (cplx) {
        cuDoubleComplex const one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);

        return cublasZgemm(dev->cublas, transa, transb, m, n, k, &one, (const cuDoubleComplex *)A, lda,
                           (const cuDoubleComplex *)B, ldb, &zero, (cuDoubleComplex *)C, ldc);
    }
    else {
        double const one = 1.0, zero = 0.0;
        cublasOperation_t const ta = (transa == CUBLAS_OP_C) ? CUBLAS_OP_T : transa;
        cublasOperation_t const tb = (transb == CUBLAS_OP_C) ? CUBLAS_OP_T : transb;

        return cublasDgemm(dev->cublas, ta, tb, m, n, k, &one, (const double *)A, lda, (const double *)B, ldb, &zero,
                           (double *)C, ldc);
    }
}

/* ------------------------------------------------------------------ */

/* the two-stage algorithm of the FP32 full solve in *params, NULL where
   cuSOLVER does not have it */
static void refine_two_stage_params(cusolverDnParams_t *params)
{
    *params = NULL;
#if CUSOLVER_VERSION >= 12304
    if (cusolverDnCreateParams(params) != CUSOLVER_STATUS_SUCCESS) {
        *params = NULL;
    }
    else if (cusolverDnSetAdvOptions(*params, CUSOLVERDN_SYEVD, CUSOLVER_ALG_2) != CUSOLVER_STATUS_SUCCESS) {
        (void)cusolverDnDestroyParams(*params);
        *params = NULL;
    }
#endif
}

/* the workspaces of the FP32 solve of all n eigenpairs: two-stage with
   params, else one-stage; af and wf may be NULL */
static cusolverStatus_t refine_fp32_buffer_size(cusolverDnHandle_t handle, cusolverDnParams_t params, int cplx, int n,
                                                const float *af, const float *wf, int two_stage, size_t *d_bytes,
                                                size_t *h_bytes)
{
    cusolverEigMode_t const jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t const  uplo = CUBLAS_FILL_MODE_LOWER;
    cudaDataType const      type = cplx ? CUDA_C_32F : CUDA_R_32F;
    float   vl = 0.0f, vu = 0.0f;
    int64_t h_meig = 0;

    if (two_stage) {
#if CUSOLVER_VERSION >= 12304
        return cusolverDnXsyevd_bufferSize(handle, params, jobz, uplo, n, type, af, n, CUDA_R_32F, wf, type, d_bytes,
                                           h_bytes);
#else
        (void)params;
        return CUSOLVER_STATUS_NOT_SUPPORTED;
#endif
    }
    return cusolverDnXsyevdx_bufferSize(handle, NULL, jobz, CUSOLVER_EIG_RANGE_ALL, uplo, n, type, af, n, &vl, &vu, 1L,
                                        (int64_t)n, &h_meig, CUDA_R_32F, wf, type, d_bytes, h_bytes);
}

/* One FP32 solve of all n eigenpairs of a (n x n, device) into af (the
   vectors) and wf (the eigenvalues): the two-stage cusolverDnXsyevd when
   two_stage is set, else the one-stage cusolverDnXsyevdx.  a is left
   untouched (af is converted from it here).  Returns 1 on success;
   otherwise says why, leaves cuSOLVER's info in *info_out and returns 0,
   or -1 when the device has no room for the workspace. */
static int refine_fp32_attempt(EigenRefineDevice *dev, int cplx, int n, const void *a, float *af, float *wf,
                               int two_stage, int32_t *info_out)
{
    cusolverEigMode_t const jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t const  uplo = CUBLAS_FILL_MODE_LOWER;
    cudaDataType const      type = cplx ? CUDA_C_32F : CUDA_R_32F;
    size_t const            nn = (size_t)n * (size_t)n;
    size_t const            count = cplx ? 2 * nn : nn;
    const double           *ad = (const double *)a;
    float vl = 0.0f, vu = 0.0f;
    int64_t h_meig = 0;
    int32_t info = 0;
    size_t d_bytes = 0, h_bytes = 0;
    cusolverStatus_t status = CUSOLVER_STATUS_NOT_SUPPORTED;

    *info_out = 0;
#pragma acc parallel loop deviceptr(ad, af)
    for (size_t i = 0; i < count; i++) af[i] = (float)ad[i];
    status = refine_fp32_buffer_size(dev->cusolver, dev->params32, cplx, n, af, wf, two_stage, &d_bytes, &h_bytes);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        if (OPENMX_STDOUT_LEVEL(2)) {
            printf("<eigen_refine_gpu> FP32 eigensolver workspace query failed (status %d)\n", (int)status);
            fflush(stdout);
        }
        return 0;
    }
    if (*dev->d_work_bytes < d_bytes) {
        void *grown = NULL;
        if (openmx_eigen_refine_malloc(dev, &grown, d_bytes) != cudaSuccess) {
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> no room for the %.1f MiB FP32 eigensolver workspace\n",
                       (double)d_bytes / (1024.0 * 1024.0));
                fflush(stdout);
            }
            return -1;
        }
        if (*dev->d_work != NULL) refine_check(OpenMX_Resource_GpuFree(dev->resources,*dev->d_work), "cudaFree workspace");
        *dev->d_work = grown;
        *dev->d_work_bytes = d_bytes;
    }
    if (*dev->h_work_bytes < h_bytes) {
        openmx_core_native_free(dev->resources,*dev->h_work);
        *dev->h_work = openmx_eigen_refine_host_malloc(dev, h_bytes, 1, "cuSOLVER host workspace");
        *dev->h_work_bytes = h_bytes;
    }
    if (two_stage) {
#if CUSOLVER_VERSION >= 12304
        status = cusolverDnXsyevd(dev->cusolver, dev->params32, jobz, uplo, n, type, af, n, CUDA_R_32F, wf, type,
                                  *dev->d_work, *dev->d_work_bytes, *dev->h_work, *dev->h_work_bytes, dev->d_info);
        h_meig = n;
#endif
    }
    else {
        status = cusolverDnXsyevdx(dev->cusolver, NULL, jobz, CUSOLVER_EIG_RANGE_ALL, uplo, n, type, af, n, &vl, &vu,
                                   1L, (int64_t)n, &h_meig, CUDA_R_32F, wf, type, *dev->d_work, *dev->d_work_bytes,
                                   *dev->h_work, *dev->h_work_bytes, dev->d_info);
    }
    if (status == CUSOLVER_STATUS_SUCCESS) {
        refine_check(cudaMemcpyAsync(&info, dev->d_info, sizeof(int32_t), cudaMemcpyDeviceToHost, dev->stream),
                     "download info");
    }
    refine_check(cudaStreamSynchronize(dev->stream), "synchronize");
    *info_out = info;
    if (status != CUSOLVER_STATUS_SUCCESS || info != 0 || h_meig < (int64_t)n) {
        if (OPENMX_STDOUT_LEVEL(2)) {
            printf("<eigen_refine_gpu> FP32 %s eigensolver failed (status %d, info %d, %lld of %d eigenpairs)\n",
                   two_stage ? "two-stage" : "one-stage", (int)status, (int)info, (long long)h_meig, n);
            fflush(stdout);
        }
        return 0;
    }
    return 1;
}

/* The FP32 solve of all n eigenpairs of a: the two-stage algorithm where
   cuSOLVER has it (12.3.4 and later; on an RTX 5080 323 ms instead of 638
   for n = 5616, at eigenvalue errors of 4e-6 instead of 1e-6 Ha that the
   refinement removes; OPENMX_EIGEN_FP32_TWO_STAGE=0 keeps the one-stage
   solve), and when that one fails to converge (info > 0: sporadic on the
   RTX 5080, e.g. info=297 on a 2808 x 2808 band problem) the one-stage
   solve from a fresh conversion of a, before anything falls to FP64 -- a
   failed FP32 solve used to leave the rest of the SCF cycle in FP64
   (+27 s on sidia333 band_on).  The one-stage solve also follows when the
   device has no room for the two-stage workspace, which is twice as large.
   a is left untouched.  Returns 1 on success; otherwise says why and
   returns 0. */
static int refine_fp32_solve(EigenRefineDevice *dev, int cplx, int n, const void *a, float *af, float *wf)
{
    int two_stage = 0, solved;
    int32_t info = 0;
#if CUSOLVER_VERSION >= 12304
    {
        const int wanted = openmx_env_flag_at(OPENMX_ENV_EIGEN_FP32_TWO_STAGE, 1);
        if (wanted && !dev->params32_tried) {
            dev->params32_tried = 1;
            refine_two_stage_params(&dev->params32);
        }
        two_stage = (wanted && dev->params32 != NULL);
    }
#endif
    {
        static int announced = 0;
        if (!announced && OPENMX_STDOUT_LEVEL(2)) {
            announced = 1;
            printf("<eigen_refine_gpu> FP32 full solve: %s\n",
                   two_stage ? "two-stage cusolverDnXsyevd (CUSOLVER_ALG_2)"
                             : "one-stage cusolverDnXsyevdx (cuSOLVER before 12.3.4, or OPENMX_EIGEN_FP32_TWO_STAGE=0)");
            fflush(stdout);
        }
    }
    /* a rejected warm start leaves the full product workspace behind */
    if (dev->shared) openmx_gemmul8TrimWorkspaces();
    solved = refine_fp32_attempt(dev, cplx, n, a, af, wf, two_stage, &info);
    if (solved != 1 && two_stage && (solved < 0 || info > 0)) {
        if (OPENMX_STDOUT_LEVEL(2)) {
            printf("<eigen_refine_gpu> retrying the FP32 solve with the one-stage algorithm\n");
            fflush(stdout);
        }
        solved = refine_fp32_attempt(dev, cplx, n, a, af, wf, 0, &info);
        if (solved == 1 && OPENMX_STDOUT_LEVEL(2)) {
            printf("<eigen_refine_gpu> the one-stage FP32 solve succeeded\n");
            fflush(stdout);
        }
    }
    if (dev->shared && *dev->d_work != NULL) {
        /* the solve is complete (refine_fp32_attempt waited for its stream) */
        refine_check(OpenMX_Resource_GpuFree(dev->resources,*dev->d_work), "cudaFree workspace");
        *dev->d_work = NULL;
        *dev->d_work_bytes = 0;
    }
    if (solved == 1) return 1;
    if (OPENMX_STDOUT_LEVEL(2)) {
        printf("<eigen_refine_gpu> FP32 eigensolver failed; solving in FP64\n");
        fflush(stdout);
    }
    return 0;
}

size_t openmx_eigen_refine_fp32_work_bytes(OpenMXNativeResources *resources, int cplx, int n)
{
    cusolverDnHandle_t handle = NULL;
    cusolverDnParams_t params = NULL;
    size_t             d_bytes = 0, h_bytes = 0;

    if (n <= 0 || OpenMX_Resource_SolverCreate(resources,&handle) != CUSOLVER_STATUS_SUCCESS) return 0;
    if (openmx_env_flag_at(OPENMX_ENV_EIGEN_FP32_TWO_STAGE, 1)) refine_two_stage_params(&params);
    if (refine_fp32_buffer_size(handle, params, cplx, n, NULL, NULL, params != NULL, &d_bytes, &h_bytes) !=
        CUSOLVER_STATUS_SUCCESS) d_bytes = 0;
    if (params != NULL) (void)cusolverDnDestroyParams(params);
    (void)OpenMX_Resource_SolverDestroy(resources,handle);
    return d_bytes;
}

size_t openmx_eigen_refine_product_bytes(int cplx, int n, int maxn)
{
    int    blocks;
    size_t block_bytes;

    if (n <= 0 || maxn <= 0) return 0;
    refine_blocks_layout(cplx, n, (maxn < n) ? maxn : n, &blocks, &block_bytes);
    return (size_t)blocks * block_bytes;
}

size_t openmx_eigen_refine_gemm_bytes(int cplx, int n, int maxn, int blocked)
{
    /* A X1 and X^H Y, n x kc x n, are the largest: the complement's products
       have a side of n - kc instead of n */
    int const kc = (openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_ALL, 0) || n < maxn) ? n : maxn;

    if (blocked || !openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_UNBLOCKED, 1))
        return cplx ? openmx_gemmul8ZWorkspaceSize(n, kc, n) : openmx_gemmul8DWorkspaceSize(n, kc, n);
    return openmx_gemmul8UnblockedWorkspaceSize(cplx, n, kc, n);
}

void *openmx_eigen_refine_fp64_work(OpenMXNativeResources *resources, size_t bytes, int verbose)
{
    const double          patience = 120.0;
    const struct timespec pause = {0, 100000000L};
    void                 *work = NULL;
    double                start;

    /* the full workspace of the refinement's products is not planned beside
       an FP64 solve */
    openmx_gemmul8TrimWorkspaces();
    if (OpenMX_Resource_GpuMalloc(resources,&work,bytes) == cudaSuccess) return work;
    openmx_gpu_consume_oom();
    openmx_gemmul8ReleaseWorkspaces();
    acc_wait_all();
    acc_clear_freelists();
    if (verbose) {
        printf("<eigen_refine_gpu> no room for the %.1f MiB FP64 eigensolver workspace; waiting up to %.0f s for the "
               "other ranks of the device\n", (double)bytes / (1024.0 * 1024.0), patience);
        fflush(stdout);
    }
    start = MPI_Wtime();
    for (;;) {
        work = NULL;
        if (OpenMX_Resource_GpuMalloc(resources,&work,bytes) == cudaSuccess) return work;
        openmx_gpu_consume_oom();
        if (patience <= MPI_Wtime() - start) return NULL;
        (void)nanosleep(&pause, NULL);
    }
}

/* ------------------------------------------------------------------ */

/* max offdiag |S| and max |I - G| of the products S (b2) and G (b1), n x kc */
static int refine_maxima(int cplx, const double *b1, const double *b2, int n, int kc, double *max_s_out,
                          double *max_r_out)
{
    int const width = cplx ? 2 : 1;
    double max_s = 0.0, max_r = 0.0;
    int finite = 1;

#pragma acc parallel loop collapse(2) deviceptr(b1, b2) reduction(max : max_s, max_r) reduction(min : finite)
    for (int j = 0; j < kc; j++) {
        for (int i = 0; i < n; i++) {
            size_t const at = (size_t)i + (size_t)j * (size_t)n;
            double const gr = b1[width * at] - ((i == j) ? 1.0 : 0.0);
            double const gi = cplx ? b1[width * at + 1] : 0.0;
            double const sr = b2[width * at];
            double const si = cplx ? b2[width * at + 1] : 0.0;

            /* fmax alone discards NaNs, so an invalid product would look
               perfectly converged and overwrite the FP64 fallback input. */
            if (!isfinite(gr) || !isfinite(gi) || !isfinite(sr) || !isfinite(si)) finite = 0;
            if (i == j && b1[width * at] <= 0.0) finite = 0;
            if (i != j) max_s = fmax(max_s, hypot(sr, si));
            max_r = fmax(max_r, hypot(gr, gi));
        }
    }
    *max_s_out = max_s;
    *max_r_out = max_r;
    return finite && isfinite(max_s) && isfinite(max_r);
}

static int refine_nonfinite(EigenRefineState *st, const EigenRefineProblem *pb, EigenRefineReport *report)
{
    if (OPENMX_STDOUT_LEVEL(2)) {
        printf("<eigen_refine_gpu> invalid refinement values; solving the preserved matrix in FP64\n");
        fflush(stdout);
    }
    refine_blocks_release(st);
    st->basis_valid = 0;
    report->persistent = pb->transient ? 0 : 1;
    return 0;
}

/* Check the final vectors before they replace a. The last Newton update
   and Rayleigh-Ritz rotation run after the last product check. */
static int refine_result_finite(int width, const double *x, const double *lam, int n, int kc)
{
    size_t const count = (size_t)width * (size_t)n * (size_t)kc;
    int finite = 1;

#pragma acc parallel loop deviceptr(x, lam) reduction(min : finite)
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(x[i])) finite = 0;
        if (i < (size_t)kc && !isfinite(lam[i])) finite = 0;
    }
    return finite;
}

int openmx_eigen_refine_prepare(EigenRefineState *st, EigenRefineDevice *dev, const EigenRefineProblem *pb, double *e0,
                                EigenRefineReport *report)
{
    int const cplx = pb->cplx, n = pb->n;
    size_t const nn = (size_t)n * (size_t)n;
    double *a = (double *)pb->a;
    double *x = (double *)pb->x;
    float *af = (float *)pb->fp32;
    float *wf;

    memset(report, 0, sizeof(*report));
    if (!openmx_fp32_enabled()) {
        st->basis_valid = 0;
        return 0;
    }
    wf = af + (cplx ? 2 * nn : nn);
    st->cplx = cplx;

    /* the caller's products that built a may still run on its streams
       (cuBLAS on a non-blocking stream is not ordered with the OpenACC
       kernels below) */
    refine_check(cudaDeviceSynchronize(), "synchronize before the refined solve");

    /* symmetric or Hermitian from the lower triangle, the part every solve
       reads: the matrix comes from products and is so only to rounding */
    if (cplx) {
#pragma acc parallel loop collapse(2) deviceptr(a)
        for (int col = 0; col < n; col++) {
            for (int row = 0; row < n; row++) {
                size_t const at = (size_t)row + (size_t)col * (size_t)n;

                if (row < col) {
                    size_t const low = (size_t)col + (size_t)row * (size_t)n;

                    a[2 * at]     = a[2 * low];
                    a[2 * at + 1] = -a[2 * low + 1];
                }
                else if (row == col) {
                    a[2 * at + 1] = 0.0;
                }
            }
        }
    }
    else {
#pragma acc parallel loop collapse(2) deviceptr(a)
        for (int col = 0; col < n; col++) {
            for (int row = 0; row < n; row++) {
                if (row < col) a[(size_t)row + (size_t)col * (size_t)n] = a[(size_t)col + (size_t)row * (size_t)n];
            }
        }
    }

    if (st->capacity < n) {
        openmx_eigen_refine_state_release(st);
        st->resources = dev->resources;
        if (openmx_eigen_refine_malloc(dev, (void **)&st->lam, (size_t)n * sizeof(double)) != cudaSuccess ||
            openmx_eigen_refine_malloc(dev, (void **)&st->occ, (size_t)n * sizeof(double)) != cudaSuccess) {
            openmx_eigen_refine_state_release(st);
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> no room for the refinement eigenvalues; FP64 eigensolver%s\n",
                       pb->transient ? "" : " for the rest of the SCF cycle");
                fflush(stdout);
            }
            report->persistent = pb->transient ? 0 : 1;
            return 0;
        }
        st->capacity = n;
    }

    refine_blocks_release(st);
    if (pb->warm) {
        /* the first refinement step's products on the old vectors (X = X1):
           Y = A X1, S = X^H Y to b2, G = X^H X1 to b1.  Their maxima are the
           residual of the old vectors on the new matrix: above 2e-5 (an
           FP32 solve leaves 4e-6) that solve follows after all, else finish
           starts from these products */
        int const kc = openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_ALL, 0) ? n : pb->maxn;   /* diagnostic: refine every column */
        long long const native0 = openmx_gemmul8NativeCalls(cplx);
        double max_s = 0.0, max_r = 0.0;
        double *b1, *b2, *yb;

        refine_check(cudaMemcpy(e0, st->lam, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost), "download lam");
        if (!refine_blocks_ensure(st, dev, pb, report)) return 0;
        b1 = st->b1;
        b2 = st->b2;
        yb = (st->b3 != NULL) ? st->b3 : b1;
        refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, kc, n, a, n, x, n, 0.0, yb, n), "A X1");
        refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, n, kc, n, x, n, yb, n, 0.0, b2, n), "X^H Y");
        refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, n, kc, n, x, n, x, n, 0.0, b1, n), "X^H X1");
        refine_products_wait(dev);
        if (pb->defaulted && openmx_gemmul8NativeCalls(cplx) != native0) {
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> the refinement products fell back to plain cuBLAS FP64 (GEMMul8 workspace "
                       "policy); FP64 eigensolver for the rest of the run\n");
                fflush(stdout);
            }
            refine_blocks_release(st);
            st->basis_valid = 0;
            report->persistent = 2;
            return 0;
        }
        if (!refine_maxima(cplx, b1, b2, n, kc, &max_s, &max_r))
            return refine_nonfinite(st, pb, report);
        if (2.0e-5 < max_s || 2.0e-5 < max_r) {
            if (OPENMX_STDOUT_LEVEL(3)) {
                printf("<eigen_refine_gpu> warm start: residual %.1e above 2e-5; FP32 eigensolver\n", fmax(max_s, max_r));
                fflush(stdout);
            }
            refine_blocks_release(st);
            return -1;
        }
        st->products_ready = 1;
    }
    else {
        float *w;

        st->basis_valid = 0;
        if (!refine_fp32_solve(dev, cplx, n, a, af, wf)) {
            /* a failure of the solve recurs on the same kind of matrix */
            report->persistent = pb->transient ? 0 : 1;
            return 0;
        }
        report->fp32_solved = 1;
        {
            size_t const count = cplx ? 2 * nn : nn;

#pragma acc parallel loop deviceptr(af, x)
            for (size_t i = 0; i < count; i++) x[i] = (double)af[i];
        }
        w = (float *)openmx_eigen_refine_host_malloc(dev, (size_t)n, sizeof(float), "FP32 eigenvalues");
        refine_check(cudaMemcpy(w, wf, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost), "download eigenvalues");
        for (int i = 0; i < n; i++) e0[i] = (double)w[i];
        openmx_core_native_free(dev->resources,w);
        for (int i = 0; i < n; i++) {
            if (!isfinite(e0[i])) return refine_nonfinite(st, pb, report);
        }
        refine_check(cudaMemcpy(st->lam, e0, (size_t)n * sizeof(double), cudaMemcpyHostToDevice), "upload lam");
    }
    st->anorm = fmax(fabs(e0[0]), fabs(e0[n - 1]));
    return 1;
}

/* ------------------------------------------------------------------ */

/* Rayleigh-Ritz inside one cluster: the m columns xc (n x m, device) span an
   invariant subspace to the accuracy of the refinement but inside it they
   are the FP32 mixtures the refinement only orthonormalized.  The cluster's
   H and overlap (m x m) are formed through z (n x m) and small (2 m^2),
   each product through GEMMul8 when it is large enough for that to pay
   (about 1e9 flops, a millisecond of FP64 on a GeForce) and in cuBLAS FP64
   otherwise; the generalized problem goes to LAPACK on the host below 256
   states and to cuSOLVER on the device beyond (w_dev, m doubles, receives
   the eigenvalues there).  xc is rotated onto the eigenvectors and their
   eigenvalues go to w.  Returns 0 (xc unchanged) if the solve fails. */
static int refine_rayleigh_ritz(EigenRefineDevice *dev, int cplx, const void *a, double *xc, int n, int m, double *z,
                                double *small, double *w_dev, double *w)
{
    int const    width = cplx ? 2 : 1;
    size_t const mm = (size_t)m * (size_t)m;
    size_t const nm = (size_t)n * (size_t)m;
    int const    big = (1.0e9 <= 8.0 * (double)n * (double)n * (double)m);
    int const    mid = (1.0e9 <= 8.0 * (double)m * (double)m * (double)n);
    double      *hc = small, *nc = small + width * mm;
    int          info = 0;

    /* z = A X_c, H_c = X_c^H z, N_c = X_c^H X_c */
    refine_check_blas(big ? refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, m, n, a, n, xc, n, 0.0, z, n)
                          : native_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, m, n, a, n, xc, n, z, n),
                      "A X_c");
    refine_check_blas(mid ? refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, m, m, n, xc, n, z, n, 0.0, hc, m)
                          : native_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, m, m, n, xc, n, z, n, hc, m),
                      "X_c^H A X_c");
    refine_check_blas(mid ? refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, m, m, n, xc, n, xc, n, 0.0, nc, m)
                          : native_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, m, m, n, xc, n, xc, n, nc, m),
                      "X_c^H X_c");
    refine_products_wait(dev);

    if (m < 256) {
        double *h = (double *)openmx_eigen_refine_host_malloc(dev, 2 * width * mm, sizeof(double), "cluster Rayleigh-Ritz");
        double *s = h + width * mm;
        double *rwork = (double *)openmx_eigen_refine_host_malloc(dev, (size_t)(3 * m), sizeof(double), "cluster Rayleigh-Ritz");
        double query[2] = {0.0, 0.0};
        double *work;
        int itype = 1, dim = m, lwork = -1;

        refine_check(cudaMemcpy(h, small, 2 * width * mm * sizeof(double), cudaMemcpyDeviceToHost), "download cluster");
        if (cplx) zhegv_(&itype, "V", "L", &dim, h, &dim, s, &dim, w, query, &lwork, rwork, &info);
        else dsygv_(&itype, "V", "L", &dim, h, &dim, s, &dim, w, query, &lwork, &info);
        lwork = (info == 0 && 1.0 <= query[0]) ? (int)query[0] : 3 * m;
        work = (double *)openmx_eigen_refine_host_malloc(dev, (size_t)width * (size_t)lwork, sizeof(double), "cluster Rayleigh-Ritz");
        if (cplx) zhegv_(&itype, "V", "L", &dim, h, &dim, s, &dim, w, work, &lwork, rwork, &info);
        else dsygv_(&itype, "V", "L", &dim, h, &dim, s, &dim, w, work, &lwork, &info);
        openmx_core_native_free(dev->resources,work);
        openmx_core_native_free(dev->resources,rwork);
        if (info == 0) {
            /* complete before the products on the solver's stream read it */
            refine_check(cudaMemcpyAsync(small, h, width * mm * sizeof(double), cudaMemcpyHostToDevice, dev->stream),
                         "upload Y");
            refine_check(cudaStreamSynchronize(dev->stream), "synchronize");
        }
        openmx_core_native_free(dev->resources,h);
        if (info != 0) return 0;
    }
    else {
        cusolverStatus_t status;
        int32_t dev_info = 0;
        int lwork = 0;
        void *work = NULL;
        int own_work = 0;
        size_t need;

        if (cplx)
            status = cusolverDnZhegvd_bufferSize(dev->cusolver, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                                 CUBLAS_FILL_MODE_LOWER, m, (cuDoubleComplex *)hc, m,
                                                 (cuDoubleComplex *)nc, m, w_dev, &lwork);
        else
            status = cusolverDnDsygvd_bufferSize(dev->cusolver, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                                 CUBLAS_FILL_MODE_LOWER, m, hc, m, nc, m, w_dev, &lwork);
        if (status != CUSOLVER_STATUS_SUCCESS) return 0;
        need = (size_t)lwork * (size_t)width * sizeof(double);
        if (*dev->d_work_bytes < need) {
            if (openmx_eigen_refine_malloc(dev, &work, need) != cudaSuccess) return 0;
            own_work = 1;
        }
        else {
            work = *dev->d_work;
        }
        if (cplx)
            status = cusolverDnZhegvd(dev->cusolver, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                      m, (cuDoubleComplex *)hc, m, (cuDoubleComplex *)nc, m, w_dev,
                                      (cuDoubleComplex *)work, lwork, dev->d_info);
        else
            status = cusolverDnDsygvd(dev->cusolver, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                      m, hc, m, nc, m, w_dev, (double *)work, lwork, dev->d_info);
        if (status == CUSOLVER_STATUS_SUCCESS)
            refine_check(cudaMemcpyAsync(&dev_info, dev->d_info, sizeof(int32_t), cudaMemcpyDeviceToHost, dev->stream),
                         "download info");
        refine_check(cudaStreamSynchronize(dev->stream), "synchronize");
        if (own_work) refine_check(OpenMX_Resource_GpuFree(dev->resources,work), "cudaFree");
        if (status != CUSOLVER_STATUS_SUCCESS || dev_info != 0) return 0;
        refine_check(cudaMemcpy(w, w_dev, (size_t)m * sizeof(double), cudaMemcpyDeviceToHost), "download w");
    }

    /* xc <- xc Y through z */
    refine_check_blas(mid ? refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, m, m, xc, n, hc, m, 0.0, z, n)
                          : native_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, m, m, xc, n, hc, m, z, n),
                      "X_c Y");
    refine_products_wait(dev);
    {
        size_t const count = width * nm;

#pragma acc parallel loop deviceptr(xc, z)
        for (size_t i = 0; i < count; i++) xc[i] = z[i];
    }
    return 1;
}

/* ------------------------------------------------------------------ */

/* Compute and check the candidate without modifying the matrix to be
   used for a retry. The scratch, X and all n eigenvalues stay private
   to this solve until its outputs have been written. */
static int refine_candidate(EigenRefineState *st, EigenRefineDevice *dev, const EigenRefineProblem *pb,
                               const double *f0, EigenRefineReport *report)
{
    int const    cplx = pb->cplx, n = pb->n, width = cplx ? 2 : 1;
    int const    kc = openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_ALL, 0) ? n : pb->maxn;   /* diagnostic: refine every column */
    size_t const nk = (size_t)n * (size_t)kc;
    double      *a = (double *)pb->a;
    double      *x = (double *)pb->x;
    double      *lam = st->lam, *occ = st->occ;
    double      *b1, *b2, *yb;
    double       max_s = 0.0, max_r = 0.0, delta = 0.0, first_delta = 0.0, chain;
    double const anorm = st->anorm;
    long long    native0;
    int          rr_clusters = 0, rr_largest = 0, rr_ok = 1;
    /* the cluster's H and overlap (2 m^2) go into b2 (n maxn); beyond 2048
       states the cluster solve would cost more than the FP64 eigensolver
       saves on a GeForce */
    int const    rr_limit = (int)fmin(2048.0, sqrt(0.5 * (double)n * (double)kc));

    for (int i = 0; i < n; i++) {
        if (!isfinite(f0[i])) return refine_nonfinite(st, pb, report);
    }
    refine_check(cudaMemcpy(occ, f0, (size_t)n * sizeof(double), cudaMemcpyHostToDevice), "upload occupations");

    /* the product blocks: the FP32 scratch now that its vectors are in x
       and its eigenvalues on the host, else a buffer of their own */
    if (st->b1 == NULL && !refine_blocks_ensure(st, dev, pb, report)) return 0;
    b1 = st->b1;
    b2 = st->b2;
    yb = (st->b3 != NULL) ? st->b3 : b1;

    native0 = openmx_gemmul8NativeCalls(cplx);
    for (int it = 0; it < pb->iterations; it++) {
        /* Y = A X1 to b3 (b1 without a complement), S = X^H Y to b2,
           G = X^H X1 to b1 (a warm prepare left the first step's) */
        if (!(it == 0 && st->products_ready)) {
            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, kc, n, a, n, x, n, 0.0, yb, n), "A X1");
            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, n, kc, n, x, n, yb, n, 0.0, b2, n), "X^H Y");
            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, n, kc, n, x, n, x, n, 0.0, b1, n), "X^H X1");
            refine_products_wait(dev);
        }
        if (pb->defaulted && openmx_gemmul8NativeCalls(cplx) != native0) {
            /* plain FP64 products cost more than the FP64 eigensolver on the
               GPUs this default is for */
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> the refinement products fell back to plain cuBLAS FP64 (GEMMul8 workspace "
                       "policy); FP64 eigensolver for the rest of the run\n");
                fflush(stdout);
            }
            refine_blocks_release(st);
            st->basis_valid = 0;
            report->persistent = 2;
            return 0;
        }

#pragma acc parallel loop deviceptr(b1, b2, lam)
        for (int j = 0; j < kc; j++) {
            size_t const at = (size_t)j + (size_t)j * (size_t)n;

            lam[j] = b2[width * at] / b1[width * at];
        }

        if (!refine_maxima(cplx, b1, b2, n, kc, &max_s, &max_r))
            return refine_nonfinite(st, pb, report);
        delta = 2.0 * (max_s + anorm * max_r);
        if (!isfinite(delta)) return refine_nonfinite(st, pb, report);
        if (it == 0) {
            /* a warm start's residual is far below an FP32 solve's, which
               would shrink delta and the cluster chain to nothing: keep the
               FP32 solve's delta as the floor, so nearly degenerate pairs are
               treated as after a cold start (OPENMX_EIGEN_REFINE_WARM_DELTA_FLOOR=0
               drops the floor) */
            if (pb->warm) {
                if (openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_WARM_DELTA_FLOOR, 1) && delta < st->delta_cold) delta = st->delta_cold;
            }
            else {
                st->delta_cold = delta;
            }
            first_delta = delta;
        }
        delta = first_delta;

        /* E in place of G */
#pragma acc parallel loop collapse(2) deviceptr(b1, b2, lam, occ)
        for (int j = 0; j < kc; j++) {
            for (int i = 0; i < n; i++) {
                size_t const at = (size_t)i + (size_t)j * (size_t)n;
                double const rr = ((i == j) ? 1.0 : 0.0) - b1[width * at];
                double const ri = cplx ? -b1[width * at + 1] : 0.0;
                double er = 0.5 * rr, ei = 0.5 * ri;

                if (i != j) {
                    double const d = lam[j] - lam[i];

                    if (delta < fabs(d) && 1.0e-12 <= fabs(occ[i] - occ[j])) {
                        er = (b2[width * at] + lam[j] * rr) / d;
                        ei = cplx ? (b2[width * at + 1] + lam[j] * ri) / d : 0.0;
                    }
                }
                b1[width * at] = er;
                if (cplx) b1[width * at + 1] = ei;
            }
        }

        if (st->b3 != NULL && kc < n) {
            /* The unrefined columns are rotated against the refined ones with
               the same formula (E_rc, refined rows i, unrefined columns j):
               left alone, they keep their FP32-level components along the
               occupied subspace, and the refined columns, whose rotations
               inside the occupied block are left to first order, then settle
               at a fixed point tilted out of the occupied subspace by
               sum_k d_ki (lambda_k - lambda_j) v_kj / (lambda_j - lambda_i),
               about 1e-8 for sidia333: an SCF floor of 1e-7 in the residual
               norm and 2 to 5 more SCF steps (2026-10-07).  S_rc = Y^H X_c
               and G_rc = X_r^H X_c (kc x nc) go to b2 and b3, E_rc in place
               of G_rc, then X_c += X_r E_rc.  OPENMX_EIGEN_REFINE_COMPLEMENT=0
               leaves the unrefined columns alone. */
            int const    nc = n - kc;
            double      *b3 = st->b3;
            double      *xc = x + (size_t)width * (size_t)kc * (size_t)n;

            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, kc, nc, n, b3, n, xc, n, 0.0, b2, kc),
                              "Y^H X_c");
            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, kc, nc, n, x, n, xc, n, 0.0, b3, kc),
                              "X_r^H X_c");
            refine_products_wait(dev);
#pragma acc parallel loop collapse(2) deviceptr(b2, b3, lam, occ)
            for (int jc = 0; jc < nc; jc++) {
                for (int i = 0; i < kc; i++) {
                    size_t const at = (size_t)i + (size_t)jc * (size_t)kc;
                    int const    j = kc + jc;
                    double const rr = -b3[width * at];
                    double const ri = cplx ? -b3[width * at + 1] : 0.0;
                    double const d = lam[j] - lam[i];
                    double       er = 0.5 * rr, ei = 0.5 * ri;

                    if (delta < fabs(d) && 1.0e-12 <= fabs(occ[i] - occ[j])) {
                        er = (b2[width * at] + lam[j] * rr) / d;
                        ei = cplx ? (b2[width * at + 1] + lam[j] * ri) / d : 0.0;
                    }
                    b3[width * at] = er;
                    if (cplx) b3[width * at + 1] = ei;
                }
            }
            refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, nc, kc, x, n, b3, kc, 1.0, xc, n),
                              "X_c + X_r E_rc");
            refine_products_wait(dev);
        }

        /* X1 + X E, through b2 */
        {
            size_t const count = width * nk;

#pragma acc parallel loop deviceptr(b2, x)
            for (size_t i = 0; i < count; i++) b2[i] = x[i];
        }
        refine_check_blas(refine_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, kc, n, x, n, b1, n, 1.0, b2, n),
                          "X1 + X E");
        refine_products_wait(dev);
        if (pb->defaulted && openmx_gemmul8NativeCalls(cplx)!=native0) {
            refine_blocks_release(st);
            st->basis_valid=0;
            report->persistent=2;
            return 0;
        }
        {
            size_t const count = width * nk;

#pragma acc parallel loop deviceptr(b2, x)
            for (size_t i = 0; i < count; i++) x[i] = b2[i];
        }
    }

    if (!refine_result_finite(width, x, lam, n, kc)) return refine_nonfinite(st, pb, report);

    /* Rayleigh-Ritz inside every cluster of consecutive estimates closer
       than chain whose occupations differ (for Fermi occupations the same
       as holding a partially occupied state, and also true of an orbital
       emptied by index) */
    chain = 30.0 * first_delta;
    {
        double *lh = (double *)openmx_eigen_refine_host_malloc(dev, (size_t)kc, sizeof(double), "refined eigenvalues");
        double *fh = (double *)openmx_eigen_refine_host_malloc(dev, (size_t)kc, sizeof(double), "refined occupations");
        int *c0s = (int *)openmx_eigen_refine_host_malloc(dev, (size_t)kc, sizeof(int), "refinement clusters");
        int *ms = (int *)openmx_eigen_refine_host_malloc(dev, (size_t)kc, sizeof(int), "refinement clusters");
        int clusters = 0;

        refine_check(cudaMemcpy(lh, lam, (size_t)kc * sizeof(double), cudaMemcpyDeviceToHost), "download lam");
        for (int j = 0; j < kc; j++) fh[j] = pb->occupation(lh[j], j + 1, pb->occupation_ctx);
        for (int c0 = 0; c0 < kc;) {
            int c1 = c0;
            double f_low = fh[c0], f_high = fh[c0];

            while (c1 + 1 < kc && fabs(lh[c1 + 1] - lh[c1]) <= chain) c1++;
            for (int j = c0; j <= c1; j++) {
                f_low = fmin(f_low, fh[j]);
                f_high = fmax(f_high, fh[j]);
            }
            if (c0 < c1 && 1.0e-12 <= f_high - f_low) {
                c0s[clusters] = c0;
                ms[clusters] = c1 - c0 + 1;
                if (rr_largest < ms[clusters]) rr_largest = ms[clusters];
                clusters++;
            }
            c0 = c1 + 1;
        }
        if (rr_limit < rr_largest) {
            if (OPENMX_STDOUT_LEVEL(2)) {
                printf("<eigen_refine_gpu> a partially occupied cluster of %d states (limit %d) is too large for the "
                       "refined FP32 eigensolver; FP64 eigensolver for the rest of the SCF cycle\n", rr_largest, rr_limit);
                fflush(stdout);
            }
            rr_ok = 0;
        }
        for (int c = 0; rr_ok && c < clusters; c++) {
            /* occ is free by now: it serves as the device eigenvalue buffer */
            if (refine_rayleigh_ritz(dev, cplx, a, x + (size_t)width * (size_t)c0s[c] * (size_t)n, n, ms[c], b1, b2,
                                     occ, lh + c0s[c])) {
                rr_clusters++;
            }
            else {
                if (OPENMX_STDOUT_LEVEL(2)) {
                    printf("<eigen_refine_gpu> the Rayleigh-Ritz step of a cluster of %d states failed; FP64 eigensolver "
                           "for the rest of the SCF cycle\n", ms[c]);
                    fflush(stdout);
                }
                rr_ok = 0;
            }
        }
        if (rr_ok) refine_check(cudaMemcpy(lam, lh, (size_t)kc * sizeof(double), cudaMemcpyHostToDevice), "upload lam");
        if (rr_ok && openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_CHECK, 0)) {
            /* diagnostic: the residuals |A x_j - lam_j x_j| / |x_j| and the
               orthogonality max_i |x_i^H x_j - delta_ij| of the refined
               columns by occupation class, with plain cuBLAS FP64 products
               (occ is free: it holds the per-column values) */
            double *rh = (double *)openmx_eigen_refine_host_malloc(dev, (size_t)kc, sizeof(double), "refinement check");
            double  res_occ = 0.0, res_part = 0.0, res_empty = 0.0, orth = 0.0;
            int     n_part = 0, worst_occ = -1;

            refine_check_blas(native_gemm(dev, cplx, CUBLAS_OP_N, CUBLAS_OP_N, n, kc, n, a, n, x, n, b1, n),
                              "check A X");
            refine_products_wait(dev);
#pragma acc parallel loop deviceptr(b1, x, lam, occ)
            for (int j = 0; j < kc; j++) {
                double num = 0.0, den = 0.0;

                for (int i = 0; i < n; i++) {
                    size_t const at = (size_t)i + (size_t)j * (size_t)n;
                    double const xr = x[width * at], xi = cplx ? x[width * at + 1] : 0.0;
                    double const yr = b1[width * at] - lam[j] * xr;
                    double const yi = cplx ? b1[width * at + 1] - lam[j] * xi : 0.0;

                    num += yr * yr + yi * yi;
                    den += xr * xr + xi * xi;
                }
                occ[j] = sqrt(num / den);
            }
            refine_check(cudaMemcpy(rh, occ, (size_t)kc * sizeof(double), cudaMemcpyDeviceToHost), "download check");
            for (int j = 0; j < kc; j++) {
                if (0.5 < fh[j]) {
                    if (res_occ < rh[j]) worst_occ = j;
                    res_occ = fmax(res_occ, rh[j]);
                }
                else if (1.0e-12 <= fh[j]) {
                    res_part = fmax(res_part, rh[j]);
                    n_part++;
                }
                else {
                    res_empty = fmax(res_empty, rh[j]);
                }
            }
            refine_check_blas(native_gemm(dev, cplx, CUBLAS_OP_C, CUBLAS_OP_N, n, kc, n, x, n, x, n, b2, n),
                              "check X^H X");
            refine_products_wait(dev);
#pragma acc parallel loop deviceptr(b2, occ)
            for (int j = 0; j < kc; j++) {
                double worst = 0.0;

                for (int i = 0; i < n; i++) {
                    size_t const at = (size_t)i + (size_t)j * (size_t)n;
                    double const gr = b2[width * at] - ((i == j) ? 1.0 : 0.0);
                    double const gi = cplx ? b2[width * at + 1] : 0.0;

                    worst = fmax(worst, hypot(gr, gi));
                }
                occ[j] = worst;
            }
            refine_check(cudaMemcpy(rh, occ, (size_t)kc * sizeof(double), cudaMemcpyDeviceToHost), "download check");
            for (int j = 0; j < kc; j++) orth = fmax(orth, rh[j]);
            printf("<eigen_refine_gpu> check: %d columns; residual max occupied %.1e (column %d), partial %.1e (%d "
                   "columns), empty %.1e; orthogonality max %.1e\n",
                   kc, res_occ, worst_occ + 1, res_part, n_part, res_empty, orth);
            fflush(stdout);
            openmx_core_native_free(dev->resources,rh);
        }
        openmx_core_native_free(dev->resources,lh);
        openmx_core_native_free(dev->resources,fh);
        openmx_core_native_free(dev->resources,c0s);
        openmx_core_native_free(dev->resources,ms);
    }
    if (pb->defaulted && openmx_gemmul8NativeCalls(cplx)!=native0) {
        refine_blocks_release(st);
        st->basis_valid=0;
        report->persistent=2;
        return 0;
    }
    if (!rr_ok) {
        /* a still holds the symmetric matrix: the caller solves it in FP64 */
        refine_blocks_release(st);
        st->basis_valid = 0;
        report->persistent = pb->transient ? 0 : 1;
        return 0;
    }

    if (rr_clusters && !refine_result_finite(width, x, lam, n, kc))
        return refine_nonfinite(st, pb, report);

    report->columns = kc;
    report->max_r = max_r;
    report->max_s = max_s;
    report->delta = first_delta;
    report->chain = chain;
    report->rr_clusters = rr_clusters;
    report->rr_largest = rr_largest;
    return 1;
}

/* Both OpenACC launches are synchronous. Only the requested panel goes
   to the caller. The complementary eigenpairs remain in X and st->lam. */
static void refine_write_output(const EigenRefineState *st, const EigenRefineProblem *pb)
{
    size_t const count = (pb->cplx ? 2u : 1u) * (size_t)pb->n * (size_t)pb->maxn;
    int const maxn = pb->maxn;
    double *a = (double *)pb->a, *x = (double *)pb->x;
    double *w = pb->w, *lam = st->lam;

    if (!pb->preserve_a) {
#pragma acc parallel loop deviceptr(a, x)
        for (size_t i = 0; i < count; i++) a[i] = x[i];
    }
#pragma acc parallel loop deviceptr(w, lam)
    for (int i = 0; i < maxn; i++) w[i] = lam[i];
}

static void refine_publish_basis(EigenRefineState *st, int n)
{
    refine_blocks_release(st);
    st->basis_n = n;
    st->basis_valid = 1;
    openmx_fp32_note_use(OPENMX_FP32_USED);
}

int openmx_eigen_refine_finish(EigenRefineState *st, EigenRefineDevice *dev, const EigenRefineProblem *pb,
                               const double *f0, EigenRefineReport *report)
{
    /* A warm prepare can have left the previous basis valid. Starting
       the update consumes it, even on an early workspace failure. */
    st->basis_valid = 0;
    if (!refine_candidate(st, dev, pb, f0, report)) {
        refine_blocks_release(st);
        st->basis_n = 0;
        st->delta_cold = 0.0;
        return 0;
    }
    refine_write_output(st, pb);
    refine_publish_basis(st, pb->n);
    return 1;
}
