/**********************************************************************
  Divide_Conquer_LNO.c

  The noncollinear solver can share one atom across several MPI ranks.
  Other clusters stay on one rank. Small matrices use the CPU.
  CUDA ranks submit solves directly to their assigned GPU. HIP checks
  the combined memory demand of a GPU group and can serialize large
  solves through its owner. Neither path changes the MPI decomposition.
***********************************************************************/

#include "openmx_gpu_runtime.h"
#include "openmx_common.h"
#include "openmx_gpu_topology.h"
#include "openmx_env.h"
#include "openmx_mpi_bytes.h"
#include "openmx_core_partition.h"
#include "openmx_solver_workspace.h"
#include "openmx_native_resources.h"
#include "lapack_prototypes.h"
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <time.h>
#if OPENMX_GPU_HIP
#include "set_hip_default_device_from_local_rank.h"
#include <float.h>

/* Preserve the CPU local solve for non-Hermitian inputs on MI300A. */
extern int openmx_gpu_is_mi300a(void);

/* 0: within tolerance, 1: non-Hermitian, 2: invalid/non-finite/unrepresentable.
   The threshold separates measured assembly roundoff (~1e-9) from the local
   Hubbard asymmetry (~1e-6).  It is a dispatch compatibility guard, not an
   eigenpair or final-SCF accuracy guarantee.  Input is tight column-major. */
#else
#include "set_cuda_default_device_from_local_rank.h"

#define measure_time 0
#define GPU_CPU_SWITCH_NUM2 800

/* Optional SCF-level accounting. Keep all ranks in the same reporting
   collectives even when their launch environments differ. */
#endif
/* Persistent metadata belongs to the explicit calculation owner. */
typedef struct {
#if OPENMX_GPU_HIP
    double max_abs, max_anti;
} DCLNO_NCGuardStats;

typedef struct {
    int                initialized;
    int                max_num;
    hipStream_t       stream;
    hipblasHandle_t     hipblas;
#else
    int                initialized;
    int                max_num;
    size_t             d_work_bytes;
    size_t             h_work_bytes;
    cudaStream_t       stream;
    cublasHandle_t     cublas;
    cusolverDnHandle_t gpusolver;
#endif
    double *           d_S;
    double *           d_H;
    double *           d_tmp;
    double *           d_W;
#if !OPENMX_GPU_HIP
    int32_t *          d_info;
    void *             d_work;
    void *             h_work;
#endif
} DCLNO_GpuSolverCtx;

typedef struct {
    int                initialized;
    int                max_num;
#if OPENMX_GPU_HIP
    hipStream_t       stream;
    hipblasHandle_t     hipblas;
#else
    size_t             d_work_bytes;
    size_t             h_work_bytes;
    cudaStream_t       stream;
    cublasHandle_t     cublas;
    cusolverDnHandle_t gpusolver;
#endif
    dcomplex *         d_S;
    dcomplex *         d_H;
    dcomplex *         d_tmp;
    dcomplex *         d_scale;
    dcomplex *         h_scale;
#if !OPENMX_GPU_HIP
    double *           d_W;
    int32_t *          d_info;
    void *             d_work;
    void *             h_work;
#endif
} DCLNO_GpuSolverZCtx;

struct OpenMXDCLNOState {
  OpenMXMemoryLog *memory_log;
  OpenMXChemicalPotentials *chemical; /* borrowed from this calculation */
  OpenMXNativeResources *resources; /* borrowed from this calculation */
  int initialized;
  DCLNO_GpuSolverZCtx gpusolverz_ctx;
  DCLNO_GpuSolverCtx gpusolver_ctx;
  int is_gpu_owner;
  int gpu_id;
  int ngpu;
  int gpu_group_size;
  int gpu_group_rank;
  int node_size;
  int node_rank;
  MPI_Comm gpu_group_comm;
  MPI_Comm node_comm;
  MPI_Comm atom_comm; /* owned only for a distributed spinor eigensolve */
  int gpu_proxy_initialized;
  int DC_NonCol_owned_firsttime;
  int DC_Col_owned_firsttime;
  int GpuGroupMemoryFits_warned;
#if OPENMX_GPU_HIP
  int ReportGpuRetry_quiet;
  int RetryTest_enabled;
  int NonColGpuEigenThreshold_threshold;
  int GpuOwnerThreshold_threshold;
  int GpuEigenThreshold_threshold;
  int ProfileEnabled_enabled;
#endif
};
typedef OpenMXDCLNOState DCLNOState;

#if OPENMX_GPU_HIP
static int DCLNO_NCGuardMatrixSlow(const dcomplex *a, int n, DCLNO_NCGuardStats *s)
{
    int i, j;
    s->max_abs = 0.0;
    s->max_anti = 0.0;
    if (a == NULL || n <= 0 || (size_t)n > SIZE_MAX/(size_t)n/sizeof(dcomplex)) return 2;
    for (j = 0; j < n; j++) {
        for (i = 0; i <= j; i++) {
            const dcomplex x = a[(size_t)j*n+i], y = a[(size_t)i*n+j];
            double ax, ay, error;
            if (!isfinite(x.r) || !isfinite(x.i) || !isfinite(y.r) || !isfinite(y.i)) return 2;
            ax = hypot(x.r, x.i);
            ay = hypot(y.r, y.i);
            error = hypot(x.r-y.r, x.i+y.i);
            /* Finite components may still overflow a magnitude/difference. */
            if (!isfinite(ax) || !isfinite(ay) || !isfinite(error)) return 2;
            if (s->max_abs < ax) s->max_abs = ax;
            if (s->max_abs < ay) s->max_abs = ay;
            if (s->max_anti < error) s->max_anti = error;
        }
    }
    return s->max_anti > 1.0e-8*fmax(1.0, s->max_abs) ? 1 : 0;
}

/* Use squared Euclidean magnitudes for ordinary finite inputs.  The checked
   component range keeps every square and sum normal and representable.  Keep
   the robust hypot implementation for extreme inputs and replay it near the
   dispatch boundary, where a few rounding ulps could change the decision. */
static int DCLNO_NCGuardMatrix(const dcomplex *a, int n, DCLNO_NCGuardStats *s)
{
    double max_abs2 = 0.0, max_anti2 = 0.0, limit;
    int i, j, k;
    if (a == NULL || n <= 0 || (size_t)n > SIZE_MAX/(size_t)n/sizeof(dcomplex))
        return DCLNO_NCGuardMatrixSlow(a, n, s);
    for (j = 0; j < n; j++) {
        for (i = 0; i <= j; i++) {
            const dcomplex x = a[(size_t)j*n+i], y = a[(size_t)i*n+j];
            const double dr = x.r-y.r, di = x.i+y.i;
            const double component[6] = {x.r, x.i, y.r, y.i, dr, di};
            double ax2, ay2, error2;
            for (k = 0; k < 6; k++) {
                const double z = fabs(component[k]);
                if (!isfinite(z) || z > 1.0e150 || (z != 0.0 && z < 1.0e-150))
                    return DCLNO_NCGuardMatrixSlow(a, n, s);
            }
            ax2 = x.r*x.r+x.i*x.i;
            ay2 = y.r*y.r+y.i*y.i;
            error2 = dr*dr+di*di;
            if (max_abs2 < ax2) max_abs2 = ax2;
            if (max_abs2 < ay2) max_abs2 = ay2;
            if (max_anti2 < error2) max_anti2 = error2;
        }
    }
    s->max_abs = sqrt(max_abs2);
    s->max_anti = sqrt(max_anti2);
    limit = 1.0e-8*fmax(1.0, s->max_abs);
    if (fabs(s->max_anti-limit) <= 64.0*DBL_EPSILON*fmax(s->max_anti, limit))
        return DCLNO_NCGuardMatrixSlow(a, n, s);
    return s->max_anti > limit ? 1 : 0;
}

static int DCLNO_NCGuardProblem(int gpu_task, int ns, const dcomplex *s,
                                 int nh, const dcomplex *h,
                                 DCLNO_NCGuardStats *s_stats, DCLNO_NCGuardStats *h_stats)
{
    int s_status, h_status;
    /* CPU/threshold/memory-admission rejection never adds a device query;
       Radeon never scans matrices and retains its existing solver policy. */
    if (!gpu_task || !openmx_gpu_is_mi300a()) return 0;
    s_status = DCLNO_NCGuardMatrix(s, ns, s_stats);
    if (s_status == 2) return 2;
    h_status = DCLNO_NCGuardMatrix(h, nh, h_stats);
    if (h_status == 2) return 2;
    return s_status || h_status;
}
#define measure_time 0
#define GPU_CPU_SWITCH_NUM2 800

/* OPENMX_DCLNO_PROFILE: per-SCF accounting of the collinear local solves
   (counts and sizes of the CPU and GPU tasks, stage times as the maximum
   and the mean over the ranks).  Host_ID reads the variable and broadcasts
   it, so that every rank enters the same reporting collectives even when
   the launch environments differ. */
static int DCLNO_ProfileEnabled(DCLNOState *state)
{
    (void)state;
#else
static int DCLNO_ProfileEnabled(void)
{
#endif /* OPENMX_GPU_HIP */
    return openmx_env_flag_at(OPENMX_ENV_DCLNO_PROFILE, 0);
}

#define DCLNO_PROFILE_BINS 8
static int DCLNO_ProfileBin(int n)
{
    const int limit[DCLNO_PROFILE_BINS - 1] = {256, 512, 800, 1024, 1536, 2048, 4096};
    int bin = 0;
    while (bin < DCLNO_PROFILE_BINS - 1 && n >= limit[bin]) bin++;
    return bin;
}

static void DCLNO_ProfileReport(int md, int scf, int rank, int ranks,
                                 const unsigned long long *hist,
                                 const int *nmin, const int *nmax,
                                 const double *seconds)
{
    unsigned long long all_hist[2 * DCLNO_PROFILE_BINS];
    int all_min[2], all_max[2];
    double sum_seconds[10], max_seconds[10];
    const char *labels[10] = {"LNO", "matrix", "solve", "residues", "PDOS",
                              "ChemP", "eigenenergy", "DM", "CPU-solve", "GPU-solve"};
    int path, bin;

    MPI_Reduce(hist, all_hist, 2 * DCLNO_PROFILE_BINS, MPI_UNSIGNED_LONG_LONG,
               MPI_SUM, Host_ID, mpi_comm_level1);
    MPI_Reduce(nmin, all_min, 2, MPI_INT, MPI_MIN, Host_ID, mpi_comm_level1);
    MPI_Reduce(nmax, all_max, 2, MPI_INT, MPI_MAX, Host_ID, mpi_comm_level1);
    MPI_Reduce(seconds, sum_seconds, 10, MPI_DOUBLE, MPI_SUM, Host_ID, mpi_comm_level1);
    MPI_Reduce(seconds, max_seconds, 10, MPI_DOUBLE, MPI_MAX, Host_ID, mpi_comm_level1);
    if (rank != Host_ID) return;

    for (path = 0; path < 2; path++) {
        unsigned long long count = 0;
        for (bin = 0; bin < DCLNO_PROFILE_BINS; bin++)
            count += all_hist[path * DCLNO_PROFILE_BINS + bin];
        printf("<DC-LNO profile> MD=%d SCF=%d %s tasks=%llu n=%d..%d "
               "hist[1:255,256:511,512:799,800:1023,1024:1535,1536:2047,2048:4095,4096:]=",
               md, scf, path ? "GPU" : "CPU", count,
               count ? all_min[path] : 0, all_max[path]);
        for (bin = 0; bin < DCLNO_PROFILE_BINS; bin++)
            printf("%s%llu", bin ? "," : "", all_hist[path * DCLNO_PROFILE_BINS + bin]);
        printf("\n");
    }
    printf("<DC-LNO profile> MD=%d SCF=%d seconds[max,rank-mean]", md, scf);
    for (bin = 0; bin < 10; bin++)
        printf(" %s=%.6f,%.6f", labels[bin], max_seconds[bin], sum_seconds[bin] / ranks);
    printf("\n");
    fflush(stdout);
}

/* task-level threshold for proxy-to-GPU */
#define DCLNO_GPU_PROXY_EIGEN_THRESHOLD_COL  (GPU_CPU_SWITCH_NUM2)

/* runtime-tunable copy of the threshold (OPENMX_DCLNO_GPU_THRESHOLD) */
#if OPENMX_GPU_HIP
static int DCLNO_GpuEigenThreshold(DCLNOState *state)
{
    (void)state;
    long value = openmx_env_long_at(OPENMX_ENV_DCLNO_GPU_THRESHOLD, DCLNO_GPU_PROXY_EIGEN_THRESHOLD_COL);
    return value <= 0 ? DCLNO_GPU_PROXY_EIGEN_THRESHOLD_COL : value > INT_MAX ? INT_MAX : (int)value;
}

/* Small local matrices benefit from concurrent owners. Larger matrices
   saturate a shared GPU: retain the original owner-GPU/other-ranks-CPU
   policy there. Zero allows all ranks at every size for controlled A/Bs. */
static int DCLNO_GpuOwnerThreshold(DCLNOState *state)
{
    (void)state;
    long value = openmx_env_long_at(OPENMX_ENV_DCLNO_GPU_OWNER_THRESHOLD, 2048);
    return value < 0 ? 2048 : value > INT_MAX ? INT_MAX : (int)value;
#else
static int DCLNO_GpuEigenThreshold(void)
{
    long parsed = openmx_env_long_at(OPENMX_ENV_DCLNO_GPU_THRESHOLD, DCLNO_GPU_PROXY_EIGEN_THRESHOLD_COL);

    return 0 < parsed && parsed <= INT_MAX ? (int)parsed : DCLNO_GPU_PROXY_EIGEN_THRESHOLD_COL;
#endif
}

/* noncollinear threshold, compared against the spinor dimension 2*(Anum-1);
   kept separate from the collinear one because the CPU zheev baseline is far
   slower, so the GPU pays off from much smaller local matrices */
#define DCLNO_NONCOL_GPU_CPU_SWITCH_NUM 400

/* runtime-tunable copy (OPENMX_DCLNO_NONCOL_GPU_THRESHOLD) */
#if OPENMX_GPU_HIP
static int DCLNO_NonColGpuEigenThreshold(DCLNOState *state)
{
    (void)state;
    long value = openmx_env_long_at(OPENMX_ENV_DCLNO_NONCOL_GPU_THRESHOLD, DCLNO_NONCOL_GPU_CPU_SWITCH_NUM);
    return value <= 0 ? DCLNO_NONCOL_GPU_CPU_SWITCH_NUM : value > INT_MAX ? INT_MAX : (int)value;
#else
static int DCLNO_NonColGpuEigenThreshold(void)
{
    long parsed = openmx_env_long_at(OPENMX_ENV_DCLNO_NONCOL_GPU_THRESHOLD, DCLNO_NONCOL_GPU_CPU_SWITCH_NUM);

    return 0 < parsed && parsed <= INT_MAX ? (int)parsed : DCLNO_NONCOL_GPU_CPU_SWITCH_NUM;
#endif
}

/* MPI tags for node-local proxy traffic */
#define DCLNO_PROXY_TAG_COL_S      41001
#define DCLNO_PROXY_TAG_COL_H      41002
#define DCLNO_PROXY_TAG_COL_EVAL   41003
#define DCLNO_PROXY_TAG_COL_CVEC   41004
#define DCLNO_PROXY_TAG_COL_STATUS 41005

#if OPENMX_GPU_HIP
/* MAGMA's allocation failures (magma_types.h).  The device is shared by
   many ranks, so a local solve that finds no room retries on the CPU like a
   nonconvergent one; DCLNO_RETRY_NO_MEMORY is its positive status (no
   LAPACK INFO reaches it).  DCLNO_RETRY_GPU_ERROR is the status of a
   noncollinear GPU solve that returned non-finite values or whose device
   call failed. */
#define DCLNO_MAGMA_ERR_HOST_ALLOC   (-112)
#define DCLNO_MAGMA_ERR_DEVICE_ALLOC (-113)
#define DCLNO_RETRY_NO_MEMORY        INT_MAX
#define DCLNO_RETRY_GPU_ERROR        (INT_MAX - 1)
/* LAPACK argument errors lie in (MAGMA_ERR, 0); MAGMA's own codes, a
   failed magma_init among them (MAGMA_ERR_UNKNOWN), lie below MAGMA_ERR.
   MAGMA_ERR_ILLEGAL_VALUE is the wrappers' own argument check. */
#define DCLNO_MAGMA_ERR               (-100)
#define DCLNO_MAGMA_ERR_ILLEGAL_VALUE (-104)
#define DCLNO_MAGMA_ERR_UNKNOWN       (-116)

extern int openmx_magma_dsyevdx_gpu(int n, int maxn, double *d_A, double *w, int *mout);
extern void magma_ozaki2_release_workspaces(void);
/* magma_openmx.cu: rocSOLVER's full-spectrum zheevd behind a unitary phase
   similarity, with a finiteness check of the vectors (see
   DCLNO_GpuSolverZ_Eigen) */
extern int openmx_hipsolver_zheevd_gpu(int n, int maxn, void *d_A, double *w, int *mout);
extern int openmx_hipsolver_release_workspace(void);
#endif /* OPENMX_GPU_HIP */
/* ------------------------------------------------------------------ */
/* forward declarations                                               */
/* ------------------------------------------------------------------ */

static double DC_Col(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                     double ***** Hks, double **** OLP0, double ***** CDM, double ***** EDM,
                     double Eele0[2], double Eele1[2], const OpenMXLocalBasisViews *local_basis);

static double DC_NonCol(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                        double ***** Hks, double ***** ImNL, double **** OLP0,
                        double ***** CDM, double ***** EDM, double Eele0[2], double Eele1[2], const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis);

static void Save_DOS_Col(const OpenMXChemicalPotentials *chemical, OpenMXSolverResidueView Residues, double **** OLP0, OpenMXSolverRealFieldView EVal,
                         int ** LO_TC, int ** HO_TC);

static void Save_DOS_NonCol(const OpenMXChemicalPotentials *chemical, OpenMXSolverResidueView Residues, double **** OLP0, OpenMXSolverRealFieldView EVal,
                            int * LO_TC, int * HO_TC);

/* ------------------------------------------------------------------ */
/* node-local GPU proxy context                                       */
/* ------------------------------------------------------------------ */

#if OPENMX_GPU_HIP
/*
 * On nodes where many MPI ranks share one GPU, forwarding every DC-LNO
 * eigenproblem to a single owner rank destroys the MPI task parallelism.
 * Keep the proxy code available. Small local matrices dispatch directly on
 * all ranks when their buffers fit; above the owner threshold a shared GPU
 * retains the original owner-only policy, with other ranks solving on CPU.
 */
#else
/*
 * On nodes where many MPI ranks share one GPU, forwarding every DC-LNO
 * eigenproblem to a single owner rank destroys the MPI task parallelism.
 * Keep the proxy code available for the one-rank-per-GPU case, but default
 * shared-GPU runs to owner-local GPU acceleration plus CPU work on the other
 * ranks.
 */
#endif
#define DCLNO_ENABLE_SHARED_GPU_PROXY 0

/* ------------------------------------------------------------------ */
/* communicator selection                                             */
/* ------------------------------------------------------------------ */

static MPI_Comm DCLNO_GPUProxy_BaseComm(void)
{
    return (mpi_comm_level1 != MPI_COMM_NULL) ? mpi_comm_level1 : MPI_COMM_WORLD;
}

static void DCLNO_AbortWithMessage(const char *message)
{
    fprintf(stderr, "%s\n", message);
    fflush(stderr);
    MPI_Abort(DCLNO_GPUProxy_BaseComm(), 1);
}

static size_t DCLNO_CheckedArrayBytes(size_t count, size_t elem_size, const char *label)
{
    if (count != 0 && elem_size > SIZE_MAX / count) {
        char msg[512];
        snprintf(msg, sizeof(msg), "Allocation size overflow in Divide_Conquer_LNO.c: %s", label);
        DCLNO_AbortWithMessage(msg);
    }

    return count * elem_size;
}

static size_t DCLNO_CheckedMulCount(size_t a, size_t b, const char *label)
{
    if (a != 0 && b > SIZE_MAX / a) {
        char msg[512];
        snprintf(msg, sizeof(msg), "Dimension overflow in Divide_Conquer_LNO.c: %s", label);
        DCLNO_AbortWithMessage(msg);
    }

    return a * b;
}

static void *DCLNO_MallocArray(DCLNOState *state, size_t count, size_t elem_size, const char *label)
{
    size_t bytes = DCLNO_CheckedArrayBytes(count, elem_size, label);
    void * ptr = openmx_core_native_malloc(state->resources,1,(bytes == 0) ? 1 : bytes,0);

    if (ptr == NULL) {
        char msg[512];
        snprintf(msg, sizeof(msg), "Out of memory in Divide_Conquer_LNO.c: %s (%zu bytes)", label, bytes);
        DCLNO_AbortWithMessage(msg);
    }

    return ptr;
}

static void *DCLNO_CallocArray(DCLNOState *state, size_t count, size_t elem_size, const char *label)
{
    void * ptr;

    (void)DCLNO_CheckedArrayBytes(count, elem_size, label);
    ptr = openmx_core_native_malloc(state->resources,(count == 0) ? 1 : count,(elem_size == 0) ? 1 : elem_size,1);

    if (ptr == NULL) {
        char msg[512];
        size_t bytes = DCLNO_CheckedArrayBytes(count, elem_size, label);
        snprintf(msg, sizeof(msg), "Out of memory in Divide_Conquer_LNO.c: %s (%zu bytes)", label, bytes);
        DCLNO_AbortWithMessage(msg);
    }

    return ptr;
}

#if OPENMX_GPU_HIP
/* Every residue row of one atom/spin has the same energy-window length.
   Retain the existing pointer view but allocate its values in one block;
   a large DC-LNO system otherwise makes millions of small allocations per
   SCF step.  The self pair [0][0][0] owns the block (freed by the caller). */
#else
/* Every residue row of one atom/spin has the same energy-window length.
   Retain the existing pointer view but allocate its values in one block;
   a large DC-LNO system otherwise makes millions of small allocations per
   SCF step. The self pair [0][0][0] owns the block used by the caller. */
#endif

static void DCLNO_GPUProxy_Init(DCLNOState *state)
{
    MPI_Comm base_comm;
    int color;
#if OPENMX_GPU_HIP
    hipError_t hip_err;
#else
    cudaError_t cuda_err;
#endif

    if (state->gpu_proxy_initialized) return;

    base_comm = DCLNO_GPUProxy_BaseComm();

    MPI_Comm_split_type(base_comm, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &state->node_comm);
    MPI_Comm_rank(state->node_comm, &state->node_rank);
    MPI_Comm_size(state->node_comm, &state->node_size);

#if OPENMX_GPU_HIP
    hip_err = hipGetDeviceCount(&state->ngpu);
    if (hip_err != hipSuccess || state->ngpu <= 0) {
        fprintf(stderr, "DC-LNO GPU proxy: failed to detect HIP devices (err=%d, count=%d).\n",
                (int)hip_err, state->ngpu);
#else
    cuda_err = cudaGetDeviceCount(&state->ngpu);
    if (cuda_err != cudaSuccess || state->ngpu <= 0) {
        fprintf(stderr, "DC-LNO GPU proxy: failed to detect CUDA devices (err=%d, count=%d).\n",
                (int)cuda_err, state->ngpu);
#endif
        fflush(stderr);
        MPI_Abort(base_comm, 1);
    }

    if (0 < SCF_Gpu_Num && SCF_Gpu_Num < state->ngpu) {
        state->ngpu = SCF_Gpu_Num;
    }

    state->gpu_id = openmx_gpu_map_rank_to_device(
        openmx_gpu_local_rank_noncollective(),
        openmx_gpu_local_size_noncollective(), state->ngpu);
    color = openmx_gpu_node_color(state->node_comm,state->gpu_id);

    MPI_Comm_split(state->node_comm, color, state->node_rank, &state->gpu_group_comm);
    MPI_Comm_rank(state->gpu_group_comm, &state->gpu_group_rank);
    MPI_Comm_size(state->gpu_group_comm, &state->gpu_group_size);

    state->is_gpu_owner = (state->gpu_group_rank == 0);

#if OPENMX_GPU_HIP
    /* Match the HIP/OpenMP device selected by every other GPU path. */
#endif
    OpenMXGpuWait(OpenMXGpuSetDevice(state->gpu_id));

    state->gpu_proxy_initialized = 1;
}

/* ------------------------------------------------------------------ */
/* utilities                                                          */
/* ------------------------------------------------------------------ */

static double **DCLNO_AllocRealMatrix1B(DCLNOState *state, int n)
{
    int i;
    double **a = (double**)DCLNO_MallocArray(state, (size_t)(n + 1), sizeof(double*), "real matrix row pointers");
    for (i=0; i<=n; i++) {
        a[i] = (double*)DCLNO_MallocArray(state, (size_t)(n + 1), sizeof(double), "real matrix row");
    }
    return a;
}

static void DCLNO_FreeRealMatrix1B(DCLNOState *state, double **a, int n)
{
    int i;
    if (a==NULL) return;
    for (i=0; i<=n; i++) openmx_core_native_free(state->resources,a[i]);
    openmx_core_native_free(state->resources,a);
}

static void DCLNO_PackRealC(double **C, int num, double *buf)
{
    int i, j;
    for (i=1; i<=num; i++) {
        for (j=1; j<=num; j++) {
            buf[(i-1)*num + (j-1)] = C[i][j];
        }
    }
}

static void DCLNO_UnpackRealC(const double *buf, int num, double **C)
{
    int i, j;
    for (i=1; i<=num; i++) {
        for (j=1; j<=num; j++) {
            C[i][j] = buf[(i-1)*num + (j-1)];
        }
    }
}

static void DCLNO_CopyPackedEigvecsToC(const double *buf, int num, int num2, double **C)
{
    int i, j;

    for (j = 1; j <= num2; j++) {
        for (i = 1; i <= num; i++) {
            C[j][i] = buf[(j - 1) * num + (i - 1)];
        }
    }
}

#if OPENMX_GPU_HIP
/* a: the packed column-major matrix; the eigenvectors stay in A (the
   column layout of BLAS), a is not written */
#endif
static void DCLNO_Eigen_lapack_d_reuse(const double *a,
                                       double *ko,
                                       int n0,
                                       int EVmax,
                                       double *A,
                                       double *WORK,
                                       INTEGER *IWORK)
{
    char JOBZ[] = "V";
    char UPLO[] = "L";
    INTEGER n = n0;
    INTEGER LDA = n;
    INTEGER LWORK = 1 + 6*n + 2*n*n;
    INTEGER LIWORK = 3 + 5*n;
    INTEGER INFO;
    int i, j;

    for (i=0; i<n0; i++) {
        for (j=0; j<n0; j++) {
            /* Preserve the original triangle: the former C[row][column]
               staging followed by its row-major flattening transposed a.
               Do not switch UPLO; H can be slightly asymmetric after GEMM. */
            A[i*n0 + j] = a[j*n0 + i];
        }
    }

    F77_NAME(dsyevd,DSYEVD)(JOBZ, UPLO, &n, A, &LDA, ko,
                            WORK, &LWORK, IWORK, &LIWORK, &INFO);

    if (INFO != 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Eigen_lapack_d workspace solve failed in Divide_Conquer_LNO.c: info=%d",
                 (int)INFO);
        DCLNO_AbortWithMessage(msg);
    }

#if OPENMX_GPU_HIP
    (void)EVmax;
#endif
    for (i=EVmax; i>=1; i--) {
        ko[i] = ko[i-1];
    }
}

static void DCLNO_GpuSolver_Destroy(DCLNOState *state)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;

    if (ctx->stream != NULL) OpenMXGpuWait(OpenMXGpuStreamSynchronize(ctx->stream));
    if (ctx->d_S    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp  != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_W    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
#if OPENMX_GPU_HIP
    if (ctx->hipblas   != NULL) OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->hipblas));
#else
    if (ctx->d_info != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    if (ctx->h_work != NULL) openmx_core_native_free(state->resources,ctx->h_work);
    if (ctx->gpusolver != NULL) OpenMXSolverWait(OpenMX_Resource_SolverDestroy(state->resources,ctx->gpusolver));
    if (ctx->cublas   != NULL) OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->cublas));
#endif
    if (ctx->stream   != NULL) OpenMXGpuWait(OpenMX_Resource_StreamDestroy(state->resources,ctx->stream));

    memset(ctx, 0, sizeof(*ctx));
}

static void DCLNO_GpuSolverZ_Destroy(DCLNOState *state);

static void DCLNO_GPUProxy_Finalize(DCLNOState *state)
{
    if (!state->gpu_proxy_initialized) return;

    DCLNO_GpuSolver_Destroy(state);
    DCLNO_GpuSolverZ_Destroy(state);

    if (state->gpu_group_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&state->gpu_group_comm);
    }
    if (state->node_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&state->node_comm);
    }

    state->gpu_proxy_initialized = 0;
    state->node_comm             = MPI_COMM_NULL;
    state->gpu_group_comm        = MPI_COMM_NULL;
    state->node_rank             = 0;
    state->node_size             = 1;
    state->gpu_group_rank        = 0;
    state->gpu_group_size        = 1;
    state->ngpu                  = 0;
    state->gpu_id                = 0;
    state->is_gpu_owner          = 0;
}

#if OPENMX_GPU_HIP
/* Run-boundary reset (between -runtest/-runtestL inputs).  The proxy
   finalizer is guarded by DCLNO_gpu_proxy_initialized, and its communicator
   frees are collective; Free_Arrays() calls this on every rank at the same
   point, which satisfies that. */
static void Divide_Conquer_LNO_Release_GPU_Caches(DCLNOState *state)
{
    DCLNO_GPUProxy_Finalize(state);
}
#endif
static void DCLNO_GpuSolver_Init(DCLNOState *state)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;

    if (ctx->initialized) return;

    OpenMXGpuWait(OpenMX_Resource_StreamCreate(state->resources,&ctx->stream,OPENMX_GPU_STREAM_NONBLOCKING));
#if OPENMX_GPU_HIP
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&ctx->hipblas));
    OpenMXBlasWait(hipblasSetStream(ctx->hipblas, ctx->stream));
#else
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&ctx->cublas));
    OpenMXSolverWait(OpenMX_Resource_SolverCreate(state->resources,&ctx->gpusolver));
    OpenMXBlasWait(cublasSetStream(ctx->cublas, ctx->stream));
    OpenMXSolverWait(cusolverDnSetStream(ctx->gpusolver, ctx->stream));
#endif

    ctx->initialized = 1;
}

static void DCLNO_GpuSolver_EnsureMatrixCapacity(DCLNOState *state, int num)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t             matrix_bytes;

    if (num <= 0) {
        DCLNO_AbortWithMessage("Invalid matrix size in DCLNO_GpuSolver_EnsureMatrixCapacity.");
    }

    DCLNO_GpuSolver_Init(state);

    if (num <= ctx->max_num) return;

    if (ctx->d_S    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp  != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_W    != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
#if OPENMX_GPU_HIP
    matrix_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)num, (size_t)num,
                                                                 "GPU solver dense matrix dimensions"),
                                           sizeof(double),
                                           "GPU solver dense matrix buffer");
#else
    if (ctx->d_info != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));

    matrix_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)num, (size_t)num,
                                                                 "GPUSOLVER dense matrix dimensions"),
                                           sizeof(double),
                                           "GPUSOLVER dense matrix buffer");
#endif

    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_S,matrix_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_H,matrix_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_tmp,matrix_bytes));
#if OPENMX_GPU_HIP
    wait_hipfunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_W,DCLNO_CheckedArrayBytes((size_t)num, sizeof(double), "GPU solver eigenvalue buffer")));

    ctx->max_num = num;
}

/* Return a positive value only when the caller is to solve the host
   inputs again on the CPU: a positive INFO (no convergence) or
   DCLNO_RETRY_NO_MEMORY (MAGMA could not allocate its workspace).  Other
   negative values (rejected arguments) require a diagnostic. A wrong
   eigenpair count are fatal. */
static int DCLNO_GpuSolver_Eigen(DCLNOState *state, double *d_A, int m, int maxn, double *W)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;
    int                info = 0;
    int                mout = 0;
    char               msg[256];

    if (m <= 0 || maxn <= 0 || maxn > m || d_A == NULL || W == NULL) {
        DCLNO_AbortWithMessage("Invalid eigensolver arguments in DCLNO_GpuSolver_Eigen.");
    }

    DCLNO_GpuSolver_EnsureMatrixCapacity(state, m);
    wait_hipfunc(hipStreamSynchronize(ctx->stream));

    info = openmx_magma_dsyevdx_gpu(m, maxn, d_A, W, &mout);
    if (info == DCLNO_MAGMA_ERR_UNKNOWN) return DCLNO_RETRY_GPU_ERROR;
    if (info == DCLNO_MAGMA_ERR_HOST_ALLOC || info == DCLNO_MAGMA_ERR_DEVICE_ALLOC) {
        fprintf(stderr, "<DC-LNO> MAGMA could not allocate its workspace: info=%d n=%d requested=%d\n",
                info, m, maxn);
        fflush(stderr);
        return DCLNO_RETRY_NO_MEMORY;
    }
    if (info < 0) {
        if (DCLNO_MAGMA_ERR < info || info == DCLNO_MAGMA_ERR_ILLEGAL_VALUE)
            snprintf(msg, sizeof(msg),
                     "magma_dsyevdx_gpu rejected an argument in DC-LNO: info=%d n=%d requested=%d",
                     info, m, maxn);
        else
            snprintf(msg, sizeof(msg),
                     "magma_dsyevdx_gpu failed in DC-LNO with MAGMA error %d (from magma_init or "
                     "the solver) n=%d requested=%d", info, m, maxn);
        DCLNO_AbortWithMessage(msg);
    }
    if (info > 0) return info;
    if (mout != maxn) return DCLNO_RETRY_GPU_ERROR;
    for (int k=0;k<maxn;k++) if (!isfinite(W[k])) return DCLNO_RETRY_GPU_ERROR;
    return 0;
}

/* OPENMX_DCLNO_RETRY_TEST=1: every collinear and noncollinear GPU task
   reports a nonconvergent overlap solve after the device has solved it, so
   the CPU retry runs on the host inputs the GPU path left (a production-
   input test of that path, like the NVIDIA version's
   OPENMX_CUSOLVER_RETRY_TEST) */
static int DCLNO_RetryTest(DCLNOState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_DCLNO_RETRY_TEST, 0);
}

static void DCLNO_ReportGpuRetry(DCLNOState *state, const char *what, int info, int n, int requested)
{

    if (level_stdout < 2 && !DCLNO_RetryTest(state)) return;
    if (DCLNO_RetryTest(state)) {
        /* one line per rank is enough for the test */
        if (state->ReportGpuRetry_quiet) return;
        state->ReportGpuRetry_quiet = 1;
    }
    if (info == DCLNO_RETRY_NO_MEMORY)
        fprintf(stderr, "<DC-LNO> GPU %s eigensolve had no device memory: n=%d requested=%d; "
                "retrying on CPU.\n", what, n, requested);
    else if (info == DCLNO_RETRY_GPU_ERROR)
        fprintf(stderr, "<DC-LNO> GPU %s eigensolve returned non-finite values or failed on the device: "
                "n=%d requested=%d; retrying on CPU.\n", what, n, requested);
    else
        fprintf(stderr, "<DC-LNO> GPU %s eigensolve did not converge: info=%d n=%d requested=%d; "
                "retrying on CPU.\n", what, info, n, requested);
    fflush(stderr);
}

/* On a positive return Smat/Hmat still hold the original host matrices
   (the device works on copies and writes back only at the end); the caller
   must solve the complete generalized problem again on its CPU scratch.
   ko is scratch until success and may hold unconverged device values. */
#else
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_W,DCLNO_CheckedArrayBytes((size_t)num, sizeof(double), "GPUSOLVER eigenvalue buffer")));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_info,sizeof(int32_t)));

    ctx->max_num = num;
}

static void DCLNO_GpuSolver_EnsureWorkspace(DCLNOState *state, int m, int maxn)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;
    cusolverEigMode_t  jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t   uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t range;
    double             vl = 0.0;
    double             vu = 0.0;
    int64_t            h_meig = 0;
    size_t             d_bytes = 0;
    size_t             h_bytes = 0;
    cusolverStatus_t   status;

    if (m <= 0 || maxn <= 0 || maxn > m) {
        DCLNO_AbortWithMessage("Invalid eigensolver dimensions in DCLNO_GpuSolver_EnsureWorkspace.");
    }

    DCLNO_GpuSolver_EnsureMatrixCapacity(state, m);

    range = (m == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;

    status = cusolverDnXsyevdx_bufferSize(ctx->gpusolver, NULL, jobz, range, uplo, m,
                                               CUDA_R_64F, ctx->d_S, m, &vl, &vu, 1L, maxn,
                                               &h_meig, CUDA_R_64F, ctx->d_W, CUDA_R_64F,
                                               &d_bytes, &h_bytes);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "DC-LNO cuSOLVER workspace query failed: status=%d n=%d requested=%d",
                 (int)status, m, maxn);
        DCLNO_AbortWithMessage(msg);
    }

    if (d_bytes > ctx->d_work_bytes) {
        if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
        ctx->d_work = NULL;
        if (d_bytes > 0) {
            wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_work,d_bytes));
        }
        ctx->d_work_bytes = d_bytes;
    }

    if (h_bytes == 0) {
        if (ctx->h_work != NULL) openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = NULL;
        ctx->h_work_bytes = 0;
    }
    else if (h_bytes > ctx->h_work_bytes) {
        if (ctx->h_work != NULL) openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = DCLNO_MallocArray(state, h_bytes, 1, "GPUSOLVER host workspace");
        ctx->h_work_bytes = h_bytes;
    }
}

/* Return positive INFO only for numerical nonconvergence. API failures,
   invalid arguments and incomplete successful results are fatal. */
static int DCLNO_GpuSolver_Eigen(DCLNOState *state, double *d_A, int m, int maxn, double *W)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;
    cusolverEigMode_t  jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t   uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t range;
    double             vl = 0.0;
    double             vu = 0.0;
    int64_t            h_meig = 0;
    int32_t            info = 0;
    cusolverStatus_t   status;

    DCLNO_GpuSolver_EnsureWorkspace(state, m, maxn);

    range = (m == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;

    status = cusolverDnXsyevdx(ctx->gpusolver, NULL, jobz, range, uplo, m, CUDA_R_64F,
                                    d_A, m, &vl, &vu, 1L, maxn, &h_meig, CUDA_R_64F,
                                    ctx->d_W, CUDA_R_64F, ctx->d_work, ctx->d_work_bytes,
                                    ctx->h_work, ctx->h_work_bytes, ctx->d_info);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "DC-LNO cuSOLVER eigensolve API failed: status=%d n=%d requested=%d",
                 (int)status, m, maxn);
        DCLNO_AbortWithMessage(msg);
    }

    wait_cudafunc(cudaMemcpyAsync(W, ctx->d_W, sizeof(double) * (size_t)maxn,
                                  cudaMemcpyDeviceToHost, ctx->stream));
    wait_cudafunc(cudaMemcpyAsync(&info, ctx->d_info, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, ctx->stream));
    wait_cudafunc(cudaStreamSynchronize(ctx->stream));

    if (info < 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "DC-LNO cuSOLVER eigensolve rejected an argument: info=%d n=%d requested=%d",
                 (int)info, m, maxn);
        DCLNO_AbortWithMessage(msg);
    }
    if (info > 0) return (int)info;
    if (h_meig != (int64_t)maxn) return INT_MAX-1;
    for (int k=0;k<maxn;k++) if (!isfinite(W[k])) return INT_MAX-1;
    return 0;
}

/* On positive return Smat/Hmat still contain the original host matrices;
   the caller must retry the complete generalized solve on its CPU scratch.
   ko is scratch until success and may contain unconverged device values. */
#endif /* OPENMX_GPU_HIP */
static int DCLNO_Solve_Col_GpuSolver(DCLNOState *state, int NUM, int NUM2, double *Smat, double *Hmat, double *ko)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;
    double             alpha = 1.0;
    double             beta = 0.0;
    size_t             full_bytes;
    size_t             partial_bytes;
    int                l, info;

    if (NUM <= 0 || NUM2 <= 0 || NUM2 > NUM) {
        DCLNO_AbortWithMessage("Invalid matrix dimensions in DCLNO_Solve_Col_GpuSolver.");
    }

    full_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM,
#if OPENMX_GPU_HIP
                                                               "GPU solver full matrix dimensions"),
                                         sizeof(double),
                                         "GPU solver full matrix copy");
    partial_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM2,
                                                                  "GPU solver eigenvector dimensions"),
                                            sizeof(double),
                                            "GPU solver partial eigenvector copy");
#else
                                                               "GPUSOLVER full matrix dimensions"),
                                         sizeof(double),
                                         "GPUSOLVER full matrix copy");
    partial_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM2,
                                                                  "GPUSOLVER eigenvector dimensions"),
                                            sizeof(double),
                                            "GPUSOLVER partial eigenvector copy");
#endif

    DCLNO_GpuSolver_EnsureMatrixCapacity(state, NUM);

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_S, Smat, full_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE, ctx->stream));
    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_H, Hmat, full_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE, ctx->stream));

    info = DCLNO_GpuSolver_Eigen(state, ctx->d_S, NUM, NUM, ko + 1);
#if OPENMX_GPU_HIP
    if (info == 0 && DCLNO_RetryTest(state)) info = 1;
    if (info > 0) {
        DCLNO_ReportGpuRetry(state, "overlap", info, NUM, NUM);
#else
    if (info > 0) {
        if (2 <= level_stdout) {
            fprintf(stderr, "<DC-LNO> GPU overlap eigensolve did not converge: "
                    "info=%d n=%d; retrying on CPU.\n", info, NUM);
        }
#endif
        return info;
    }

    for (l = 1; l <= NUM; l++) {
        ko[l] = 1.0 / sqrt(fabs(ko[l]));
    }

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_W, ko + 1,
                                  DCLNO_CheckedArrayBytes((size_t)NUM, sizeof(double),
#if OPENMX_GPU_HIP
                                                          "GPU solver host-to-device eigenvalue scale"),
                                  hipMemcpyHostToDevice, ctx->stream));

    OpenMXBlasWait(hipblasDdgmm(ctx->hipblas, HIPBLAS_SIDE_RIGHT, NUM, NUM,
                              ctx->d_S, NUM, ctx->d_W, 1, ctx->d_tmp, NUM));

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, NUM, NUM, NUM, &alpha, ctx->d_H, NUM,
                                     ctx->d_tmp, NUM, &beta, ctx->d_S, NUM));

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas, HIPBLAS_OP_C, HIPBLAS_OP_N, NUM, NUM, NUM, &alpha, ctx->d_tmp, NUM,
#else
                                                          "GPUSOLVER host-to-device eigenvalue scale"),
                                  cudaMemcpyHostToDevice, ctx->stream));

    OpenMXBlasWait(cublasDdgmm(ctx->cublas, CUBLAS_SIDE_RIGHT, NUM, NUM,
                              ctx->d_S, NUM, ctx->d_W, 1, ctx->d_tmp, NUM));

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, NUM, NUM, NUM, &alpha, ctx->d_H, NUM,
                                     ctx->d_tmp, NUM, &beta, ctx->d_S, NUM));

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->cublas, CUBLAS_OP_C, CUBLAS_OP_N, NUM, NUM, NUM, &alpha, ctx->d_tmp, NUM,
#endif
                                     ctx->d_S, NUM, &beta, ctx->d_H, NUM));

    info = DCLNO_GpuSolver_Eigen(state, ctx->d_H, NUM, NUM2, ko + 1);
    if (info > 0) {
#if OPENMX_GPU_HIP
        DCLNO_ReportGpuRetry(state, "Hamiltonian", info, NUM, NUM2);
        return info;
    }

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, NUM, NUM2, NUM, &alpha, ctx->d_tmp,
#else
        if (2 <= level_stdout) {
            fprintf(stderr, "<DC-LNO> GPU Hamiltonian eigensolve did not converge: "
                    "info=%d n=%d requested=%d; retrying on CPU.\n", info, NUM, NUM2);
        }
        return info;
    }

    OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, NUM, NUM2, NUM, &alpha, ctx->d_tmp,
#endif
                                     NUM, ctx->d_H, NUM, &beta, ctx->d_S, NUM));

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(Hmat, ctx->d_S, partial_bytes,
                                  OPENMX_GPU_COPY_DEVICE_TO_HOST, ctx->stream));
    OpenMXGpuWait(OpenMXGpuStreamSynchronize(ctx->stream));
    return 0;
}

/* ------------------------------------------------------------------ */
/* local dense solve kernel (collinear)                               */
/* ------------------------------------------------------------------ */

static void DCLNO_Solve_Col_Local(DCLNOState *state, int NUM,
                                  int NUM2,
                                  double *Smat,
                                  double *Hmat,
                                  double **C,
                                  double *ko,
                                  double *Tmp,
                                  double *Eig_A,
                                  double *Eig_Work,
                                  INTEGER *Eig_IWork)
{
    int i1, j1, l;
    int owns_tmp = 0;
    double alpha, beta;
    int BM, BN, BK;

    if (Tmp == NULL) {
        Tmp = (double*)DCLNO_MallocArray(state, DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM,
                                                               "local DGEMM scratch dimensions"),
                                         sizeof(double), "local DGEMM scratch");
        owns_tmp = 1;
    }

#if OPENMX_GPU_HIP
    /* Keep the LAPACK eigenvectors packed: the former C staging copied
       each dense matrix twice on both sides of each solve. */
#else
    /* Keep LAPACK eigenvectors packed. The former C staging copied each
       dense matrix twice on both sides of each solve. */
#endif
    DCLNO_Eigen_lapack_d_reuse(Smat, ko, NUM, NUM, Eig_A, Eig_Work, Eig_IWork);

    for (l=1; l<=NUM; l++) ko[l] = 1.0/sqrt(fabs(ko[l]));

    /* Smat <- U * s^{-1/2} */
    for (j1=1; j1<=NUM; j1++) {
        for (i1=1; i1<=NUM; i1++) {
            Smat[(j1-1)*NUM + (i1-1)] = Eig_A[(j1-1)*NUM + (i1-1)]*ko[j1];
        }
    }

    /* Tmp = H * Smat */
    BM = NUM; BN = NUM; BK = NUM;
    alpha = 1.0; beta = 0.0;
    F77_NAME(dgemm,DGEMM)
    ("N","N",&BM,&BN,&BK,&alpha,
     Hmat,&BM,Smat,&BK,&beta,Tmp,&BM);

    /* Hmat = Smat^+ * Tmp */
    alpha = 1.0; beta = 0.0;
    F77_NAME(dgemm,DGEMM)
    ("C","N",&BM,&BN,&BK,&alpha,
     Smat,&BM,Tmp,&BK,&beta,Hmat,&BM);

    /* diagonalize transformed H; Eig_A already has the BLAS column layout */
    DCLNO_Eigen_lapack_d_reuse(Hmat, ko, NUM, NUM2, Eig_A, Eig_Work, Eig_IWork);

#if OPENMX_GPU_HIP
    /* Tmp(:,1:NUM2) = Smat * Eig_A(:,1:NUM2) */
#else
    /* Tmp(:,1:NUM2) = Smat * Hmat(:,1:NUM2) */
#endif
    BM = NUM; BN = NUM2; BK = NUM;
    alpha = 1.0; beta = 0.0;
    F77_NAME(dgemm,DGEMM)
    ("N","N",&BM,&BN,&BK,&alpha,
     Smat,&BM,Eig_A,&BK,&beta,Tmp,&BM);

    /* return C[eig_index][basis_index] */
    for (j1=1; j1<=NUM2; j1++) {
        memcpy(C[j1] + 1, Tmp + (size_t)(j1-1)*NUM, sizeof(double)*(size_t)NUM);
    }

    if (owns_tmp) openmx_core_native_free(state->resources,Tmp);
}

/* ------------------------------------------------------------------ */
/* GPU dense solve kernel (noncollinear)                              */
/* ------------------------------------------------------------------ */

#if OPENMX_GPU_HIP
/* the solve buffers; the stream and the handle stay */
static void DCLNO_GpuSolverZ_FreeBuffers(DCLNOState *state, DCLNO_GpuSolverZCtx *ctx)
{
#else
static void DCLNO_GpuSolverZ_Destroy(DCLNOState *state)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;

    if (!ctx->initialized) return;
#endif
    if (ctx->stream != NULL) OpenMXGpuWait(OpenMXGpuStreamSynchronize(ctx->stream));

    if (ctx->d_S != NULL)     OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)     OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)   OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_scale != NULL) OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_scale));
#if OPENMX_GPU_HIP
    openmx_core_native_free(state->resources,ctx->h_scale);

    ctx->d_S = NULL;
    ctx->d_H = NULL;
    ctx->d_tmp = NULL;
    ctx->d_scale = NULL;
    ctx->h_scale = NULL;
    ctx->max_num = 0;
}

static void DCLNO_GpuSolverZ_Destroy(DCLNOState *state)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;

    if (!ctx->initialized) return;

    DCLNO_GpuSolverZ_FreeBuffers(state, ctx);
    if (ctx->hipblas != NULL)    OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->hipblas));
    if (ctx->stream != NULL)    wait_hipfunc(OpenMX_Resource_StreamDestroy(state->resources,ctx->stream));

    memset(ctx, 0, sizeof(*ctx));
}

/* 0 when the hipBLAS handle cannot be created (a full device shows up
   there first); nothing is kept then */
static int DCLNO_GpuSolverZ_Init(DCLNOState *state)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;

    if (ctx->initialized) return 1;

    wait_hipfunc(OpenMX_Resource_StreamCreate(state->resources,&ctx->stream,hipStreamNonBlocking));
    if (OpenMX_Resource_BlasCreate(state->resources,&ctx->hipblas) != HIPBLAS_STATUS_SUCCESS) {
        openmx_gpu_consume_oom();
        ctx->hipblas = NULL;
        wait_hipfunc(OpenMX_Resource_StreamDestroy(state->resources,ctx->stream));
        ctx->stream = NULL;
        return 0;
    }
    OpenMXBlasWait(hipblasSetStream(ctx->hipblas, ctx->stream));

    ctx->initialized = 1;
    return 1;
}

/* 0 when the device has no room for the buffers (none are kept then) */
static int DCLNO_GpuSolverZ_EnsureMatrixCapacity(DCLNOState *state, int num)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    dcomplex **buffers[4];
    size_t bytes[4];
    int b;

    if (num <= 0) {
        DCLNO_AbortWithMessage("Invalid matrix size in DCLNO_GpuSolverZ_EnsureMatrixCapacity.");
    }

    if (!DCLNO_GpuSolverZ_Init(state)) return 0;

    if (num <= ctx->max_num) return 1;

    DCLNO_GpuSolverZ_FreeBuffers(state, ctx);

    buffers[0] = &ctx->d_S;
    buffers[1] = &ctx->d_H;
    buffers[2] = &ctx->d_tmp;
    buffers[3] = &ctx->d_scale;
    bytes[0] = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)num, (size_t)num,
                                                             "GPUSOLVER NC dense matrix dimensions"),
                                       sizeof(dcomplex),
                                       "GPUSOLVER NC dense matrix buffer");
    bytes[1] = bytes[0];
    bytes[2] = bytes[0];
    bytes[3] = DCLNO_CheckedArrayBytes((size_t)num, sizeof(dcomplex), "GPUSOLVER NC scale buffer");

    for (b = 0; b < 4; b++) {
        if (OpenMX_Resource_GpuMalloc(state->resources,(void**)buffers[b],bytes[b]) != hipSuccess) {
            *buffers[b] = NULL;
            openmx_gpu_consume_oom();
            DCLNO_GpuSolverZ_FreeBuffers(state, ctx);
            return 0;
        }
    }
#else
    if (ctx->d_W != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
    if (ctx->d_info != NULL)  wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    if (ctx->d_work != NULL)  wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    openmx_core_native_free(state->resources,ctx->h_work);
    openmx_core_native_free(state->resources,ctx->h_scale);
    if (ctx->gpusolver != NULL) OpenMXSolverWait(OpenMX_Resource_SolverDestroy(state->resources,ctx->gpusolver));
    if (ctx->cublas != NULL)    OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->cublas));
    if (ctx->stream != NULL)    wait_cudafunc(OpenMX_Resource_StreamDestroy(state->resources,ctx->stream));

    memset(ctx, 0, sizeof(*ctx));
}

static void DCLNO_GpuSolverZ_Init(DCLNOState *state)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;

    if (ctx->initialized) return;

    wait_cudafunc(OpenMX_Resource_StreamCreate(state->resources,&ctx->stream,cudaStreamNonBlocking));
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&ctx->cublas));
    OpenMXSolverWait(OpenMX_Resource_SolverCreate(state->resources,&ctx->gpusolver));
    OpenMXBlasWait(cublasSetStream(ctx->cublas, ctx->stream));
    OpenMXSolverWait(cusolverDnSetStream(ctx->gpusolver, ctx->stream));

    ctx->initialized = 1;
}

static void DCLNO_GpuSolverZ_EnsureMatrixCapacity(DCLNOState *state, int num)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    size_t matrix_bytes;

    if (num <= 0) {
        DCLNO_AbortWithMessage("Invalid matrix size in DCLNO_GpuSolverZ_EnsureMatrixCapacity.");
    }

    DCLNO_GpuSolverZ_Init(state);

    if (num <= ctx->max_num) return;

    if (ctx->d_S != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)   wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_scale != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_scale));
    if (ctx->d_W != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
    if (ctx->d_info != NULL)  wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    openmx_core_native_free(state->resources,ctx->h_scale);

    matrix_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)num, (size_t)num,
                                                                 "GPUSOLVER NC dense matrix dimensions"),
                                           sizeof(dcomplex),
                                           "GPUSOLVER NC dense matrix buffer");

    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_S,matrix_bytes));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_H,matrix_bytes));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_tmp,matrix_bytes));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_scale,DCLNO_CheckedArrayBytes((size_t)num, sizeof(dcomplex),
                                                     "GPUSOLVER NC scale buffer")));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_W,DCLNO_CheckedArrayBytes((size_t)num, sizeof(double),
                                                     "GPUSOLVER NC eigenvalue buffer")));
    wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_info,sizeof(int32_t)));
#endif /* OPENMX_GPU_HIP */
    ctx->h_scale = (dcomplex*)DCLNO_MallocArray(state, (size_t)num, sizeof(dcomplex),
                                                "GPUSOLVER NC host scale buffer");

    ctx->max_num = num;
#if OPENMX_GPU_HIP
    return 1;
}

/*
   Eigenpairs of the m x m Hermitian matrix d_A (lower triangle): all m
   vectors replace d_A, the lowest maxn eigenvalues go to W.  The solve is
   openmx_hipsolver_zheevd_gpu, rocSOLVER's full-spectrum zheevd behind the
   unitary phase similarity D^H A D (vectors D V) that sidesteps the ROCm
   7.2 divide-and-conquer defect: INFO 0 with NaN vectors for a matrix whose
   elements are all real (the overlap here, always; the Hamiltonian of a
   non-collinear system without spin-orbit coupling) or that is block
   diagonal (a non-magnetic one).  The zheevdx used before had no such
   check; on gfx1200 (n=400-1200) it took 1.1-2x the time of the full
   zheevd for all eigenpairs and 2.4-3.3x for 60 % of them, and with that
   range it returned wrong eigenvalues (errors of 0.9) for a matrix of
   exactly degenerate pairs at n=300 and 500.

   0 on success; a positive value when the caller is to solve the local
   problem again on the CPU: INFO or a hipSOLVER status (positive codes),
   DCLNO_RETRY_NO_MEMORY (no memory for the solver) or DCLNO_RETRY_GPU_ERROR
   (non-finite eigenpairs, MAGMA_ERR_UNKNOWN for non-finite vectors or a
   failed device call, or another MAGMA error of the wrapper's MAGMA
   retry).  A rejected argument and a wrong eigenpair count are fatal.
*/
static int DCLNO_GpuSolverZ_Eigen(DCLNOState *state, dcomplex *d_A, int m, int maxn, double *W)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    int                info, mout = 0, k;
    char               msg[256];

    if (m <= 0 || maxn <= 0 || maxn > m || d_A == NULL || W == NULL) {
        DCLNO_AbortWithMessage("Invalid eigensolver arguments in DCLNO_GpuSolverZ_Eigen.");
    }

    /* the solver runs on the null stream: d_A must be complete */
    wait_hipfunc(hipStreamSynchronize(ctx->stream));

    info = openmx_hipsolver_zheevd_gpu(m, maxn, (void*)d_A, W, &mout);
    if (info == 0) {
        for (k = 0; k < maxn; k++) {
            if (!isfinite(W[k])) return DCLNO_RETRY_GPU_ERROR;
        }
        if (mout != maxn) return DCLNO_RETRY_GPU_ERROR;
        return 0;
    }

    /* a failure returns before the solver's closing device synchronization */
    (void)hipDeviceSynchronize();
    openmx_gpu_consume_oom();
    if (info == DCLNO_MAGMA_ERR_HOST_ALLOC || info == DCLNO_MAGMA_ERR_DEVICE_ALLOC) return DCLNO_RETRY_NO_MEMORY;
    if ((DCLNO_MAGMA_ERR < info && info < 0) || info == DCLNO_MAGMA_ERR_ILLEGAL_VALUE) {
        snprintf(msg, sizeof(msg),
                 "openmx_hipsolver_zheevd_gpu rejected an argument in DC-LNO (NC): info=%d n=%d requested=%d",
                 info, m, maxn);
        DCLNO_AbortWithMessage(msg);
    }
    if (info < 0) {
        if (info != DCLNO_MAGMA_ERR_UNKNOWN) {
            fprintf(stderr, "<DC-LNO> openmx_hipsolver_zheevd_gpu failed with MAGMA error %d: n=%d requested=%d\n",
                    info, m, maxn);
            fflush(stderr);
        }
        return DCLNO_RETRY_GPU_ERROR;
    }
    return info;
}

/* A hipBLAS/GEMMul8 call of the noncollinear GPU solve that returned an
   error: the local problem goes back to the CPU like after a failed
   eigensolve, and an allocation failure keeps the remaining tasks of the
   call there. */
static int DCLNO_NonColGpuCallFailed(DCLNOState *state, const char *what, int status, int n, int requested)
{
    const int retry = (status == HIPBLAS_STATUS_ALLOC_FAILED) ? DCLNO_RETRY_NO_MEMORY
                                                              : DCLNO_RETRY_GPU_ERROR;

    (void)hipStreamSynchronize(state->gpusolverz_ctx.stream);
    openmx_gpu_consume_oom();
    if (2 <= level_stdout) {
        fprintf(stderr, "<DC-LNO> %s failed in the noncollinear GPU solve: status=%d n=%d requested=%d; "
                "retrying on CPU.\n", what, status, n, requested);
        fflush(stderr);
    }
    return retry;
}

/*
   GPU counterpart of the noncollinear per-cluster solve for
   Eigen_MPI_flag==0.  Reproduces the CPU flow, which diagonalizes the
   TRANSPOSE (= conjugate for a Hermitian matrix) of the transformed
   Hamiltonian and stores the back-transformed eigenvectors transposed
   (state-major rows with leading dimension NUM) into Hmat.

   The CPU flow transforms with T = diag(U s^{-1/2}, U s^{-1/2}) built from
   the real vectors U its solver finds for the real overlap, and the vectors
   of conj(H') = T^H conj(H) T then belong to conj(H) and S through T.  The
   phase similarity of the GPU solver returns U with complex phases (and a
   degenerate overlap eigenvalue may mix its vectors), so the back
   transformation uses conj(T), which is T for a real U: conj(T)^H S conj(T)
   = 1 because S is real, and conj(H') = conj(T)^H conj(H) conj(T).

   On a positive return (DCLNO_GpuSolverZ_Eigen's codes, also
   DCLNO_RETRY_NO_MEMORY and DCLNO_RETRY_GPU_ERROR for the buffers and the
   products) Smat and Hmat still hold the original host matrices: the device
   works on copies and writes Hmat back only at the end.  The caller then
   solves the local problem again on the CPU; ko is scratch until success.
*/
static int DCLNO_Solve_NonCol_GpuSolver(DCLNOState *state, int NUM, int NUMH, int NUM2, int rebuild_s,
#else
}

static void DCLNO_GpuSolverZ_EnsureWorkspace(DCLNOState *state, int m, int maxn)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    cusolverEigMode_t  jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t   uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t range;
    double vl = 0.0, vu = 0.0;
    int64_t h_meig = 0;
    size_t d_bytes = 0, h_bytes = 0;

    if (m <= 0 || maxn <= 0 || maxn > m) {
        DCLNO_AbortWithMessage("Invalid eigensolver dimensions in DCLNO_GpuSolverZ_EnsureWorkspace.");
    }

    range = (m == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;

    OpenMXSolverWait(cusolverDnXsyevdx_bufferSize(ctx->gpusolver, NULL, jobz, range, uplo, m,
                                               CUDA_C_64F, ctx->d_tmp, m, &vl, &vu, 1L, maxn, &h_meig,
                                               CUDA_R_64F, ctx->d_W, CUDA_C_64F, &d_bytes, &h_bytes));

    if (ctx->d_work_bytes < d_bytes) {
        if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
        ctx->d_work = NULL;
        if (0 < d_bytes) {
            wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_work,d_bytes));
        }
        ctx->d_work_bytes = d_bytes;
    }

    if (h_bytes == 0) {
        openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = NULL;
        ctx->h_work_bytes = 0;
    }
    else if (ctx->h_work_bytes < h_bytes) {
        openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = DCLNO_MallocArray(state, h_bytes, 1, "GPUSOLVER NC host workspace");
        ctx->h_work_bytes = h_bytes;
    }
}

static int DCLNO_GpuSolverZ_Eigen(DCLNOState *state, dcomplex *d_A, int m, int maxn, double *W)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    cusolverEigMode_t  jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t   uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t range;
    double vl = 0.0, vu = 0.0;
    int64_t h_meig = 0;
    int32_t info = 0;

    DCLNO_GpuSolverZ_EnsureWorkspace(state, m, maxn);

    range = (m == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;

    OpenMXSolverWait(cusolverDnXsyevdx(ctx->gpusolver, NULL, jobz, range, uplo, m, CUDA_C_64F,
                                    d_A, m, &vl, &vu, 1L, maxn, &h_meig, CUDA_R_64F, ctx->d_W,
                                    CUDA_C_64F, ctx->d_work, ctx->d_work_bytes,
                                    ctx->h_work, ctx->h_work_bytes, ctx->d_info));
    wait_cudafunc(cudaMemcpyAsync(&info, ctx->d_info, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream));
    wait_cudafunc(cudaMemcpyAsync(W, ctx->d_W,
                                  DCLNO_CheckedArrayBytes((size_t)maxn, sizeof(double),
                                                          "GPUSOLVER NC eigenvalue copy"),
                                  cudaMemcpyDeviceToHost, ctx->stream));
    wait_cudafunc(cudaStreamSynchronize(ctx->stream));

    if (info < 0) {
        fprintf(stderr, "cusolverDnXsyevdx failed in DC-LNO (NC): info=%d\n", (int)info);
        DCLNO_AbortWithMessage("cusolverDnXsyevdx (complex) failed in Divide_Conquer_LNO.c.");
    }
    if (info>0) return (int)info;
    if (h_meig!=(int64_t)maxn) return INT_MAX-1;
    for (int k=0;k<maxn;k++) if (!isfinite(W[k])) return INT_MAX-1;
    return 0;
}

/*
   GPU counterpart of the noncollinear per-cluster solve for
   Eigen_MPI_flag==0.  Reproduces the CPU flow, which diagonalizes the
   TRANSPOSE (= conjugate for a Hermitian matrix) of the transformed
   Hamiltonian and stores the back-transformed eigenvectors transposed
   (state-major rows with leading dimension NUM) into Hmat.
*/
static int DCLNO_Solve_NonCol_GpuSolver(DCLNOState *state, int NUM, int NUMH, int NUM2, int rebuild_s,
#endif /* OPENMX_GPU_HIP */
                                         const dcomplex *Smat, dcomplex *Hmat, double *ko)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;
    OpenMXGpuComplex zone  = OpenMXGpuMakeComplex(1.0, 0.0);
    OpenMXGpuComplex zzero = OpenMXGpuMakeComplex(0.0, 0.0);
    size_t full_bytes;
    int l, info;
#if OPENMX_GPU_HIP
    int status;
#endif

    if (NUM <= 0 || NUM2 <= 0 || NUM2 > NUM || 2*NUMH != NUM) {
        DCLNO_AbortWithMessage("Invalid matrix dimensions in DCLNO_Solve_NonCol_GpuSolver.");
    }
    if (!rebuild_s) {
        DCLNO_AbortWithMessage("DCLNO_Solve_NonCol_GpuSolver requires the overlap stage (LNO_recalc_flag==1).");
    }

    full_bytes = DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM,
                                                               "GPUSOLVER NC full matrix dimensions"),
                                         sizeof(dcomplex),
                                         "GPUSOLVER NC full matrix copy");

#if OPENMX_GPU_HIP
    if (!DCLNO_GpuSolverZ_EnsureMatrixCapacity(state, NUM)) {
        DCLNO_ReportGpuRetry(state, "noncollinear", DCLNO_RETRY_NO_MEMORY, NUM, NUM2);
        return DCLNO_RETRY_NO_MEMORY;
    }
#else
    DCLNO_GpuSolverZ_EnsureMatrixCapacity(state, NUM);
#endif

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_H, Hmat, full_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE, ctx->stream));

    /* diagonalize the NUMH x NUMH overlap and build the spin-doubled
       transform T = diag(U s^{-1/2}, U s^{-1/2}) in d_S */

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_tmp, Smat,
                                  DCLNO_CheckedArrayBytes(DCLNO_CheckedMulCount((size_t)NUMH, (size_t)NUMH,
                                                                                "GPUSOLVER NC overlap dimensions"),
                                                          sizeof(dcomplex),
                                                          "GPUSOLVER NC overlap copy"),
                                  OPENMX_GPU_COPY_HOST_TO_DEVICE, ctx->stream));

#if OPENMX_GPU_HIP
    info = DCLNO_GpuSolverZ_Eigen(state, ctx->d_tmp, NUMH, NUMH, ko + 1);
    if (info == 0 && DCLNO_RetryTest(state)) info = 1;
    if (info > 0) {
        DCLNO_ReportGpuRetry(state, "noncollinear overlap", info, NUMH, NUMH);
        return info;
    }
#else
    info = DCLNO_GpuSolverZ_Eigen(state, ctx->d_tmp, NUMH, NUMH, ko + 1);
    if (info) {
        if (level_stdout>=2) fprintf(stderr,"DC-LNO (NC): invalid GPU eigenpairs (info=%d), retrying on CPU.\n",info);
        return info;
    }
#endif

    for (l = 1; l <= NUMH; l++) {
        ko[l] = 1.0 / sqrt(fabs(ko[l]));
        ctx->h_scale[l-1].r = ko[l];
        ctx->h_scale[l-1].i = 0.0;
    }

    OpenMXGpuWait(OpenMXGpuMemcpyAsync(ctx->d_scale, ctx->h_scale,
                                  DCLNO_CheckedArrayBytes((size_t)NUMH, sizeof(dcomplex),
                                                          "GPUSOLVER NC scale copy"),
                                  OPENMX_GPU_COPY_HOST_TO_DEVICE, ctx->stream));

    OpenMXGpuWait(OpenMXGpuMemsetAsync(ctx->d_S, 0, full_bytes, ctx->stream));

    /* top-left block: U * s^{-1/2}, written with leading dimension NUM */
#if OPENMX_GPU_HIP
    status = hipblasZdgmm(ctx->hipblas, HIPBLAS_SIDE_RIGHT, NUMH, NUMH,
                          (hipDoubleComplex*)ctx->d_tmp, NUMH,
                          (hipDoubleComplex*)ctx->d_scale, 1,
                          (hipDoubleComplex*)ctx->d_S, NUM);
    if (status != HIPBLAS_STATUS_SUCCESS) return DCLNO_NonColGpuCallFailed(state, "hipblasZdgmm", status, NUM, NUM2);
#else
    OpenMXBlasWait(cublasZdgmm(ctx->cublas, CUBLAS_SIDE_RIGHT, NUMH, NUMH,
                              (cuDoubleComplex*)ctx->d_tmp, NUMH,
                              (cuDoubleComplex*)ctx->d_scale, 1,
                              (cuDoubleComplex*)ctx->d_S, NUM));
#endif

    /* bottom-right block: copy of the top-left block */
    OpenMXGpuWait(OpenMXGpuMemcpy2DAsync(ctx->d_S + (size_t)NUMH * (size_t)NUM + (size_t)NUMH,
                                    (size_t)NUM * sizeof(dcomplex),
                                    ctx->d_S,
                                    (size_t)NUM * sizeof(dcomplex),
                                    (size_t)NUMH * sizeof(dcomplex),
                                    (size_t)NUMH,
                                    OPENMX_GPU_COPY_DEVICE_TO_DEVICE, ctx->stream));

    /* H' = T^H * H * T */

#if OPENMX_GPU_HIP
    status = openmx_gemmul8Zgemm(ctx->hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, NUM, NUM, NUM, &zone,
                                 (hipDoubleComplex*)ctx->d_H, NUM,
                                 (hipDoubleComplex*)ctx->d_S, NUM, &zzero,
                                 (hipDoubleComplex*)ctx->d_tmp, NUM);
    if (status != HIPBLAS_STATUS_SUCCESS) return DCLNO_NonColGpuCallFailed(state, "ZGEMM H*T", status, NUM, NUM2);

    status = openmx_gemmul8Zgemm(ctx->hipblas, HIPBLAS_OP_C, HIPBLAS_OP_N, NUM, NUM, NUM, &zone,
                                 (hipDoubleComplex*)ctx->d_S, NUM,
                                 (hipDoubleComplex*)ctx->d_tmp, NUM, &zzero,
                                 (hipDoubleComplex*)ctx->d_H, NUM);
    if (status != HIPBLAS_STATUS_SUCCESS) return DCLNO_NonColGpuCallFailed(state, "ZGEMM T^H*(H*T)", status, NUM, NUM2);

    /* d_tmp = (H')^T = conj(H'), matching the CPU packing into C */
    status = hipblasZgeam(ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, NUM, NUM,
                          &zone, (hipDoubleComplex*)ctx->d_H, NUM,
                          &zzero, (hipDoubleComplex*)ctx->d_H, NUM,
                          (hipDoubleComplex*)ctx->d_tmp, NUM);
    if (status != HIPBLAS_STATUS_SUCCESS) return DCLNO_NonColGpuCallFailed(state, "hipblasZgeam", status, NUM, NUM2);

    info = DCLNO_GpuSolverZ_Eigen(state, ctx->d_tmp, NUM, NUM2, ko + 1);
    if (info > 0) {
        DCLNO_ReportGpuRetry(state, "noncollinear Hamiltonian", info, NUM, NUM2);
        return info;
    }

    /* Hmat(state, basis) = (conj(T) * V)^T = V^T * T^H, stored with ld NUM */
    status = openmx_gemmul8Zgemm(ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_C, NUM2, NUM, NUM, &zone,
                                 (hipDoubleComplex*)ctx->d_tmp, NUM,
                                 (hipDoubleComplex*)ctx->d_S, NUM, &zzero,
                                 (hipDoubleComplex*)ctx->d_H, NUM);
    if (status != HIPBLAS_STATUS_SUCCESS) return DCLNO_NonColGpuCallFailed(state, "ZGEMM V^T*T^H", status, NUM, NUM2);

    wait_hipfunc(hipMemcpyAsync(Hmat, ctx->d_H, full_bytes, hipMemcpyDeviceToHost, ctx->stream));
    wait_hipfunc(hipStreamSynchronize(ctx->stream));
    return 0;
#else
    OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, NUM, NUM, NUM, &zone,
                                      (cuDoubleComplex*)ctx->d_H, NUM,
                                      (cuDoubleComplex*)ctx->d_S, NUM, &zzero,
                                      (cuDoubleComplex*)ctx->d_tmp, NUM));

    OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, CUBLAS_OP_C, CUBLAS_OP_N, NUM, NUM, NUM, &zone,
                                      (cuDoubleComplex*)ctx->d_S, NUM,
                                      (cuDoubleComplex*)ctx->d_tmp, NUM, &zzero,
                                      (cuDoubleComplex*)ctx->d_H, NUM));

    /* d_tmp = (H')^T = conj(H'), matching the CPU packing into C */
    OpenMXBlasWait(cublasZgeam(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, NUM, NUM,
                              &zone, (cuDoubleComplex*)ctx->d_H, NUM,
                              &zzero, (cuDoubleComplex*)ctx->d_H, NUM,
                              (cuDoubleComplex*)ctx->d_tmp, NUM));

    info = DCLNO_GpuSolverZ_Eigen(state, ctx->d_tmp, NUM, NUM2, ko + 1);
    if (info) {
        if (level_stdout>=2) fprintf(stderr,"DC-LNO (NC): invalid GPU eigenpairs (info=%d), retrying on CPU.\n",info);
        return info;
    }

    /* Hmat(state, basis) = (conj(T) * V)^T = V^T * T^H, stored with ld NUM */
    OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_C, NUM2, NUM, NUM, &zone,
                                      (cuDoubleComplex*)ctx->d_tmp, NUM,
                                      (cuDoubleComplex*)ctx->d_S, NUM, &zzero,
                                      (cuDoubleComplex*)ctx->d_H, NUM));

    wait_cudafunc(cudaMemcpyAsync(Hmat, ctx->d_H, full_bytes, cudaMemcpyDeviceToHost, ctx->stream));
    wait_cudafunc(cudaStreamSynchronize(ctx->stream));
    return 0;
#endif /* OPENMX_GPU_HIP */
}

/* ------------------------------------------------------------------ */
/* per-iteration GPU memory hygiene                                   */
/* ------------------------------------------------------------------ */

static int DCLNO_GpuTurnRelease(void)
{
#if !OPENMX_GPU_HIP
    /* Releasing the GEMMul8 workspace and the solver buffers once the DC-LNO
       phase is done keeps them from occupying the shared device through the
       grid/force phases of the SCF step; opt out with
       OPENMX_DCLNO_GPU_TURN_RELEASE=0 (falls back to the band-path knob). */
#endif
    return openmx_env_flag_at(OPENMX_ENV_DCLNO_GPU_TURN_RELEASE, openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1));
}

static void DCLNO_GpuSolver_ReleaseDeviceMemory(DCLNOState *state)
{
    DCLNO_GpuSolverCtx *ctx = &state->gpusolver_ctx;

    if (!ctx->initialized) return;

    if (ctx->stream != NULL) OpenMXGpuWait(OpenMXGpuStreamSynchronize(ctx->stream));

    if (ctx->d_S != NULL)    OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)    OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)  OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_W != NULL)    OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
#if !OPENMX_GPU_HIP
    if (ctx->d_info != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
#endif

    ctx->d_S = NULL;
    ctx->d_H = NULL;
    ctx->d_tmp = NULL;
    ctx->d_W = NULL;
#if !OPENMX_GPU_HIP
    ctx->d_info = NULL;
    ctx->d_work = NULL;
    ctx->d_work_bytes = 0;
#endif
    ctx->max_num = 0;
}

static void DCLNO_GpuSolverZ_ReleaseDeviceMemory(DCLNOState *state)
{
    DCLNO_GpuSolverZCtx *ctx = &state->gpusolverz_ctx;

    if (!ctx->initialized) return;

#if OPENMX_GPU_HIP
    DCLNO_GpuSolverZ_FreeBuffers(state, ctx);
#else
    if (ctx->stream != NULL) wait_cudafunc(cudaStreamSynchronize(ctx->stream));

    if (ctx->d_S != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)   wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_scale != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_scale));
    if (ctx->d_W != NULL)     wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
    if (ctx->d_info != NULL)  wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    if (ctx->d_work != NULL)  wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    openmx_core_native_free(state->resources,ctx->h_scale);

    ctx->d_S = NULL;
    ctx->d_H = NULL;
    ctx->d_tmp = NULL;
    ctx->d_scale = NULL;
    ctx->h_scale = NULL;
    ctx->d_W = NULL;
    ctx->d_info = NULL;
    ctx->d_work = NULL;
    ctx->d_work_bytes = 0;
    ctx->max_num = 0;
#endif
}

/*
   All ranks sharing a device keep their solver buffers resident through the
   whole atom loop, so the direct per-rank dispatch only pays off when the
   combined footprint fits; otherwise ranks spin in allocation retries and
   the GPU path ends up slower than the CPU eigensolver.  Collective over
   DCLNO_gpu_group_comm.
*/
static int DCLNO_GpuGroupMemoryFits(DCLNOState *state, int max_msize, int is_complex)
{
    const size_t elem = is_complex ? sizeof(dcomplex) : sizeof(double);
    const size_t reserve = 1536ULL*1024ULL*1024ULL;
    const size_t overhead = 256ULL*1024ULL*1024ULL;
    size_t mm, need;
    size_t free_bytes = 0, total_bytes = 0;
    unsigned long long my_need, group_need = 0ULL;
    unsigned long long my_free, group_free = 0ULL;

    if (max_msize <= 0) max_msize = 1;

    mm = DCLNO_CheckedMulCount((size_t)max_msize, (size_t)max_msize, "GPU fit-check matrix count");
#if OPENMX_GPU_HIP
    /* three dense matrices plus roughly four matrix-sized eigensolver work
       areas, the GEMMul8 workspace, and per-rank HIP context overhead */
#else
    /* three dense matrices plus roughly four matrix-sized eigensolver work
       areas, the GEMMul8 workspace, and per-rank CUDA context overhead */
#endif
    need = DCLNO_CheckedMulCount(mm, 7u*elem, "GPU fit-check per-rank bytes");
    need += is_complex ? openmx_gemmul8ZWorkspaceSize(max_msize, max_msize, max_msize)
                       : openmx_gemmul8DWorkspaceSize(max_msize, max_msize, max_msize);
    need += overhead;

    if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != OPENMX_GPU_SUCCESS) {
        free_bytes = 0;
    }

    my_need = (unsigned long long)need;
    my_free = (unsigned long long)free_bytes;
    MPI_Allreduce(&my_need, &group_need, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, state->gpu_group_comm);
    MPI_Allreduce(&my_free, &group_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, state->gpu_group_comm);

    if (group_free < (unsigned long long)reserve ||
        group_need > group_free - (unsigned long long)reserve) {
        if (!state->GpuGroupMemoryFits_warned && state->gpu_group_rank == 0) {
            printf("<DC-LNO> GPU device %d: %d rank(s) would need %.3f GiB "
                   "(free %.3f GiB, reserve %.3f GiB); using the CPU eigensolver instead.\n",
                   state->gpu_id, state->gpu_group_size,
                   (double)group_need/(1024.0*1024.0*1024.0),
                   (double)group_free/(1024.0*1024.0*1024.0),
                   (double)reserve/(1024.0*1024.0*1024.0));
            fflush(stdout);
            state->GpuGroupMemoryFits_warned = 1;
        }
        return 0;
    }

    return 1;
}

/* ------------------------------------------------------------------ */
/* node-local proxy service                                           */
/* ------------------------------------------------------------------ */

#if OPENMX_GPU_HIP
/* Return this rank's retry status.  A remote task retries at its origin,
   whose CPU scratch is sized for that task rather than for the GPU owner. */
#else
/* Return this rank's retry status. A remote task retries at its origin,
   whose CPU scratch is sized for that task rather than for the GPU owner. */
#endif
static int DCLNO_GPUProxy_Col_Service(DCLNOState *state, int active,
                                       int NUM,
                                       int NUM2,
                                       double *Smat,
                                       double *Hmat,
                                       double **C,
                                       double *ko)
{
    int rank, size, src;
    int myinfo[3], *allinfo;
    int any_active = 0;
    int retry_info = 0;
    double **recv_Sbuf = NULL;
    double **recv_Hbuf = NULL;
    MPI_Request *recv_Sreq = NULL;
    MPI_Request *recv_Hreq = NULL;

    if (state->gpu_group_comm == MPI_COMM_NULL) return 0;

    MPI_Comm_rank(state->gpu_group_comm, &rank);
    MPI_Comm_size(state->gpu_group_comm, &size);

    myinfo[0] = active;
    myinfo[1] = NUM;
    myinfo[2] = NUM2;

    allinfo = (int*)DCLNO_MallocArray(state, DCLNO_CheckedMulCount(3u, (size_t)size, "GPU proxy allgather metadata count"),
                                      sizeof(int), "GPU proxy allgather metadata");
    MPI_Allgather(myinfo, 3, MPI_INT, allinfo, 3, MPI_INT, state->gpu_group_comm);

    for (src=0; src<size; src++) {
        if (allinfo[3*src + 0]) {
            any_active = 1;
            break;
        }
    }

    if (!any_active) {
        openmx_core_native_free(state->resources,allinfo);
        return 0;
    }

    if (rank == 0) {

        recv_Sbuf = (double**)DCLNO_CallocArray(state, (size_t)size, sizeof(double*), "GPU proxy S receive buffers");
        recv_Hbuf = (double**)DCLNO_CallocArray(state, (size_t)size, sizeof(double*), "GPU proxy H receive buffers");
        recv_Sreq = (MPI_Request*)DCLNO_MallocArray(state, (size_t)size, sizeof(MPI_Request), "GPU proxy S requests");
        recv_Hreq = (MPI_Request*)DCLNO_MallocArray(state, (size_t)size, sizeof(MPI_Request), "GPU proxy H requests");

        for (src = 0; src < size; src++) {
            recv_Sreq[src] = MPI_REQUEST_NULL;
            recv_Hreq[src] = MPI_REQUEST_NULL;
        }

        for (src = 1; src < size; src++) {
            int s_active = allinfo[3*src + 0];
            int s_num    = allinfo[3*src + 1];
            int s_num2   = allinfo[3*src + 2];

            if (!s_active) continue;
            if (s_num <= 0 || s_num2 <= 0 || s_num2 > s_num) {
                DCLNO_AbortWithMessage("Invalid GPU proxy task metadata in DCLNO_GPUProxy_Col_Service.");
            }

            recv_Sbuf[src] = (double*)DCLNO_MallocArray(state, DCLNO_CheckedMulCount((size_t)s_num, (size_t)s_num,
                                                                              "GPU proxy received overlap matrix dimensions"),
                                                        sizeof(double),
                                                        "GPU proxy received overlap matrix");
            recv_Hbuf[src] = (double*)DCLNO_MallocArray(state, DCLNO_CheckedMulCount((size_t)s_num, (size_t)s_num,
                                                                              "GPU proxy received Hamiltonian matrix dimensions"),
                                                        sizeof(double),
                                                        "GPU proxy received Hamiltonian matrix");

            MPI_Irecv(recv_Sbuf[src], s_num*s_num, MPI_DOUBLE, src,
                      DCLNO_PROXY_TAG_COL_S, state->gpu_group_comm, &recv_Sreq[src]);
            MPI_Irecv(recv_Hbuf[src], s_num*s_num, MPI_DOUBLE, src,
                      DCLNO_PROXY_TAG_COL_H, state->gpu_group_comm, &recv_Hreq[src]);
        }

        /* owner handles its own task first */
        if (active) {
            retry_info = DCLNO_Solve_Col_GpuSolver(state, NUM, NUM2, Smat, Hmat, ko);
            if (retry_info == 0) DCLNO_CopyPackedEigvecsToC(Hmat, NUM, NUM2, C);
        }

        /* then serve other ranks in the group */
        for (src=1; src<size; src++) {
            int s_active = allinfo[3*src + 0];
            int s_num    = allinfo[3*src + 1];
            int s_num2   = allinfo[3*src + 2];

            if (!s_active) continue;

            {
                double *Sbuf, *Hbuf;
                double *kbuf;
                int solve_info;

                MPI_Wait(&recv_Sreq[src], MPI_STATUS_IGNORE);
                MPI_Wait(&recv_Hreq[src], MPI_STATUS_IGNORE);

                Sbuf = recv_Sbuf[src];
                Hbuf = recv_Hbuf[src];
                kbuf = (double*)DCLNO_MallocArray(state, (size_t)(s_num + 2), sizeof(double),
                                                 "GPU proxy eigenvalue buffer");

                solve_info = DCLNO_Solve_Col_GpuSolver(state, s_num, s_num2, Sbuf, Hbuf, kbuf);

                MPI_Send(&solve_info, 1, MPI_INT, src,
                         DCLNO_PROXY_TAG_COL_STATUS, state->gpu_group_comm);
                if (solve_info == 0) {
                    MPI_Send(&kbuf[1], s_num2, MPI_DOUBLE, src,
                             DCLNO_PROXY_TAG_COL_EVAL, state->gpu_group_comm);
                    MPI_Send(Hbuf, s_num*s_num2, MPI_DOUBLE, src,
                             DCLNO_PROXY_TAG_COL_CVEC, state->gpu_group_comm);
                }

                openmx_core_native_free(state->resources,Sbuf);
                openmx_core_native_free(state->resources,Hbuf);
                openmx_core_native_free(state->resources,kbuf);
            }
        }

        openmx_core_native_free(state->resources,recv_Sbuf);
        openmx_core_native_free(state->resources,recv_Hbuf);
        openmx_core_native_free(state->resources,recv_Sreq);
        openmx_core_native_free(state->resources,recv_Hreq);
    }
    else if (active) {
        double *Cbuf = (double*)DCLNO_MallocArray(state, DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM2,
                                                                        "GPU proxy packed eigenvector dimensions"),
                                                  sizeof(double),
                                                  "GPU proxy packed eigenvectors");

        MPI_Send(Smat, NUM*NUM, MPI_DOUBLE, 0,
                 DCLNO_PROXY_TAG_COL_S, state->gpu_group_comm);
        MPI_Send(Hmat, NUM*NUM, MPI_DOUBLE, 0,
                 DCLNO_PROXY_TAG_COL_H, state->gpu_group_comm);

        MPI_Recv(&retry_info, 1, MPI_INT, 0,
                 DCLNO_PROXY_TAG_COL_STATUS, state->gpu_group_comm, MPI_STATUS_IGNORE);
        if (retry_info == 0) {
            MPI_Recv(&ko[1], NUM2, MPI_DOUBLE, 0,
                     DCLNO_PROXY_TAG_COL_EVAL, state->gpu_group_comm, MPI_STATUS_IGNORE);
            MPI_Recv(Cbuf, NUM*NUM2, MPI_DOUBLE, 0,
                     DCLNO_PROXY_TAG_COL_CVEC, state->gpu_group_comm, MPI_STATUS_IGNORE);

            DCLNO_CopyPackedEigvecsToC(Cbuf, NUM, NUM2, C);
        }

        openmx_core_native_free(state->resources,Cbuf);
    }

    openmx_core_native_free(state->resources,allinfo);
    return retry_info;
}

/* ------------------------------------------------------------------ */
/* public wrapper                                                     */
/* ------------------------------------------------------------------ */

double Divide_Conquer_LNO(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                          double ***** Hks, double ***** ImNL, double **** OLP0,
                          double ***** CDM, double ***** EDM, double Eele0[2], double Eele1[2], const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis)
{
    double time0;

    if (SpinP_switch == 0 || SpinP_switch == 1) {
        time0 = DC_Col(state, mode, MD_iter, SCF_iter, SucceedReadingDMfile,
                       Hks, OLP0, CDM, EDM, Eele0, Eele1, local_basis);
    }
    else if (SpinP_switch == 3) {
        time0 = DC_NonCol(state, mode, MD_iter, SCF_iter, SucceedReadingDMfile,
                          Hks, ImNL, OLP0, CDM, EDM, Eele0, Eele1, electronic, local_basis);
    }
    else {
        time0 = 0.0;
    }

    return time0;
}

/* ------------------------------------------------------------------ */
/* collinear main                                                     */
/* ------------------------------------------------------------------ */

typedef struct {
  DCLNOState *state;
  char * mode;
  int MD_iter;
  int SCF_iter;
  int SucceedReadingDMfile;
  double ***** Hks;
  double **** OLP0;
  double ***** CDM;
  double ***** EDM;
  double *Eele0;
  double *Eele1;
  const OpenMXLocalBasisViews *local_basis;
} DC_Col_arguments;
static double DC_Col_owned(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                     double ***** Hks, double **** OLP0, double ***** CDM, double ***** EDM,
                     double Eele0[2], double Eele1[2], const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *solver_owner);
static int DC_Col_operation(OpenMXSolverInvocation *owner,void *arguments,double *result)
{
  DC_Col_arguments *a=(DC_Col_arguments*)arguments;
  *result=DC_Col_owned(a->state, a->mode,a->MD_iter,a->SCF_iter,a->SucceedReadingDMfile,a->Hks,a->OLP0,a->CDM,a->EDM,a->Eele0,a->Eele1,a->local_basis,owner);
  return 1;
}
static double DC_Col(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                     double ***** Hks, double **** OLP0, double ***** CDM, double ***** EDM,
                     double Eele0[2], double Eele1[2], const OpenMXLocalBasisViews *local_basis)
{
  DC_Col_arguments arguments={state,mode,MD_iter,SCF_iter,SucceedReadingDMfile,Hks,OLP0,CDM,EDM,Eele0,Eele1,local_basis};
  return OpenMX_Solver_Run(DC_Col_operation,&arguments);
}

static double DC_Col_owned(DCLNOState *state, char * mode, int MD_iter, int SCF_iter, int SucceedReadingDMfile,
                     double ***** Hks, double **** OLP0, double ***** CDM, double ***** EDM,
                     double Eele0[2], double Eele1[2], const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *solver_owner)
{
  struct History { double *BLAS_OLP; int **LO_TC,**HO_TC; int BLAS_allocate_flag,LO_HO_allocate_flag; };
  struct History *history=(struct History*)OpenMX_Resource_State(state->resources,"DC_Col_owned",sizeof(struct History));

    int             Mc_AN, Gc_AN, i, Gi, wan, wanA, wanB, Anum;
    int             size1, size2, num, NUM, NUM2, n2, Cwan, Hwan;
    int             LNO_recalc_flag;
    int             Mi, Mj, ig, ian, j, kl, jg, jan, Bnum, m, n, spin;
    int             l, i1, j1, i2, ip, po1, k;
    int             po, loopN, tno1, tno2, h_AN, Gh_AN, iwan, jwan;
    int             MA_AN, GA_AN, GB_AN, tnoA, tnoB, ino, jno;
    long int        m_size;
    long int        size_Residues;
    double          My_TZ, TZ, sumS, sumH, FermiF;
    double          tmp1, x;
    double          My_Num_State, Num_State;
    double          Dnum, ex, ex1, coe;
    double          TStime, TEtime;
    double          My_Eele0[2], My_Eele1[2];
    double          max_x = 30.0, Erange;
    double          ChemP_MAX, ChemP_MIN, spin_degeneracy;
    double *        Sc, *Hc, *Stmp, *Htmp;
    double *        ko, **C;
    OpenMXSolverRealFieldView EVal;
    OpenMXSolverResidueView Residues;
    OpenMXSolverRealFieldView PDOS_DC;
    int *           MP, *Msize, Max_Msize;
    double *        BLAS_H, *BLAS_C, *BLAS_Tmp, *BLAS_Eig_A, *BLAS_Eig_Work;
    INTEGER *       BLAS_Eig_IWork;
    double *        tmp_array;
    double *        tmp_array2;
    int *           Snd_H_Size, *Rcv_H_Size;
    int *           Snd_S_Size, *Rcv_S_Size;
    int             numprocs0, myid0, ID, IDS, IDR, tag = 999;
    double          Stime_atom, Etime_atom;
    double          stime, etime;
    double          time0, time1, time2, time3, time6, time7, time8, time9;
    MPI_Status      stat;
    MPI_Request     request;
    int             use_gpu_accel, use_gpu_proxy;
    int             gpu_group_max_msize;
    int             group_max_atoms, atom_slot;
    int             have_local_atom, use_gpu_task, gpu_retry_info;
#if OPENMX_GPU_HIP
    int             gpu_no_memory = 0;
    int             gpu_tasks = 0;
    double          gpu_seconds = 0.0;
    int             gpu_profile = 0;
#endif
    size_t          eig_matrix_count, eig_work_count, eig_iwork_count;
    int             profile_enabled, timed;
    unsigned long long profile_hist[2 * DCLNO_PROFILE_BINS] = {0};
    int             profile_min[2] = {INT_MAX, INT_MAX}, profile_max[2] = {0, 0};
    double          profile_solve[2] = {0.0, 0.0};

    MPI_Comm_size(mpi_comm_level1, &numprocs0);
    MPI_Comm_rank(mpi_comm_level1, &myid0);

    dtime(&TStime);

    if (strcasecmp(mode, "free") == 0) {
        if (history->LO_HO_allocate_flag == 1) {
            if (history->LO_TC != NULL) {
                for (spin = 0; spin < 2; spin++) openmx_core_native_free(state->resources,history->LO_TC[spin]);
                openmx_core_native_free(state->resources,history->LO_TC);
                history->LO_TC = NULL;
            }

            if (history->HO_TC != NULL) {
                for (spin = 0; spin < 2; spin++) openmx_core_native_free(state->resources,history->HO_TC[spin]);
                openmx_core_native_free(state->resources,history->HO_TC);
                history->HO_TC = NULL;
            }

            history->LO_HO_allocate_flag = 0;
        }

        openmx_core_native_free(state->resources,history->BLAS_OLP);
        history->BLAS_OLP = NULL;
        history->BLAS_allocate_flag = 0;
        state->DC_Col_owned_firsttime = 1;

        DCLNO_GPUProxy_Finalize(state);
        openmx_gemmul8ReleaseWorkspaces();

        return 0.0;
    }

#if OPENMX_GPU_HIP
    profile_enabled = DCLNO_ProfileEnabled(state);
#else
    profile_enabled = DCLNO_ProfileEnabled();
#endif
    timed = measure_time || profile_enabled;

    time0 = 0.0;
    time1 = 0.0;
    time2 = 0.0;
    time3 = 0.0;
    time6 = 0.0;
    time7 = 0.0;
    time8 = 0.0;
    time9 = 0.0;

    use_gpu_accel = (scf_eigen_lib_flag == GPUSOLVER);
    if (use_gpu_accel) {
#if OPENMX_GPU_HIP
        gpu_profile = openmx_env_flag_at(OPENMX_ENV_DCLNO_GPU_PROFILE, 0);
#endif
        DCLNO_GPUProxy_Init(state);
    }
    use_gpu_proxy = (use_gpu_accel && DCLNO_ENABLE_SHARED_GPU_PROXY &&
                     state->gpu_group_size > 1);

#if !OPENMX_GPU_HIP
    if (state->DC_Col_owned_firsttime && myid0 == Host_ID && use_gpu_accel && 2 <= level_stdout) {
        printf("<DC-LNO> GPUSOLVER direct per-rank dispatch is enabled for local matrices with dimension >= %d on %d CUDA device(s).\n",
               DCLNO_GpuEigenThreshold(), state->ngpu);
        fflush(stdout);
    }
#endif
    size_Residues = 0;

    /****************************************************
              find the total number of electrons
    ****************************************************/

    My_TZ = 0.0;
    for (i = 1; i <= Matomnum; i++) {
        Gc_AN = M2G[i];
        wan   = WhatSpecies[Gc_AN];
        My_TZ += Spe_Core_Charge[wan];
    }

    MPI_Barrier(mpi_comm_level1);
    MPI_Allreduce(&My_TZ, &TZ, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

    /****************************************************
                    calculation of LNOs
    ****************************************************/

    LNO_recalc_flag = 1;
    if (LNO_recalc_flag == 1) {
        time0 = LNO(mode, SCF_iter, OLP0, Hks, CDM, local_basis);
    }

    /****************************************************
      allocation of LO/HO trackers
    ****************************************************/

    if (history->LO_HO_allocate_flag == 1 && SCF_iter == 1) {
        for (spin = 0; spin < 2; spin++) openmx_core_native_free(state->resources,history->LO_TC[spin]);
        openmx_core_native_free(state->resources,history->LO_TC);
        for (spin = 0; spin < 2; spin++) openmx_core_native_free(state->resources,history->HO_TC[spin]);
        openmx_core_native_free(state->resources,history->HO_TC);
        history->LO_HO_allocate_flag = 0;
    }

    if (history->LO_HO_allocate_flag == 0) {
        history->LO_TC = (int**)DCLNO_MallocArray(state, 2, sizeof(int*), "LO tracker pointers");
        history->HO_TC = (int**)DCLNO_MallocArray(state, 2, sizeof(int*), "HO tracker pointers");

        for (spin = 0; spin < 2; spin++) {
            history->LO_TC[spin] = (int*)DCLNO_MallocArray(state, (size_t)(Matomnum + 1), sizeof(int), "LO tracker");
            history->HO_TC[spin] = (int*)DCLNO_MallocArray(state, (size_t)(Matomnum + 1), sizeof(int), "HO tracker");
            for (i = 0; i <= Matomnum; i++) {
                history->LO_TC[spin][i] = 1;
                history->HO_TC[spin][i] = 1;
            }
        }

        history->LO_HO_allocate_flag = 1;
    }

    /****************************************************
      sizing
    ****************************************************/

    Msize=OpenMX_Solver_Int(solver_owner,"Msize",(size_t)(Matomnum + 1));
    Max_Msize = 0;
    m_size = 0;

    EVal=OpenMX_Solver_Field(solver_owner,(size_t)(SpinP_switch + 1),(size_t)(Matomnum + 1));
    for (spin = 0; spin <= SpinP_switch; spin++) {

        for (Mc_AN = 0; Mc_AN <= Matomnum; Mc_AN++) {

            if (Mc_AN == 0) {
                Msize[Mc_AN] = 1;
                n2 = 1;
            }
            else {
                Gc_AN = M2G[Mc_AN];
                Anum  = 1;

                for (i = 0; i <= FNAN_DCLNO[Gc_AN]; i++) {
                    Gi   = natn[Gc_AN][i];
                    wanA = WhatSpecies[Gi];
                    Anum += Spe_Total_CNO[wanA];
                }

                for (i = (FNAN_DCLNO[Gc_AN] + 1);
                     i <= (FNAN_DCLNO[Gc_AN] + SNAN_DCLNO[Gc_AN]); i++) {
                    Gi = natn[Gc_AN][i];
                    Anum += LNO_Num[Gi];
                }

                Msize[Mc_AN] = Anum - 1;
                n2           = Msize[Mc_AN] + 3;
            }

            if (Max_Msize < Msize[Mc_AN]) Max_Msize = Msize[Mc_AN];
            m_size += n2;
            OpenMX_Solver_FieldResize(EVal,spin,Mc_AN,(size_t)n2);
        }
    }

    /****************************************************
      static work array
    ****************************************************/

    if (history->BLAS_allocate_flag == 1 && LNO_recalc_flag == 1) {
        openmx_core_native_free(state->resources,history->BLAS_OLP);
        history->BLAS_allocate_flag = 0;
    }

    if (history->BLAS_allocate_flag == 0) {
        history->BLAS_OLP = (double*)DCLNO_MallocArray(state,
            DCLNO_CheckedMulCount(DCLNO_CheckedMulCount((size_t)Max_Msize, (size_t)Max_Msize,
                                                        "overlap work buffer matrix dimensions"),
                                  (size_t)(SpinP_switch + 1),
                                  "overlap work buffer spin dimensions"),
            sizeof(double), "overlap work buffer");
        history->BLAS_allocate_flag = 1;
    }

    BLAS_H=OpenMX_Solver_Real(solver_owner,"BLAS_H",DCLNO_CheckedMulCount(DCLNO_CheckedMulCount((size_t)Max_Msize, (size_t)Max_Msize,
                                                    "Hamiltonian work buffer matrix dimensions"),
                              (size_t)(SpinP_switch + 1),
                              "Hamiltonian work buffer spin dimensions"));
    BLAS_Tmp=OpenMX_Solver_Real(solver_owner,"BLAS_Tmp",DCLNO_CheckedMulCount((size_t)Max_Msize, (size_t)Max_Msize,
                              "local eigensolver scratch matrix dimensions"));
    eig_matrix_count = DCLNO_CheckedMulCount((size_t)Max_Msize, (size_t)Max_Msize,
                                             "local eigensolver LAPACK matrix dimensions");
    eig_work_count = 1 + 6*(size_t)Max_Msize + 2*eig_matrix_count;
    eig_iwork_count = 3 + 5*(size_t)Max_Msize;
    BLAS_Eig_A=OpenMX_Solver_Real(solver_owner,"BLAS_Eig_A",eig_matrix_count);
    BLAS_Eig_Work=OpenMX_Solver_Real(solver_owner,"BLAS_Eig_Work",eig_work_count);
    BLAS_Eig_IWork = (INTEGER*)OpenMX_Solver_Bytes(solver_owner,"BLAS_Eig_IWork",eig_iwork_count,sizeof(INTEGER));
    BLAS_C=OpenMX_Solver_Real(solver_owner,"BLAS_C",(size_t)(Max_Msize + 1));

    ko=OpenMX_Solver_Real(solver_owner,"ko",(size_t)(Max_Msize + 2));
    C = OpenMX_Solver_RealMatrix(solver_owner,"C",Max_Msize+2,Max_Msize+2);

    Sc=OpenMX_Solver_Real(solver_owner,"Sc",DCLNO_CheckedMulCount((size_t)List_YOUSO[7], (size_t)List_YOUSO[7],
                                                            "Sc scratch dimensions"));
    Hc=OpenMX_Solver_Real(solver_owner,"Hc",DCLNO_CheckedMulCount((size_t)List_YOUSO[7], (size_t)List_YOUSO[7],
                                                            "Hc scratch dimensions"));
    Stmp=OpenMX_Solver_Real(solver_owner,"Stmp",DCLNO_CheckedMulCount((size_t)List_YOUSO[7], (size_t)List_YOUSO[7],
                                                            "Stmp scratch dimensions"));
    Htmp=OpenMX_Solver_Real(solver_owner,"Htmp",DCLNO_CheckedMulCount((size_t)List_YOUSO[7], (size_t)List_YOUSO[7],
                                                            "Htmp scratch dimensions"));

    Snd_H_Size=OpenMX_Solver_Int(solver_owner,"Snd_H_Size",(size_t)numprocs0);
    Rcv_H_Size=OpenMX_Solver_Int(solver_owner,"Rcv_H_Size",(size_t)numprocs0);
    Snd_S_Size=OpenMX_Solver_Int(solver_owner,"Snd_S_Size",(size_t)numprocs0);
    Rcv_S_Size=OpenMX_Solver_Int(solver_owner,"Rcv_S_Size",(size_t)numprocs0);

    MP=OpenMX_Solver_Int(solver_owner,"MP",(size_t)List_YOUSO[2]);

    if (use_gpu_accel && !use_gpu_proxy &&
#if OPENMX_GPU_HIP
        !DCLNO_GpuGroupMemoryFits(state, Max_Msize >= DCLNO_GpuEigenThreshold(state) ? Max_Msize : 0, 0)) {
#else
        !DCLNO_GpuGroupMemoryFits(state, Max_Msize >= DCLNO_GpuEigenThreshold() ? Max_Msize : 0, 0)) {
#endif
        use_gpu_accel = 0;
    }

    gpu_group_max_msize = Max_Msize;
    if (use_gpu_proxy) {
        MPI_Allreduce(MPI_IN_PLACE, &gpu_group_max_msize, 1, MPI_INT, MPI_MAX, state->gpu_group_comm);
#if OPENMX_GPU_HIP
        if (state->is_gpu_owner && gpu_group_max_msize >= DCLNO_GpuEigenThreshold(state)) {
            DCLNO_GpuSolver_EnsureMatrixCapacity(state, gpu_group_max_msize);
        }
    }
    else if (use_gpu_accel && Max_Msize >= DCLNO_GpuEigenThreshold(state)) {
        DCLNO_GpuSolver_EnsureMatrixCapacity(state, Max_Msize);
#else
        if (state->is_gpu_owner && gpu_group_max_msize >= DCLNO_GpuEigenThreshold()) {
            DCLNO_GpuSolver_EnsureMatrixCapacity(state, gpu_group_max_msize);
            DCLNO_GpuSolver_EnsureWorkspace(state, gpu_group_max_msize, gpu_group_max_msize);
        }
    }
    else if (use_gpu_accel && Max_Msize >= DCLNO_GpuEigenThreshold()) {
        DCLNO_GpuSolver_EnsureMatrixCapacity(state, Max_Msize);
        DCLNO_GpuSolver_EnsureWorkspace(state, Max_Msize, Max_Msize);
#endif
    }

    /****************************************************
      allocation of Residues
    ****************************************************/

    Residues=OpenMX_Solver_Residues(solver_owner,(size_t)(SpinP_switch + 1),0,0);

    /****************************************************
      PDOS
    ****************************************************/

    PDOS_DC=OpenMX_Solver_Field(solver_owner,(size_t)(SpinP_switch + 1),(size_t)Matomnum);
    for (spin = 0; spin <= SpinP_switch; spin++) {
        for (Mc_AN = 0; Mc_AN < Matomnum; Mc_AN++) {
            OpenMX_Solver_FieldResize(PDOS_DC,spin,Mc_AN,(size_t)(Msize[Mc_AN + 1] + 3));
        }
    }

    if (state->DC_Col_owned_firsttime) {
        openmx_memory_record(state->memory_log, "Divide_Conquer_LNO(col): EVal", sizeof(double) * m_size);
        openmx_memory_record(state->memory_log, "Divide_Conquer_LNO(col): BLAS_OLP",
                    sizeof(double) * Max_Msize * Max_Msize * (SpinP_switch + 1));
        openmx_memory_record(state->memory_log, "Divide_Conquer_LNO(col): BLAS_H",
                    sizeof(double) * Max_Msize * Max_Msize * (SpinP_switch + 1));
        openmx_memory_record(state->memory_log, "Divide_Conquer_LNO(col): BLAS_C",
                    sizeof(double) * (Max_Msize + 1));
    }

    /****************************************************
     MPI of Hks
    ****************************************************/

    for (ID = 0; ID < numprocs0; ID++) {

        IDS = (myid0 + ID) % numprocs0;
        IDR = (myid0 - ID + numprocs0) % numprocs0;

        if (ID != 0) {

            if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {

                size1 = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (n = 0; n < (F_Snd_Num[IDS] + S_Snd_Num[IDS]); n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            size1 += tno1 * tno2;
                        }
                    }
                }

                Snd_H_Size[IDS] = size1;
                MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
            }
            else {
                Snd_H_Size[IDS] = 0;
            }

            if ((F_Rcv_Num[IDR] + S_Rcv_Num[IDR]) != 0) {
                MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                Rcv_H_Size[IDR] = size2;
            }
            else {
                Rcv_H_Size[IDR] = 0;
            }

            if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {
                MPI_Wait(&request, &stat);
            }
        }
        else {
            Snd_H_Size[IDS] = 0;
            Rcv_H_Size[IDR] = 0;
        }
    }

    for (ID = 0; ID < numprocs0; ID++) {

        IDS = (myid0 + ID) % numprocs0;
        IDR = (myid0 - ID + numprocs0) % numprocs0;

        if (ID != 0) {

            if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {

                size1 = Snd_H_Size[IDS];
                tmp_array=OpenMX_Solver_Real(solver_owner,"tmp_array",(size_t)size1);

                num = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (n = 0; n < (F_Snd_Num[IDS] + S_Snd_Num[IDS]); n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    tmp_array[num] = Hks[spin][Mc_AN][h_AN][i][j];
                                    num++;
                                }
                            }
                        }
                    }
                }

                MPI_Isend(tmp_array, size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
            }

            if ((F_Rcv_Num[IDR] + S_Rcv_Num[IDR]) != 0) {

                size2 = Rcv_H_Size[IDR];
                tmp_array2=OpenMX_Solver_Real(solver_owner,"tmp_array2",(size_t)size2);
                MPI_Recv(tmp_array2, size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                num = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    Mc_AN = S_TopMAN[IDR] - 1;
                    for (n = 0; n < (F_Rcv_Num[IDR] + S_Rcv_Num[IDR]); n++) {
                        Mc_AN++;
                        Gc_AN = Rcv_GAN[IDR][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];

                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    Hks[spin][Mc_AN][h_AN][i][j] = tmp_array2[num];
                                    num++;
                                }
                            }
                        }
                    }
                }

                ;
            }

            if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {
                MPI_Wait(&request, &stat);
            }
        }
    }

    /****************************************************
     MPI of OLP0 (SCF_iter==1)
    ****************************************************/

    if (SCF_iter == 1) {

        for (ID = 0; ID < numprocs0; ID++) {

            IDS = (myid0 + ID) % numprocs0;
            IDR = (myid0 - ID + numprocs0) % numprocs0;

            if (ID != 0) {

                if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {
                    size1 = 0;
                    for (n = 0; n < (F_Snd_Num[IDS] + S_Snd_Num[IDS]); n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            size1 += tno1 * tno2;
                        }
                    }

                    Snd_S_Size[IDS] = size1;
                    MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
                }
                else {
                    Snd_S_Size[IDS] = 0;
                }

                if ((F_Rcv_Num[IDR] + S_Rcv_Num[IDR]) != 0) {
                    MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                    Rcv_S_Size[IDR] = size2;
                }
                else {
                    Rcv_S_Size[IDR] = 0;
                }

                if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {
                    MPI_Wait(&request, &stat);
                }
            }
            else {
                Snd_S_Size[IDS] = 0;
                Rcv_S_Size[IDR] = 0;
            }
        }

        for (ID = 0; ID < numprocs0; ID++) {

            IDS = (myid0 + ID) % numprocs0;
            IDR = (myid0 - ID + numprocs0) % numprocs0;

            if (ID != 0) {

                if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {

                    size1 = Snd_S_Size[IDS];
                    tmp_array=OpenMX_Solver_Real(solver_owner,"tmp_array",(size_t)size1);

                    num = 0;
                    for (n = 0; n < (F_Snd_Num[IDS] + S_Snd_Num[IDS]); n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    tmp_array[num] = OLP0[Mc_AN][h_AN][i][j];
                                    num++;
                                }
                            }
                        }
                    }

                    MPI_Isend(tmp_array, size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
                }

                if ((F_Rcv_Num[IDR] + S_Rcv_Num[IDR]) != 0) {

                    size2 = Rcv_S_Size[IDR];
                    tmp_array2=OpenMX_Solver_Real(solver_owner,"tmp_array2",(size_t)size2);
                    MPI_Recv(tmp_array2, size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                    num   = 0;
                    Mc_AN = S_TopMAN[IDR] - 1;
                    for (n = 0; n < (F_Rcv_Num[IDR] + S_Rcv_Num[IDR]); n++) {
                        Mc_AN++;
                        Gc_AN = Rcv_GAN[IDR][n];
                        Cwan  = WhatSpecies[Gc_AN];
                        tno1  = Spe_Total_CNO[Cwan];

                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan  = WhatSpecies[Gh_AN];
                            tno2  = Spe_Total_CNO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    OLP0[Mc_AN][h_AN][i][j] = tmp_array2[num];
                                    num++;
                                }
                            }
                        }
                    }

                    ;
                }

                if ((F_Snd_Num[IDS] + S_Snd_Num[IDS]) != 0) {
                    MPI_Wait(&request, &stat);
                }
            }
        }
    }

    /****************************************************
      group max atom count for lock-step proxy service
    ****************************************************/

    group_max_atoms = Matomnum;
    if (use_gpu_proxy) {
        MPI_Allreduce(MPI_IN_PLACE, &group_max_atoms, 1, MPI_INT, MPI_MAX, state->gpu_group_comm);
    }

    /****************************************************
      per-atom loop
    ****************************************************/

    for (atom_slot = 1; atom_slot <= group_max_atoms; atom_slot++) {

        have_local_atom = (atom_slot <= Matomnum);

        if (have_local_atom) {
            dtime(&Stime_atom);
            if (timed) dtime(&stime);

            Mc_AN = atom_slot;
            Gc_AN = M2G[Mc_AN];
            wan   = WhatSpecies[Gc_AN];

            Anum = 1;
            for (i = 0; i <= FNAN_DCLNO[Gc_AN]; i++) {
                MP[i] = Anum;
                Gi    = natn[Gc_AN][i];
                wanA  = WhatSpecies[Gi];
                Anum += Spe_Total_CNO[wanA];
            }

            for (i = (FNAN_DCLNO[Gc_AN] + 1);
                 i <= (FNAN_DCLNO[Gc_AN] + SNAN_DCLNO[Gc_AN]); i++) {
                MP[i] = Anum;
                Gi    = natn[Gc_AN][i];
                Anum += LNO_Num[Gi];
            }

            NUM = Anum - 1;
            n2  = NUM + 3;

#define S_ref(k, i, j) history->BLAS_OLP[(k) * NUM * NUM + ((j) - 1) * NUM + ((i) - 1)]
#define H_ref(k, i, j) BLAS_H[(k) * NUM * NUM + ((j) - 1) * NUM + ((i) - 1)]

            for (spin = 0; spin <= SpinP_switch; spin++) {

                for (i = 0; i <= (FNAN_DCLNO[Gc_AN] + SNAN_DCLNO[Gc_AN]); i++) {

                    ig   = natn[Gc_AN][i];
                    iwan = WhatSpecies[ig];
                    ian  = Spe_Total_CNO[iwan];
                    ino  = LNO_Num[ig];

                    Anum = MP[i];
                    Mi   = S_G2M[ig];

                    for (j = 0; j <= (FNAN_DCLNO[Gc_AN] + SNAN_DCLNO[Gc_AN]); j++) {

                        kl   = RMI1[Mc_AN][i][j];
                        jg   = natn[Gc_AN][j];
                        jwan = WhatSpecies[jg];
                        jan  = Spe_Total_CNO[jwan];
                        jno  = LNO_Num[jg];

                        Bnum = MP[j];
                        Mj   = S_G2M[jg];

                        if (0 <= kl) {

                            if (i <= FNAN_DCLNO[Gc_AN] && j <= FNAN_DCLNO[Gc_AN]) {

                                for (m = 0; m < ian; m++) {
                                    for (n = 0; n < jan; n++) {
                                        H_ref(spin, Anum + m, Bnum + n) = Hks[spin][Mi][kl][m][n];
                                    }
                                }

                                if (LNO_recalc_flag == 1) {
                                    for (m = 0; m < ian; m++) {
                                        for (n = 0; n < jan; n++) {
                                            S_ref(spin, Anum + m, Bnum + n) = OLP0[Mi][kl][m][n];
                                        }
                                    }
                                }
                            }

                            else if (i <= FNAN_DCLNO[Gc_AN] && FNAN_DCLNO[Gc_AN] < j) {

                                for (m = 0; m < ian; m++) {
                                    for (n = 0; n < jno; n++) {
                                        sumH = 0.0;
                                        for (k = 0; k < jan; k++) {
                                            sumH += Hks[spin][Mi][kl][m][k] *
                                                    openmx_local_lno_row(local_basis, spin, Mj)[n * jan + k];
                                        }
                                        H_ref(spin, Anum + m, Bnum + n) = sumH;
                                    }
                                }

                                if (LNO_recalc_flag == 1) {
                                    for (m = 0; m < ian; m++) {
                                        for (n = 0; n < jno; n++) {
                                            sumS = 0.0;
                                            for (k = 0; k < jan; k++) {
                                                sumS += OLP0[Mi][kl][m][k] *
                                                        openmx_local_lno_row(local_basis, spin, Mj)[n * jan + k];
                                            }
                                            S_ref(spin, Anum + m, Bnum + n) = sumS;
                                        }
                                    }
                                }
                            }

                            else if (FNAN_DCLNO[Gc_AN] < i && j <= FNAN_DCLNO[Gc_AN]) {

                                for (m = 0; m < ian; m++) {
                                    for (n = 0; n < jan; n++) {
                                        Hc[n * ian + m] = Hks[spin][Mi][kl][m][n];
                                    }
                                }

                                for (m = 0; m < ino; m++) {
                                    for (n = 0; n < jan; n++) {
                                        sumH = 0.0;
                                        for (k = 0; k < ian; k++) {
                                            sumH += openmx_local_lno_row(local_basis, spin, Mi)[m * ian + k] *
                                                    Hc[n * ian + k];
                                        }
                                        H_ref(spin, Anum + m, Bnum + n) = sumH;
                                    }
                                }

                                if (LNO_recalc_flag == 1) {
                                    for (m = 0; m < ian; m++) {
                                        for (n = 0; n < jan; n++) {
                                            Sc[n * ian + m] = OLP0[Mi][kl][m][n];
                                        }
                                    }

                                    for (m = 0; m < ino; m++) {
                                        for (n = 0; n < jan; n++) {
                                            sumS = 0.0;
                                            for (k = 0; k < ian; k++) {
                                                sumS += openmx_local_lno_row(local_basis, spin, Mi)[m * ian + k] *
                                                        Sc[n * ian + k];
                                            }
                                            S_ref(spin, Anum + m, Bnum + n) = sumS;
                                        }
                                    }
                                }
                            }

                            else if (FNAN_DCLNO[Gc_AN] < i && FNAN_DCLNO[Gc_AN] < j) {

                                for (m = 0; m < ian; m++) {
                                    for (n = 0; n < jan; n++) {
                                        Hc[n * ian + m] = Hks[spin][Mi][kl][m][n];
                                    }
                                }

                                for (m = 0; m < ino; m++) {
                                    for (n = 0; n < jan; n++) {
                                        sumH = 0.0;
                                        for (k = 0; k < ian; k++) {
                                            sumH += openmx_local_lno_row(local_basis, spin, Mi)[m * ian + k] *
                                                    Hc[n * ian + k];
                                        }
                                        Htmp[m * jan + n] = sumH;
                                    }
                                }

                                for (m = 0; m < ino; m++) {
                                    for (n = 0; n < jno; n++) {
                                        sumH = 0.0;
                                        for (k = 0; k < jan; k++) {
                                            sumH += Htmp[m * jan + k] *
                                                    openmx_local_lno_row(local_basis, spin, Mj)[n * jan + k];
                                        }
                                        H_ref(spin, Anum + m, Bnum + n) = sumH;
                                    }
                                }

                                if (LNO_recalc_flag == 1) {

                                    for (m = 0; m < ian; m++) {
                                        for (n = 0; n < jan; n++) {
                                            Sc[n * ian + m] = OLP0[Mi][kl][m][n];
                                        }
                                    }

                                    for (m = 0; m < ino; m++) {
                                        for (n = 0; n < jan; n++) {
                                            sumS = 0.0;
                                            for (k = 0; k < ian; k++) {
                                                sumS += openmx_local_lno_row(local_basis, spin, Mi)[m * ian + k] *
                                                        Sc[n * ian + k];
                                            }
                                            Stmp[m * jan + n] = sumS;
                                        }
                                    }

                                    for (m = 0; m < ino; m++) {
                                        for (n = 0; n < jno; n++) {
                                            sumS = 0.0;
                                            for (k = 0; k < jan; k++) {
                                                sumS += Stmp[m * jan + k] *
                                                        openmx_local_lno_row(local_basis, spin, Mj)[n * jan + k];
                                            }
                                            S_ref(spin, Anum + m, Bnum + n) = sumS;
                                        }
                                    }
                                }
                            }
                        }
                        else {
                            int ni, nj;

                            if (i <= FNAN_DCLNO[Gc_AN] && j <= FNAN_DCLNO[Gc_AN]) {
                                ni = ian; nj = jan;
                            }
                            else if (i <= FNAN_DCLNO[Gc_AN] && FNAN_DCLNO[Gc_AN] < j) {
                                ni = ian; nj = jno;
                            }
                            else if (FNAN_DCLNO[Gc_AN] < i && j <= FNAN_DCLNO[Gc_AN]) {
                                ni = ino; nj = jan;
                            }
                            else {
                                ni = ino; nj = jno;
                            }

                            for (m = 0; m < ni; m++) {
                                for (n = 0; n < nj; n++) {
                                    H_ref(spin, Anum + m, Bnum + n) = 0.0;
                                }
                            }

                            if (LNO_recalc_flag == 1) {
                                for (m = 0; m < ni; m++) {
                                    for (n = 0; n < nj; n++) {
                                        S_ref(spin, Anum + m, Bnum + n) = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (timed) {
                dtime(&etime);
                time1 += etime - stime;
            }
        }

        /****************************************************
          spin loop: solve local dense generalized EVP
        ****************************************************/

        for (spin = 0; spin <= SpinP_switch; spin++) {

            gpu_retry_info = 0;
            if (have_local_atom) {
                Mc_AN = atom_slot;
                Gc_AN = M2G[Mc_AN];
                NUM   = Msize[Mc_AN];

                if (SCF_iter <= 2) {
                    NUM2 = NUM;
                }
                else {
                    NUM2 = history->HO_TC[spin][Mc_AN] + 100;
                    if (NUM < NUM2) NUM2 = NUM;
                    if (NUM2 < 1)   NUM2 = NUM;
                }

#if OPENMX_GPU_HIP
                /* a direct-dispatch rank whose MAGMA solve found no device
                   memory keeps its remaining tasks of this call on the CPU */
                use_gpu_task = (use_gpu_accel && NUM >= DCLNO_GpuEigenThreshold(state) &&
                                (use_gpu_proxy || !gpu_no_memory) &&
                                (use_gpu_proxy || state->is_gpu_owner ||
                                 state->gpu_group_size == 1 || DCLNO_GpuOwnerThreshold(state) == 0 ||
                                 NUM < DCLNO_GpuOwnerThreshold(state)));
#else
                use_gpu_task = (use_gpu_accel &&
                                NUM >= DCLNO_GpuEigenThreshold());
#endif

                if (profile_enabled) {
                    const int path = use_gpu_task ? 1 : 0;
                    profile_hist[path * DCLNO_PROFILE_BINS + DCLNO_ProfileBin(NUM)]++;
                    if (NUM < profile_min[path]) profile_min[path] = NUM;
                    if (NUM > profile_max[path]) profile_max[path] = NUM;
                }

                if (timed) dtime(&stime);

                if (use_gpu_task && !use_gpu_proxy) {
#if OPENMX_GPU_HIP
                    double gpu_start = 0.0, gpu_stop;
                    if (gpu_profile) dtime(&gpu_start);
#endif
                    gpu_retry_info = DCLNO_Solve_Col_GpuSolver(state, NUM, NUM2,
                                             &history->BLAS_OLP[spin * NUM * NUM],
                                             &BLAS_H[spin * NUM * NUM],
                                             ko);
                    if (gpu_retry_info == 0)
                        DCLNO_CopyPackedEigvecsToC(&BLAS_H[spin * NUM * NUM], NUM, NUM2, C);
#if OPENMX_GPU_HIP
                    else if (gpu_retry_info == DCLNO_RETRY_NO_MEMORY)
                        gpu_no_memory = 1;
                    if (gpu_profile) {
                        dtime(&gpu_stop);
                        gpu_seconds += gpu_stop - gpu_start;
                        ++gpu_tasks;
                        if (gpu_tasks == 1 || gpu_tasks % 16 == 0) {
                            printf("DCLNO_GPU rank=%d SCF=%d route=gpu-dispatch solves=%d n=%d seconds=%.3f\n",
                                   myid0, SCF_iter,
                                   gpu_tasks, NUM, gpu_seconds);
                            fflush(stdout);
                        }
                    }
#endif
                }
                else if (!use_gpu_task) {
                    DCLNO_Solve_Col_Local(state, NUM, NUM2,
                                          &history->BLAS_OLP[spin * NUM * NUM],
                                          &BLAS_H[spin * NUM * NUM],
                                          C, ko, BLAS_Tmp,
                                          BLAS_Eig_A, BLAS_Eig_Work, BLAS_Eig_IWork);
                }
            }
            else {
                NUM = 0;
                NUM2 = 0;
                use_gpu_task = 0;
            }

            if (use_gpu_proxy && state->gpu_group_size > 1) {
                gpu_retry_info = DCLNO_GPUProxy_Col_Service(state, use_gpu_task,
                                           NUM,
                                           NUM2,
                                           (have_local_atom ? &history->BLAS_OLP[spin * NUM * NUM] : NULL),
                                           (have_local_atom ? &BLAS_H[spin * NUM * NUM]   : NULL),
                                           C, ko);
            }

            if (!have_local_atom) continue;

            if (gpu_retry_info > 0) {
                /* Both direct and proxy failures retain these host inputs.
                   Retry here so remote tasks use their origin's scratch. */
                DCLNO_Solve_Col_Local(state, NUM, NUM2,
                                      &history->BLAS_OLP[spin * NUM * NUM],
                                      &BLAS_H[spin * NUM * NUM],
                                      C, ko, BLAS_Tmp,
                                      BLAS_Eig_A, BLAS_Eig_Work, BLAS_Eig_IWork);
            }

            if (timed) {
                dtime(&etime);
                time2 += etime - stime;
                if (profile_enabled) profile_solve[use_gpu_task ? 1 : 0] += etime - stime;
                if (profile_enabled && myid0 == Host_ID &&
                    (atom_slot == 1 || atom_slot % 32 == 0)) {
                    printf("<DC-LNO sample> MD=%d SCF=%d atom=%d/%d spin=%d %s n=%d requested=%d solve=%.6f s\n",
                           MD_iter, SCF_iter, atom_slot, Matomnum, spin,
                           use_gpu_task ? "GPU" : "CPU", NUM, NUM2, etime - stime);
                    fflush(stdout);
                }
            }

            if (timed) dtime(&stime);

            Mc_AN = atom_slot;
            Gc_AN = M2G[Mc_AN];
            NUM   = Msize[Mc_AN];

            {
              double *eval_row_56=openmx_solver_field_row(&EVal,spin,Mc_AN);
              for (i1 = 1; i1 <= NUM2; i1++) {
                eval_row_56[i1] = ko[i1];
            }
            }

            /* store eigenvectors in H_ref(spin,i_eig,basis) layout */
            for (i1 = 1; i1 <= NUM2; i1++) {
                for (j1 = 1; j1 <= NUM; j1++) {
                    H_ref(spin, i1, j1) = C[i1][j1];
                }
            }

            /******************************************************
              set energy window for residues
            ******************************************************/

            Erange = 10.0 / 27.2113845;

            i   = 1;
            ip  = 1;
            po1 = 0;
            do {
                if ((state->chemical->chemical_potential - Erange) < openmx_solver_field_row(&EVal,spin,Mc_AN)[i]) {
                    ip  = i;
                    po1 = 1;
                }
                i++;
            } while (po1 == 0 && i <= NUM2);

            history->LO_TC[spin][Mc_AN] = ip;

            if ((TZ / 2 - 5) < history->LO_TC[spin][Mc_AN]) history->LO_TC[spin][Mc_AN] -= 30;
            if (history->LO_TC[spin][Mc_AN] < 1) history->LO_TC[spin][Mc_AN] = 1;

            i   = 1;
            ip  = NUM2;
            po1 = 0;
            do {
                if ((state->chemical->chemical_potential + Erange) < openmx_solver_field_row(&EVal,spin,Mc_AN)[i]) {
                    ip  = i;
                    po1 = 1;
                }
                i++;
            } while (po1 == 0 && i <= NUM2);

            history->HO_TC[spin][Mc_AN] = ip;

            if (history->HO_TC[spin][Mc_AN] < (TZ / 2 + 5)) history->HO_TC[spin][Mc_AN] += 30;
            if (NUM2 < history->HO_TC[spin][Mc_AN]) history->HO_TC[spin][Mc_AN] = NUM2;

            n2 = history->HO_TC[spin][Mc_AN] - history->LO_TC[spin][Mc_AN] + 3;
            if (n2 < 1) n2 = 1;

            /******************************************************
              store residues
            ******************************************************/

            OpenMX_Solver_ResidueResize(Residues,spin,Mc_AN - 1,n2);

            wanA = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[wanA];

            {
              double *eval_row_55=openmx_solver_field_row(&EVal,spin,Mc_AN);
              for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                Gh_AN = natn[Gc_AN][h_AN];
                wanB  = WhatSpecies[Gh_AN];
                tno2  = Spe_Total_CNO[wanB];
                Bnum  = MP[h_AN];

                for (i = 0; i < tno1; i++) {
                    for (j = 0; j < tno2; j++) {

                        size_Residues += n2;
                        openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[0] = 0.0;
                        openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[1] = 0.0;

                        {
                          double *residues_row_51=openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j);
                          for (i1 = 1; i1 < history->LO_TC[spin][Mc_AN]; i1++) {
                            tmp1 = H_ref(spin, i1, 1 + i) * H_ref(spin, i1, Bnum + j);
                            residues_row_51[0] += tmp1;
                            residues_row_51[1] += tmp1 * eval_row_55[i1];
                        }
                        }

                        {
                          double *residues_row_50=openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j);
                          for (i1 = history->LO_TC[spin][Mc_AN]; i1 <= history->HO_TC[spin][Mc_AN]; i1++) {
                            i2 = i1 - history->LO_TC[spin][Mc_AN] + 2;
                            residues_row_50[i2] =
                                H_ref(spin, i1, 1 + i) * H_ref(spin, i1, Bnum + j);
                        }
                        }
                    }
                }
            }
            }

            if (timed) {
                dtime(&etime);
                time3 += etime - stime;
            }
        }

        if (have_local_atom) {
            dtime(&Etime_atom);
            time_per_atom[M2G[atom_slot]] += Etime_atom - Stime_atom;
        }
    }

    /****************************************************
      projected DOS, ChemP, CDM/EDM
    ****************************************************/

    if (strcasecmp(mode, "scf") == 0 || strcasecmp(mode, "full") == 0) {

        if (timed) dtime(&stime);

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                Gc_AN = M2G[Mc_AN];
                wanA  = WhatSpecies[Gc_AN];
                tno1  = Spe_Total_CNO[wanA];

                {
                  double *pdos_dc_row_49=openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1);
                  for (i1 = 0; i1 < (Msize[Mc_AN] + 3); i1++) {
                    pdos_dc_row_49[i1] = 0.0;
                }
                }

                {
                  double *pdos_dc_row_48=openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1);
                  for (i = 0; i < tno1; i++) {
                    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                        Gh_AN = natn[Gc_AN][h_AN];
                        wanB  = WhatSpecies[Gh_AN];
                        tno2  = Spe_Total_CNO[wanB];

                        for (j = 0; j < tno2; j++) {
                            tmp1 = OLP0[Mc_AN][h_AN][i][j];
                            pdos_dc_row_48[0] += openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[0] * tmp1;
                            pdos_dc_row_48[1] += openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[1] * tmp1;

                            {
                              double *residues_row_45=openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j);
                              for (i1 = history->LO_TC[spin][Mc_AN]; i1 <= history->HO_TC[spin][Mc_AN]; i1++) {
                                i2 = i1 - history->LO_TC[spin][Mc_AN] + 2;
                                pdos_dc_row_48[i2] +=
                                    residues_row_45[i2] * tmp1;
                            }
                            }
                        }
                    }
                }
                }
            }
        }

        if (timed) {
            dtime(&etime);
            time6 += etime - stime;
        }

        /****************************************************
          chemical potential
        ****************************************************/

        MPI_Barrier(mpi_comm_level1);
        if (timed) dtime(&stime);

        po    = 0;
        loopN = 0;
        Dnum  = 100.0;

        if (SCF_iter <= 2) {
            ChemP_MIN = -10.0;
            ChemP_MAX =  10.0;
        }
        else {
            ChemP_MIN = state->chemical->chemical_potential - 5.0;
            ChemP_MAX = state->chemical->chemical_potential + 5.0;
        }

        if      (SpinP_switch == 0) spin_degeneracy = 2.0;
        else if (SpinP_switch == 1) spin_degeneracy = 1.0;
        else                        spin_degeneracy = 1.0;

        do {
            state->chemical->chemical_potential = 0.50 * (ChemP_MAX + ChemP_MIN);
            My_Num_State = 0.0;

            for (spin = 0; spin <= SpinP_switch; spin++) {
                for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
                    My_Num_State += spin_degeneracy * openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1)[0];

                    {
                      double *eval_row_42=openmx_solver_field_row(&EVal,spin,Mc_AN);
                      double *pdos_dc_row_43=openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1);
                      for (i = history->LO_TC[spin][Mc_AN]; i <= history->HO_TC[spin][Mc_AN]; i++) {
                        i1 = i - history->LO_TC[spin][Mc_AN] + 2;
                        x  = (eval_row_42[i] - state->chemical->chemical_potential) * Beta;
                        if (x <= -max_x) x = -max_x;
                        if ( max_x <= x) x =  max_x;

                        ex  = exp(x);
                        ex1 = 1.0 + ex;
                        coe = spin_degeneracy * pdos_dc_row_43[i1];

                        My_Num_State += coe / ex1;
                    }
                    }
                }
            }

            MPI_Allreduce(&My_Num_State, &Num_State, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

            Dnum = (TZ - Num_State) - system_charge;

            if (0.0 <= Dnum) ChemP_MIN = state->chemical->chemical_potential;
            else             ChemP_MAX = state->chemical->chemical_potential;

            if (fabs(Dnum) < 1.0e-12) po = 1;

            loopN++;
        } while (po == 0 && loopN < 1000);

        if (timed) {
            dtime(&etime);
            time7 += etime - stime;
        }

        /****************************************************
          eigenenergy
        ****************************************************/

        if (timed) dtime(&stime);

        My_Eele0[0] = 0.0;
        My_Eele0[1] = 0.0;

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
                My_Eele0[spin] += openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1)[1];

                {
                  double *eval_row_40=openmx_solver_field_row(&EVal,spin,Mc_AN);
                  double *pdos_dc_row_41=openmx_solver_field_row(&PDOS_DC,spin,Mc_AN - 1);
                  for (i = history->LO_TC[spin][Mc_AN]; i <= history->HO_TC[spin][Mc_AN]; i++) {
                    i1 = i - history->LO_TC[spin][Mc_AN] + 2;
                    x  = (eval_row_40[i] - state->chemical->chemical_potential) * Beta;
                    if (x <= -max_x) x = -max_x;
                    if ( max_x <= x) x =  max_x;
                    FermiF = 1.0 / (1.0 + exp(x));

                    My_Eele0[spin] += FermiF * eval_row_40[i] *
                                      pdos_dc_row_41[i1];
                }
                }
            }
        }

        MPI_Barrier(mpi_comm_level1);
        for (spin = 0; spin <= SpinP_switch; spin++) {
            MPI_Allreduce(&My_Eele0[spin], &Eele0[spin], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
        }

        if (SpinP_switch == 0) Eele0[1] = Eele0[0];

        if (timed) {
            dtime(&etime);
            time8 += etime - stime;
        }

        /****************************************************
          CDM / EDM
        ****************************************************/

        if (timed) dtime(&stime);

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                Gc_AN = M2G[Mc_AN];
                wanA  = WhatSpecies[Gc_AN];
                tno1  = Spe_Total_CNO[wanA];

                {
                  double *eval_row_39=openmx_solver_field_row(&EVal,spin,Mc_AN);
                  for (i1 = history->LO_TC[spin][Mc_AN]; i1 <= history->HO_TC[spin][Mc_AN]; i1++) {
                    x = (eval_row_39[i1] - state->chemical->chemical_potential) * Beta;
                    if (x <= -max_x) x = -max_x;
                    if ( max_x <= x) x =  max_x;
                    BLAS_C[i1] = 1.0 / (1.0 + exp(x));
                }
                }

                {
                  double *eval_row_38=openmx_solver_field_row(&EVal,spin,Mc_AN);
                  for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    wanB  = WhatSpecies[Gh_AN];
                    tno2  = Spe_Total_CNO[wanB];

                    for (i = 0; i < tno1; i++) {
                        for (j = 0; j < tno2; j++) {

                            double sum1 = openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[0];
                            double sum2 = openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j)[1];

                            {
                              double *residues_row_34=openmx_solver_residue_row(&Residues,spin,Mc_AN - 1,h_AN,i,j);
                              for (i1 = history->LO_TC[spin][Mc_AN]; i1 <= history->HO_TC[spin][Mc_AN]; i1++) {
                                i2   = i1 - history->LO_TC[spin][Mc_AN] + 2;
                                tmp1 = BLAS_C[i1] * residues_row_34[i2];
                                sum1 += tmp1;
                                sum2 += tmp1 * eval_row_38[i1];
                            }
                            }

                            CDM[spin][Mc_AN][h_AN][i][j] = sum1;
                            EDM[spin][Mc_AN][h_AN][i][j] = sum2;
                        }
                    }
                }
                }
            }
        }

        /****************************************************
          bond energies
        ****************************************************/

        My_Eele1[0] = 0.0;
        My_Eele1[1] = 0.0;

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (MA_AN = 1; MA_AN <= Matomnum; MA_AN++) {
                GA_AN = M2G[MA_AN];
                wanA  = WhatSpecies[GA_AN];
                tnoA  = Spe_Total_CNO[wanA];

                for (j = 0; j <= FNAN[GA_AN]; j++) {
                    GB_AN = natn[GA_AN][j];
                    wanB  = WhatSpecies[GB_AN];
                    tnoB  = Spe_Total_CNO[wanB];

                    for (k = 0; k < tnoA; k++) {
                        for (l = 0; l < tnoB; l++) {
                            My_Eele1[spin] += CDM[spin][MA_AN][j][k][l] *
                                              Hks[spin][MA_AN][j][k][l];
                        }
                    }
                }
            }
        }

        MPI_Barrier(mpi_comm_level1);
        for (spin = 0; spin <= SpinP_switch; spin++) {
            MPI_Allreduce(&My_Eele1[spin], &Eele1[spin], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
        }

        if (SpinP_switch == 0) Eele1[1] = Eele1[0];

        if (timed) {
            dtime(&etime);
            time9 += etime - stime;
        }
    }

    else if (strcasecmp(mode, "dos") == 0) {
        Save_DOS_Col(state->chemical, Residues, OLP0, EVal, history->LO_TC, history->HO_TC);
    }

    if (profile_enabled) {
        const double seconds[10] = {time0, time1, time2, time3, time6, time7,
                                     time8, time9, profile_solve[0], profile_solve[1]};
        DCLNO_ProfileReport(MD_iter, SCF_iter, myid0, numprocs0,
                             profile_hist, profile_min, profile_max, seconds);
    }

    if (measure_time) {
        printf("Divide_Conquer_LNO(col) myid0=%2d time0=%7.3f time1=%7.3f time2=%7.3f time3=%7.3f time6=%7.3f time7=%7.3f time8=%7.3f time9=%7.3f\n",
               myid0, time0, time1, time2, time3, time6, time7, time8, time9);
        fflush(stdout);
    }

    if (state->DC_Col_owned_firsttime) {
        openmx_memory_record(state->memory_log, "Divide_Conquer_LNO(col): Residues", sizeof(double) * size_Residues);
    }

    /* Host workspaces are released by the C++ invocation. */

    if (SCF_iter == 2) state->DC_Col_owned_firsttime = 0;

    /* free the GEMMul8 workspace and solver buffers so the grid/force phases
       of this SCF step see the memory; handles stay alive. */
    if (use_gpu_accel && DCLNO_GpuTurnRelease()) {
        DCLNO_GpuSolver_ReleaseDeviceMemory(state);
        openmx_gemmul8ReleaseWorkspaces();
#if OPENMX_GPU_HIP
        /* Every direct-dispatch rank also owns MAGMA's separate GEMMul8
           cache. Return it before the next SCF memory check and forces. */
        magma_ozaki2_release_workspaces();
#endif
    }

    dtime(&TEtime);
    return (TEtime - TStime);
}

typedef struct {
  DCLNOState *state;
  char *mode;
  int MD_iter;
  int SCF_iter;
  int SucceedReadingDMfile;
  double *****Hks;
  double *****ImNL;
  double ****OLP0;
  double *****CDM;
  double *****EDM;
  double *Eele0;
  double *Eele1;
  const OpenMXElectronicViews *electronic;
  const OpenMXLocalBasisViews *local_basis;
} DC_NonCol_arguments;
static double DC_NonCol_owned(DCLNOState *state, char *mode,
			int MD_iter,
			int SCF_iter,
			int SucceedReadingDMfile,
			double *****Hks,
			double *****ImNL,
                        double ****OLP0,
			double *****CDM,
			double *****EDM,
			double Eele0[2], double Eele1[2], const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *solver_owner);
static int DC_NonCol_operation(OpenMXSolverInvocation *owner,void *arguments,double *result)
{
  DC_NonCol_arguments *a=(DC_NonCol_arguments*)arguments;
  *result=DC_NonCol_owned(a->state, a->mode,a->MD_iter,a->SCF_iter,a->SucceedReadingDMfile,a->Hks,a->ImNL,a->OLP0,a->CDM,a->EDM,a->Eele0,a->Eele1,a->electronic,a->local_basis,owner);
  return 1;
}
static double DC_NonCol(DCLNOState *state, char *mode,
			int MD_iter,
			int SCF_iter,
			int SucceedReadingDMfile,
			double *****Hks,
			double *****ImNL,
                        double ****OLP0,
			double *****CDM,
			double *****EDM,
			double Eele0[2], double Eele1[2], const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis)
{
  /* A spinor solve returns the complete bond energy in channel zero.
     Define the unused channel before DFT sums both entries; callers may
     reuse uninitialized or poisoned output storage on different ranks. */
  if (strcasecmp(mode,"scf")==0) {
    Eele0[1] = 0.0;
    Eele1[1] = 0.0;
  }

  DC_NonCol_arguments arguments={state,mode,MD_iter,SCF_iter,SucceedReadingDMfile,Hks,ImNL,OLP0,CDM,EDM,Eele0,Eele1,electronic,local_basis};
  return OpenMX_Solver_Run(DC_NonCol_operation,&arguments);
}

static double DC_NonCol_owned(DCLNOState *state, char *mode,
			int MD_iter,
			int SCF_iter,
			int SucceedReadingDMfile,
			double *****Hks,
			double *****ImNL,
                        double ****OLP0,
			double *****CDM,
			double *****EDM,
			double Eele0[2], double Eele1[2], const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *solver_owner)
{
  struct History { dcomplex *BLAS_OLP; int *LO_TC,*HO_TC; int BLAS_allocate_flag,LO_HO_allocate_flag; };
  struct History *history=(struct History*)OpenMX_Resource_State(state->resources,"DC_NonCol_owned",sizeof(struct History));

  double ******iDM=electronic->iDM;

  int Mc_AN,Gc_AN,i,Gi,wan,wanA,wanB,Anum;
  int size1,size2,num,NUM,NUMH,NUM2,n2,Cwan,Hwan;
  dcomplex *BLAS_H,*BLAS_C;
  OpenMXSolverComplexTensor C;
  int LNO_recalc_flag,so;
  int Mi,Mj,ig,ian,j,kl,jg,jan,Bnum,m,n,spin;
  int l,i1,j1,i2,ip,po1,m_size,ns,ne,BM,BN,BK,ni,nj;
  int po,loopN,tno1,tno2,h_AN,Gh_AN,iwan,jwan;
  int MA_AN,GA_AN,GB_AN,tnoA,tnoB,k,ino,jno,size_Residues;
  double My_TZ,TZ,sum,sumS,sumH,FermiF;
  double tmp1,tmp2,tmp3,x;
  dcomplex ctmp1,ctmp2;
  double My_Num_State,Num_State;
  double My_Num_State_1d,Num_State_1d;
  double My_Num_State_2d,Num_State_2d;
  double Dnum,g1,g2,ex,ex1,coe;
  double TStime,TEtime;
  double My_Eele0[2],My_Eele1[2];
  double max_x=30.0,Erange;
  double ChemP_MAX,ChemP_MIN,spin_degeneracy;
  double *Sc,*Stmp;
  double *Hc00r,*Hc11r,*Hc01r;
  double *Hc00i,*Hc11i,*Hc01i;
  double *Hc00r_tmp,*Hc11r_tmp,*Hc01r_tmp;
  double *Hc00i_tmp,*Hc11i_tmp,*Hc01i_tmp;
  double *ko;
  OpenMXSolverRealFieldView EVal;
  double sumH00r,sumH00i,sumH11r,sumH11i,sumH01r,sumH01i;
  OpenMXSolverResidueView Residues;
  OpenMXSolverRealFieldView PDOS_DC;
  int *MP,*Msize,Max_Msize;
  int *is1,*ie1,*is2,*ie2;
  MPI_Status *stat_send;
  MPI_Request *request_send;
  MPI_Request *request_recv;
  double *tmp_array;
  double *tmp_array2;
  int *Snd_H_Size,*Rcv_H_Size;
  int *Snd_iHNL_Size,*Rcv_iHNL_Size;
  int *Snd_S_Size,*Rcv_S_Size;
  int numprocs0,myid0,ID1,ID,IDS,IDR,tag=999;
  double Stime_atom, Etime_atom;
  double OLP_eigen_cut=Threshold_OLP_Eigen;
  double stime,etime;
  double time0,time1,time2,time3,time4;
  double time5,time6,time7,time8;
  int bcast_flag;
  int use_gpu_accel_nc,use_gpu_task_nc;
  int gpu_retry_info_nc = 0;
#if OPENMX_GPU_HIP
  int gpu_no_memory_nc = 0;
  int nc_guard_reported = 0;
#endif
  double sum1,sum2,sum4;
  int i1s, j1s;

  MPI_Status stat;
  MPI_Request request;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  size_Residues = 0;

  /* for time check */

  dtime(&TStime);

  if (measure_time){
    time0 = 0.0;
    time1 = 0.0;
    time2 = 0.0;
    time3 = 0.0;
    time4 = 0.0;
    time5 = 0.0;
    time5 = 0.0;
    time6 = 0.0;
    time7 = 0.0;
    time8 = 0.0;
  }

  /****************************************************
                      if mode==free
  ****************************************************/

  if ( strcasecmp(mode,"free")==0 ){

    openmx_core_native_free(state->resources,history->LO_TC);
    openmx_core_native_free(state->resources,history->HO_TC);
    history->LO_HO_allocate_flag = 0;
    openmx_core_native_free(state->resources,history->BLAS_OLP);
    history->BLAS_allocate_flag = 0;
    return 0.0;
  }

  /****************************************************
            find the total number of electrons
  ****************************************************/

  My_TZ = 0.0;
  for (i=1; i<=Matomnum; i++){
    Gc_AN = M2G[i];
    wan = WhatSpecies[Gc_AN];
    My_TZ += Spe_Core_Charge[wan];
  }

  /* MPI, My_TZ */

  MPI_Barrier(mpi_comm_level1);
  MPI_Allreduce(&My_TZ, &TZ, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

  /****************************************************
                 calculaiton of LNOs
  ****************************************************/

  /*
  if (MD_iter==1){
    LNO_recalc_flag = 1;
  }
  else if (SCF_iter==1 && SucceedReadingDMfile==1){
    LNO_recalc_flag = 1;
  }
  else if (SCF_iter==2 && SucceedReadingDMfile==0){
    LNO_recalc_flag = 1;
  }
  else{
    LNO_recalc_flag = 0;
  }
  */

  LNO_recalc_flag = 1;

  if (LNO_recalc_flag==1){
    time0 = LNO(mode,SCF_iter,OLP0,Hks,CDM, local_basis);
  }

  /****************************************************
     get information of MPI for eigenvalue problems
  ****************************************************/

  use_gpu_accel_nc = (scf_eigen_lib_flag == GPUSOLVER);
  if (use_gpu_accel_nc) {
    DCLNO_GPUProxy_Init(state);
  }

  if (state->DC_NonCol_owned_firsttime && myid0 == Host_ID && use_gpu_accel_nc && 2 <= level_stdout) {
#if OPENMX_GPU_HIP
    printf("<DC-LNO> GPUSOLVER direct per-rank dispatch (noncollinear) is enabled for local matrices with dimension >= %d on %d HIP device(s).\n",
           DCLNO_NonColGpuEigenThreshold(state), state->ngpu);
#else
    printf("<DC-LNO> GPUSOLVER direct per-rank dispatch (noncollinear) is enabled for local matrices with dimension >= %d on %d CUDA device(s).\n",
           DCLNO_NonColGpuEigenThreshold(), state->ngpu);
#endif
    fflush(stdout);
  }

  /* Atom assignment and the eigensolver use the same contiguous groups.
     Spinors have just one spin group per atom. Keep the single-rank GPU
     admission rule unchanged, even for one rank per atom. */
  const int Eigen_MPI_flag = atomnum<=numprocs0;
  MPI_Comm eigen_comm = MPI_COMM_SELF;
  int eigen_rank = 0, eigen_size = 1;
  int shared_atom = 0;
  const int work_count = Eigen_MPI_flag ? 1 : Matomnum;
  if (Eigen_MPI_flag) {
    const OpenMXRankGroup group = openmx_rank_group(numprocs0,atomnum,myid0);
    if (!group.size || Matomnum!=(myid0==group.root))
      OpenMX_Solver_Failure("inconsistent DC-LNO atom partition");
    if (atomnum<numprocs0) {
      if (state->atom_comm==MPI_COMM_NULL &&
          MPI_Comm_split(mpi_comm_level1,group.index,myid0,&state->atom_comm)!=MPI_SUCCESS)
        OpenMX_Solver_Failure("cannot split DC-LNO atom communicator");
      eigen_comm = state->atom_comm;
      eigen_rank = myid0 - group.root;
      eigen_size = group.size;
    }
    /* Workers need the atom index for matrix dimensions, but never acquire
       the owner's density, basis rows or global atom mapping. */
    if (eigen_rank==0) shared_atom = M2G[1];
    if (eigen_size>1 && MPI_Bcast(&shared_atom,1,MPI_INT,0,eigen_comm)!=MPI_SUCCESS)
      OpenMX_Solver_Failure("cannot broadcast DC-LNO atom index");
  }

  if (history->LO_HO_allocate_flag==1 && SCF_iter==1){
    openmx_core_native_free(state->resources,history->LO_TC);
    openmx_core_native_free(state->resources,history->HO_TC);
    history->LO_HO_allocate_flag = 0;
  }

  if (history->LO_HO_allocate_flag==0){
    history->LO_TC = (int*)openmx_core_native_malloc(state->resources,1,sizeof(int)*(work_count+1),0);
    history->HO_TC = (int*)openmx_core_native_malloc(state->resources,1,sizeof(int)*(work_count+1),0);
    history->LO_HO_allocate_flag = 1;
  }

  /****************************************************
    allocation of arrays:

    int MP[List_YOUSO[2]];
    int Msize[work_count+1];
    double EVal[work_count+1][n2];
  ****************************************************/

  Sc=OpenMX_Solver_Real(solver_owner,"Sc",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);

  Hc00r=OpenMX_Solver_Real(solver_owner,"Hc00r",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc11r=OpenMX_Solver_Real(solver_owner,"Hc11r",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc01r=OpenMX_Solver_Real(solver_owner,"Hc01r",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc00i=OpenMX_Solver_Real(solver_owner,"Hc00i",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc11i=OpenMX_Solver_Real(solver_owner,"Hc11i",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc01i=OpenMX_Solver_Real(solver_owner,"Hc01i",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);

  Hc00r_tmp=OpenMX_Solver_Real(solver_owner,"Hc00r_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc11r_tmp=OpenMX_Solver_Real(solver_owner,"Hc11r_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc01r_tmp=OpenMX_Solver_Real(solver_owner,"Hc01r_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc00i_tmp=OpenMX_Solver_Real(solver_owner,"Hc00i_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc11i_tmp=OpenMX_Solver_Real(solver_owner,"Hc11i_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);
  Hc01i_tmp=OpenMX_Solver_Real(solver_owner,"Hc01i_tmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);

  Stmp=OpenMX_Solver_Real(solver_owner,"Stmp",((size_t)1)*List_YOUSO[7]*List_YOUSO[7]);

  Snd_H_Size=OpenMX_Solver_Int(solver_owner,"Snd_H_Size",((size_t)1)*numprocs0);
  Rcv_H_Size=OpenMX_Solver_Int(solver_owner,"Rcv_H_Size",((size_t)1)*numprocs0);
  Snd_iHNL_Size=OpenMX_Solver_Int(solver_owner,"Snd_iHNL_Size",((size_t)1)*numprocs0);
  Rcv_iHNL_Size=OpenMX_Solver_Int(solver_owner,"Rcv_iHNL_Size",((size_t)1)*numprocs0);
  Snd_S_Size=OpenMX_Solver_Int(solver_owner,"Snd_S_Size",((size_t)1)*numprocs0);
  Rcv_S_Size=OpenMX_Solver_Int(solver_owner,"Rcv_S_Size",((size_t)1)*numprocs0);

  m_size = 0;
  Msize=OpenMX_Solver_Int(solver_owner,"Msize",((size_t)1)*(work_count+1));
  Max_Msize = 0;

  EVal=OpenMX_Solver_Field(solver_owner,1,((size_t)1)*(work_count+1));
  for (Mc_AN=0; Mc_AN<=work_count; Mc_AN++){

    if (Mc_AN==0){
      Gc_AN = 0;
      FNAN_DCLNO[0] = 1;
      SNAN_DCLNO[0] = 0;
      n2 = 1;
      Msize[Mc_AN] = 1;
    }
    else{

      Gc_AN = Eigen_MPI_flag ? shared_atom : M2G[Mc_AN];
      Anum = 1;

      for (i=0; i<=FNAN_DCLNO[Gc_AN]; i++){
	Gi = natn[Gc_AN][i];
	wanA = WhatSpecies[Gi];
	Anum += Spe_Total_CNO[wanA];
      }

      for (i=(FNAN_DCLNO[Gc_AN]+1); i<=(FNAN_DCLNO[Gc_AN]+SNAN_DCLNO[Gc_AN]); i++){
	Gi = natn[Gc_AN][i];
	Anum += LNO_Num[Gi];
      }

      NUM = 2*(Anum-1);
      Msize[Mc_AN] = NUM;
      n2 = NUM + 3;
    }

    if ( Max_Msize<Msize[Mc_AN] ) Max_Msize = Msize[Mc_AN];

    m_size += n2;
    OpenMX_Solver_FieldResize(EVal,0,Mc_AN,((size_t)1)*n2);
  }

  if (eigen_size>1 && MPI_Bcast(&Max_Msize,1,MPI_INT,0,eigen_comm)!=MPI_SUCCESS)
    OpenMX_Solver_Failure("cannot broadcast DC-LNO matrix size");

  if (use_gpu_accel_nc &&
#if OPENMX_GPU_HIP
      !DCLNO_GpuGroupMemoryFits(state, (Eigen_MPI_flag==0 && Max_Msize >= DCLNO_NonColGpuEigenThreshold(state)) ? Max_Msize : 0, 1)) {
#else
      !DCLNO_GpuGroupMemoryFits(state, (Eigen_MPI_flag==0 && Max_Msize >= DCLNO_NonColGpuEigenThreshold()) ? Max_Msize : 0, 1)) {
#endif
    use_gpu_accel_nc = 0;
  }

  if (history->BLAS_allocate_flag==1 && LNO_recalc_flag==1){
    openmx_core_native_free(state->resources,history->BLAS_OLP);
    history->BLAS_allocate_flag = 0;
  }

  if (history->BLAS_allocate_flag==0){
    history->BLAS_OLP = (dcomplex*)openmx_core_native_malloc(state->resources,1,sizeof(dcomplex)*Max_Msize*Max_Msize,0);
    history->BLAS_allocate_flag = 1;
  }

  BLAS_H=OpenMX_Solver_Complex(solver_owner,"BLAS_H",((size_t)1)*Max_Msize*Max_Msize);
  BLAS_C=OpenMX_Solver_Complex(solver_owner,"BLAS_C",((size_t)1)*Max_Msize*Max_Msize);

  ko=OpenMX_Solver_Real(solver_owner,"ko",((size_t)1)*(Max_Msize+2));

  C=OpenMX_Solver_ComplexView(solver_owner,"C",((size_t)1)*(Max_Msize+2),((size_t)1)*(Max_Msize+2));
  for (i=0; i<(Max_Msize+2); i++){
  }

  if (state->DC_NonCol_owned_firsttime){
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: EVal",sizeof(double)*m_size);
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: ko",  sizeof(double)*(Max_Msize+2));
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: C",   sizeof(double)*(Max_Msize+2)*(Max_Msize+2));
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: BLAS_OLP", sizeof(double)*Max_Msize*Max_Msize);
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: BLAS_H",   sizeof(double)*Max_Msize*Max_Msize);
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: BLAS_C",   sizeof(double)*Max_Msize*Max_Msize);
  }

  if (2<=level_stdout){
    for (Mc_AN=1; Mc_AN<=work_count; Mc_AN++){
        printf("<DC> myid0=%i Mc_AN=%2d Gc_AN=%2d Msize=%3d\n",
        myid0,Mc_AN,Eigen_MPI_flag ? shared_atom : M2G[Mc_AN],Msize[Mc_AN]);
    }
  }

  /****************************************************
    allocation of arrays:

    dcomplex Residues[3]
                     [work_count]
                     [FNAN[Gc_AN]+1]
                     [Spe_Total_CNO[Gc_AN]]
                     [Spe_Total_CNO[Gh_AN]]
                     [HO_TC-LO_TC+3]
  ****************************************************/

  if ( eigen_rank==0 ){

    Residues=OpenMX_Solver_Residues(solver_owner,((size_t)1)*3,0,1);
  }

  MP=OpenMX_Solver_Int(solver_owner,"MP",((size_t)1)*List_YOUSO[2]);

  /****************************************************
    allocation of arrays:

    double PDOS_DC[2][work_count+1][NUM]
  ****************************************************/

  m_size = 0;
  PDOS_DC=OpenMX_Solver_Field(solver_owner,1,((size_t)1)*work_count);
  for (Mc_AN=0; Mc_AN<work_count; Mc_AN++){

    n2 = Msize[Mc_AN+1] + 3;
    m_size += n2;
    OpenMX_Solver_FieldResize(PDOS_DC,0,Mc_AN,((size_t)1)*n2);
  }

  if (state->DC_NonCol_owned_firsttime){
  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: PDOS_DC",sizeof(double)*m_size);
  }

  /****************************************************
   MPI

   Hks
  ****************************************************/

  /***********************************
             set data size
  ************************************/

  for (ID=0; ID<numprocs0; ID++){

    IDS = (myid0 + ID) % numprocs0;
    IDR = (myid0 - ID + numprocs0) % numprocs0;

    if (ID!=0){
      tag = 999;

      /* find data size to send block data */
      if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){

        size1 = 0;
        for (spin=0; spin<=SpinP_switch; spin++){
          for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
            Mc_AN = Snd_MAN[IDS][n];
            Gc_AN = Snd_GAN[IDS][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];
            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              size1 += tno1*tno2;
	    }
          }
	}

        Snd_H_Size[IDS] = size1;
        MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
      }
      else{
        Snd_H_Size[IDS] = 0;
      }

      /* receiving of size of data */

      if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){

        MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
        Rcv_H_Size[IDR] = size2;
      }
      else{
        Rcv_H_Size[IDR] = 0;
      }

      if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0) MPI_Wait(&request,&stat);
    }
    else{
      Snd_H_Size[IDS] = 0;
      Rcv_H_Size[IDR] = 0;
    }
  }

  /***********************************
             data transfer
  ************************************/

  tag = 999;
  for (ID=0; ID<numprocs0; ID++){

    IDS = (myid0 + ID) % numprocs0;
    IDR = (myid0 - ID + numprocs0) % numprocs0;

    if (ID!=0){

      /*****************************
              sending of data
      *****************************/

      if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){

        size1 = Snd_H_Size[IDS];

        /* allocation of array */

        tmp_array=OpenMX_Solver_Real(solver_owner,"tmp_array",((size_t)1)*size1);

	if (state->DC_NonCol_owned_firsttime){
	  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: tmp_array",sizeof(double)*size1);
	}

        /* multidimentional array to vector array */

        num = 0;
        for (spin=0; spin<=SpinP_switch; spin++){
          for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
            Mc_AN = Snd_MAN[IDS][n];
            Gc_AN = Snd_GAN[IDS][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];
            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              for (i=0; i<tno1; i++){
                for (j=0; j<tno2; j++){
                  tmp_array[num] = Hks[spin][Mc_AN][h_AN][i][j];
                  num++;
                }
              }
	    }
          }
	}

        MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);

      }

      /*****************************
         receiving of block data
      *****************************/

      if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){

        size2 = Rcv_H_Size[IDR];

        /* allocation of array */
        tmp_array2=OpenMX_Solver_Real(solver_owner,"tmp_array2",((size_t)1)*size2);

	if (state->DC_NonCol_owned_firsttime){
	  openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: tmp_array2",sizeof(double)*size2);
	}

        MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

        num = 0;
        for (spin=0; spin<=SpinP_switch; spin++){
          Mc_AN = S_TopMAN[IDR] - 1;  /* S_TopMAN should be used. */
          for (n=0; n<(F_Rcv_Num[IDR]+S_Rcv_Num[IDR]); n++){
            Mc_AN++;
            Gc_AN = Rcv_GAN[IDR][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];

            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              for (i=0; i<tno1; i++){
                for (j=0; j<tno2; j++){
                  Hks[spin][Mc_AN][h_AN][i][j] = tmp_array2[num];
                  num++;
		}
	      }
	    }
	  }
	}

        /* freeing of array */
        ;
      }

      if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){
        MPI_Wait(&request,&stat);
      }
    }
  }

  /****************************************************
   MPI

   ImNL
  ****************************************************/

  /***********************************
             set data size
  ************************************/

  /* spin-orbit coupling or LDA+U */

  if (SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
      || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1){

    for (ID=0; ID<numprocs0; ID++){

      IDS = (myid0 + ID) % numprocs0;
      IDR = (myid0 - ID + numprocs0) % numprocs0;

      if (ID!=0){
	tag = 999;

	/* find data size to send block data */
	if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){

	  size1 = 0;
	  for (so=0; so<List_YOUSO[5]; so++){
	    for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
	      Mc_AN = Snd_MAN[IDS][n];
	      Gc_AN = Snd_GAN[IDS][n];
	      Cwan = WhatSpecies[Gc_AN];
	      tno1 = Spe_Total_CNO[Cwan];
	      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
		Gh_AN = natn[Gc_AN][h_AN];
		Hwan = WhatSpecies[Gh_AN];
		tno2 = Spe_Total_CNO[Hwan];
		for (i=0; i<tno1; i++){
		  for (j=0; j<tno2; j++){
		    size1++;
		  }
		}
	      }
	    }
	  }

	  Snd_iHNL_Size[IDS] = size1;
	  MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
	}
	else{
	  Snd_iHNL_Size[IDS] = 0;
	}

	/* receiving of size of data */

	if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){
	  MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
	  Rcv_iHNL_Size[IDR] = size2;
	}
	else{
	  Rcv_iHNL_Size[IDR] = 0;
	}

	if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0) MPI_Wait(&request,&stat);

      }
      else{
	Snd_iHNL_Size[IDS] = 0;
	Rcv_iHNL_Size[IDR] = 0;
      }
    }

    /***********************************
               data transfer
    ************************************/

    tag = 999;
    for (ID=0; ID<numprocs0; ID++){

      IDS = (myid0 + ID) % numprocs0;
      IDR = (myid0 - ID + numprocs0) % numprocs0;

      if (ID!=0){

	/*****************************
               sending of data
	*****************************/

	if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){

	  size1 = Snd_iHNL_Size[IDS];

	  /* allocation of array */

	  tmp_array=OpenMX_Solver_Real(solver_owner,"tmp_array",((size_t)1)*size1);

	  /* multidimentional array to vector array */

	  num = 0;
	  for (so=0; so<List_YOUSO[5]; so++){
	    for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
	      Mc_AN = Snd_MAN[IDS][n];
	      Gc_AN = Snd_GAN[IDS][n];
	      Cwan = WhatSpecies[Gc_AN];
	      tno1 = Spe_Total_CNO[Cwan];
	      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
		Gh_AN = natn[Gc_AN][h_AN];
		Hwan = WhatSpecies[Gh_AN];
		tno2 = Spe_Total_CNO[Hwan];
		for (i=0; i<tno1; i++){
		  for (j=0; j<tno2; j++){
		    tmp_array[num] = ImNL[so][Mc_AN][h_AN][i][j];
		    num++;
		  }
		}
	      }
	    }
	  }

	  MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);

	}

	/*****************************
	   receiving of block data
	*****************************/

	if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){

	  size2 = Rcv_iHNL_Size[IDR];

	  /* allocation of array */
	  tmp_array2=OpenMX_Solver_Real(solver_owner,"tmp_array2",((size_t)1)*size2);

	  MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

	  num = 0;
	  for (so=0; so<List_YOUSO[5]; so++){
	    Mc_AN = S_TopMAN[IDR] - 1;  /* S_TopMAN should be used. */
	    for (n=0; n<(F_Rcv_Num[IDR]+S_Rcv_Num[IDR]); n++){
	      Mc_AN++;
	      Gc_AN = Rcv_GAN[IDR][n];
	      Cwan = WhatSpecies[Gc_AN];
	      tno1 = Spe_Total_CNO[Cwan];

	      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
		Gh_AN = natn[Gc_AN][h_AN];
		Hwan = WhatSpecies[Gh_AN];
		tno2 = Spe_Total_CNO[Hwan];
		for (i=0; i<tno1; i++){
		  for (j=0; j<tno2; j++){
		    ImNL[so][Mc_AN][h_AN][i][j] = tmp_array2[num];
		    num++;
		  }
		}
	      }
	    }
	  }

	  /* freeing of array */
	  ;
	}

	if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){
	  MPI_Wait(&request,&stat);
	}
      }
    }
  }

  /****************************************************
   MPI

   OLP0
  ****************************************************/

  /***********************************
             set data size
  ************************************/

  if (SCF_iter==1){

    for (ID=0; ID<numprocs0; ID++){

      IDS = (myid0 + ID) % numprocs0;
      IDR = (myid0 - ID + numprocs0) % numprocs0;

      if (ID!=0){
        tag = 999;

        /* find data size to send block data */

        if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){
          size1 = 0;
          for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
            Mc_AN = Snd_MAN[IDS][n];
            Gc_AN = Snd_GAN[IDS][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];
            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              for (i=0; i<tno1; i++){
                for (j=0; j<tno2; j++){
                  size1++;
                }
              }
	    }
          }

          Snd_S_Size[IDS] = size1;
          MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
        }
        else{
          Snd_S_Size[IDS] = 0;
        }

        /* receiving of size of data */

        if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){
          MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
          Rcv_S_Size[IDR] = size2;
        }
        else{
          Rcv_S_Size[IDR] = 0;
        }

        if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0) MPI_Wait(&request,&stat);
      }
      else{
        Snd_S_Size[IDS] = 0;
        Rcv_S_Size[IDR] = 0;
      }
    }

    /***********************************
               data transfer
    ************************************/

    tag = 999;
    for (ID=0; ID<numprocs0; ID++){

      IDS = (myid0 + ID) % numprocs0;
      IDR = (myid0 - ID + numprocs0) % numprocs0;

      if (ID!=0){

        /*****************************
                sending of data
        *****************************/

        if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){

          size1 = Snd_S_Size[IDS];

          /* allocation of array */

          tmp_array=OpenMX_Solver_Real(solver_owner,"tmp_array",((size_t)1)*size1);

          /* multidimentional array to vector array */

          num = 0;

          for (n=0; n<(F_Snd_Num[IDS]+S_Snd_Num[IDS]); n++){
            Mc_AN = Snd_MAN[IDS][n];
            Gc_AN = Snd_GAN[IDS][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];
            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              for (i=0; i<tno1; i++){
                for (j=0; j<tno2; j++){
                  tmp_array[num] = OLP0[Mc_AN][h_AN][i][j];
                  num++;
                }
              }
	    }
          }

          MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
        }

        /*****************************
           receiving of block data
        *****************************/

        if ((F_Rcv_Num[IDR]+S_Rcv_Num[IDR])!=0){

          size2 = Rcv_S_Size[IDR];

         /* allocation of array */
          tmp_array2=OpenMX_Solver_Real(solver_owner,"tmp_array2",((size_t)1)*size2);

          MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

          num = 0;
          Mc_AN = S_TopMAN[IDR] - 1; /* S_TopMAN should be used. */
          for (n=0; n<(F_Rcv_Num[IDR]+S_Rcv_Num[IDR]); n++){
            Mc_AN++;
            Gc_AN = Rcv_GAN[IDR][n];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = Spe_Total_CNO[Cwan];

            for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
              Gh_AN = natn[Gc_AN][h_AN];
              Hwan = WhatSpecies[Gh_AN];
              tno2 = Spe_Total_CNO[Hwan];
              for (i=0; i<tno1; i++){
                for (j=0; j<tno2; j++){
                  OLP0[Mc_AN][h_AN][i][j] = tmp_array2[num];
                  num++;
                }
	      }
	    }
	  }

          /* freeing of array */
          ;

        }

        if ((F_Snd_Num[IDS]+S_Snd_Num[IDS])!=0){
          MPI_Wait(&request,&stat);
	}
      }
    }
  }

  /****************************************************
      Setting of Hamiltonian and overlap matrices

         MP indicates the starting position of
              atom i in arraies H and S
  ****************************************************/

  is1=OpenMX_Solver_Int(solver_owner,"is1",((size_t)1)*eigen_size);
  ie1=OpenMX_Solver_Int(solver_owner,"ie1",((size_t)1)*eigen_size);

  is2=OpenMX_Solver_Int(solver_owner,"is2",((size_t)1)*eigen_size);
  ie2=OpenMX_Solver_Int(solver_owner,"ie2",((size_t)1)*eigen_size);

  stat_send=OpenMX_Solver_Bytes(solver_owner,"stat_send",((size_t)1)*eigen_size,sizeof(MPI_Status));
  request_send=OpenMX_Solver_Bytes(solver_owner,"request_send",((size_t)1)*eigen_size,sizeof(MPI_Request));
  request_recv=OpenMX_Solver_Bytes(solver_owner,"request_recv",((size_t)1)*eigen_size,sizeof(MPI_Request));

  for (Mc_AN=1; Mc_AN<=work_count; Mc_AN++){

    dtime(&Stime_atom);
    if (measure_time) dtime(&stime);

    /***********************************************
       find the size of matrix for the atom Mc_AN
                 and set the MP vector

       Note:
         MP indicates the starting position of
              atom i in arraies H and S
    ***********************************************/

    Gc_AN = Eigen_MPI_flag ? shared_atom : M2G[Mc_AN];
    wan = WhatSpecies[Gc_AN];

    Anum = 1;
    for (i=0; i<=FNAN_DCLNO[Gc_AN]; i++){
      MP[i] = Anum;
      Gi = natn[Gc_AN][i];
      wanA = WhatSpecies[Gi];
      Anum += Spe_Total_CNO[wanA];
    }

    for (i=(FNAN_DCLNO[Gc_AN]+1); i<=(FNAN_DCLNO[Gc_AN]+SNAN_DCLNO[Gc_AN]); i++){
      MP[i] = Anum;
      Gi = natn[Gc_AN][i];
      Anum += LNO_Num[Gi];
    }

    NUM = 2*(Anum-1);
    NUMH = Anum-1;

    n2 = NUM + 3;

    /*
    if (myid0==0){
      printf("QQQ0 %2d %2d\n",FNAN[Gc_AN],SNAN[Gc_AN]);
      printf("QQQ1 %2d %2d\n",FNAN_DCLNO[Gc_AN],SNAN_DCLNO[Gc_AN]);
      printf("QQQ2 %2d\n",NUM);
    }
    */

    /* define S_ref(i,j) and H_ref(i,j) */

#define SNC_ref(i,j)  history->BLAS_OLP[(j-1)*NUMH+(i-1)]
#define SNC2_ref(i,j) history->BLAS_OLP[(j-1)*NUM+(i-1)]
#define HNC_ref(i,j)  BLAS_H[(j-1)*NUM+(i-1)]

    if (!openmx_eigenvector_ranges(NUM,eigen_size,is1,ie1,eigen_size))
      OpenMX_Solver_Failure("invalid DC-LNO eigenvector range");

    /*****************************************************
        construct cluster full matrices of Hamiltonian
              and overlap for the atom Mc_AN
    *****************************************************/

    if ( eigen_rank==0 ){

      for (i=0; i<=(FNAN_DCLNO[Gc_AN]+SNAN_DCLNO[Gc_AN]); i++){

	ig = natn[Gc_AN][i];
	iwan = WhatSpecies[ig];
	ian = Spe_Total_CNO[iwan];
	ino = LNO_Num[ig];

	Anum = MP[i];
	Mi = S_G2M[ig];

	for (j=0; j<=(FNAN_DCLNO[Gc_AN]+SNAN_DCLNO[Gc_AN]); j++){

	  kl = RMI1[Mc_AN][i][j];
	  jg = natn[Gc_AN][j];
	  jwan = WhatSpecies[jg];
	  jan = Spe_Total_CNO[jwan];
	  jno = LNO_Num[jg];

	  Bnum = MP[j];
	  Mj = S_G2M[jg];

	  if (0<=kl){

            /* i<=FNAN_DCLNO[Gc_AN] && j<=FNAN_DCLNO[Gc_AN] */

	    if ( i<=FNAN_DCLNO[Gc_AN] && j<=FNAN_DCLNO[Gc_AN] ){

	      /* non-spin-orbit coupling and non-LDA+U */
	      if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
		  && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    HNC_ref(Anum+m,     Bnum+n     ).r = Hks[0][Mi][kl][m][n];
		    HNC_ref(Anum+m,     Bnum+n     ).i = 0.0;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = Hks[1][Mi][kl][m][n];
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = 0.0;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = Hks[2][Mi][kl][m][n];
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = Hks[3][Mi][kl][m][n];
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      /* spin-orbit coupling or LDA+U */
	      else {
		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){

		    /*
                    if ( Gc_AN==1 && (Anum+m)==1 && (Bnum+n)==5 ){
                      printf("GGG1 Gc_AN=%2d i=%2d j=%2d Mi=%2d ig=%2d kl=%2d %15.12f\n",
                              Gc_AN,i,j,Mi,ig,kl,Hks[0][Mi][kl][m][n]);
		    }
		    */

		    HNC_ref(Anum+m,     Bnum+n     ).r =  Hks[0][Mi][kl][m][n];
		    HNC_ref(Anum+m,     Bnum+n     ).i = ImNL[0][Mi][kl][m][n];
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r =  Hks[1][Mi][kl][m][n];
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = ImNL[1][Mi][kl][m][n];
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r =  Hks[2][Mi][kl][m][n];
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i =  Hks[3][Mi][kl][m][n] + ImNL[2][Mi][kl][m][n];
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      if (LNO_recalc_flag==1){
		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    SNC_ref(Anum+m, Bnum+n).r = OLP0[Mi][kl][m][n];
		    SNC_ref(Anum+m, Bnum+n).i = 0.0;
		  }
		}
	      }
	    }

            /* i<=FNAN_DCLNO[Gc_AN] && FNAN_DCLNO[Gc_AN]<j */

	    else if ( i<=FNAN_DCLNO[Gc_AN] && FNAN_DCLNO[Gc_AN]<j ){

	      /* non-spin-orbit coupling and non-LDA+U */
	      if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
		  && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){

		for (m=0; m<ian; m++){
		  for (n=0; n<jno; n++){

		    sumH00r = 0.0;
		    sumH11r = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<jan; k++){
		      sumH00r += Hks[0][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11r += Hks[1][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01r += Hks[2][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01i += Hks[3][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = 0.0;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = 0.0;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      /* spin-orbit coupling or LDA+U */
	      else {
		for (m=0; m<ian; m++){
		  for (n=0; n<jno; n++){

		    sumH00r = 0.0;
		    sumH00i = 0.0;
		    sumH11r = 0.0;
		    sumH11i = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<jan; k++){
		      sumH00r +=  Hks[0][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH00i += ImNL[0][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11r +=  Hks[1][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11i += ImNL[1][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01r +=  Hks[2][Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01i += (Hks[3][Mi][kl][m][k]+ImNL[2][Mi][kl][m][k])*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = sumH00i;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = sumH11i;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      if (LNO_recalc_flag==1){
		for (m=0; m<ian; m++){
		  for (n=0; n<jno; n++){
		    sumS = 0.0;
		    for (k=0; k<jan; k++){
		      sumS += OLP0[Mi][kl][m][k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    SNC_ref(Anum+m, Bnum+n).r = sumS;
		    SNC_ref(Anum+m, Bnum+n).i = 0.0;
		  }
		}
	      }
	    }

            /* FNAN_DCLNO[Gc_AN]<i && j<=FNAN_DCLNO[Gc_AN] */

	    else if ( FNAN_DCLNO[Gc_AN]<i && j<=FNAN_DCLNO[Gc_AN] ){

	      /* non-spin-orbit coupling and non-LDA+U */
	      if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
		  && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Hc00r[n*ian+m] = Hks[0][Mi][kl][m][n];
		    Hc11r[n*ian+m] = Hks[1][Mi][kl][m][n];
		    Hc01r[n*ian+m] = Hks[2][Mi][kl][m][n];
		    Hc01i[n*ian+m] = Hks[3][Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){

		    sumH00r = 0.0;
		    sumH11r = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<ian; k++){
		      sumH00r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00r[n*ian+k];
		      sumH11r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11r[n*ian+k];
		      sumH01r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01r[n*ian+k];
		      sumH01i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01i[n*ian+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = 0.0;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = 0.0;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      /* spin-orbit coupling or LDA+U */
	      else {

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Hc00r[n*ian+m] =  Hks[0][Mi][kl][m][n];
		    Hc00i[n*ian+m] = ImNL[0][Mi][kl][m][n];
		    Hc11r[n*ian+m] =  Hks[1][Mi][kl][m][n];
		    Hc11i[n*ian+m] = ImNL[1][Mi][kl][m][n];
		    Hc01r[n*ian+m] =  Hks[2][Mi][kl][m][n];
		    Hc01i[n*ian+m] =  Hks[3][Mi][kl][m][n] + ImNL[2][Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){

		    sumH00r = 0.0;
		    sumH00i = 0.0;
		    sumH11r = 0.0;
		    sumH11i = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<ian; k++){
		      sumH00r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00r[n*ian+k];
		      sumH00i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00i[n*ian+k];
		      sumH11r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11r[n*ian+k];
		      sumH11i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11i[n*ian+k];
		      sumH01r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01r[n*ian+k];
		      sumH01i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01i[n*ian+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = sumH00i;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = sumH11i;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      if (LNO_recalc_flag==1){
		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Sc[n*ian+m] = OLP0[Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){
		    sumS = 0.0;
		    for (k=0; k<ian; k++){
		      sumS += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Sc[n*ian+k];
		    }

		    SNC_ref(Anum+m, Bnum+n).r = sumS;
		    SNC_ref(Anum+m, Bnum+n).i = 0.0;
		  }
		}
	      }
	    }

            /* FNAN_DCLNO[Gc_AN]<i && FNAN_DCLNO[Gc_AN]<j */

	    else if ( FNAN_DCLNO[Gc_AN]<i && FNAN_DCLNO[Gc_AN]<j ){

	      /* non-spin-orbit coupling and non-LDA+U */
	      if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
		  && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Hc00r[n*ian+m] = Hks[0][Mi][kl][m][n];
		    Hc11r[n*ian+m] = Hks[1][Mi][kl][m][n];
		    Hc01r[n*ian+m] = Hks[2][Mi][kl][m][n];
		    Hc01i[n*ian+m] = Hks[3][Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){

		    sumH00r = 0.0;
		    sumH11r = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<ian; k++){
		      sumH00r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00r[n*ian+k];
		      sumH11r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11r[n*ian+k];
		      sumH01r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01r[n*ian+k];
		      sumH01i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01i[n*ian+k];
		    }

		    Hc00r_tmp[m*jan+n] = sumH00r;
		    Hc11r_tmp[m*jan+n] = sumH11r;
		    Hc01r_tmp[m*jan+n] = sumH01r;
		    Hc01i_tmp[m*jan+n] = sumH01i;
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jno; n++){

		    sumH00r = 0.0;
		    sumH11r = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<jan; k++){
		      sumH00r += Hc00r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11r += Hc11r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01r += Hc01r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01i += Hc01i_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = 0.0;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = 0.0;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      /* spin-orbit coupling or LDA+U */
	      else {

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Hc00r[n*ian+m] =  Hks[0][Mi][kl][m][n];
		    Hc00i[n*ian+m] = ImNL[0][Mi][kl][m][n];
		    Hc11r[n*ian+m] =  Hks[1][Mi][kl][m][n];
		    Hc11i[n*ian+m] = ImNL[1][Mi][kl][m][n];
		    Hc01r[n*ian+m] =  Hks[2][Mi][kl][m][n];
		    Hc01i[n*ian+m] =  Hks[3][Mi][kl][m][n] + ImNL[2][Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){

		    sumH00r = 0.0;
		    sumH00i = 0.0;
		    sumH11r = 0.0;
		    sumH11i = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<ian; k++){
		      sumH00r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00r[n*ian+k];
		      sumH00i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc00i[n*ian+k];
		      sumH11r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11r[n*ian+k];
		      sumH11i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc11i[n*ian+k];
		      sumH01r += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01r[n*ian+k];
		      sumH01i += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Hc01i[n*ian+k];
		    }

		    Hc00r_tmp[m*jan+n] = sumH00r;
		    Hc00i_tmp[m*jan+n] = sumH00i;
		    Hc11r_tmp[m*jan+n] = sumH11r;
		    Hc11i_tmp[m*jan+n] = sumH11i;
		    Hc01r_tmp[m*jan+n] = sumH01r;
		    Hc01i_tmp[m*jan+n] = sumH01i;
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jno; n++){

		    sumH00r = 0.0;
		    sumH00i = 0.0;
		    sumH11r = 0.0;
		    sumH11i = 0.0;
		    sumH01r = 0.0;
		    sumH01i = 0.0;

		    for (k=0; k<jan; k++){
		      sumH00r += Hc00r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH00i += Hc00i_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11r += Hc11r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH11i += Hc11i_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01r += Hc01r_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		      sumH01i += Hc01i_tmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    HNC_ref(Anum+m,     Bnum+n     ).r = sumH00r;
		    HNC_ref(Anum+m,     Bnum+n     ).i = sumH00i;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = sumH11r;
		    HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = sumH11i;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).r = sumH01r;
		    HNC_ref(Anum+m,     Bnum+n+NUMH).i = sumH01i;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).r = HNC_ref(Anum+m, Bnum+n+NUMH).r;
		    HNC_ref(Bnum+n+NUMH,Anum+m     ).i =-HNC_ref(Anum+m, Bnum+n+NUMH).i;
		  }
		}
	      }

	      if (LNO_recalc_flag==1){

		for (m=0; m<ian; m++){
		  for (n=0; n<jan; n++){
		    Sc[n*ian+m] = OLP0[Mi][kl][m][n];
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jan; n++){
		    sumS = 0.0;
		    for (k=0; k<ian; k++){
		      sumS += openmx_local_lno_row(local_basis, 0, Mi)[m*ian+k]*Sc[n*ian+k];
		    }
		    Stmp[m*jan+n] = sumS;
		  }
		}

		for (m=0; m<ino; m++){
		  for (n=0; n<jno; n++){
		    sumS = 0.0;
		    for (k=0; k<jan; k++){
		      sumS += Stmp[m*jan+k]*openmx_local_lno_row(local_basis, 0, Mj)[n*jan+k];
		    }

		    SNC_ref(Anum+m, Bnum+n).r = sumS;
		    SNC_ref(Anum+m, Bnum+n).i = 0.0;
		  }
		}
	      }
	    }

	  }

          /* else */

	  else{

	    if      ( i<=FNAN_DCLNO[Gc_AN] && j<=FNAN_DCLNO[Gc_AN] ) { ni = ian; nj = jan; }
	    else if ( i<=FNAN_DCLNO[Gc_AN] && FNAN_DCLNO[Gc_AN]<j )  { ni = ian; nj = jno; }
	    else if ( FNAN_DCLNO[Gc_AN]<i && j<=FNAN_DCLNO[Gc_AN] )  { ni = ino; nj = jan; }
	    else if ( FNAN_DCLNO[Gc_AN]<i && FNAN_DCLNO[Gc_AN]<j )   { ni = ino; nj = jno; }

	    for (m=0; m<ni; m++){
	      for (n=0; n<nj; n++){
		HNC_ref(Anum+m,     Bnum+n     ).r = 0.0;
		HNC_ref(Anum+m,     Bnum+n     ).i = 0.0;
		HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).r = 0.0;
		HNC_ref(Anum+m+NUMH,Bnum+n+NUMH).i = 0.0;
		HNC_ref(Anum+m,     Bnum+n+NUMH).r = 0.0;
		HNC_ref(Anum+m,     Bnum+n+NUMH).i = 0.0;
		HNC_ref(Bnum+n+NUMH,Anum+m     ).r = 0.0;
		HNC_ref(Bnum+n+NUMH,Anum+m     ).i = 0.0;
	      }
	    }

	    if (LNO_recalc_flag==1){
	      for (m=0; m<ni; m++){
		for (n=0; n<nj; n++){
		  SNC_ref(Anum+m, Bnum+n).r = 0.0;
		  SNC_ref(Anum+m, Bnum+n).i = 0.0;
		}
	      }
	    }
	  }
	}
      }

    } /* if ( eigen_rank==0 ) */

    if (eigen_size>1) {
      const size_t count = DCLNO_CheckedMulCount((size_t)NUM, (size_t)NUM, "matrix broadcast");
      const size_t bytes = DCLNO_CheckedArrayBytes(count, sizeof(dcomplex), "matrix broadcast");
      if (OpenMX_BcastBytes(BLAS_H, bytes, 0, eigen_comm) != MPI_SUCCESS ||
          (LNO_recalc_flag == 1 && OpenMX_BcastBytes(history->BLAS_OLP, bytes, 0, eigen_comm) != MPI_SUCCESS))
        OpenMX_Solver_Failure("cannot broadcast DC-LNO matrices");
    }

    if (measure_time){
      dtime(&etime);
      time1 += etime - stime;
    }

    /*
    printf("ABC0 %2d %2d %2d %2d\n",sizeof(BLAS_OLP),sizeof(tmp1),sizeof(l),sizeof(dcomplex));
    */

    if (Gc_AN==1){

      /*
    printf("HNC_ref.r\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("HNC_ref.r i=%2d j=%2d %7.4f\n",i,j,HNC_ref(i,j).r);
      }
    }

    printf("HNC_ref.i\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("HNC_ref.i i=%2d j=%2d %7.4f\n",i,j,HNC_ref(i,j).i);
      }
    }
      */

    }

    /*
      for (i1=1; i1<=NUM; i1++){
	for (j1=1; j1<=NUM; j1++){
	  C[i1][j1] = HNC_ref(i1,j1);
	}
      }

    EigenBand_lapack(C, ko, NUM, NUM, 1);

    if (Gc_AN==1){
      for (l=1; l<=NUM; l++){
	printf("ABC8 myid0=%2d l=%2d ko=%15.12f\n",myid0,l,ko[l]);fflush(stdout);
      }
    }
    */

    /****************************************************
       Solve the generalized eigenvalue problem
       HC = SCE
    ****************************************************/

    if (measure_time) dtime(&stime);

#if OPENMX_GPU_HIP
    /* a rank whose GPU solve found no device memory keeps its remaining
       tasks of this call on the CPU */
    use_gpu_task_nc = (use_gpu_accel_nc && !gpu_no_memory_nc && Eigen_MPI_flag==0 &&
                       DCLNO_NonColGpuEigenThreshold(state) <= NUM);
    gpu_retry_info_nc = 0;
    {
      DCLNO_NCGuardStats s_stats, h_stats;
      int guard_status = DCLNO_NCGuardProblem(use_gpu_task_nc, NUMH, history->BLAS_OLP,
                                               NUM, BLAS_H, &s_stats, &h_stats);
      if (guard_status == 2) {
        DCLNO_AbortWithMessage("Invalid or non-finite matrix in MI300A NC DC-LNO Hermitian guard.");
      }
      if (guard_status == 1) {
        /* Keep the complete existing CPU generalized solve, including its
           overlap basis and ELPA1 full-matrix handling.  Never symmetrize or
           otherwise modify the original physical matrices in this guard. */
        use_gpu_task_nc = 0;

        if (!nc_guard_reported && (2 <= level_stdout ||
                                   (openmx_env_flag_at(OPENMX_ENV_GPU_VERBOSE, 0)))) {
          fprintf(stderr, "DCLNO_NC_GUARD rank=%d scf=%d atom=%d n=%d route=cpu reason=non-Hermitian S_herm=%.17g S_scale=%.17g H_herm=%.17g H_scale=%.17g relative_tolerance=1e-8\n",
                  myid0, SCF_iter, Gc_AN, NUM, s_stats.max_anti, fmax(1.0,s_stats.max_abs),
                  h_stats.max_anti, fmax(1.0,h_stats.max_abs));
          fflush(stderr);
          nc_guard_reported = 1;
        }
      }
    }
#else
    gpu_retry_info_nc = 0;
    use_gpu_task_nc = (use_gpu_accel_nc && Eigen_MPI_flag==0 &&
                       DCLNO_NonColGpuEigenThreshold() <= NUM);
#endif /* OPENMX_GPU_HIP */

    if (use_gpu_task_nc){

      /* same rule as the CPU flow below */
      if (SCF_iter<=2){
        NUM2 = NUM;
      }
      else{
        NUM2 = history->HO_TC[Mc_AN] + 100;
        if (NUM<NUM2) NUM2 = NUM;
      }

      gpu_retry_info_nc = DCLNO_Solve_NonCol_GpuSolver(state, NUM, NUMH, NUM2, LNO_recalc_flag,
                                                       history->BLAS_OLP, BLAS_H, ko);
#if OPENMX_GPU_HIP
      if (gpu_retry_info_nc == DCLNO_RETRY_NO_MEMORY) gpu_no_memory_nc = 1;
#endif

      if (measure_time){
        dtime(&etime);
        time3 += etime - stime;
      }
    }
    /* the CPU flow, also the retry of a failed GPU solve: that one left
       BLAS_OLP and BLAS_H as they were, and since the GPU path requires
       Eigen_MPI_flag==0 the eigensolver communicator holds this rank alone */
    if (!use_gpu_task_nc || 0 < gpu_retry_info_nc){

    /* if (LNO_recalc_flag==1) */

    if (LNO_recalc_flag==1){

      /****************************************************
                          diagonalize S
      ****************************************************/

      for (i1=1; i1<=NUMH; i1++){
	{
	  dcomplex *c_row_33=openmx_solver_complex_matrix_row(&C,i1);
	  for (j1=1; j1<=NUMH; j1++){
	  c_row_33[j1] = SNC_ref(i1,j1);
	}
	}
      }

      bcast_flag = 1;
      Eigen_PHH(eigen_comm,OpenMX_Solver_ComplexMatrix(solver_owner,"C",C.extent[0],C.extent[1]),ko,NUMH,NUMH,bcast_flag);

      /***********************************************
                calculation of S^{-1/2}
      ************************************************/

      for (l=1; l<=NUMH; l++)  ko[l] = 1.0/sqrt(fabs(ko[l]));

       for (i=0; i<NUM*NUM; i++){
         history->BLAS_OLP[i].r = 0.0; history->BLAS_OLP[i].i = 0.0;
       }

      for (i1=1; i1<=NUMH; i1++){
	{
	  dcomplex *c_row_32=openmx_solver_complex_matrix_row(&C,i1);
	  for (j1=1; j1<=NUMH; j1++){
	  SNC2_ref(i1,     j1     ).r = c_row_32[j1].r*ko[j1];
	  SNC2_ref(i1,     j1     ).i = c_row_32[j1].i*ko[j1];
	  SNC2_ref(i1+NUMH,j1+NUMH).r = c_row_32[j1].r*ko[j1];
	  SNC2_ref(i1+NUMH,j1+NUMH).i = c_row_32[j1].i*ko[j1];
	}
	}
      }
    }

    if (measure_time){
      dtime(&etime);
      time2 += etime - stime;
    }

    /***********************************************
              transform Hamiltonian matrix
    ************************************************/

    if (Gc_AN==1){

      /*
    printf("SNC2_ref.r\n");
    for (i=1; i<=NUMH; i++){
      for (j=1; j<=NUMH; j++){
        printf("SNC2_ref.r i=%2d j=%2d %7.4f\n",i,j,SNC2_ref(i,j).r);
      }
    }
      */

    /*
    printf("SNC2_ref.i\n");
    for (i=1; i<=40; i++){
      for (j=1; j<=40; j++){
        printf("SNC2_ref.i i=%2d j=%2d %7.4f\n",i,j,SNC2_ref(i,j).i);
      }
    }
    */
    }

    if (measure_time) dtime(&stime);

    /* H * U * ko^{-1/2} */
    /* C is distributed by row in each processor */

    /* note for BLAS, A[M*K] * B[K*N] = C[M*N] */

    ns = is1[eigen_rank];
    ne = ie1[eigen_rank];

    BM = NUM;
    BN = ne - ns + 1;
    BK = NUM;

    ctmp1.r = 1.0; ctmp1.i = 0.0;
    ctmp2.r = 0.0; ctmp2.i = 0.0;

    if (0<BN){

      F77_NAME(zgemm,ZGEMM)("N","N", &BM,&BN,&BK,
			    &ctmp1,
			    &BLAS_H[0], &BM,
			    &history->BLAS_OLP[(ns-1)*NUM], &BK,
			    &ctmp2,
			    &BLAS_C[(ns-1)*NUM], &BM);
    }

    /* ko^{-1/2} * U^+ H * U * ko^{-1/2} */
    /* H is distributed by row in each processor */

    ns = is1[eigen_rank];
    ne = ie1[eigen_rank];

    BM = NUM;
    BN = ne - ns + 1;
    BK = NUM;

    ctmp1.r = 1.0; ctmp1.i = 0.0;
    ctmp2.r = 0.0; ctmp2.i = 0.0;

    if (0<BN){
      F77_NAME(zgemm,ZGEMM)("C","N", &BM,&BN,&BK,
			    &ctmp1,
			    &history->BLAS_OLP[0], &BM,
			    &BLAS_C[(ns-1)*NUM], &BK,
			    &ctmp2,
			    &BLAS_H[(ns-1)*NUM], &BM);
    }

    for (j1=ns; j1<=ne; j1++){
      {
        dcomplex *c_row_31=openmx_solver_complex_matrix_row(&C,j1);
        for (i1=1; i1<=NUM; i1++){
	c_row_31[i1] = BLAS_H[(j1-1)*NUM+i1-1];
      }
      }
    }

    /*
    if (Gc_AN==1){

      printf("WWW1 NUM=%2d ns=%2d ne=%2d\n",NUM,ns,ne);

    printf("BLAS_C.r\n");
    for (i=1; i<=40; i++){
      for (j=1; j<=40; j++){
        printf("BLAS_C.r i=%2d j=%2d %7.4f\n",i,j,BLAS_C[j*NUM+i].r);
      }
    }

    printf("BLAS_C.i\n");
    for (i=1; i<=40; i++){
      for (j=1; j<=40; j++){
        printf("BLAS_C.i i=%2d j=%2d %7.4f\n",i,j,BLAS_C[j*NUM+i].i);
      }
    }

    }
    */

    /* broadcast C */

    if (eigen_size>1){

      BroadCast_ComplexMatrix( eigen_comm, OpenMX_Solver_ComplexMatrix(solver_owner,"C",C.extent[0],C.extent[1]),
                               NUM, is1, ie1, eigen_rank, eigen_size,
			       stat_send, request_send, request_recv );
    }

    if (Gc_AN==1){

      /*
    printf("C.r\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("ABC2 C.r i=%2d j=%2d %7.4f\n",i,j,C[i][j].r);
      }
    }

    printf("C.i\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("ABC2 C.i i=%2d j=%2d %7.4f\n",i,j,C[i][j].i);
      }
    }
      */
      /*
    printf("C.r\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("%7.4f",C[i][j].r);
      }
      printf("\n");
    }

    printf("C.i\n");
    for (i=1; i<=NUM; i++){
      for (j=1; j<=NUM; j++){
        printf("%7.4f",C[i][j].i);
      }
      printf("\n");
    }
      */

    }
    /*
    MPI_Finalize();
    exit(0);
    */

    /***************************************************
      estimate the number of orbitals to be calculated
    ***************************************************/

    if (eigen_size>1 && MPI_Bcast(&history->HO_TC[Mc_AN],1,MPI_INT,0,eigen_comm)!=MPI_SUCCESS)
      OpenMX_Solver_Failure("cannot broadcast DC-LNO state count");

    if (SCF_iter<=2){
      NUM2 = NUM;
    }
    else{
      NUM2 = history->HO_TC[Mc_AN] + 100;
    }

    if (NUM<NUM2) NUM2 = NUM;

    /*
    if (myid0==0){
      printf("ABC0 NUM2=%2d\n",NUM2);
    }
    */

    /* printf("ABC0 myid0=%2d NUM=%2d NUM2=%2d\n",myid0,NUM,NUM2); */

    if (!openmx_eigenvector_ranges(NUM2,eigen_size,is2,ie2,eigen_size))
      OpenMX_Solver_Failure("invalid DC-LNO eigenvector range");

    /***********************************************
     diagonalize the transformed Hamiltonian matrix
    ************************************************/

    bcast_flag = 0;
    Eigen_PHH(eigen_comm,OpenMX_Solver_ComplexMatrix(solver_owner,"C",C.extent[0],C.extent[1]),ko,NUM,NUM2,bcast_flag);

    /* The H matrix is distributed by column */
    /* C to H */

    for (i1=1; i1<=NUM; i1++){
      {
        dcomplex *c_row_30=openmx_solver_complex_matrix_row(&C,i1);
        for (j1=is2[eigen_rank]; j1<=ie2[eigen_rank]; j1++){
	BLAS_H[(j1-1)*NUM+i1-1] = c_row_30[j1];
      }
      }
    }

    /***********************************************
      transformation to the original eigenvectors.
                     NOTE 244P
    ***********************************************/

    /* note for BLAS, A[M*K] * B[K*N] = C[M*N] */

    ns = is2[eigen_rank];
    ne = ie2[eigen_rank];

    BM = NUM;
    BN = ne - ns + 1;
    BK = NUM;

    ctmp1.r = 1.0; ctmp1.i = 0.0;
    ctmp2.r = 0.0; ctmp2.i = 0.0;

    if (0<BN){
      F77_NAME(zgemm,ZGEMM)("N","N", &BM,&BN,&BK,
			    &ctmp1,
			    &history->BLAS_OLP[0], &BM,
			    &BLAS_H[(ns-1)*NUM], &BK,
			    &ctmp2,
			    &BLAS_C[(ns-1)*NUM], &BM);
    }

    for (j1=ns; j1<=ne; j1++){
      {
        dcomplex *c_row_29=openmx_solver_complex_matrix_row(&C,j1);
        for (i1=1; i1<=NUM; i1++){
	c_row_29[i1] = BLAS_C[(j1-1)*NUM+i1-1];
      }
      }
    }

    /* broadcast C:
       C is distributed by row in each processor
    */

    if (eigen_size>1){

      BroadCast_ComplexMatrix( eigen_comm, OpenMX_Solver_ComplexMatrix(solver_owner,"C",C.extent[0],C.extent[1]),
                               NUM, is2, ie2, eigen_rank, eigen_size,
			       stat_send, request_send, request_recv );
    }

    /* C to H
       H consists of column vectors
    */

    for (i1=1; i1<=NUM2; i1++){
      {
        dcomplex *c_row_28=openmx_solver_complex_matrix_row(&C,i1);
        for (j1=1; j1<=NUM; j1++){
	HNC_ref(i1,j1) = c_row_28[j1];
      }
      }
    }

    if (measure_time){
      dtime(&etime);
      time3 += etime - stime;
    }

#if OPENMX_GPU_HIP
    } /* CPU eigensolver: fallback and retry */
#else
    } /* else: CPU eigensolver fallback */
#endif

    /***********************************************
        store eigenvalues and residues of poles
    ***********************************************/

    if (measure_time) dtime(&stime);

    if ( eigen_rank==0 ){

      {
        double *eval_row_27=openmx_solver_field_row(&EVal,0,Mc_AN);
        for (i1=1; i1<=NUM2; i1++){
	eval_row_27[i1] = ko[i1];
      }
      }

      /******************************************************
        set an energy range (-Erange+ChemP to Erange+ChemP)
        of eigenvalues used to store the Residues.
      ******************************************************/

      Erange = 10.0/27.2113845;  /* in hartree, corresponds to 8.0 eV */

      /***********************************************
          find LO_TC and HO_TC
      ***********************************************/

      /* LO_TC */
      i = 1;
      ip = 1;
      po1 = 0;
      do{
	if ( (state->chemical->chemical_potential-Erange)<openmx_solver_field_row(&EVal,0,Mc_AN)[i]){
	  ip = i;
	  po1 = 1;
	}
	i++;
      } while (po1==0 && i<=NUM2);

      history->LO_TC[Mc_AN] = ip;

      /* HO_TC */
      i = 1;
      ip = NUM2;
      po1 = 0;
      do{
	if ( (state->chemical->chemical_potential+Erange)<openmx_solver_field_row(&EVal,0,Mc_AN)[i]){
	  ip = i;
	  po1 = 1;
	}
	i++;
      } while (po1==0 && i<=NUM2);

      history->HO_TC[Mc_AN] = ip;

      n2 = history->HO_TC[Mc_AN] - history->LO_TC[Mc_AN] + 3;
      if (n2<1) n2 = 1;

      /***********************************************
          store residues of poles
      ***********************************************/

      for (spin=0; spin<3; spin++)
        OpenMX_Solver_ResidueResize(Residues,spin,Mc_AN-1,n2);

      wanA = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[wanA];

      {
        double *eval_row_26=openmx_solver_field_row(&EVal,0,Mc_AN);
        for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	wanB = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[wanB];
	Bnum = MP[h_AN];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){

	    /* <allocation of Residues */
            size_Residues += n2*3;

	    /* allocation of Residues> */

            for (spin=0; spin<=2; spin++){
              openmx_solver_complex_residue_row(&Residues,spin,Mc_AN-1,h_AN,i,j)[0].r = 0.0;
              openmx_solver_complex_residue_row(&Residues,spin,Mc_AN-1,h_AN,i,j)[1].r = 0.0;
              openmx_solver_complex_residue_row(&Residues,spin,Mc_AN-1,h_AN,i,j)[0].i = 0.0;
              openmx_solver_complex_residue_row(&Residues,spin,Mc_AN-1,h_AN,i,j)[1].i = 0.0;
	    }

	    for (i1=1; i1<history->LO_TC[Mc_AN]; i1++){

	      /* Re11 */
	      tmp1 = HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j).r + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j).i;
	      openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[0].r += tmp1;
	      openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[1].r += tmp1*eval_row_26[i1];

	      /* Re22 */
	      tmp1 = HNC_ref(i1,1+i+NUMH).r*HNC_ref(i1,Bnum+j+NUMH).r + HNC_ref(i1,1+i+NUMH).i*HNC_ref(i1,Bnum+j+NUMH).i;
	      openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[0].r += tmp1;
	      openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[1].r += tmp1*eval_row_26[i1];

	      /* Re12 */
	      tmp1 = HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j+NUMH).r + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j+NUMH).i;
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[0].r += tmp1;
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[1].r += tmp1*eval_row_26[i1];

	      /* Im12 */
	      tmp1 = -HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j+NUMH).i + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j+NUMH).r;
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[0].i += tmp1;
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[1].i += tmp1*eval_row_26[i1];
	    }

	    /* spin-orbit coupling or LDA+U */
	    if ( SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
		 || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1){

	      for (i1=1; i1<history->LO_TC[Mc_AN]; i1++){

		/* Im11 */
		tmp1 = -HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j).i + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j).r;
		openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[0].i += tmp1;
		openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[1].i += tmp1*eval_row_26[i1];

		/* Im22 */
		tmp1 = -HNC_ref(i1,1+i+NUMH).r*HNC_ref(i1,Bnum+j+NUMH).i + HNC_ref(i1,1+i+NUMH).i*HNC_ref(i1,Bnum+j+NUMH).r;
		openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[0].i += tmp1;
		openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[1].i += tmp1*eval_row_26[i1];
	      }
	    }

	    for (i1=history->LO_TC[Mc_AN]; i1<=history->HO_TC[Mc_AN]; i1++){

              i2 = i1 - history->LO_TC[Mc_AN] + 2;

	      /* Re11 */
	      openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[i2].r = HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j).r
                                                     + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j).i;

	      /* Re22 */
	      openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[i2].r = HNC_ref(i1,1+i+NUMH).r*HNC_ref(i1,Bnum+j+NUMH).r
                                                     + HNC_ref(i1,1+i+NUMH).i*HNC_ref(i1,Bnum+j+NUMH).i;

	      /* Re12 */
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[i2].r = HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j+NUMH).r
                                                     + HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j+NUMH).i;

	      /* Im12 */
	      openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[i2].i = -HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j+NUMH).i
                                                       +HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j+NUMH).r;

              /* spin-orbit coupling or LDA+U */
	      if ( SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
		   || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1){

		/* Im11 */
		openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[i2].i =-HNC_ref(i1,1+i).r*HNC_ref(i1,Bnum+j).i
                                                        +HNC_ref(i1,1+i).i*HNC_ref(i1,Bnum+j).r;

		/*
                printf("VVV1 Mc_AN=%2d h_AN=%2d i=%2d j=%2d i1=%2d %15.10f\n",
                        Mc_AN,h_AN,i,j,i1,Residues[0][Mc_AN-1][h_AN][i][j][i2].i);
		*/

		/* Im22 */
		openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[i2].i =-HNC_ref(i1,1+i+NUMH).r*HNC_ref(i1,Bnum+j+NUMH).i
                                                        +HNC_ref(i1,1+i+NUMH).i*HNC_ref(i1,Bnum+j+NUMH).r;
	      }
	    }
	  }
	}
      }
      }

    } /* end of if ( eigen_rank==0 ) */

    if (measure_time){
      dtime(&etime);
      time4 += etime - stime;
    }

    if ( eigen_rank==0 ){
      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }

  } /* end of Mc_AN */

  /* projected DOS, find chemical potential, eigenenergy, density and energy density matrices */

  if ( strcasecmp(mode,"scf")==0 || strcasecmp(mode,"full")==0 ){

    /****************************************************
                  calculate projected DOS
    ****************************************************/

    if (measure_time) dtime(&stime);

    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      wanA = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[wanA];

      {
        double *pdos_dc_row_21=openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1);
        for (i1=0; i1<(Msize[Mc_AN]+3); i1++){
	pdos_dc_row_21[i1] = 0.0;
      }
      }

      {
        double *pdos_dc_row_20=openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1);
        for (i=0; i<tno1; i++){
	for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	  Gh_AN = natn[Gc_AN][h_AN];
	  wanB = WhatSpecies[Gh_AN];
	  tno2 = Spe_Total_CNO[wanB];
	  for (j=0; j<tno2; j++){

	    tmp1 = OLP0[Mc_AN][h_AN][i][j];
            pdos_dc_row_20[0] += (openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[0].r+openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[0].r)*tmp1;
            pdos_dc_row_20[1] += (openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[1].r+openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[1].r)*tmp1;

	    {
	      dcomplex *residues_row_16=openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j);
	      dcomplex *residues_row_17=openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j);
	      for (i1=history->LO_TC[Mc_AN]; i1<=history->HO_TC[Mc_AN]; i1++){
              i2 = i1 - history->LO_TC[Mc_AN] + 2;
	      pdos_dc_row_20[i2] += (residues_row_16[i2].r+residues_row_17[i2].r)*tmp1;
	    }
	    }
	  }
	}
      }
      }

      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }

    if (measure_time){
      dtime(&etime);
      time5 += etime - stime;
    }

    /****************************************************
                   find chemical potential
    ****************************************************/

    MPI_Barrier(mpi_comm_level1);
    if (measure_time) dtime(&stime);

    po = 0;
    loopN = 0;
    Dnum = 100.0;

    if (SCF_iter<=2){
      ChemP_MIN =-10.0;
      ChemP_MAX = 10.0;
    }
    else{
      ChemP_MIN = state->chemical->chemical_potential - 5.0;
      ChemP_MAX = state->chemical->chemical_potential + 5.0;
    }

    do {

      state->chemical->chemical_potential = 0.50*(ChemP_MAX + ChemP_MIN);
      My_Num_State = 0.0;

      for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

	dtime(&Stime_atom);

	Gc_AN = M2G[Mc_AN];
        My_Num_State += openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1)[0];

        {
          double *eval_row_13=openmx_solver_field_row(&EVal,0,Mc_AN);
          double *pdos_dc_row_14=openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1);
          for (i=history->LO_TC[Mc_AN]; i<=history->HO_TC[Mc_AN]; i++){

          i1 = i - history->LO_TC[Mc_AN] + 2;
	  x = (eval_row_13[i] - state->chemical->chemical_potential)*Beta;
	  if (x<=-max_x) x = -max_x;
	  if (max_x<=x)  x = max_x;

	  ex = exp(x);
	  ex1 = 1.0 + ex;
	  coe = pdos_dc_row_14[i1];

	  My_Num_State += coe/ex1;
	}
        }

	dtime(&Etime_atom);
	time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
      }

      /* MPI, My_Num_State */

      MPI_Allreduce(&My_Num_State, &Num_State, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

      Dnum = (TZ - Num_State) - system_charge;

      if (0.0<=Dnum) ChemP_MIN = state->chemical->chemical_potential;
      else           ChemP_MAX = state->chemical->chemical_potential;

      if (fabs(Dnum)<1.0e-12) po = 1;

      if (myid0==Host_ID && 2<=level_stdout){
	printf("loopN=%2d ChemP=%15.12f TZ=%15.12f Num_state=%15.12f\n",loopN,state->chemical->chemical_potential,TZ,Num_State);
      }

      loopN++;
    }
    while (po==0 && loopN<1000);

    if (measure_time){
      dtime(&etime);
      time6 += etime - stime;
    }

    /****************************************************
        eigenenergy by summing up eigenvalues
    ****************************************************/

    if (measure_time) dtime(&stime);

    My_Eele0[0] = 0.0;
    My_Eele0[1] = 0.0;

    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      My_Eele0[0] += openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1)[1];

      {
        double *eval_row_11=openmx_solver_field_row(&EVal,0,Mc_AN);
        double *pdos_dc_row_12=openmx_solver_field_row(&PDOS_DC,0,Mc_AN-1);
        for (i=history->LO_TC[Mc_AN]; i<=history->HO_TC[Mc_AN]; i++){

        i1 = i - history->LO_TC[Mc_AN] + 2;
	x = (eval_row_11[i] - state->chemical->chemical_potential)*Beta;
	if (x<=-max_x) x = -max_x;
	if (max_x<=x)  x = max_x;
	FermiF = 1.0/(1.0 + exp(x));

	My_Eele0[0] += FermiF*eval_row_11[i]*pdos_dc_row_12[i1];
      }
      }

      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }

    /* MPI, My_Eele0 */

    MPI_Barrier(mpi_comm_level1);
    MPI_Allreduce(&My_Eele0[0], &Eele0[0], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

    if (measure_time){
      dtime(&etime);
      time7 += etime - stime;
    }

    /****************************************************
       calculate density and energy density matrices

        CDM[0]  Re alpha alpha density matrix
        CDM[1]  Re beta  beta  density matrix
        CDM[2]  Re alpha beta  density matrix
        CDM[3]  Im alpha beta  density matrix
        iDM[0][0]  Im alpha alpha density matrix
        iDM[0][1]  Im beta  beta  density matrix

        EDM[0]  Re alpha alpha energy density matrix
        EDM[1]  Re beta  beta  energy density matrix
        EDM[2]  Re alpha beta  energy density matrix
        EDM[3]  Im alpha beta  energy density matrix
    ****************************************************/

    if (measure_time) dtime(&stime);

    /* initialize CDM, iDM, and EDM */

    for (spin=0; spin<=SpinP_switch; spin++){
      for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
	Gc_AN = M2G[Mc_AN];
	wanA = WhatSpecies[Gc_AN];
	tno1 = Spe_Total_CNO[wanA];
	for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	  Gh_AN = natn[Gc_AN][h_AN];
	  wanB = WhatSpecies[Gh_AN];
	  tno2 = Spe_Total_CNO[wanB];

	  for (i=0; i<tno1; i++){
	    for (j=0; j<tno2; j++){
	      CDM[spin][Mc_AN][h_AN][i][j] = 0.0;
	      EDM[spin][Mc_AN][h_AN][i][j] = 0.0;
	    }
	  }

	  /* spin-orbit coupling or LDA+U */
	  if ( (SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
		|| Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1) && spin==0 ){
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		iDM[0][0][Mc_AN][h_AN][i][j] = 0.0;
		iDM[0][1][Mc_AN][h_AN][i][j] = 0.0;
	      }
	    }
	  }
	}
      }
    }

    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      wanA = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[wanA];

      {
        double *eval_row_10=openmx_solver_field_row(&EVal,0,Mc_AN);
        for (i1=history->LO_TC[Mc_AN]; i1<=history->HO_TC[Mc_AN]; i1++){
	x   = (eval_row_10[i1] - state->chemical->chemical_potential)*Beta;
	if (x<=-max_x) x = -max_x;
	if (max_x<=x)  x = max_x;
	ko[i1] = 1.0/(1.0 + exp(x));  /* temporal use of ko */
      }
      }

      {
        double *eval_row_9=openmx_solver_field_row(&EVal,0,Mc_AN);
        for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	wanB = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[wanB];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){

	    CDM[0][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[0].r;
	    EDM[0][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[1].r;

	    CDM[1][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[0].r;
	    EDM[1][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[1].r;

	    CDM[2][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[0].r;
	    EDM[2][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[1].r;

	    CDM[3][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[0].i;
	    EDM[3][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[1].i;

	    /* spin-orbit coupling or LDA+U */
	    if (SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
		|| Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1){

	      iDM[0][0][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[0].i;
	      iDM[0][1][Mc_AN][h_AN][i][j] = openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[0].i;
	    }

            {
              dcomplex *residues_row_3=openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j);
              dcomplex *residues_row_5=openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j);
              dcomplex *residues_row_6=openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j);
              for (i1=history->LO_TC[Mc_AN]; i1<=history->HO_TC[Mc_AN]; i1++){

              i2 = i1 - history->LO_TC[Mc_AN] + 2;

	      tmp1 = ko[i1]*residues_row_3[i2].r;
	      sum1 = tmp1;
	      sum2 = tmp1*eval_row_9[i1];

	      CDM[0][Mc_AN][h_AN][i][j] += sum1;
	      EDM[0][Mc_AN][h_AN][i][j] += sum2;

	      tmp1 = ko[i1]*residues_row_5[i2].r;
	      sum1 = tmp1;
	      sum2 = tmp1*eval_row_9[i1];

	      CDM[1][Mc_AN][h_AN][i][j] += sum1;
	      EDM[1][Mc_AN][h_AN][i][j] += sum2;

	      tmp1 = ko[i1]*residues_row_6[i2].r;
	      sum1 = tmp1;
	      sum2 = tmp1*eval_row_9[i1];

	      CDM[2][Mc_AN][h_AN][i][j] += sum1;
	      EDM[2][Mc_AN][h_AN][i][j] += sum2;

	      tmp1 = ko[i1]*residues_row_6[i2].i;
	      sum1 = tmp1;
	      sum2 = tmp1*eval_row_9[i1];

	      CDM[3][Mc_AN][h_AN][i][j] += sum1;
	      EDM[3][Mc_AN][h_AN][i][j] += sum2;

	      /* spin-orbit coupling or LDA+U */
	      if (SO_switch==1 || Hub_U_switch==1 || 1<=Constraint_NCS_switch
		  || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1){

		iDM[0][0][Mc_AN][h_AN][i][j] += ko[i1]*residues_row_3[i2].i;
		iDM[0][1][Mc_AN][h_AN][i][j] += ko[i1]*residues_row_5[i2].i;
	      }
	    }
            }
	  }
	}
      }
      }

      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }

    /*
      if (myid0==0){
	for (l=1; l<=NUMH; l++){
	  printf("ABC9 myid0=%2d l=%2d ko=%15.12f\n",myid0,l,ko[l]);fflush(stdout);
	}
      }
      MPI_Finalize();
      exit(0);
    */

    /****************************************************
                        bond energies
    ****************************************************/

    My_Eele1[0] = 0.0;

    for (MA_AN=1; MA_AN<=Matomnum; MA_AN++){

      GA_AN = M2G[MA_AN];
      wanA = WhatSpecies[GA_AN];
      tnoA = Spe_Total_CNO[wanA];

      for (j=0; j<=FNAN[GA_AN]; j++){

        GB_AN = natn[GA_AN][j];
	wanB = WhatSpecies[GB_AN];
	tnoB = Spe_Total_CNO[wanB];

	/* non-spin-orbit coupling and non-LDA+U */
	if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
	    && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){

	  for (k=0; k<tnoA; k++){
	    for (l=0; l<tnoB; l++){

	      My_Eele1[0] +=
		+ CDM[0][MA_AN][j][k][l]*Hks[0][MA_AN][j][k][l]
		+ CDM[1][MA_AN][j][k][l]*Hks[1][MA_AN][j][k][l]
		+ 2.0*CDM[2][MA_AN][j][k][l]*Hks[2][MA_AN][j][k][l]
		- 2.0*CDM[3][MA_AN][j][k][l]*Hks[3][MA_AN][j][k][l];
	    }
	  }
	}

	/* spin-orbit coupling or LDA+U */
	else {
	  for (k=0; k<tnoA; k++){
	    for (l=0; l<tnoB; l++){

	      My_Eele1[0] +=
		+ CDM[0][MA_AN][j][k][l]*Hks[0][MA_AN][j][k][l]
		- iDM[0][0][MA_AN][j][k][l]*ImNL[0][MA_AN][j][k][l]
		+ CDM[1][MA_AN][j][k][l]*Hks[1][MA_AN][j][k][l]
		- iDM[0][1][MA_AN][j][k][l]*ImNL[1][MA_AN][j][k][l]
		+ 2.0*CDM[2][MA_AN][j][k][l]*Hks[2][MA_AN][j][k][l]
		- 2.0*CDM[3][MA_AN][j][k][l]*(Hks[3][MA_AN][j][k][l]
				            +ImNL[2][MA_AN][j][k][l]);
	    }
	  }
	}

      }
    }

    /* MPI, My_Eele1 */
    MPI_Barrier(mpi_comm_level1);
    MPI_Allreduce(&My_Eele1[0], &Eele1[0], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

    if (3<=level_stdout && myid0==Host_ID){
      printf("Eele0=%15.12f\n",Eele0[0]);
      printf("Eele1=%15.12f\n",Eele1[0]);
    }

    if (measure_time){
      dtime(&etime);
      time8 += etime - stime;
    }

  } /* if ( strcasecmp(mode,"scf")==0 || strcasecmp(mode,"full")==0 ) */

  else if ( strcasecmp(mode,"dos")==0 ){

    if ( eigen_rank==0 ){
      Save_DOS_NonCol(state->chemical, Residues,OLP0,EVal,history->LO_TC,history->HO_TC);
    }
  }

  if (measure_time){
    printf("Divide_Conquer_LNO myid0=%2d NUM=%2d time0=%7.3f time1=%7.3f time2=%7.3f time3=%7.3f time4=%7.3f time5=%7.3f time6=%7.3f time7=%7.3f time8=%7.3f\n",
	   myid0,NUM,time0,time1,time2,time3,time4,time5,time6,time7,time8);fflush(stdout);
  }

  /****************************************************
    freeing of arrays:
  ****************************************************/

  if (state->DC_NonCol_owned_firsttime){
    openmx_memory_record(state->memory_log, "Divide_Conquer_LNO: Residues",sizeof(double)*size_Residues);
  }

  /* for PrintMemory */
  if (SCF_iter==2) state->DC_NonCol_owned_firsttime=0;

  /* for time */
#if OPENMX_GPU_HIP
  /* free the GEMMul8 workspace, the zheevd scratch and the solver buffers
     so the grid/force phases of this SCF step see the memory; handles stay
     alive.  MAGMA's own GEMMul8 cache is filled when a failed rocSOLVER
     solve was solved again with MAGMA Ozaki-II (openmx_hipsolver_zheevd_gpu). */
#else
  /* free the GEMMul8 workspace and solver buffers so the grid/force phases
     of this SCF step see the memory; handles stay alive. */
#endif
  if (use_gpu_accel_nc && DCLNO_GpuTurnRelease()) {
    DCLNO_GpuSolverZ_ReleaseDeviceMemory(state);
    openmx_gemmul8ReleaseWorkspaces();
#if OPENMX_GPU_HIP
    (void)openmx_hipsolver_release_workspace();
    magma_ozaki2_release_workspaces();
#endif
  }

  dtime(&TEtime);

  return (TEtime - TStime);
}

void Save_DOS_Col(const OpenMXChemicalPotentials *chemical, OpenMXSolverResidueView Residues, double ****OLP0, OpenMXSolverRealFieldView EVal, int **LO_TC, int **HO_TC)
{
  int spin,Mc_AN,wanA,Gc_AN,tno1;
  int i1,i,j,MaxL,l,h_AN,Gh_AN,wanB,tno2;
  double Stime_atom,Etime_atom;
  double sum;
  int i_vec[10];
  char file_eig[YOUSO10],file_ev[YOUSO10];
  FILE *fp_eig, *fp_ev;
  int numprocs,myid,ID,tag;

  /* for OpenMP */
  int OMPID,Nthrds,Nprocs;

  /* MPI */

  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  if (myid==Host_ID){
    printf("The DOS is supported for a range from -8 to 8 eV for the O(N) DC-LNO method.\n");
  }

  /* open file pointers */

  if (myid==Host_ID){
    sprintf(file_eig,"%s%s.Dos.val",filepath,filename);
    if ( (fp_eig=fopen(file_eig,"w"))==NULL ) {
      printf("cannot open a file %s\n",file_eig);
    }
  }

  sprintf(file_ev, "%s%s.Dos.vec%i",filepath,filename,myid);
  if ( (fp_ev=fopen(file_ev,"w"))==NULL ) {
    printf("cannot open a file %s\n",file_ev);
  }

  /****************************************************
                   save *.Dos.vec
  ****************************************************/

  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      wanA = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[wanA];

      fprintf(fp_ev,"<AN%dAN%d\n",Gc_AN,spin);
      fprintf(fp_ev,"%d\n",(HO_TC[spin][Mc_AN]-LO_TC[spin][Mc_AN]+1));

      {
        double *eval_row_2=openmx_solver_field_row(&EVal,spin,Mc_AN);
        for (i1=0; i1<(HO_TC[spin][Mc_AN]-LO_TC[spin][Mc_AN]+1); i1++){

	fprintf(fp_ev,"%4d  %10.6f  ",i1,eval_row_2[i1+LO_TC[spin][Mc_AN]]);

	for (i=0; i<tno1; i++){

	  sum = 0.0;
	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wanB = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[wanB];
	    for (j=0; j<tno2; j++){

	      sum += openmx_solver_residue_row(&Residues,spin,Mc_AN-1,h_AN,i,j)[i1+2]*
		               OLP0[Mc_AN][h_AN][i][j];

	    }
	  }

	  fprintf(fp_ev,"%8.5f",sum);
	}
	fprintf(fp_ev,"\n");
      }
      }

      fprintf(fp_ev,"AN%dAN%d>\n",Gc_AN,spin);

      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }
  }

  /****************************************************
                   save *.Dos.val
  ****************************************************/

  if ( ((fp_eig=fopen(file_eig,"w")) != NULL) && myid==Host_ID ) {

    fprintf(fp_eig,"mode        5\n");
    fprintf(fp_eig,"NonCol      0\n");
    /*      fprintf(fp_eig,"N           %d\n",n); */
    fprintf(fp_eig,"Nspin       %d\n",SpinP_switch);
    fprintf(fp_eig,"Erange      %lf %lf\n",Dos_Erange[0],Dos_Erange[1]);
    fprintf(fp_eig,"atomnum     %d\n",atomnum);

    fprintf(fp_eig,"<WhatSpecies\n");
    for (i=1;i<=atomnum;i++) {
      fprintf(fp_eig,"%d ",WhatSpecies[i]);
    }
    fprintf(fp_eig,"\nWhatSpecies>\n");

    fprintf(fp_eig,"SpeciesNum     %d\n",SpeciesNum);
    fprintf(fp_eig,"<Spe_Total_CNO\n");
    for (i=0;i<SpeciesNum;i++) {
      fprintf(fp_eig,"%d ",Spe_Total_CNO[i]);
    }
    fprintf(fp_eig,"\nSpe_Total_CNO>\n");

    MaxL=Supported_MaxL;
    fprintf(fp_eig,"MaxL           %d\n",Supported_MaxL);
    fprintf(fp_eig,"<Spe_Num_CBasis\n");
    for (i=0;i<SpeciesNum;i++) {
      for (l=0;l<=MaxL;l++) {
	fprintf(fp_eig,"%d ",Spe_Num_CBasis[i][l]);
      }
      fprintf(fp_eig,"\n");
    }
    fprintf(fp_eig,"Spe_Num_CBasis>\n");
    fprintf(fp_eig,"ChemP       %lf\n",chemical->chemical_potential);

  }

  /* close file pointers */

  if (myid==Host_ID){
    if (fp_eig) fclose(fp_eig);
  }

  if (fp_ev)  fclose(fp_ev);
}

void Save_DOS_NonCol(const OpenMXChemicalPotentials *chemical, OpenMXSolverResidueView Residues, double ****OLP0, OpenMXSolverRealFieldView EVal, int *LO_TC, int *HO_TC)
{
  int spin,Mc_AN,wanA,Gc_AN,tno1;
  int i1,i2,i,j,MaxL,l,h_AN,Gh_AN,wanB,tno2;
  double Stime_atom,Etime_atom;
  double tmp1,tmp2,tmp3,sum,SDup,SDdn;
  double Re11,Re22,Re12,Im12;
  double theta,phi,sit,cot,sip,cop;
  int i_vec[10];
  char file_eig[YOUSO10],file_ev[YOUSO10];
  FILE *fp_eig, *fp_ev;
  int numprocs,myid,ID,tag;

  /* for OpenMP */
  int OMPID,Nthrds,Nprocs;

  /* MPI */

  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* open file pointers */

  if (myid==Host_ID){

    sprintf(file_eig,"%s%s.Dos.val",filepath,filename);
    if ( (fp_eig=fopen(file_eig,"w"))==NULL ) {
      printf("cannot open a file %s\n",file_eig);
    }
  }

  sprintf(file_ev, "%s%s.Dos.vec%i",filepath,filename,myid);
  if ( (fp_ev=fopen(file_ev,"w"))==NULL ) {
    printf("cannot open a file %s\n",file_ev);
  }

  /****************************************************
                   save *.Dos.vec
  ****************************************************/

  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

    dtime(&Stime_atom);

    Gc_AN = M2G[Mc_AN];
    wanA = WhatSpecies[Gc_AN];
    tno1 = Spe_Total_CNO[wanA];

    theta = Angle0_Spin[Gc_AN];
    phi   = Angle1_Spin[Gc_AN];

    sit = sin(theta);
    cot = cos(theta);
    sip = sin(phi);
    cop = cos(phi);

    fprintf(fp_ev,"<AN%d\n",Gc_AN);
    fprintf(fp_ev,"%d %d\n",HO_TC[Mc_AN]-LO_TC[Mc_AN]+1,HO_TC[Mc_AN]-LO_TC[Mc_AN]+1);

    {
      double *eval_row_1=openmx_solver_field_row(&EVal,0,Mc_AN);
      for (i1=LO_TC[Mc_AN]; i1<=HO_TC[Mc_AN]; i1++){

      i2 = i1 - LO_TC[Mc_AN] + 2;

      fprintf(fp_ev,"%4d  %10.6f %10.6f ",i1,eval_row_1[i1],eval_row_1[i1]);

      for (i=0; i<tno1; i++){

	Re11 = 0.0;
	Re22 = 0.0;
	Re12 = 0.0;
	Im12 = 0.0;

	for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	  Gh_AN = natn[Gc_AN][h_AN];
	  wanB = WhatSpecies[Gh_AN];
	  tno2 = Spe_Total_CNO[wanB];

	  for (j=0; j<tno2; j++){

	    Re11 += openmx_solver_complex_residue_row(&Residues,0,Mc_AN-1,h_AN,i,j)[i2].r*
	                   OLP0[Mc_AN][h_AN][i][j];

	    Re22 += openmx_solver_complex_residue_row(&Residues,1,Mc_AN-1,h_AN,i,j)[i2].r*
	                   OLP0[Mc_AN][h_AN][i][j];

	    Re12 += openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[i2].r*
                           OLP0[Mc_AN][h_AN][i][j];

	    Im12 += openmx_solver_complex_residue_row(&Residues,2,Mc_AN-1,h_AN,i,j)[i2].i*
	                   OLP0[Mc_AN][h_AN][i][j];

	  }
	}

	tmp1 = 0.5*(Re11 + Re22);
	tmp2 = 0.5*cot*(Re11 - Re22);
	tmp3 = (Re12*cop - Im12*sip)*sit;

	SDup = tmp1 + tmp2 + tmp3;
	SDdn = tmp1 - tmp2 - tmp3;

	fprintf(fp_ev,"%8.5f %8.5f ",SDup,SDdn);
      }
      fprintf(fp_ev,"\n");
    }
    }

    fprintf(fp_ev,"AN%d>\n",Gc_AN);

    dtime(&Etime_atom);
    time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
  }

  /****************************************************
                   save *.Dos.val
  ****************************************************/

  if (myid==Host_ID){

    fprintf(fp_eig,"mode        5\n");
    fprintf(fp_eig,"NonCol      1\n");
    /*      fprintf(fp_eig,"N           %d\n",n); */
    fprintf(fp_eig,"Nspin       %d\n",1);  /* switch to 1 */
    fprintf(fp_eig,"Erange      %lf %lf\n",Dos_Erange[0],Dos_Erange[1]);
    fprintf(fp_eig,"atomnum     %d\n",atomnum);

    fprintf(fp_eig,"<WhatSpecies\n");
    for (i=1;i<=atomnum;i++) {
      fprintf(fp_eig,"%d ",WhatSpecies[i]);
    }
    fprintf(fp_eig,"\nWhatSpecies>\n");

    fprintf(fp_eig,"SpeciesNum     %d\n",SpeciesNum);
    fprintf(fp_eig,"<Spe_Total_CNO\n");
    for (i=0;i<SpeciesNum;i++) {
      fprintf(fp_eig,"%d ",Spe_Total_CNO[i]);
    }
    fprintf(fp_eig,"\nSpe_Total_CNO>\n");

    MaxL=Supported_MaxL;
    fprintf(fp_eig,"MaxL           %d\n",Supported_MaxL);
    fprintf(fp_eig,"<Spe_Num_CBasis\n");
    for (i=0;i<SpeciesNum;i++) {
      for (l=0;l<=MaxL;l++) {
	fprintf(fp_eig,"%d ",Spe_Num_CBasis[i][l]);
      }
      fprintf(fp_eig,"\n");
    }
    fprintf(fp_eig,"Spe_Num_CBasis>\n");
    fprintf(fp_eig,"ChemP       %lf\n",chemical->chemical_potential);

    fprintf(fp_eig,"<SpinAngle\n");
    for (i=1; i<=atomnum; i++) {
      fprintf(fp_eig,"%lf %lf\n",Angle0_Spin[i],Angle1_Spin[i]);
    }
    fprintf(fp_eig,"SpinAngle>\n");
  }

  /* close file pointers */

  if (myid==Host_ID){
    if (fp_eig) fclose(fp_eig);
  }

  if (fp_ev)  fclose(fp_ev);

}

#if !OPENMX_GPU_HIP
/* Run-boundary reset: geometry and device state must not survive into the
   next -runtest input, whose host allocations can reuse the same addresses.
   Called on every rank before Free_Arrays(0) frees the current system. */
static void Divide_Conquer_LNO_Release_GPU_Caches(DCLNOState *state)
{
    /* The communicator frees are collective on the participating ranks. */
    DCLNO_GPUProxy_Finalize(state);
}
#endif
static void DCLNO_Reset(OpenMXNativeResources *owner, void *metadata)
{
  DCLNOState *state = (DCLNOState *)metadata;
  (void)owner;
  if (state->initialized) {
    Divide_Conquer_LNO_Release_GPU_Caches(state);
    if (state->atom_comm!=MPI_COMM_NULL) MPI_Comm_free(&state->atom_comm);
  }
}

OpenMXDCLNOState *Divide_Conquer_LNO_Bind_Resources(OpenMXCoreContext *core)
{
  OpenMXNativeResources *owner = NULL;
  void *metadata = NULL;
  char error[256];
  if (!openmx_core_native_resources_state(core, "Divide_Conquer_LNO", sizeof(DCLNOState),
      DCLNO_Reset, &owner, &metadata, error, sizeof(error))) {
    fprintf(stderr, "OpenMX Divide_Conquer_LNO state: %s\n", error);
    abort();
  }
  DCLNOState *state = (DCLNOState *)metadata;
  if (!state->initialized) {
    state->resources = owner;
    state->memory_log = openmx_core_memory_log(core);
    state->gpu_group_size = 1;
    state->node_size = 1;
    state->gpu_group_comm = MPI_COMM_NULL;
    state->node_comm = MPI_COMM_NULL;
    state->atom_comm = MPI_COMM_NULL;
    state->DC_NonCol_owned_firsttime = 1;
    state->DC_Col_owned_firsttime = 1;
#if OPENMX_GPU_HIP
    state->RetryTest_enabled = -1;
    state->NonColGpuEigenThreshold_threshold = -1;
    state->GpuOwnerThreshold_threshold = -1;
    state->GpuEigenThreshold_threshold = -1;
    state->ProfileEnabled_enabled = -1;
#endif
    if(!openmx_core_chemical_potentials(core,&state->chemical,error,sizeof(error))) {
      fprintf(stderr,"OpenMX chemical potentials: %s\n",error);
      abort();
    }
    state->initialized = 1;
  }
  return state;
}
