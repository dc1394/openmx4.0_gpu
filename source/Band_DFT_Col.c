/**********************************************************************
  Band_DFT_Col.c:

     Band_DFT_Col.c is a subroutine to perform band calculations
     based on a collinear DFT

  Log of Band_DFT_Col.c:

     22/Nov/2001  Released by T. Ozaki

***********************************************************************/

#include "openmx_gpu_runtime.h"
#include "mpi.h"
#include "lapack_prototypes.h"
#include "openmx_common.h"
#include "openmx_gpu_topology.h"
#include "openmx_env.h"
#include "openmx_solver_workspace.h"
#include "openmx_native_resources.h"
#include "openmx_mgpu_runtime.h"
#include "openmx_gpu_transform.h"
#include "openmx_gpu_dm_collective.h"
#include "openmx_gpu_workers.h"
#include "openmx_dense_cpu.h"
#include "tran_variables.h"
#include "eigen_refine_gpu.h"
#if !OPENMX_GPU_HIP
#include "openmx_band_pass.h"
#include "openmx_band_basis_budget.h"
#if OPENMX_GPU_CUDA
#include "openmx_band_basis_transfer.h"
#include "openmx_band_fast_cuda.h"
#endif
#endif
#include "openmx_precision.h"
#include "openmx_host_simd.h"
#include "openmx_core_energy_simd.h"
#include "openmx_exact_exchange.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "openmx_mgpu_band_plan.h"
#if OPENMX_GPU_HIP
#include "openmx_exact_exchange_hip.h"
#include "set_hip_default_device_from_local_rank.h"
#include "eigen_refine_hooks.h"
#include <omp.h>
#include <stdint.h>
#else
#include "set_cuda_default_device_from_local_rank.h"
#include "set_openacc_device_from_local_rank.h"
#include <accel.h>
#include <openacc.h>
#endif

/* Persistent metadata has the explicit calculation lifetime. Fields borrow
   buffers and handles owned by its native resource group. */
typedef struct
{
#if !OPENMX_GPU_HIP
    double geths;
    double construct_cache;
    double construct_gpu;
    double prep_s;
    double load_s_alloc;
    double load_s_h2d;
    double gemm_fwd;
    double syevdx;
    double gemm_back;
    double evec_d2h;
    double release1;
    double barrier_eig;
    double eig_bcast;
    double chemp;
    double occw;
    double evec_h2d;
    double dm_kernel;
    double release2;
    double barrier_dm;
    double allreduce_dm;
    double store_dm;
} BandColProfileCounters;

typedef struct
{
#endif /* OPENMX_GPU_HIP */
    int                initialized;
    int                device_id;
    int                matrix_dim;
    int                scale_dim;
    int                transformed_s_valid;
    int                transformed_s_dim;
    size_t             d_work_bytes;
    size_t             h_work_bytes;
#if OPENMX_GPU_HIP
    hipblasHandle_t     hipblas;
#else
    cublasHandle_t     cublas;
#endif
    OpenMXSolverHandle gpusolver;
    dcomplex *         d_S;
    dcomplex *         d_H;
    dcomplex *         d_tmp;
    dcomplex *         d_evec;
    dcomplex *         d_scale;
    double *           d_W;
    int32_t *          d_info;
    void *             d_work;
    void *             h_work;
    dcomplex *         h_scale;
    dcomplex *         h_evec;
    int                h_evec_dim;
    size_t             h_evec_count;
#if OPENMX_GPU_HIP
    int                h_evec_stride;
    int                d_evec_dim;
    int                d_evec_stride;
    size_t             d_evec_count;
#else
    int                h_evec_cols;
    int                d_evec_dim;
    int                d_evec_cols;
#endif
    dcomplex *         h_transformed_s;
    int                h_transformed_s_dim;
    size_t             h_transformed_s_count;
} BandColGpuSolverCtx;

#if !OPENMX_GPU_HIP
typedef struct
{
    int     iterations;    /* -1 until the environment is read */
    double  until;         /* printed NormRD below which the FP64 eigensolver takes over; 0 off */
    int     final_stage;   /* the FP64 eigensolver for the rest of the SCF cycle */
    int     last_refined;  /* the latest SCF eigensolve was a refined one (any k-point) */
    int     cycle_refined; /* some eigensolve of this SCF cycle was */
    int     defaulted;     /* on because of the device, not of OPENMX_EIGEN_REFINE */
    int     force_fp64;    /* Band_DFT_Col_RefineForceFP64: this call in FP64 whatever the stage */
    int     transient;     /* the first step of a cycle: its failures do not condemn the cycle */
    int     pending;       /* this rank's k-point: prepared, waiting for the chemical potential */
    int     solved;        /* this rank's k-point was refined this step */
    int     persistent;    /* the strongest persistent failure of this step on this rank */
    int     kdense;        /* this call refines the k-dense path (several k-points per rank) */
    int     scf_iter;      /* the step of the call */
    int     staged;        /* this call refines the one-k-point-per-rank path in serialized GPU turns: pass 1
                              and pass 2 as on the k-dense path, the bases on the host between them */
} BandColRefineState;

typedef struct
{
    dcomplex *basis;       /* n x n, host */
    double   *lam;         /* n eigenvalue estimates */
    int       valid;       /* basis and lam hold the latest refined solve */
    int       refined;     /* pass 1 of this step refined the k-point */
    uint64_t  generation;
    int       saved_step;
    double    delta_cold;
    int       preserved_a;
    int       pinned;
} BandColKRefineSlot;

typedef struct
{
    double mu;
} BandColOccupationCtx;
#endif /* OPENMX_GPU_HIP */
typedef struct {
    dcomplex *matrix;
    double k1, k2, k3;
} BandColKOverlap;

typedef struct
{
    int      max_tno;
    int      max_nk;
    double * buf_Re0;
    double * buf_Im0;
    double * buf_Re1;
    double * buf_Im1;
    double * TmpEIGEN;
    double * OccWeight;
    double **ReEVec0;
    double **ImEVec0;
    double **ReEVec1;
    double **ImEVec1;
} BandColDMWorkspace;

typedef struct
{
    int                valid;
    int                n;
    unsigned long long fingerprint;
    int                entry_count;
    int                pair_count;
    int *              basis0;
    int *              basis1;
    int *              phase_index;
    int *              pair_l1;
    int *              pair_l2;
    int *              pair_l3;
    double *           phase_r;
    double *           phase_i;
} BandColDMEntryCache;

typedef struct
{
    int h_index;
    int index0;
    int index1;
    int l1;
    int l2;
    int l3;
    int phase_index;
} BandColConstructEntry;

typedef struct
{
    int                    valid;
    int                    n;
    int                    na_rows;
    int                    na_cols;
    int                    nblk;
    int                    np_rows;
    int                    np_cols;
    int                    my_prow;
    int                    my_pcol;
    unsigned long long     fingerprint;
    int                    dense_count;
    int                    local_count;
    int                    h_count;
    int                    dense_phase_count;
    int                    has_dense;
    int                    has_local;
    int *                  dense_phase_l1;
    int *                  dense_phase_l2;
    int *                  dense_phase_l3;
    double *               dense_phase_r;
    double *               dense_phase_i;
    /* device-resident: the entries are only ever read by the device
       construct kernel, so no host copy is kept */
    BandColConstructEntry *dense_entries_dev;
    BandColConstructEntry *local_entries;
} BandColConstructCache;

typedef struct
{
#if OPENMX_GPU_HIP
    int     iterations;    /* -1 until the environment is read */
    double  until;         /* printed NormRD below which the FP64 eigensolver takes over; 0 off */
    int     final_stage;   /* the FP64 eigensolver for the rest of the SCF cycle */
    int     last_refined;  /* the latest SCF eigensolve was a refined one (any k-point) */
    int     cycle_refined; /* some eigensolve of this SCF cycle was */
    int     defaulted;     /* on because of the device, not of OPENMX_EIGEN_REFINE */
    int     force_fp64;    /* Band_DFT_Col_RefineForceFP64: this call in FP64 whatever the stage */
    int     transient;     /* the first step of a cycle: its failures do not condemn the cycle */
    int     pending;       /* this rank's k-point: prepared, waiting for the chemical potential */
    int     solved;        /* this rank's k-point was refined this step */
    int     persistent;    /* the strongest persistent failure of this step on this rank */
    int     kdense;        /* this call refines the k-dense path (several k-points per rank) */
    int     scf_iter;      /* the step of the call */
    int     staged;        /* this call refines the one-k-point-per-rank path in serialized GPU turns: pass 1
                              and pass 2 as on the k-dense path, the bases on the host between them */
} BandColRefineState;

typedef struct
{
    dcomplex *basis;       /* n x n, host */
    double   *lam;         /* n eigenvalue estimates */
    int       valid;       /* basis and lam hold the latest refined solve */
    int       refined;     /* pass 1 of this step refined the k-point */
} BandColKRefineSlot;

typedef struct
{
    double mu;
} BandColOccupationCtx;
#else
    int valid;
    unsigned char uuid[16];
} BandColGpuUuidRecord;
#endif /* OPENMX_GPU_HIP */

struct OpenMXBandColState {
  struct OpenMXGpuPhaseNeeds *phase_needs;
  OpenMXMemoryLog *memory_log;
  OpenMXChemicalPotentials *chemical; /* borrowed from this calculation */
  OpenMXBandEnergies *energies; /* borrowed from this calculation */
  OpenMXNativeResources *resources; /* borrowed from this calculation */
  const OpenMXScfControl *scf_control;
  OpenMXScfScreening *screening;
#if OPENMX_GPU_HIP
  OpenMXHamiltonianGpuState *hamiltonian_state; /* borrowed from this calculation */
  OpenMXHamiltonianCache *hamiltonian_cache; /* borrowed from this calculation */
  OpenMXDensityGpuState *density_state; /* borrowed from the same calculation */
  OpenMXExactExchangeState *exact_exchange; /* borrowed from this calculation */
  int initialized;
#else
  OpenMXHamiltonianCache *hamiltonian_cache; /* borrowed from this calculation */
  struct OpenMXExactExchangeState *exact_exchange; /* borrowed from this calculation; NULL without a hybrid functional */
  int initialized;
  int last_construct_on_device;
  BandColConstructCache construct_cache;
  BandColDMEntryCache dm_entry_cache;
  BandColDMWorkspace dm_workspace;
  size_t k_overlap_bytes;
  size_t k_overlap_used;
  int k_overlap_n;
  int k_overlap_points;
  BandColKOverlap *k_overlap;
#endif
  int refine_e0_n;
  double *refine_e0;
  int refine_x_n;
  dcomplex *refine_x;
  BandColOccupationCtx refine_occ;
  EigenRefineProblem refine_pb;
  EigenRefineDevice refine_dev;
  EigenRefineState refine_state;
  BandColRefineState refine;
  EigenRefineState kref_state;
  size_t kref_used;
  int kref_slots;
  int kref_n;
  BandColKRefineSlot *kref;
#if !OPENMX_GPU_HIP
  int pass_mode;
  int pass_level;
  uint64_t pass_generation;
  OpenMXBandPass held;
  int basis_mode;
  size_t basis_quota;
#if OPENMX_GPU_CUDA
  OpenMXBandBasisTransfer basis_transfer;
#endif
#endif
#if OPENMX_GPU_HIP
  int device_ranks_cached;
  int last_construct_on_device;
  BandColConstructCache construct_cache;
  BandColDMEntryCache dm_entry_cache;
  BandColDMWorkspace dm_workspace;
  size_t k_overlap_bytes;
  size_t k_overlap_used;
  int k_overlap_n;
  int k_overlap_points;
  BandColKOverlap *k_overlap;
  BandColGpuSolverCtx gpusolver_ctx;
#else
  BandColGpuSolverCtx gpusolver_ctx;
  BandColProfileCounters prof;
#endif
  dcomplex *host_s;
  dcomplex *host_h;
  dcomplex *host_tmp;
#if OPENMX_GPU_HIP
  int mgpu_host_dense;
  int host_n;
  int host_stride;
#else
  int host_n;
  int mgpu_host_dense;
#endif
  int Band_DFT_Col_owned_announced;
  double Band_DFT_Col_owned_partmulsum;
  double Band_DFT_Col_owned_part4sum;
  double Band_DFT_Col_owned_part3sum;
  double Band_DFT_Col_owned_part2_5sum;
  double Band_DFT_Col_owned_part2_4sum;
  double Band_DFT_Col_owned_part2_3sum;
  double Band_DFT_Col_owned_part2_2sum;
  double Band_DFT_Col_owned_part2_1sum;
  double Band_DFT_Col_owned_part1sum;
  int Band_DFT_Col_owned_firsttime;
#if OPENMX_GPU_HIP
  int RefineBasisLimit_checked;
  size_t RefineBasisLimit_limit;
  int GemmulBackTransformEnabled_enabled;
  int SolveTimingEnabled_enabled;
  int ZgemmLogCpuFallbackOnce_logged;
  int GpuLibraryReserveBytes_checked;
  size_t GpuLibraryReserveBytes_reserve;
  int CacheTraceEnabled_enabled;
#else
  int AutoGpuTurnLimit_last_device_ranks;
  int AutoGpuTurnLimit_last_limit;
  int GpuDenseFits_verdict_n;
  int GpuDenseFits_verdict;
  int QueryGpuSolverWorkBytes_cached_next;
  size_t QueryGpuSolverWorkBytes_cached_bytes[2];
  int QueryGpuSolverWorkBytes_cached_maxn[2];
  int QueryGpuSolverWorkBytes_cached_n[2];
  int RefineWorkBytes_n;
  size_t RefineWorkBytes_bytes;
  /* the turn plan (BandCol_AutoGpuTurnLimit), alike on every rank */
#if OPENMX_GPU_CUDA
  int forward_L;              /* 0 means the existing Band policy */
  int forward_positive_n;     /* checked before overlap eigenvalue replacement */
#endif
  int plan_forward_full;       /* the selected wave can accommodate the entire forward product */
  int plan_back_rows;          /* 0 for capped, otherwise the exact output range budgeted */
  int plan_blocked_products;   /* the refinement's products keep to the capped GEMMul8 workspace */
  int plan_verbose;            /* report a solve that has to leave the plan */
#endif
  int GpuPersistentDecide_decided;
};
typedef OpenMXBandColState BandColState;

static void BandCol_ReleaseCaches(BandColState *state);
static void BandCol_Reset(OpenMXNativeResources *owner, void *metadata)
{
  BandColState *state = (BandColState *)metadata;
  (void)owner;
  if (state->initialized) BandCol_ReleaseCaches(state);
}

OpenMXBandColState *Band_DFT_Col_Bind_Resources(OpenMXCoreContext *core)
{
  OpenMXNativeResources *owner = NULL;
  void *metadata = NULL;
  char error[256];
  if (!openmx_core_native_resources_state(core, "Band_DFT_Col",
      sizeof(BandColState), BandCol_Reset, &owner, &metadata, error, sizeof(error))) {
    fprintf(stderr, "OpenMX collinear band state: %s\n", error);
    abort();
  }
  BandColState *state = (BandColState *)metadata;
  if (!state->initialized) {
    state->phase_needs = openmx_core_gpu_phase_needs(core);
    state->resources = owner;
    state->memory_log = openmx_core_memory_log(core);
    state->scf_control = openmx_core_scf_control(core);
    state->screening = openmx_core_scf_screening(core);
#if OPENMX_GPU_HIP
    state->hamiltonian_state = Set_Hamiltonian_GPU_Bind_Resources(core);
    state->hamiltonian_cache = Set_Hamiltonian_Cache_Bind_Resources(core);
    state->density_state = Set_Density_Grid_GPU_Bind_Resources(core);
#else
    state->hamiltonian_cache = Set_Hamiltonian_Cache_Bind_Resources(core);
#endif
    const BandColRefineState initial_refine = {-1, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    state->refine = initial_refine;
    state->Band_DFT_Col_owned_firsttime = 1;
#if OPENMX_GPU_HIP
    state->GemmulBackTransformEnabled_enabled = -1;
    state->SolveTimingEnabled_enabled = -1;
    state->CacheTraceEnabled_enabled = -1;
#else
    state->AutoGpuTurnLimit_last_device_ranks = -1;
    state->AutoGpuTurnLimit_last_limit = -1;
    state->GpuDenseFits_verdict = -1;
    const int initial_QueryGpuSolverWorkBytes_cached_maxn[2] = {-1, -1};
    memcpy(state->QueryGpuSolverWorkBytes_cached_maxn, initial_QueryGpuSolverWorkBytes_cached_maxn, sizeof(state->QueryGpuSolverWorkBytes_cached_maxn));
    const int initial_QueryGpuSolverWorkBytes_cached_n[2] = {-1, -1};
    memcpy(state->QueryGpuSolverWorkBytes_cached_n, initial_QueryGpuSolverWorkBytes_cached_n, sizeof(state->QueryGpuSolverWorkBytes_cached_n));
#endif
    state->GpuPersistentDecide_decided = -1;
    if(!openmx_core_band_energies(core,&state->energies,error,sizeof(error))) {
      fprintf(stderr,"OpenMX band energies: %s\n",error);
      abort();
    }
    if(!openmx_core_chemical_potentials(core,&state->chemical,error,sizeof(error))) {
      fprintf(stderr,"OpenMX chemical potentials: %s\n",error);
      abort();
    }
    state->initialized = 1;
  }
  return state;
}

#if OPENMX_GPU_HIP
#define measure_time 0
#else
static void BandCol_GpuSolver_Destroy(BandColState *state);
static void BandCol_HostEnsure(BandColState *state, int n);

#define measure_time 0

/* Runtime phase profiling gated by OPENMX_BAND_PROFILE=1 (one BANDPROF line
   per rank per call on stderr; zero overhead when the variable is unset). */

static int BandCol_ProfileEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_PROFILE, 0);
}

#define BANDCOL_PROF_T0(t)                                                                                             \
    do {                                                                                                               \
        if (BandCol_ProfileEnabled())                                                                                  \
            dtime(&(t));                                                                                               \
    } while (0)

#define BANDCOL_PROF_ADD(field, t)                                                                                     \
    do {                                                                                                               \
        if (BandCol_ProfileEnabled()) {                                                                                \
            double _prof_t1;                                                                                           \
            dtime(&_prof_t1);                                                                                          \
            state->prof.field += _prof_t1 - (t);                                                                      \
        }                                                                                                              \
    } while (0)
#endif /* OPENMX_GPU_HIP */

void set_up_blacsgrid_f(int mpi_comm_parent, int np_rows, int np_cols, char layout, int * my_blacs_ctxt, int * my_prow,
                        int * my_pcol);
void set_up_blacs_descriptor_f(int na, int nblk, int my_prow, int my_pcol, int np_rows, int np_cols, int * na_rows,
                               int * na_cols, int sc_desc[9], int my_blacs_ctxt, int * info);

void solve_evp_complex_(int * n1, int * n2, dcomplex * Cs, int * na_rows1, double * ko, dcomplex * Ss, int * na_rows2,
                        int * nblk, int * mpi_comm_rows_int, int * mpi_comm_cols_int);

void elpa_solve_evp_complex_2stage_double_impl_(int * n, int * MaxN, dcomplex * Hs, int * na_rows1, double * ko,
                                                dcomplex * Cs, int * na_rows2, int * nblk, int * na_cols1,
                                                int * mpi_comm_rows_int, int * mpi_comm_cols_int, int * mpiworld);

#if OPENMX_GPU_HIP
extern int openmx_magma_zheevdx_gpu(int n, int maxn, void *d_A, double *w, int *mout);
extern int openmx_hipsolver_zheevd_gpu(int n, int maxn, void *d_A, double *w, int *mout);
extern int openmx_gpu_eigensolver_use_hipsolver(void);
extern int openmx_gpu_is_apu(void);
extern int openmx_magma_release_z_workspace(void);
extern void openmx_gemmul8TrimWorkspaces(void);
extern size_t Set_Hamiltonian_DemoteResidency(OpenMXHamiltonianGpuState *hamiltonian_state);
extern int openmx_hipsolver_release_workspace(void);
extern int BandCol_ReleaseDMDeviceWorkspace_HIP(void);

extern hipblasStatus_t openmx_gemmul8ZgemmSolve(hipblasHandle_t handle, hipblasOperation_t transa,
                                                hipblasOperation_t transb, int m, int n, int k,
                                                const hipDoubleComplex *alpha, const hipDoubleComplex *A, int lda,
                                                const hipDoubleComplex *B, int ldb, const hipDoubleComplex *beta,
                                                hipDoubleComplex *C, int ldc);

#endif
static void Construct_Band_CsHs(BandColState *state, int spin, int SCF_iter, int all_knum, int * order_GA, int * MP, double * S1, double * H1,
                                double k1, double k2, double k3, dcomplex * Cs, dcomplex * Hs, int n,
                                int use_gpusolver_dense, int owns_global_dense_rank);
static int  BandCol_LastConstructOnDevice(BandColState *state);

static double get_max_value(double localValue);
static void   BandCol_GpuSolver_EnsureMatrixCapacity(BandColState *state, int n);
#if OPENMX_GPU_HIP
static void   BandCol_ConstructCache_Reset(BandColState *state);
static void   BandCol_RefineRelease(BandColState *state);
static void   BandCol_RefineResetStage(BandColState *state);
static void   BandCol_RefineDropBasis(BandColState *state);

static void BandCol_HostEnsure(BandColState *state, int n);
static void BandCol_GpuSolver_Destroy(BandColState *state);
#else
/* The refined FP32 eigensolver (eigen_refine_gpu.c) on the one-k-point-
   per-rank path of the SCF solves (all_knum == 1, every rank's buffers on
   the device at once).  OPENMX_EIGEN_REFINE=K (0: off), unset: on by
   default on GPUs whose FP64 throughput is a small fraction of their FP32
   one when the complex GEMMul8 products are on; the global root's device
   decides for all ranks.  The refinement's occupations need the chemical
   potential of all k-points, which the solver only knows after the
   eigenvalues are gathered: every owner first solves in FP32 (or starts
   from its previous vectors), the estimates are gathered and a chemical
   potential found on them, then the owners finish their refinements, and
   the solver goes on with the refined eigenvalues.  The k-dense path (several
   k-points per rank) keeps the FP64 eigensolver.  An SCF that ends on a
   refined step is solved once more in FP64 (Band_DFT_Col_RefineForceFP64
   around a repeated call, which recomputes the density matrices), and the
   last step scf.maxIter allows is FP64 in any case. */

/* The k-dense path keeps, per k-point and spin of this rank, the basis of the
   latest refined solve on the host (the device scratch goes with every turn
   group): pass 2 starts its refinement from it, and the next SCF step's pass
   1 as well when OPENMX_EIGEN_REFINE_WARM_BAND is on.  The budget is
   OPENMX_BAND_REFINE_BASIS_MB per rank (default 1024). */

#if !OPENMX_GPU_HIP
/* KRefReset precedes the destruction of any backing storage. A pending
   transfer can also be discarded between enqueue and the refined solve. */
static void BandCol_BasisDrain(BandColState *state)
{
#if OPENMX_GPU_CUDA
    /* CPU fallback ranks may have no usable CUDA context. OpenMXGpuWait
       also checks the runtime before invoking its argument. */
    if (openmx_band_basis_has_stream(&state->basis_transfer))
        OpenMXGpuWait(openmx_band_basis_complete(&state->basis_transfer));
#else
    (void)state;
#endif
}

static void BandCol_BasisReleaseStorage(BandColState *state, BandColKRefineSlot *slot)
{
    BandCol_BasisDrain(state);
    if (slot->pinned) {
        OpenMXGpuWait(OpenMX_Resource_HostFree(state->resources, slot->basis));
    } else {
        openmx_core_native_free(state->resources, slot->basis);
        openmx_core_native_free(state->resources, slot->lam);
    }
    slot->pinned = slot->valid = 0;
    slot->basis = NULL;
    slot->lam = NULL;
    slot->delta_cold = 0.0;
}
#endif


static void BandCol_KRefReset(BandColState *state);

       /* the basis, n x n */

static void BandCol_RefineDropBasis(BandColState *state)
{
#if !OPENMX_GPU_HIP
    BandCol_BasisDrain(state);
    state->held.basis_ready = state->held.a_ready = 0;
#endif
    if (state->refine_x != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,state->refine_x));
    state->refine_x = NULL;
    state->refine_x_n = 0;
    state->refine_state.basis_valid = 0;
    state->kref_state.basis_valid = 0;
}

static void BandCol_RefineRelease(BandColState *state)
{
#if !OPENMX_GPU_HIP
    BandCol_BasisDrain(state);
#endif
    openmx_eigen_refine_state_release(&state->refine_state);
    openmx_eigen_refine_state_release(&state->kref_state);
    BandCol_KRefReset(state);
    openmx_eigen_refine_device_release(&state->refine_dev);
    BandCol_RefineDropBasis(state);
    openmx_core_native_free(state->resources,state->refine_e0);
    state->refine_e0 = NULL;
    state->refine_e0_n = 0;
}

/* every rank, once: OPENMX_EIGEN_REFINE, or the default the global root's
   device implies, for all ranks alike */
static void BandCol_RefineConfigure(BandColState *state)
{
    BandColRefineState *st = &state->refine;
    int myid, config[2] = {0, 0};

    /* Input files in -runtest share a process; do not cache an input veto. */
    if (!openmx_fp32_enabled()) return;
    if (0 <= st->iterations) return;
    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (myid == Host_ID) config[0] = openmx_eigen_refine_configure(1, 2 <= level_stdout, &config[1]);
    MPI_Bcast(config, 2, MPI_INT, Host_ID, mpi_comm_level1);
    st->iterations = config[0];
    st->defaulted = (0 < config[1]);
    st->until = openmx_eigen_refine_until();
}

static int BandCol_RefineIterations(BandColState *state)
{
    return (openmx_fp32_enabled() && 0 < state->refine.iterations) ? state->refine.iterations : 0;
}

/* what the refined solve adds to a dense owner's device memory: the basis */
static size_t BandCol_RefineBasisBytes(BandColState *state, int n)
{
    return (0 < BandCol_RefineIterations(state)) ? sizeof(dcomplex) * (size_t)n * (size_t)n : 0;
}

/* every rank, before the k-point loop of a call: possible says whether the
   call takes the one-k-point-per-rank path with resident buffers,
   possible_staged the same path with serialized turns (the bases staged on
   the host between the passes), possible_kdense the k-dense path */
static void BandCol_RefineBeginStep(BandColState *state, int SCF_iter, int possible, int possible_kdense, int possible_staged)
{
#if !OPENMX_GPU_HIP
    /* The SCF index can repeat for a final verification or a geometry change. */
    ++state->pass_generation;
    state->pass_mode = state->pass_level = OPENMX_PASS_NONE;
    memset(&state->held, 0, sizeof(state->held));
#endif
    if (state->mgpu_host_dense) possible=possible_kdense=possible_staged=0;
    /* a hybrid functional keeps the FP64 eigensolver: the vectors that build
       its exchange matrix come from an FP64 solve, and the passes of the
       refined solves do not add the exchange matrix */
    if (state->exact_exchange != NULL) possible=possible_kdense=possible_staged=0;
    BandColRefineState *st = &state->refine;

    BandCol_RefineConfigure(state);
    if (SCF_iter == 1) {
        st->final_stage = 0;
        st->cycle_refined = 0;
        state->refine_state.basis_valid = 0;   /* a new cycle may come with a new geometry */
        BandCol_KRefReset(state);
    }
    st->transient = (SCF_iter == 1);
    st->scf_iter = SCF_iter;
    st->pending = 0;
    st->solved = 0;
    st->persistent = 0;
    /* the occupations of the refinement are the plain Fermi function of
       one chemical potential: XANES and emptied orbitals or states keep
       the FP64 eigensolver */
    st->last_refined = (possible && 0 < BandCol_RefineIterations(state) && !st->final_stage && !st->force_fp64 &&
                        Cnt_switch == 0 && SCF_iter < state->scf_control->max_iterations && xanes_calc == 0 &&
                        empty_occupation_flag == 0 && empty_states_flag == 0);
    /* the k-dense path gates its first pass with the previous step's
       chemical potential, so it starts at the second step */
    st->kdense = (possible_kdense && 2 <= SCF_iter && 0 < BandCol_RefineIterations(state) && !st->final_stage &&
                  !st->force_fp64 && Cnt_switch == 0 && SCF_iter < state->scf_control->max_iterations && xanes_calc == 0 &&
                  empty_occupation_flag == 0 && empty_states_flag == 0);
    st->staged = (possible_staged && 2 <= SCF_iter && 0 < BandCol_RefineIterations(state) && !st->final_stage &&
                  !st->force_fp64 && Cnt_switch == 0 && SCF_iter < state->scf_control->max_iterations && xanes_calc == 0 &&
                  empty_occupation_flag == 0 && empty_states_flag == 0);
    if (state->kref != NULL) {
        for (int slot = 0; slot < state->kref_slots; slot++) state->kref[slot].refined = 0;
    }
}

/* every rank, after the second halves: the owners' solves decide the stage
   for all ranks alike */
static void BandCol_RefineEndStep(BandColState *state)
{
    BandColRefineState *st = &state->refine;
    int mine[2], all[2];

    mine[0] = st->solved;
    mine[1] = st->persistent;
    MPI_Allreduce(mine, all, 2, MPI_INT, MPI_MAX, mpi_comm_level1);
    st->last_refined = all[0];
    if (all[0]) st->cycle_refined = 1;
    if (1 <= all[1]) st->final_stage = 1;
    if (2 <= all[1]) {
        st->iterations = 0;
        st->defaulted = 0;
    }
}

int Band_DFT_Col_RefineLastRefined(BandColState *state)
{
    return state->refine.last_refined;
}

void Band_DFT_Col_RefineForceFP64(BandColState *state, int on)
{
    state->refine.force_fp64 = on;
}

void Band_DFT_Col_ExactExchange(BandColState *state, struct OpenMXExactExchangeState *exact_exchange)
{
    state->exact_exchange = exact_exchange;
}

/* the end of an SCF cycle: the warm-start bases go (the device one and the
   host slots), so the forces and the next cycle's first step start with the
   device memory free (RTX 5080, 2026-10-07: the resident bases of the NC
   band left Force3 without room) */
void Band_DFT_Col_RefineEndCycle(BandColState *state)
{
    BandCol_RefineDropBasis(state);
    BandCol_KRefReset(state);
    state->refine_state.basis_valid = 0;
    state->kref_state.basis_valid = 0;
}

/* DFT.c, after the mixing of an SCF step that goes on: normrd is the printed
   NormRD */
void Band_DFT_Col_RefineAfterMixing(BandColState *state, double normrd)
{
    BandColRefineState *st = &state->refine;
    int myid;

    if (!st->cycle_refined || st->final_stage || st->until <= 0.0 || st->until <= normrd) return;
    st->final_stage = 1;
    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (myid == Host_ID && 2 <= level_stdout) {
        printf("<DFT>  eigensolver: NormRD %.3e < %.3e, FP64 eigensolver from the next SCF step\n", normrd,
               st->until);
        fflush(stdout);
    }
}

/* Fermi occupation at the chemical potential mu, as the solver's search
   counts the states (without XANES and emptied orbitals, see above) */
static double BandCol_RefineFermi(double e, int index, void *ctx)
{
    double x = (e - ((BandColOccupationCtx *)ctx)->mu) * Beta;

    (void)index;
    if (x <= -60.0) x = -60.0;
    if (60.0 <= x) x = 60.0;
    return 1.0 / (1.0 + exp(x));
}

/* The chemical potential of TZ - system_charge electrons over the lowest
   maxn estimates of every k-point and spin in EIGEN (the solver's search on
   the same weights), to the accuracy the refinement's occupations need */
static double BandCol_RefineChemP(double ***EIGEN, int T_knum, int maxn, int SpinP_switch, const int *T_k_op,
                                  double sum_weights, double TZ)
{
    double lo = -20.0, hi = 20.0, mu = 0.0;
    BandColOccupationCtx ctx;

    for (int it = 0; it < 1000; it++) {
        double count = 0.0, dnum;

        mu = 0.5 * (lo + hi);
        ctx.mu = mu;
        for (int kloop = 0; kloop < T_knum; kloop++) {
            for (int spin = 0; spin <= SpinP_switch; spin++) {
                for (int l = 1; l <= maxn; l++) {
                    count += BandCol_RefineFermi(EIGEN[spin][kloop][l], l, &ctx) * (double)T_k_op[kloop];
                }
            }
        }
        count = ((SpinP_switch == 0) ? 2.0 * count : count) / sum_weights;
        dnum = TZ - count - system_charge;
        if (0.0 <= dnum) lo = mu;
        else hi = mu;
        if (fabs(dnum) < 1.0e-12) break;
    }
    return mu;
}

/* Multi-k overlaps survive SCFs of one geometry. Eigenvector panels below
   live only within one Band_DFT_Col call, between its two diagonalizations. */
#endif /* OPENMX_GPU_HIP */

static void BandCol_KOverlapReset(BandColState *state)
{
    for (int k = 0; k < state->k_overlap_points; ++k)
        openmx_core_native_free(state->resources,state->k_overlap[k].matrix);
    openmx_core_native_free(state->resources,state->k_overlap);
    state->k_overlap = NULL;
    state->k_overlap_n = state->k_overlap_points = 0;
    state->k_overlap_bytes = state->k_overlap_used = 0;
}

#if OPENMX_GPU_HIP
/* Overlap and eigenvector caches each receive at most 1/64 of available
   node RAM, divided among local ranks. Allocation failure keeps the
   original GPU recomputation path available. */
#else
/* Each cache receives at most 1/64 of available node RAM, divided among
   local ranks, as well as its per-rank cap. Unknown launcher topology uses
   the full MPI world size, which is conservative. Zero disables a cache. */
#endif
static size_t BandCol_HostCacheLimit(int id, double default_mib)
{
    double cap = openmx_env_double_at(id, default_mib);
    unsigned long long available_kib = 0;
    int ranks = openmx_gpu_local_size_noncollective();
    FILE *file;
    char line[256];
    size_t limit;
#if !OPENMX_GPU_HIP
    unsigned long long node_limit;
#endif

    if (!(cap > 0.0) || cap >= (double)SIZE_MAX / 1048576.0) return 0;
    limit = (size_t)(cap * 1048576.0);
    file = fopen("/proc/meminfo", "r");
    if (file == NULL) return 0;
    while (fgets(line, sizeof(line), file) != NULL) {
        if (sscanf(line, "MemAvailable: %llu kB", &available_kib) == 1) break;
    }
    fclose(file);
    if (ranks < 1) ranks = 1;
#if OPENMX_GPU_HIP
    if (available_kib / (unsigned)ranks * (1024ULL / 64ULL) < limit)
        limit = (size_t)(available_kib / (unsigned)ranks * (1024ULL / 64ULL));
    return limit;
}

/* An entry holds the transformed overlap (n x n complex) and, behind it,
   the n overlap eigenvalues, which a hit restores to ko and koS as the
   overlap solve would leave them (the outputs and diagnostics read them). */
#else
    node_limit = available_kib / (unsigned)ranks * (1024ULL / 64ULL);
    if (node_limit < limit) limit = (size_t)node_limit;
    return limit;
}

static int BandCol_CacheTraceEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_CACHE_TRACE, 0);
}
#endif
static void BandCol_KOverlapPrepare(BandColState *state, int n, int points)
{
    size_t matrix_bytes, bytes;
    if (state->k_overlap_n != n || state->k_overlap_points != points)
        BandCol_KOverlapReset(state);
    if (state->k_overlap != NULL || n <= 0 || points <= 0 ||
        (size_t)n > SIZE_MAX / (size_t)n / sizeof(dcomplex)) return;
    matrix_bytes = (size_t)n * (size_t)n * sizeof(dcomplex);
#if !OPENMX_GPU_HIP
    /* Keep the overlap eigenvalues too, preserving the ko/koS outputs. */
#endif
    if ((size_t)n > (SIZE_MAX - matrix_bytes) / sizeof(double)) return;
    bytes = matrix_bytes + (size_t)n * sizeof(double);
    if (bytes > BandCol_HostCacheLimit(OPENMX_ENV_BAND_COL_OVERLAP_CACHE_MB, 512.0)) return;
    state->k_overlap = (BandColKOverlap*)openmx_core_native_malloc(state->resources,(size_t)points,sizeof(BandColKOverlap),1);
    if (state->k_overlap == NULL) return;
    state->k_overlap_n = n;
    state->k_overlap_points = points;
    state->k_overlap_bytes = bytes;
}

#if OPENMX_GPU_HIP
static int BandCol_KOverlapRestore(BandColState *state, int point, double k1, double k2, double k3, double *ko, double *koS)
#else
static int BandCol_KOverlapRestore(BandColState *state, int point, double k1, double k2, double k3,
                                  double *ko, double *koS)
#endif
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColKOverlap *entry;
    size_t matrix_bytes, eigen_bytes;
    if (state->k_overlap == NULL || point < 0 || point >= state->k_overlap_points) return 0;
    entry = &state->k_overlap[point];
    if (entry->matrix == NULL || entry->k1 != k1 || entry->k2 != k2 || entry->k3 != k3) return 0;
    matrix_bytes = (size_t)state->k_overlap_n * (size_t)state->k_overlap_n * sizeof(dcomplex);
    eigen_bytes = (size_t)state->k_overlap_n * sizeof(double);
    if (state->mgpu_host_dense) {
        BandCol_HostEnsure(state, state->k_overlap_n);
        memcpy(state->host_s,entry->matrix,matrix_bytes);
    } else {
        BandCol_GpuSolver_EnsureMatrixCapacity(state, state->k_overlap_n);
        OpenMXGpuWait(OpenMXGpuMemcpy(ctx->d_S, entry->matrix, matrix_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE));
    }
#if OPENMX_GPU_HIP
    memcpy(ko + 1, (const char*)entry->matrix + matrix_bytes, eigen_bytes);
    memcpy(koS + 1, (const char*)entry->matrix + matrix_bytes, eigen_bytes);
#else
    memcpy(ko + 1, (char*)entry->matrix + matrix_bytes, eigen_bytes);
    memcpy(koS + 1, (char*)entry->matrix + matrix_bytes, eigen_bytes);
#endif
    ctx->transformed_s_valid = 1;
    ctx->transformed_s_dim = state->k_overlap_n;
    return 1;
}

#if !OPENMX_GPU_HIP
/* the overlap matrix of one of these k-points has yet to be diagonalized */
static int BandCol_KOverlapMissing(const BandColState *state, int first, int count)
{
    for (int point = first; point < first + count; point++) {
        if (state->k_overlap == NULL || state->k_overlap_points <= point || state->k_overlap[point].matrix == NULL) return 1;
    }
    return 0;
}
#endif

static void BandCol_KOverlapSave(BandColState *state, int point, double k1, double k2, double k3, const double *koS)
{
    BandColKOverlap *entry;
    size_t matrix_bytes;
    if (state->k_overlap == NULL || point < 0 || point >= state->k_overlap_points) return;
    entry = &state->k_overlap[point];
    if (entry->matrix == NULL) {
        size_t limit = BandCol_HostCacheLimit(OPENMX_ENV_BAND_COL_OVERLAP_CACHE_MB, 512.0);
        if (state->k_overlap_used > limit || state->k_overlap_bytes > limit - state->k_overlap_used) return;
        entry->matrix = (dcomplex*)openmx_core_native_malloc(state->resources,1,state->k_overlap_bytes,0);
        if (entry->matrix == NULL) return;
        state->k_overlap_used += state->k_overlap_bytes;
    }
    matrix_bytes = (size_t)state->k_overlap_n * (size_t)state->k_overlap_n * sizeof(dcomplex);
    if (state->mgpu_host_dense) memcpy(entry->matrix,state->host_s,matrix_bytes);
#if OPENMX_GPU_HIP
    else wait_hipfunc(hipMemcpy(entry->matrix, state->gpusolver_ctx.d_S, matrix_bytes, hipMemcpyDeviceToHost));
    memcpy((char*)entry->matrix + matrix_bytes, koS + 1, (size_t)state->k_overlap_n * sizeof(double));
#else
    else wait_cudafunc(cudaMemcpy(entry->matrix, state->gpusolver_ctx.d_S,
                            matrix_bytes, cudaMemcpyDeviceToHost));
    memcpy((char*)entry->matrix + matrix_bytes, koS + 1,
           (size_t)state->k_overlap_n * sizeof(double));
#endif
    entry->k1 = k1;
    entry->k2 = k2;
    entry->k3 = k3;
}

#if OPENMX_GPU_HIP
/* d_entries is DEVICE-resident (the construct cache keeps no host copy) */
extern int BandCol_BuildDenseCsHs_HIP(int need_s, int count, int h_count, int phase_count, int n,
                                      const BandColConstructEntry *d_entries, const double *phase_r,
                                      const double *phase_i, const double *H1, const double *S1,
                                      dcomplex *d_H, dcomplex *d_S);
extern int BandCol_AccumulateDenseTransposedDM_HIP(int entry_count, int pair_count, int nk, int evec_stride,
                                                   const int *basis0, const int *basis1, const int *phase_index,
                                                   const double *phase_r, const double *phase_i,
                                                   const double *eigen, const double *occ_weight,
                                                   const dcomplex *evec_device, double *CDM1, double *EDM1);
#endif
static void BandCol_AbortWithMessage(const char * msg)
{
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

#if OPENMX_GPU_HIP
/* Reusing S(k) and the occupation-pass eigenvectors lowers the collinear
   band crossover: GEL (n=456) improves with eight ranks on gfx1200.
   OPENMX_BAND_GPU_SWITCH_NUM overrides this path only; DFT.c also uses
   the value for its startup fallback notice. */
#define BAND_GPU_CPU_SWITCH_NUM 400

int Band_DFT_Col_GpuSwitchNum(void)
{
    long value = openmx_env_long_at(OPENMX_ENV_BAND_GPU_SWITCH_NUM, BAND_GPU_CPU_SWITCH_NUM);
    if (openmx_band_gpu_dense_oversubscribed()) return INT_MAX;
    return value <= 0 ? BAND_GPU_CPU_SWITCH_NUM : value > INT_MAX ? INT_MAX : (int)value;
}

static int BandCol_DefaultGpuTurnGroup(void)
{
    /* Upper bound on how many MPI ranks (k-point turns) use the GPU at the same
       time.  With a single GPU this lets at most 2 k-points be diagonalized on
       the GPU concurrently; the remaining ranks wait their turn.  Override with
       OPENMX_BAND_GPU_MAX_CONCURRENT_K, OPENMX_BAND_GPU_MAX_RANKS_PER_DEVICE, or
       OPENMX_BAND_GPU_TURN_GROUP. */
    return 2;
}
#endif
static int BandCol_SerializeGpuSolverGpuTurns(void)
{
#if !OPENMX_GPU_HIP
    /* Serialized GPU turns measured ~27% faster than concurrent submission for
       8 owner ranks sharing one device; opt out with
       OPENMX_GPUSOLVER_SERIAL_GPU_TURNS=0. */
#endif
    return openmx_env_flag_at(OPENMX_ENV_GPUSOLVER_SERIAL_GPU_TURNS, 1);
}

static int BandCol_GpuPersistentEnabled(void)
{
#if OPENMX_GPU_HIP
    return openmx_env_flag_at(OPENMX_ENV_BAND_GPU_PERSISTENT, openmx_gpu_is_apu());
#else
    /* Keeping the GPU solver context resident across SCF iterations sounds
       attractive, but on a 16 GB device shared by 8 owner ranks the extra
       standing allocations push the GEMMul8 workspace into its FP64 fallback,
       which costs far more than the ~0.2 s/iteration the persistence saves.
       Off by default; opt in with OPENMX_BAND_GPU_PERSISTENT=1. */
    return openmx_env_flag_at(OPENMX_ENV_BAND_GPU_PERSISTENT, 0);
#endif
}

static int BandCol_GpuPersistentDecide(BandColState *state)
{
#if !OPENMX_GPU_HIP
    if (state->mgpu_host_dense) return 0;
    /* Sticky per-rank decision taken right after the first full device
       allocation: persistence stays off when the shared device is too full
       (threshold via OPENMX_BAND_GPU_PERSISTENT_MIN_FREE_MB, default 2048). */
#endif

    if (state->GpuPersistentDecide_decided < 0) {
        if (!BandCol_GpuPersistentEnabled()) {
            state->GpuPersistentDecide_decided = 0;
        } else {
            size_t      free_bytes = 0, total_bytes = 0;
            size_t      min_free = openmx_env_mib_bytes_at(OPENMX_ENV_BAND_GPU_PERSISTENT_MIN_FREE_MB, 2048);

#if OPENMX_GPU_HIP
            if (OpenMXGpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
#else
            if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
#endif
                state->GpuPersistentDecide_decided = 0;
            } else if (free_bytes < min_free) {
                if (2 <= level_stdout) {
                    fprintf(stderr,
                            "Band_DFT_Col: persistent GPU buffers disabled (%.0f MiB free < %.0f MiB threshold).\n",
                            (double)free_bytes / (1024.0 * 1024.0), (double)min_free / (1024.0 * 1024.0));
                }
                state->GpuPersistentDecide_decided = 0;
            } else {
                state->GpuPersistentDecide_decided = 1;
            }
        }
    }
    return state->GpuPersistentDecide_decided;
}

#if OPENMX_GPU_HIP
static int BandCol_GemmWorkspaceTurnRelease(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, !openmx_gpu_is_apu());
}

/* Preserve the historical SCF-boundary behaviour unless retention was
   explicitly requested.  The APU default above is useful between staggered
   k-point turns, but carrying a roughly GiB-sized Z-GEMMul8 workspace per
   rank into the next SCF is too broad a default for other inputs. */
static int BandCol_GemmWorkspaceScfRelease(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1);
}

static int BandCol_GpuTurnGroup(void)
{
    long group = openmx_env_long_at(OPENMX_ENV_BAND_GPU_TURN_GROUP,
        openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_RANKS_PER_DEVICE, BandCol_DefaultGpuTurnGroup()));
    return group < 1 ? 1 : group > 1024 ? 1024 : (int)group;
}

/* Cached overlap matrices remove a relatively long eigensolver call which
   used to stagger the k-point ranks naturally.  On a single shared GPU that
   can make every Hamiltonian solve arrive at once (a "thundering herd").
   Allow the cached-SCF concurrency to be tuned independently without changing
   the first-SCF setting.  Keeping the variable unset preserves the historical
   behaviour. */
static int BandCol_GpuTurnGroupForScf(int SCF_iter)
{
    if (SCF_iter <= 1) return BandCol_GpuTurnGroup();
    long group = openmx_env_long_at(OPENMX_ENV_BAND_GPU_CACHED_TURN_GROUP, BandCol_GpuTurnGroup());
    return group < 1 ? 1 : group > 1024 ? 1024 : (int)group;
}

static int BandCol_CacheTraceEnabled(BandColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_BAND_CACHE_TRACE, 0);
}

static int BandCol_AbortAfterEigenScf(void)
{
    long scf = openmx_env_long_at(OPENMX_ENV_ABORT_AFTER_EIGEN_SCF, 0);
    if (scf > 0 && scf <= INT_MAX) return (int)scf;
    return openmx_env_flag_at(OPENMX_ENV_ABORT_AFTER_EIGEN, 0);
}

static int BandCol_MaxConcurrentKGpuTurns(int n)
{
    long limit = openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_CONCURRENT_K,
        openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_RANKS_PER_DEVICE,
                           n <= 512 ? 8 : BandCol_DefaultGpuTurnGroup()));
    return limit < 1 ? 1 : limit > INT_MAX ? INT_MAX : (int)limit;
}

/* Fixed per-rank device cost of the BLAS/eigensolver libraries beyond the
   dense matrices (handle workspaces, kernel code objects): 200-300 MiB per
   rank measured on ROCm 7.2, independent of n, and an allocation failing
   inside hipBLASLt terminates the process.  Charged per concurrently solving
   rank; OPENMX_BAND_GPU_RESERVE_MB overrides the default of 512 MiB. */
static size_t BandCol_GpuLibraryReserveBytes(BandColState *state)
{
    (void)state;
    return openmx_env_mib_bytes_at(OPENMX_ENV_BAND_GPU_RESERVE_MB, 512);
}

/* Ranks of mpi_comm_level1 that share this rank's GPU.  Collective on the
   first call; every rank reaches BandCol_HipDenseFits together. */

static int BandCol_DeviceRanks(BandColState *state)
{
    if (state->device_ranks_cached==0){
        MPI_Comm node_comm, device_comm;
        int hip_device = 0;
        int device_ranks = 0;

        MPI_Comm_split_type(mpi_comm_level1,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&node_comm);
        if (hipGetDevice(&hip_device)!=hipSuccess) hip_device = 0;
        device_comm=openmx_gpu_device_group(node_comm,hip_device,0);
        MPI_Comm_size(device_comm,&device_ranks);
        MPI_Comm_free(&device_comm);
        MPI_Comm_free(&node_comm);
        state->device_ranks_cached = (device_ranks<1) ? 1 : device_ranks;
    }
    return state->device_ranks_cached;
}

/* non-collective: for the per-k-point paths, which not every rank reaches
   the same number of times (BandCol_HipDenseFits fills the cache first) */
static int BandCol_DeviceRanksCached(BandColState *state)
{
    return (state->device_ranks_cached<1) ? 1 : state->device_ranks_cached;
}

static int BandCol_NativeGpuDenseFits(BandColState *state, int n, int owns_dense)
{

    size_t free_bytes=0,total_bytes=0,reserve=(size_t)1024*1024*1024;
    size_t per_rank,required=0,fixed_all;
    int device_ranks;
    int turns=BandCol_MaxConcurrentKGpuTurns(n);
    int local_fit=1,fit=1,has_budget=0;

    reserve = openmx_env_mib_bytes_at(OPENMX_ENV_BAND_GPU_DIAG_RESERVE_MB, reserve / (1024ULL * 1024ULL));
    if (turns<1) turns=1;
    if ((size_t)n>SIZE_MAX/(size_t)n/sizeof(dcomplex)/5U){
        per_rank=SIZE_MAX;
    }
    else per_rank=(size_t)5*(size_t)n*(size_t)n*sizeof(dcomplex)+(size_t)n*sizeof(double);
    /* every rank sharing the device pays the library-side fixed cost,
       however many of them solve at a time; collective, so keep it before
       the owner-only check */
    device_ranks=BandCol_DeviceRanks(state);
    fixed_all=BandCol_GpuLibraryReserveBytes(state)*(size_t)device_ranks;
    if (per_rank!=SIZE_MAX && reserve<=SIZE_MAX-fixed_all &&
        (size_t)turns<=(SIZE_MAX-reserve-fixed_all)/per_rank){
        required=per_rank*(size_t)turns+reserve+fixed_all;
        OpenMX_GpuPhaseNeed_Register(state->phase_needs, "band_col",required);
        has_budget=1;
    }
    /* A completed DM/density phase may still own hundreds of MiB. Reclaim
       its reproducible device buffers before accepting a CPU fallback;
       keep the original admission budget and transformed overlap intact. */
    for (int attempt=0; attempt<2; ++attempt) {
        /* -1 is an explicit/invalid-budget fallback, 0 is memory pressure,
           and 1 fits. Only memory pressure should evict reusable caches. */
        local_fit=(has_budget && (openmx_env_flag_at(OPENMX_ENV_BAND_GPU_DIAG, 1))) ? 1 : -1;
        if (local_fit==1 && owns_dense &&
            (OpenMXGpuMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess || free_bytes<required))
            local_fit=0;
        MPI_Allreduce(&local_fit,&fit,1,MPI_INT,MPI_MIN,mpi_comm_level1);
        if (fit!=0 || attempt==1) break;
        (void)BandCol_ReleaseDMDeviceWorkspace_HIP();
        BandCol_ConstructCache_Reset(state);
        /* the basis the resident refined path keeps for its warm start */
        BandCol_RefineDropBasis(state);
        Set_Density_Grid_GPU_Release_Device_Caches(state->density_state);
        /* the Hamiltonian's resident orbital tables as well, for the rest of
           the run: re-uploaded per call they leave the eigensolver its room */
        (void)Set_Hamiltonian_DemoteResidency(state->hamiltonian_state);
        openmx_gemmul8ReleaseWorkspaces();
        (void)openmx_magma_release_z_workspace();
        (void)openmx_hipsolver_release_workspace();
        MPI_Barrier(mpi_comm_level1);
    }
    if (fit==0 && local_fit==0 && owns_dense) {
        int myid;
        MPI_Comm_rank(mpi_comm_level1,&myid);
        if (myid==Host_ID) {
            const double MiB=1024.0*1024.0;
            fprintf(stderr,
                    "Band_DFT_Col: GPU device is shared by %d rank(s), has %.3f MiB free "
                    "(%.3f MiB total), but %.3f MiB is required for the dense GPU diagonalization "
                    "(%.3f MiB library reserve per rank); switching to CPU path.\n",
                    device_ranks,(double)free_bytes/MiB,(double)total_bytes/MiB,
                    (double)required/MiB,(double)BandCol_GpuLibraryReserveBytes(state)/MiB);
            fflush(stderr);
        }
    }
    /* Mixing_H must leave room for the same admission check next step.
       A local fit alone does not mean the MPI group chose the GPU. */
    if (fit==1 && owns_dense) OpenMX_GpuPhaseNeed_Register(state->phase_needs, "plan_band_col",required);
    return fit==1;
}

static int BandCol_HipDenseFits(BandColState *state, int n,int owns_dense)
{

    state->mgpu_host_dense=0;
    if (!openmx_env_flag_at(OPENMX_ENV_BAND_GPU_DIAG, 1) && !openmx_mgpu_host_required()) return 0;
    int fit=openmx_mgpu_host_required()?0:BandCol_NativeGpuDenseFits(state, n,owns_dense);
    if (!fit && !gpusolver2_flag) {
        BandCol_GpuSolver_Destroy(state);
        openmx_gemmul8ReleaseWorkspaces();
        MPI_Barrier(mpi_comm_level1);
        int rank;
        MPI_Comm_rank(mpi_comm_level1,&rank);
        if (rank==Host_ID) {
            int total=openmx_mgpu_band_kpoint_count(SpinP_switch,way_of_kpoint,
                Kspace_grid1,Kspace_grid2,Kspace_grid3,num_non_eq_kpt);
            fit=openmx_mgpu_host_plan(total,n,1)!=0;
            if (level_stdout>=1) {
                if (fit) printf("<OpenMX_MGPU> Band collinear n=%d: host-backed MAGMA capacity path.\n",n);
                else printf("<OpenMX_MGPU> Band collinear n=%d: %s; CPU solve.\n",n,openmx_mgpu_host_error());
                fflush(stdout);
            }
        }
        MPI_Bcast(&fit,1,MPI_INT,Host_ID,mpi_comm_level1);
        state->mgpu_host_dense=fit;
    }
    return fit;
}
#else
size_t openmx_gemmul8UnblockedWorkspaceSize(int is_complex, int m, int n, int k);
#include "openmx_band_col_plan_cuda.h"
#endif /* OPENMX_GPU_HIP */

static void BandCol_ConstructCache_Reset(BandColState *state)
{
    if (state->construct_cache.dense_entries_dev != NULL) {
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,state->construct_cache.dense_entries_dev));
    }

    openmx_core_native_free(state->resources,state->construct_cache.local_entries);
    openmx_core_native_free(state->resources,state->construct_cache.dense_phase_l1);
    openmx_core_native_free(state->resources,state->construct_cache.dense_phase_l2);
    openmx_core_native_free(state->resources,state->construct_cache.dense_phase_l3);
    openmx_core_native_free(state->resources,state->construct_cache.dense_phase_r);
    openmx_core_native_free(state->resources,state->construct_cache.dense_phase_i);
    memset(&state->construct_cache, 0, sizeof(state->construct_cache));
}

static unsigned long long BandCol_ConstructFingerprint(int *order_GA, int *MP)
{
    unsigned long long h = 1469598103934665603ULL;

#define BANDCOL_HASH_INT(v)                                                                                             \
    do {                                                                                                                \
        h ^= (unsigned long long)(unsigned int)(v);                                                                      \
        h *= 1099511628211ULL;                                                                                          \
    } while (0)

    BANDCOL_HASH_INT(atomnum);
    for (int AN = 1; AN <= atomnum; AN++) {
        int GA_AN = order_GA[AN];
        BANDCOL_HASH_INT(GA_AN);
        BANDCOL_HASH_INT(MP[GA_AN]);
        BANDCOL_HASH_INT(WhatSpecies[GA_AN]);
        BANDCOL_HASH_INT(Spe_Total_CNO[WhatSpecies[GA_AN]]);
        BANDCOL_HASH_INT(FNAN[GA_AN]);
        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
            BANDCOL_HASH_INT(natn[GA_AN][LB_AN]);
            BANDCOL_HASH_INT(ncn[GA_AN][LB_AN]);
        }
    }

#undef BANDCOL_HASH_INT

    return h;
}

static void BandCol_ConstructCache_Ensure(BandColState *state, int *order_GA, int *MP, int n, int want_dense)
{
    BandColConstructCache *cache = &state->construct_cache;
    unsigned long long     fingerprint = BandCol_ConstructFingerprint(order_GA, MP);
    int                    dense_count = 0;
    int                    local_count = 0;
    int                    dense_phase_count = 0;
    int                    prev_dense_l1 = 0x7fffffff, prev_dense_l2 = 0x7fffffff, prev_dense_l3 = 0x7fffffff;
    BandColConstructEntry *dense_host = NULL;

    /* Only the side this rank actually consumes is built: the dense side
       feeds the device construct kernel of the GPU owner ranks, the local
       side feeds the host ScaLAPACK/ELPA construction.  Building both cost
       every ELPA rank the full dense table (~28 B per matrix element pair)
       it never read. */
    if (cache->valid && cache->n == n && cache->na_rows == na_rows && cache->na_cols == na_cols &&
        cache->nblk == nblk && cache->np_rows == np_rows && cache->np_cols == np_cols && cache->my_prow == my_prow &&
        cache->my_pcol == my_pcol && cache->fingerprint == fingerprint &&
        ((want_dense && cache->has_dense) || (!want_dense && cache->has_local))) {
        return;
    }

    BandCol_ConstructCache_Reset(state);

    for (int AN = 1; AN <= atomnum; AN++) {
        int GA_AN = order_GA[AN];
        int wanA  = WhatSpecies[GA_AN];
        int tnoA  = Spe_Total_CNO[wanA];
        int Anum  = MP[GA_AN];

        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
            int GB_AN = natn[GA_AN][LB_AN];
            int Rn    = ncn[GA_AN][LB_AN];
            int wanB  = WhatSpecies[GB_AN];
            int tnoB  = Spe_Total_CNO[wanB];
            int Bnum  = MP[GB_AN];
            int l1    = atv_ijk[Rn][1];
            int l2    = atv_ijk[Rn][2];
            int l3    = atv_ijk[Rn][3];
            int block_dense_count = 0;

            for (int i = 0; i < tnoA; i++) {
                int ig = Anum + i;
                int j_start = ig - Bnum;
                int brow = (ig - 1) / nblk;
                int prow = brow % np_rows;

                if (j_start < 0) {
                    j_start = 0;
                } else if (j_start > tnoB) {
                    j_start = tnoB;
                }

                dense_count += tnoB - j_start;
                block_dense_count += tnoB - j_start;

                for (int j = 0; j < tnoB; j++) {
                    int jg   = Bnum + j;
                    int bcol = (jg - 1) / nblk;
                    int pcol = bcol % np_cols;

                    if (my_prow == prow && my_pcol == pcol) {
                        local_count++;
                    }
                }
            }

            if (0 < block_dense_count &&
                (l1 != prev_dense_l1 || l2 != prev_dense_l2 || l3 != prev_dense_l3)) {
                dense_phase_count++;
                prev_dense_l1 = l1;
                prev_dense_l2 = l2;
                prev_dense_l3 = l3;
            }
        }
    }

    if (want_dense) {
        dense_host = (BandColConstructEntry *)openmx_core_native_malloc(state->resources,1,sizeof(BandColConstructEntry) * (size_t)(dense_count + 1),0);
        cache->dense_phase_l1 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(dense_phase_count + 1),0);
        cache->dense_phase_l2 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(dense_phase_count + 1),0);
        cache->dense_phase_l3 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(dense_phase_count + 1),0);
        cache->dense_phase_r  = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)(dense_phase_count + 1),0);
        cache->dense_phase_i  = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)(dense_phase_count + 1),0);

        if (dense_host == NULL || cache->dense_phase_l1 == NULL ||
            cache->dense_phase_l2 == NULL || cache->dense_phase_l3 == NULL || cache->dense_phase_r == NULL ||
            cache->dense_phase_i == NULL) {
            openmx_core_native_free(state->resources,dense_host);
            BandCol_ConstructCache_Reset(state);
            BandCol_AbortWithMessage("Failed to allocate Construct_Band_CsHs cache in Band_DFT_Col.c.");
        }
    } else {
        cache->local_entries = (BandColConstructEntry *)openmx_core_native_malloc(state->resources,1,sizeof(BandColConstructEntry) * (size_t)(local_count + 1),0);

        if (cache->local_entries == NULL) {
            BandCol_ConstructCache_Reset(state);
            BandCol_AbortWithMessage("Failed to allocate Construct_Band_CsHs cache in Band_DFT_Col.c.");
        }
    }

    dense_count = 0;
    local_count = 0;
    dense_phase_count = 0;
    prev_dense_l1 = 0x7fffffff;
    prev_dense_l2 = 0x7fffffff;
    prev_dense_l3 = 0x7fffffff;
    int h_index = 0;
    for (int AN = 1; AN <= atomnum; AN++) {
        int GA_AN = order_GA[AN];
        int wanA  = WhatSpecies[GA_AN];
        int tnoA  = Spe_Total_CNO[wanA];
        int Anum  = MP[GA_AN];

        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
            int GB_AN = natn[GA_AN][LB_AN];
            int Rn    = ncn[GA_AN][LB_AN];
            int wanB  = WhatSpecies[GB_AN];
            int tnoB  = Spe_Total_CNO[wanB];
            int Bnum  = MP[GB_AN];
            int l1    = atv_ijk[Rn][1];
            int l2    = atv_ijk[Rn][2];
            int l3    = atv_ijk[Rn][3];
            int phase_index = -1;

            for (int i = 0; i < tnoA; i++) {
                int ig = Anum + i;
                int j_start = ig - Bnum;
                int brow = (ig - 1) / nblk;
                int prow = brow % np_rows;

                if (j_start < 0) {
                    j_start = 0;
                } else if (j_start > tnoB) {
                    j_start = tnoB;
                }

                for (int j = 0; j < tnoB; j++, h_index++) {
                    int jg = Bnum + j;

                    if (want_dense && j_start <= j) {
                        if (phase_index < 0) {
                            if (l1 != prev_dense_l1 || l2 != prev_dense_l2 || l3 != prev_dense_l3) {
                                phase_index = dense_phase_count++;
                                cache->dense_phase_l1[phase_index] = l1;
                                cache->dense_phase_l2[phase_index] = l2;
                                cache->dense_phase_l3[phase_index] = l3;
                                prev_dense_l1 = l1;
                                prev_dense_l2 = l2;
                                prev_dense_l3 = l3;
                            } else {
                                phase_index = dense_phase_count - 1;
                            }
                        }

                        BandColConstructEntry *entry = &dense_host[dense_count++];
                        entry->h_index = h_index;
                        entry->index0  = (jg - 1) * n + (ig - 1);
                        entry->index1  = (jg > ig) ? (ig - 1) * n + (jg - 1) : -1;
                        entry->l1      = l1;
                        entry->l2      = l2;
                        entry->l3      = l3;
                        entry->phase_index = phase_index;
                    }

                    int bcol = (jg - 1) / nblk;
                    int pcol = bcol % np_cols;

                    if (!want_dense && my_prow == prow && my_pcol == pcol) {
                        int il = (brow / np_rows + 1) * nblk + 1;
                        int jl = (bcol / np_cols + 1) * nblk + 1;

                        if (((my_prow + np_rows) % np_rows) >= (brow % np_rows)) {
                            if (my_prow == prow) {
                                il += (ig - 1) % nblk;
                            }
                            il -= nblk;
                        }

                        if (((my_pcol + np_cols) % np_cols) >= (bcol % np_cols)) {
                            if (my_pcol == pcol) {
                                jl += (jg - 1) % nblk;
                            }
                            jl -= nblk;
                        }

                        BandColConstructEntry *entry = &cache->local_entries[local_count++];
                        entry->h_index = h_index;
                        entry->index0  = (jl - 1) * na_rows + il - 1;
                        entry->index1  = -1;
                        entry->l1      = l1;
                        entry->l2      = l2;
                        entry->l3      = l3;
                        entry->phase_index = -1;
                    }
                }
            }
        }
    }

    if (want_dense && 0 < dense_count) {
        /* the dense entry table is read exclusively by the device construct
           kernel, so it lives in device memory only; the host copy above is
           a build scratch and is released right here */
        size_t dense_bytes = sizeof(BandColConstructEntry) * (size_t)dense_count;

        OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&cache->dense_entries_dev,dense_bytes));
        OpenMXGpuWait(OpenMXGpuMemcpy(cache->dense_entries_dev, dense_host, dense_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE));
    }
    openmx_core_native_free(state->resources,dense_host);

    cache->valid       = 1;
    cache->n           = n;
    cache->na_rows     = na_rows;
    cache->na_cols     = na_cols;
    cache->nblk        = nblk;
    cache->np_rows     = np_rows;
    cache->np_cols     = np_cols;
    cache->my_prow     = my_prow;
    cache->my_pcol     = my_pcol;
    cache->fingerprint = fingerprint;
    cache->dense_count = dense_count;
    cache->local_count = local_count;
    cache->h_count     = h_index;
    cache->dense_phase_count = dense_phase_count;
    cache->has_dense   = want_dense;
    cache->has_local   = !want_dense;
}

static void BandCol_DMWorkspace_Reset(BandColState *state)
{
    BandColDMWorkspace *ws = &state->dm_workspace;

    openmx_core_native_free(state->resources,ws->buf_Re0);
    openmx_core_native_free(state->resources,ws->buf_Im0);
    openmx_core_native_free(state->resources,ws->buf_Re1);
    openmx_core_native_free(state->resources,ws->buf_Im1);
    openmx_core_native_free(state->resources,ws->TmpEIGEN);
    openmx_core_native_free(state->resources,ws->OccWeight);
    openmx_core_native_free(state->resources,ws->ReEVec0);
    openmx_core_native_free(state->resources,ws->ImEVec0);
    openmx_core_native_free(state->resources,ws->ReEVec1);
    openmx_core_native_free(state->resources,ws->ImEVec1);

    memset(ws, 0, sizeof(*ws));
}

static void BandCol_DMWorkspace_Ensure(BandColState *state, int max_tno, int nk)
{
    BandColDMWorkspace *ws = &state->dm_workspace;
    size_t              vec_bytes;

    if (max_tno <= 0 || nk <= 0) {
        BandCol_AbortWithMessage("Invalid DM workspace size in Band_DFT_Col.c.");
    }

    if (ws->max_tno >= max_tno && ws->max_nk >= nk) {
        return;
    }

    BandCol_DMWorkspace_Reset(state);

    vec_bytes = sizeof(double) * (size_t)max_tno * (size_t)nk;

    ws->buf_Re0  = (double *)openmx_core_native_malloc(state->resources,1,vec_bytes,0);
    ws->buf_Im0  = (double *)openmx_core_native_malloc(state->resources,1,vec_bytes,0);
    ws->buf_Re1  = (double *)openmx_core_native_malloc(state->resources,1,vec_bytes,0);
    ws->buf_Im1  = (double *)openmx_core_native_malloc(state->resources,1,vec_bytes,0);
    ws->TmpEIGEN = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)nk,0);
    ws->OccWeight = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)nk,0);
    ws->ReEVec0  = (double **)openmx_core_native_malloc(state->resources,1,sizeof(double *) * (size_t)max_tno,0);
    ws->ImEVec0  = (double **)openmx_core_native_malloc(state->resources,1,sizeof(double *) * (size_t)max_tno,0);
    ws->ReEVec1  = (double **)openmx_core_native_malloc(state->resources,1,sizeof(double *) * (size_t)max_tno,0);
    ws->ImEVec1  = (double **)openmx_core_native_malloc(state->resources,1,sizeof(double *) * (size_t)max_tno,0);

    if (ws->buf_Re0 == NULL || ws->buf_Im0 == NULL || ws->buf_Re1 == NULL || ws->buf_Im1 == NULL ||
        ws->TmpEIGEN == NULL || ws->OccWeight == NULL || ws->ReEVec0 == NULL || ws->ImEVec0 == NULL || ws->ReEVec1 == NULL ||
        ws->ImEVec1 == NULL) {
        BandCol_DMWorkspace_Reset(state);
        BandCol_AbortWithMessage("Failed to allocate DM workspace in Band_DFT_Col.c.");
    }

    ws->max_tno = max_tno;
    ws->max_nk  = nk;
}

static void BandCol_ZeroComplex(dcomplex *a, size_t count)
{
    memset(a, 0, sizeof(dcomplex) * count);
}

static void BandCol_DMWorkspace_SetPointers(BandColDMWorkspace *ws, int max_tno, int nk)
{
    for (int i = 0; i < max_tno; ++i) {
        ws->ReEVec0[i] = ws->buf_Re0 + (size_t)i * (size_t)nk;
        ws->ImEVec0[i] = ws->buf_Im0 + (size_t)i * (size_t)nk;
        ws->ReEVec1[i] = ws->buf_Re1 + (size_t)i * (size_t)nk;
        ws->ImEVec1[i] = ws->buf_Im1 + (size_t)i * (size_t)nk;
    }
}

static void BandCol_DMEntryCache_Reset(BandColState *state)
{
    openmx_core_native_free(state->resources,state->dm_entry_cache.basis0);
    openmx_core_native_free(state->resources,state->dm_entry_cache.basis1);
    openmx_core_native_free(state->resources,state->dm_entry_cache.phase_index);
    openmx_core_native_free(state->resources,state->dm_entry_cache.pair_l1);
    openmx_core_native_free(state->resources,state->dm_entry_cache.pair_l2);
    openmx_core_native_free(state->resources,state->dm_entry_cache.pair_l3);
    openmx_core_native_free(state->resources,state->dm_entry_cache.phase_r);
    openmx_core_native_free(state->resources,state->dm_entry_cache.phase_i);
    memset(&state->dm_entry_cache, 0, sizeof(state->dm_entry_cache));
}

static void BandCol_DMEntryCache_Ensure(BandColState *state, int *order_GA, int *MP, int n)
{
    BandColDMEntryCache *cache = &state->dm_entry_cache;
    unsigned long long   fingerprint = BandCol_ConstructFingerprint(order_GA, MP);
    int                  entry_count = 0;
    int                  pair_count = 0;

    if (cache->valid && cache->n == n && cache->fingerprint == fingerprint) {
        return;
    }

    BandCol_DMEntryCache_Reset(state);

    for (int GA_AN = 1; GA_AN <= atomnum; GA_AN++) {
        int wanA  = WhatSpecies[GA_AN];
        int tnoA  = Spe_Total_CNO[wanA];

        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
            int GB_AN = natn[GA_AN][LB_AN];
            int wanB  = WhatSpecies[GB_AN];
            int tnoB  = Spe_Total_CNO[wanB];

            pair_count++;
            entry_count += tnoA * tnoB;
        }
    }

    cache->basis0 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(entry_count + 1),0);
    cache->basis1 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(entry_count + 1),0);
    cache->phase_index = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(entry_count + 1),0);
    cache->pair_l1 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(pair_count + 1),0);
    cache->pair_l2 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(pair_count + 1),0);
    cache->pair_l3 = (int *)openmx_core_native_malloc(state->resources,1,sizeof(int) * (size_t)(pair_count + 1),0);
    cache->phase_r = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)(pair_count + 1),0);
    cache->phase_i = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)(pair_count + 1),0);

    if (cache->basis0 == NULL || cache->basis1 == NULL || cache->phase_index == NULL || cache->pair_l1 == NULL ||
        cache->pair_l2 == NULL || cache->pair_l3 == NULL || cache->phase_r == NULL || cache->phase_i == NULL) {
        BandCol_DMEntryCache_Reset(state);
        BandCol_AbortWithMessage("Failed to allocate DM entry cache in Band_DFT_Col.c.");
    }

    entry_count = 0;
    pair_count  = 0;

    for (int GA_AN = 1; GA_AN <= atomnum; GA_AN++) {
        int wanA  = WhatSpecies[GA_AN];
        int tnoA  = Spe_Total_CNO[wanA];
        int Anum  = MP[GA_AN];

        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
            int GB_AN = natn[GA_AN][LB_AN];
            int Rn    = ncn[GA_AN][LB_AN];
            int wanB  = WhatSpecies[GB_AN];
            int tnoB  = Spe_Total_CNO[wanB];
            int Bnum  = MP[GB_AN];
            int pair  = pair_count++;

            cache->pair_l1[pair] = atv_ijk[Rn][1];
            cache->pair_l2[pair] = atv_ijk[Rn][2];
            cache->pair_l3[pair] = atv_ijk[Rn][3];

            for (int i = 0; i < tnoA; i++) {
                int ibasis = Anum + i - 1;

                for (int j = 0; j < tnoB; j++) {
                    cache->basis0[entry_count]      = ibasis;
                    cache->basis1[entry_count]      = Bnum + j - 1;
                    cache->phase_index[entry_count] = pair;
                    entry_count++;
                }
            }
        }
    }

    cache->valid       = 1;
    cache->n           = n;
    cache->fingerprint = fingerprint;
    cache->entry_count = entry_count;
    cache->pair_count  = pair_count;
}

static void BandCol_UpdateDMEntryPhases(BandColState *state, double k1, double k2, double k3)
{
    BandColDMEntryCache *cache = &state->dm_entry_cache;

    for (int pair = 0; pair < cache->pair_count; pair++) {
        double kRn = k1 * (double)cache->pair_l1[pair] + k2 * (double)cache->pair_l2[pair] +
                     k3 * (double)cache->pair_l3[pair];
        cache->phase_i[pair] = sin(2.0 * PI * kRn);
        cache->phase_r[pair] = cos(2.0 * PI * kRn);
    }
}

/* One (atom, neighbour) block of the dense density-matrix accumulation: the
   neighbour's eigenvector rows (row j at rows + j*row_stride, weighted by occ
   when given) against the atom's prepared rows, into cdm/edm in the legacy
   (i, j) order. With a host SIMD policy and a transposed panel (re1T/im1T of
   nk x ((tnoB+7)/8*8) doubles) the Core's Kokkos::simd kernel accumulates
   every element in the legacy band order; otherwise, or when the kernel
   refuses, the legacy loops run. */
static void BandCol_DM_Block(int tnoA, int tnoB, int nk, double **ReEVec0, double **ImEVec0,
                             double **ReEVec1, double **ImEVec1, const dcomplex *rows, size_t row_stride,
                             const double *occ, const double *TmpEIGEN_local, double co, double si,
                             double *cdm, double *edm, int simd_mode, double *re1T, double *im1T,
                             const double *pre, const double *pim, size_t pstride)
{
    size_t p = 0;

    /* the neighbour's panel of this k point is ready (BandCol_DM_Panels) */
    if (simd_mode != OPENMX_HOST_SIMD_LEGACY && pre != NULL && pim != NULL) {
        OpenMXEnergyBandBlock block;
        block.rows    = tnoA;
        block.columns = tnoB;
        block.bands   = nk;
        block.stride  = pstride;
        block.re0     = (const double *const *)ReEVec0;
        block.im0     = (const double *const *)ImEVec0;
        block.re1T    = pre;
        block.im1T    = pim;
        block.eigen   = TmpEIGEN_local;
        block.co      = co;
        block.si      = si;
        block.cdm     = cdm;
        block.edm     = edm;
        if (openmx_core_energy_band_block(&block, simd_mode)) return;
    }

    if (simd_mode != OPENMX_HOST_SIMD_LEGACY && re1T != NULL && im1T != NULL) {
        const size_t stride = ((size_t)tnoB + 7) / 8 * 8;
        OpenMXEnergyBandBlock block;

        for (int j = 0; j < tnoB; ++j) {
            const dcomplex *v = rows + (size_t)j * row_stride;
            if (occ != NULL) {
                for (int k = 0; k < nk; ++k) {
                    const double w = occ[k];
                    re1T[(size_t)k * stride + j] = v[k].r * w;
                    im1T[(size_t)k * stride + j] = v[k].i * w;
                }
            }
            else {
                for (int k = 0; k < nk; ++k) {
                    re1T[(size_t)k * stride + j] = v[k].r;
                    im1T[(size_t)k * stride + j] = v[k].i;
                }
            }
        }
        for (int k = 0; k < nk; ++k) {
            for (size_t j = (size_t)tnoB; j < stride; ++j) {
                re1T[(size_t)k * stride + j] = 0.0;
                im1T[(size_t)k * stride + j] = 0.0;
            }
        }
        block.rows    = tnoA;
        block.columns = tnoB;
        block.bands   = nk;
        block.stride  = stride;
        block.re0     = (const double *const *)ReEVec0;
        block.im0     = (const double *const *)ImEVec0;
        block.re1T    = re1T;
        block.im1T    = im1T;
        block.eigen   = TmpEIGEN_local;
        block.co      = co;
        block.si      = si;
        block.cdm     = cdm;
        block.edm     = edm;
        if (openmx_core_energy_band_block(&block, simd_mode)) return;
    }

    for (int j = 0; j < tnoB; ++j) {
        const dcomplex * restrict v  = rows + (size_t)j * row_stride;
        double * restrict          r  = ReEVec1[j];
        double * restrict          im = ImEVec1[j];
        if (occ != NULL) {
            for (int k = 0; k < nk; ++k) {
                const double w = occ[k];
                r[k]           = v[k].r * w;
                im[k]          = v[k].i * w;
            }
        }
        else {
            for (int k = 0; k < nk; ++k) {
                r[k]  = v[k].r;
                im[k] = v[k].i;
            }
        }
    }

    for (int i = 0; i < tnoA; ++i) {
        const double * restrict r0  = ReEVec0[i];
        const double * restrict im0 = ImEVec0[i];

        for (int j = 0; j < tnoB; ++j, ++p) {
            const double * restrict r1  = ReEVec1[j];
            const double * restrict im1 = ImEVec1[j];
            double                  d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0;
            int                     k = 0;

            for (; k + 3 < nk; k += 4) {
#define KSTEP(idx)                                                                                                     \
    do {                                                                                                               \
        double reA = r0[idx] * r1[idx] + im0[idx] * im1[idx];                                                          \
        double imA = r0[idx] * im1[idx] - im0[idx] * r1[idx];                                                          \
        d1 += reA;                                                                                                     \
        d2 += imA;                                                                                                     \
        d3 += reA * TmpEIGEN_local[idx];                                                                               \
        d4 += imA * TmpEIGEN_local[idx];                                                                               \
    } while (0)
                KSTEP(k);
                KSTEP(k + 1);
                KSTEP(k + 2);
                KSTEP(k + 3);
#undef KSTEP
            }

            for (; k < nk; ++k) {
                double reA = r0[k] * r1[k] + im0[k] * im1[k];
                double imA = r0[k] * im1[k] - im0[k] * r1[k];
                d1 += reA;
                d2 += imA;
                d3 += reA * TmpEIGEN_local[k];
                d4 += imA * TmpEIGEN_local[k];
            }

            cdm[p] += co * d1 - si * d2;
            edm[p] += co * d3 - si * d4;
        }
    }
}

/* The transposed panel of BandCol_DM_Block for one k point (NULL when the
   policy is legacy or memory is short: the legacy loops run). */
static double *BandCol_DM_Panel(int simd_mode, int max_tno, int nk)
{
    if (simd_mode == OPENMX_HOST_SIMD_LEGACY) return NULL;
    const size_t panel = (size_t)nk * (((size_t)max_tno + 7) / 8 * 8);
    return (double *)malloc(sizeof(double) * (panel ? panel : 1));
}

/* The neighbour panels of one k point: every atom's eigenvector rows
   (weighted by occ when given) transposed once to [band][orbital], real and
   imaginary parts apart, with a row stride of max_tno rounded up to 8 and zero
   padding, atom after atom. Every (atom, neighbour) block then reads its
   neighbour's contiguous panel instead of transposing it again for each of
   the neighbour's ~FNAN partners. Row o of the source is rows + o*row_stride;
   atom G's panel starts at (G-1)*(*panel). Beyond BANDCOL_DM_PANELS_BYTES, or
   without memory, the outputs stay NULL and every block builds its own. */
#define BANDCOL_DM_PANELS_BYTES ((size_t)128 << 20)
static void BandCol_DM_Panels(int simd_mode, int max_tno, int nk, const dcomplex *rows, size_t row_stride,
                              const double *occ, const int *MP, double **re, double **im, size_t *pstride,
                              size_t *panel)
{
    *re = *im = NULL;
    *pstride = *panel = 0;
    if (simd_mode == OPENMX_HOST_SIMD_LEGACY || max_tno <= 0 || nk <= 0 || atomnum <= 0) return;
    const size_t stride = ((size_t)max_tno + 7) / 8 * 8;
    const size_t one    = stride * (size_t)nk;
    if ((size_t)atomnum > BANDCOL_DM_PANELS_BYTES / (2 * sizeof(double) * one)) return;
    double *pr = (double *)malloc(sizeof(double) * one * (size_t)atomnum);
    double *pi = (double *)malloc(sizeof(double) * one * (size_t)atomnum);
    if (pr == NULL || pi == NULL) {
        free(pr);
        free(pi);
        return;
    }
    for (int G = 1; G <= atomnum; ++G) {
        const int tno = Spe_Total_CNO[WhatSpecies[G]];
        double *  dr  = pr + (size_t)(G - 1) * one;
        double *  di  = pi + (size_t)(G - 1) * one;
        for (int j = 0; j < tno; ++j) {
            const dcomplex *v = rows + (size_t)(MP[G] + j - 1) * row_stride;
            if (occ != NULL) {
                for (int k = 0; k < nk; ++k) {
                    const double w = occ[k];
                    dr[(size_t)k * stride + j] = v[k].r * w;
                    di[(size_t)k * stride + j] = v[k].i * w;
                }
            }
            else {
                for (int k = 0; k < nk; ++k) {
                    dr[(size_t)k * stride + j] = v[k].r;
                    di[(size_t)k * stride + j] = v[k].i;
                }
            }
        }
        for (int k = 0; k < nk; ++k) {
            for (size_t j = (size_t)tno; j < stride; ++j) {
                dr[(size_t)k * stride + j] = 0.0;
                di[(size_t)k * stride + j] = 0.0;
            }
        }
    }
    *re      = pr;
    *im      = pi;
    *pstride = stride;
    *panel   = one;
}

static void BandCol_AccumulateDenseTransposedDM(BandColState *state, int n, int nk, int max_tno, int spin, int kloop, double k1,
                                                double k2, double k3, const dcomplex *evec_t, int evec_stride,
                                                int *MP, double ***EIGEN, const double *occ_weight, double *CDM1,
                                                double *EDM1)
{
    BandColDMWorkspace *ws;
    double *            TmpEIGEN_local;
    double **           ReEVec0_local;
    double **           ImEVec0_local;
    double **           ReEVec1_local;
    double **           ImEVec1_local;
    size_t              p = 0;

    BandCol_DMWorkspace_Ensure(state, max_tno, nk);

    ws = &state->dm_workspace;
    BandCol_DMWorkspace_SetPointers(ws, max_tno, nk);

    TmpEIGEN_local = ws->TmpEIGEN;
    ReEVec0_local  = ws->ReEVec0;
    ImEVec0_local  = ws->ImEVec0;
    ReEVec1_local  = ws->ReEVec1;
    ImEVec1_local  = ws->ImEVec1;

    const int simd_mode = OpenMX_HostSimdMode();
    double *  pre = NULL, *pim = NULL;
    size_t    pstride = 0, panel = 0;
    BandCol_DM_Panels(simd_mode, max_tno, nk, evec_t, (size_t)evec_stride, occ_weight, MP, &pre, &pim, &pstride, &panel);
    double *  re1T      = pre ? NULL : BandCol_DM_Panel(simd_mode, max_tno, nk);
    double *  im1T      = pre ? NULL : BandCol_DM_Panel(simd_mode, max_tno, nk);

    for (int k = 0; k < nk; ++k) {
        TmpEIGEN_local[k] = EIGEN[spin][kloop][k + 1];
    }

    for (int GA_AN = 1; GA_AN <= atomnum; ++GA_AN) {
        const int wanA = WhatSpecies[GA_AN];
        const int tnoA = Spe_Total_CNO[wanA];
        const int Anum = MP[GA_AN];

        for (int i = 0; i < tnoA; ++i) {
            const dcomplex * restrict v  = &evec_t[(size_t)(Anum + i - 1) * (size_t)evec_stride];
            double * restrict          r  = ReEVec0_local[i];
            double * restrict          im = ImEVec0_local[i];

            for (int k = 0; k < nk; ++k) {
                const double w = occ_weight[k];
                r[k]           = v[k].r * w;
                im[k]          = v[k].i * w;
            }
        }

        for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; ++LB_AN) {
            const int GB_AN = natn[GA_AN][LB_AN];
            const int Rn    = ncn[GA_AN][LB_AN];
            const int wanB  = WhatSpecies[GB_AN];
            const int tnoB  = Spe_Total_CNO[wanB];
            const int Bnum  = MP[GB_AN];

            const int    l1  = atv_ijk[Rn][1];
            const int    l2  = atv_ijk[Rn][2];
            const int    l3  = atv_ijk[Rn][3];
            const double kRn = k1 * l1 + k2 * l2 + k3 * l3;
            const double si  = sin(2.0 * PI * kRn);
            const double co  = cos(2.0 * PI * kRn);

            BandCol_DM_Block(tnoA, tnoB, nk, ReEVec0_local, ImEVec0_local, ReEVec1_local, ImEVec1_local,
                             &evec_t[(size_t)(Bnum - 1) * (size_t)evec_stride], (size_t)evec_stride, occ_weight,
                             TmpEIGEN_local, co, si, CDM1 + p, EDM1 + p, simd_mode, re1T, im1T,
                             pre ? pre + (size_t)(GB_AN - 1) * panel : NULL,
                             pim ? pim + (size_t)(GB_AN - 1) * panel : NULL, pstride);
            p += (size_t)tnoA * (size_t)tnoB;
        }
    }
    free(re1T);
    free(im1T);
    free(pre);
    free(pim);
}

#if OPENMX_GPU_HIP
/* Returns 0 on success and -1 when the HIP path failed (the device buffers
   are released in that case, CDM1/EDM1 are untouched); the fallback loops
   then redo the k point on the CPU, the dense paths abort. */
/* host_recovery (every policy but OPENMX_HOST_SIMD=legacy): only the direct
   device attempts run (the HIP kernel for device eigenvectors, then
   openmx_gpu_dm_try_entries), without the collective capacity recovery of
   openmx_gpu_dm_collective; -1 is returned when they decline, with CDM1/EDM1
   untouched, and the caller accumulates on the host SIMD path
   (BandCol_DM_Block). No rank waits for another, so ranks may differ. */
static int BandCol_AccumulateDenseTransposedDM_Device(BandColState *state, int n, int nk, int spin, int kloop, double k1, double k2,
                                                      double k3, const dcomplex *evec_device, int evec_stride, int *MP,
                                                      int *order_GA, double ***EIGEN, const double *occ_weight,
                                                      double *CDM1, double *EDM1, int size_H1, int state_first, MPI_Comm dm_comm, int host_vectors,
                                                      int host_recovery)
{
    const int active=nk>0 && evec_device!=NULL;
    BandColDMEntryCache *cache=&state->dm_entry_cache;
    int done=0;
    if(host_recovery && !active)return 0;
    if(active){
        BandCol_DMEntryCache_Ensure(state, order_GA,MP,n);BandCol_UpdateDMEntryPhases(state, k1,k2,k3);
        if(cache->entry_count!=size_H1)BandCol_AbortWithMessage("DM entry count mismatch");
        if(!host_vectors && !openmx_gpu_capacity_test_recovery())
            done=BandCol_AccumulateDenseTransposedDM_HIP(cache->entry_count,cache->pair_count,nk,evec_stride,
                cache->basis0,cache->basis1,cache->phase_index,cache->phase_r,cache->phase_i,
                EIGEN[spin][kloop]+state_first,occ_weight,evec_device,CDM1,EDM1)==0;
    }
    double *outputs[10]={CDM1,EDM1};
    if(host_recovery){
        if(!done && !openmx_gpu_capacity_test_recovery())
            done=openmx_gpu_dm_try_entries(OPENMX_GPU_DM_COL,n,nk,evec_stride,cache->entry_count,
                evec_device,host_vectors,cache->basis0,cache->basis1,cache->phase_index,cache->pair_count,
                cache->phase_r,cache->phase_i,occ_weight,EIGEN[spin][kloop]+state_first,NULL,outputs,1);
        return done?0:-1;
    }
    openmx_gpu_dm_collective(dm_comm,OPENMX_GPU_DM_COL,n,active && !done?nk:0,evec_stride,
        active && !done?cache->entry_count:0,evec_device,host_vectors,cache->basis0,cache->basis1,
        active && !done?cache->phase_index:NULL,cache->pair_count,cache->phase_r,cache->phase_i,
        occ_weight,active?EIGEN[spin][kloop]+state_first:NULL,NULL,outputs,1);
    return 0;
}

/* GPU DM accumulation inside the ScaLAPACK/ELPA fallback of the collinear
   band path.  The preflight refuses the full dense solve when its three
   n x n matrices plus the gpusolver workspace do not fit, but the DM step
   only needs the eigenvector panel and the packed DM arrays, which are far
   smaller, so it can stay on the GPU.  Opt in with OPENMX_BAND_GPU_DM=1
   (the default only under OPENMX_HOST_SIMD=legacy): the host SIMD DM
   (BandCol_DM_Block) wins where the device is too small for the dense
   solve.  Sizes below the band threshold keep the CPU loop either way.
   The value is rank-uniform (the registry synchronises both knobs). */
#else
/* Stream state panels to the DM kernel as well: a capacity fallback must
   never recreate the complete owner GPU eigenvector matrix.
   host_recovery (host eigenvectors of the ELPA/ScaLAPACK fallback): only the
   direct device attempt runs, without the collective capacity recovery of
   openmx_gpu_dm_collective (per-chunk collectives with a serial host body);
   0 is returned when it declines or fails, with CDM1/EDM1 untouched, and the
   caller accumulates this rank's k point on the host SIMD path
   (BandCol_DM_Block). No rank then waits for another, so ranks may differ.
   Otherwise the collective path runs as before and 1 is returned. */
static int BandCol_AccumulateDenseTransposedDM_OpenACC(BandColState *state, int n,int nk,int spin,int kloop,double k1,double k2,
    double k3,const dcomplex *evec,int stride,int *MP,int *order_GA,double ***EIGEN,const double *weight,
    double *CDM1,double *EDM1,int size_H1,int state_first,MPI_Comm dm_comm,int host_vectors,int host_recovery)
{
    int active=nk>0 && evec!=NULL;
    if(host_recovery && !active)return 1;
    if(active){BandCol_DMEntryCache_Ensure(state, order_GA,MP,n);BandCol_UpdateDMEntryPhases(state, k1,k2,k3);}
    BandColDMEntryCache *cache=&state->dm_entry_cache;
    if(active && cache->entry_count!=size_H1)BandCol_AbortWithMessage("DM entry count mismatch");
    double *outputs[10]={CDM1,EDM1};
    if(host_recovery)
        return !openmx_gpu_capacity_test_recovery() &&
            openmx_gpu_dm_try_entries(OPENMX_GPU_DM_COL,n,nk,stride,cache->entry_count,
                evec,host_vectors,cache->basis0,cache->basis1,cache->phase_index,
                cache->pair_count,cache->phase_r,cache->phase_i,weight,EIGEN[spin][kloop]+state_first,
                NULL,outputs,1);
    openmx_gpu_dm_collective(dm_comm,OPENMX_GPU_DM_COL,n,active?nk:0,stride,active?cache->entry_count:0,
        evec,host_vectors,cache->basis0,cache->basis1,active?cache->phase_index:NULL,
        cache->pair_count,cache->phase_r,cache->phase_i,weight,active?EIGEN[spin][kloop]+state_first:NULL,
        NULL,outputs,1);
    return 1;
}

/* GPU DM accumulation inside the ScaLAPACK/ELPA fallback of the collinear
   band path.  The preflight refuses the full dense solve when its three
   n x n matrices plus the cusolver workspace do not fit, but the DM step
   only needs the eigenvector panel and the packed DM arrays, which are far
   smaller, so it can stay on the GPU.  Opt in with OPENMX_BAND_GPU_DM=1
   (the default only under OPENMX_HOST_SIMD=legacy): the host SIMD DM
   (BandCol_DM_Block) wins where the device is too small for the dense
   solve (sidia333 at a 1536 MiB device cap: diagonalization 84 -> 64 s).
   Sizes below the band threshold keep the CPU loop either way.  The value
   is rank-uniform (the registry synchronises both knobs). */
#endif /* OPENMX_GPU_HIP */
static int BandCol_UseGpuFallbackDM(int n)
{
    if (!openmx_env_flag_at(OPENMX_ENV_BAND_GPU_DM, OpenMX_HostSimdMode() == OPENMX_HOST_SIMD_LEGACY)) return 0;
#if OPENMX_GPU_HIP
    return (scf_eigen_lib_flag == GPUSOLVER && Band_DFT_Col_GpuSwitchNum() <= n);
#else
    return (scf_eigen_lib_flag == GPUSOLVER && (openmx_mgpu_host_required() || Band_DFT_Col_GpuSwitchNum() <= n));
#endif
}

/* Device-or-host decision of that fallback DM (OpenMX_HostSimdStageOnHost,
   collective over mpi_comm_level1: called by every rank at the same point,
   behind the rank-uniform BandCol_UseGpuFallbackDM). need = the working set
   of the direct device attempt with host eigenvectors (the capacity_cost of
   openmx_gpu_dm_try_entries): two indices and twelve doubles per DM entry,
   three weights per state and the eigenvector rows of all n orbitals over the
   states; budget = free device memory minus the 256 MiB reserve of the worker
   capacity check. 1 = every rank accumulates on the host SIMD path. */
static int BandCol_DMVote(const char *stage, int entries, int states, size_t panel_bytes)
{
    size_t need = 0;
    if (0 < entries && 0 < states)
        need = (size_t)entries * (2 * sizeof(int) + 12 * sizeof(double))
             + 3 * (size_t)states * sizeof(double) + panel_bytes;
    return OpenMX_HostSimdStageOnHost(stage, need, OpenMX_HostSimdDeviceBudget((size_t)256 << 20));
}
static int BandCol_DMOnHost(int n, int states, int entries)
{
    return BandCol_DMVote("Band_DFT_Col density matrix", entries, states,
                          (size_t)n * (size_t)(states > 0 ? states : 0) * sizeof(dcomplex));
}
/* The direct device DM attempt with the host SIMD route behind it (no
   collective capacity recovery), except under OPENMX_HOST_SIMD=legacy, which
   keeps the collective recovery of openmx_gpu_dm_collective. Rank-uniform:
   the registry synchronises the policy. */
static int BandCol_DMHostRecovery(void)
{
    return OpenMX_HostSimdMode() != OPENMX_HOST_SIMD_LEGACY;
}

#if OPENMX_GPU_HIP
/* The host SIMD DM of one dense GPU-solver turn (the vote, or declined
   direct attempts) on the DM owner: device-resident eigenvectors are copied
   back as BandCol_GpuSolver_SaveDeviceEigenvectors copies them (the n x stride
   block), then BandCol_AccumulateDenseTransposedDM (BandCol_DM_Block) with the
   same weights, eigenvalues (states from 1) and packed entry order as the
   device DM. */
#else
/* The host SIMD DM of one dense GPU-solver turn (the vote, or a declined
   direct attempt) on the DM owner: the n x maxn eigenvector panel on the
   host, copied back when it is device-resident (stride `stride`), then
   BandCol_AccumulateDenseTransposedDM (BandCol_DM_Block) with the same
   occupation weights, eigenvalues (states from 1) and packed entry order as
   the device DM. */
#endif
static void BandCol_DenseDMHost(BandColState *state, int n, int maxn, int max_tno, int spin, int kloop,
                                double k1, double k2, double k3, const dcomplex *evec, int stride,
#if OPENMX_GPU_HIP
                                int host_vectors, int *MP, double ***EIGEN, const double *occ_weight,
                                double *CDM1, double *EDM1)
#else
                                int host_vectors, int *MP, double ***EIGEN, double *CDM1, double *EDM1)
#endif
{
    dcomplex *panel = NULL;

    if (evec == NULL || maxn <= 0 || stride < maxn) {
        BandCol_AbortWithMessage("The dense eigenvectors of the host DM are not available in Band_DFT_Col.c.");
    }
    if (!host_vectors) {
#if OPENMX_GPU_HIP
        panel = (dcomplex *)malloc(sizeof(dcomplex) * (size_t)n * (size_t)stride);
        if (panel == NULL) {
            BandCol_AbortWithMessage("Failed to allocate the host eigenvector panel of the DM in Band_DFT_Col.c.");
        }
        wait_hipfunc(hipMemcpy(panel, evec, sizeof(dcomplex) * (size_t)n * (size_t)stride, hipMemcpyDeviceToHost));
        evec = panel;
    }
    BandCol_AccumulateDenseTransposedDM(state, n, maxn, max_tno, spin, kloop, k1, k2, k3, evec, stride, MP, EIGEN,
                                        occ_weight, CDM1, EDM1);
    free(panel);
}

/* Uploads the host eigenvector panel of one fallback k point; returns NULL
   (leaving no latched HIP error behind) when the device cannot take it, so
   the caller falls back to the CPU loop. */
static dcomplex *BandCol_FallbackDMUpload(BandColState *state, const dcomplex *host, size_t count)
{
    size_t bytes = count * sizeof(dcomplex);
    size_t free_bytes = 0, total_bytes = 0;
    void  *device = NULL;

    if (OpenMXGpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
        openmx_gpu_consume_oom();
        return NULL;
    }
    /* Every rank sharing the device uploads its own panel and launches its
       own kernel at about the same time, and the launch pays the library
       reserve like the eigensolvers do, so the check is device-wide; a
       kernel that fails to launch for lack of memory cannot be caught. */
    if (bytes > SIZE_MAX / (size_t)BandCol_DeviceRanksCached(state) ||
        free_bytes < (bytes + BandCol_GpuLibraryReserveBytes(state)) * (size_t)BandCol_DeviceRanksCached(state)) return NULL;
    if (OpenMX_Resource_GpuMalloc(state->resources,&device,bytes) != hipSuccess) {
        openmx_gpu_consume_oom();
        return NULL;
    }
    if (hipMemcpy(device, host, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        openmx_gpu_consume_oom();
        if (OpenMX_Resource_GpuFree(state->resources,device) != hipSuccess)
            openmx_gpu_consume_oom();
        return NULL;
    }
    return (dcomplex *)device;
#else
        panel = (dcomplex *)malloc(sizeof(dcomplex) * (size_t)n * (size_t)maxn);
        if (panel == NULL) {
            BandCol_AbortWithMessage("Failed to allocate the host eigenvector panel of the DM in Band_DFT_Col.c.");
        }
        wait_cudafunc(cudaMemcpy2D(panel, sizeof(dcomplex) * (size_t)maxn, evec, sizeof(dcomplex) * (size_t)stride,
                                   sizeof(dcomplex) * (size_t)maxn, (size_t)n, cudaMemcpyDeviceToHost));
        evec   = panel;
        stride = maxn;
    }
    BandCol_AccumulateDenseTransposedDM(state, n, maxn, max_tno, spin, kloop, k1, k2, k3, evec, stride, MP, EIGEN,
                                        state->dm_workspace.OccWeight, CDM1, EDM1);
    free(panel);
#endif /* OPENMX_GPU_HIP */
}

static void BandCol_GpuSolver_ReleaseDeviceMemory(BandColState *state)
{
#if !OPENMX_GPU_HIP
    BandCol_BasisDrain(state);
    memset(&state->held, 0, sizeof(state->held));
#endif
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;

    if (ctx->d_S != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_evec != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_evec));
    if (ctx->d_scale != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_scale));
    if (ctx->d_W != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
    if (ctx->d_info != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    if (ctx->d_work != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    if (ctx->h_work != NULL)
        openmx_core_native_free(state->resources,ctx->h_work);
    if (ctx->h_scale != NULL)
        openmx_core_native_free(state->resources,ctx->h_scale);
    if (ctx->gpusolver != NULL)
        OpenMXSolverWait(OpenMX_Resource_SolverDestroy(state->resources,ctx->gpusolver));
#if OPENMX_GPU_HIP
    if (ctx->hipblas != NULL)
        OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->hipblas));
#else
    if (ctx->cublas != NULL)
        OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,ctx->cublas));
#endif

    ctx->initialized         = 0;
    ctx->device_id           = -1;
    ctx->matrix_dim          = 0;
    ctx->scale_dim           = 0;
    ctx->d_evec_dim          = 0;
#if OPENMX_GPU_HIP
    ctx->d_evec_stride       = 0;
    ctx->d_evec_count        = 0;
#else
    ctx->d_evec_cols         = 0;
#endif
    ctx->transformed_s_valid = 0;
    ctx->transformed_s_dim   = 0;
    ctx->d_work_bytes        = 0;
    ctx->h_work_bytes        = 0;
#if OPENMX_GPU_HIP
    ctx->hipblas              = NULL;
#else
    ctx->cublas              = NULL;
#endif
    ctx->gpusolver            = NULL;
    ctx->d_S                 = NULL;
    ctx->d_H                 = NULL;
    ctx->d_tmp               = NULL;
    ctx->d_evec              = NULL;
    ctx->d_scale             = NULL;
    ctx->d_W                 = NULL;
    ctx->d_info              = NULL;
    ctx->d_work              = NULL;
    ctx->h_work              = NULL;
    ctx->h_scale             = NULL;
}

static void BandCol_GpuSolver_Destroy(BandColState *state)
{
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;

#if OPENMX_GPU_HIP
    BandCol_RefineRelease(state);
    BandCol_GpuSolver_ReleaseDeviceMemory(state);
#else
    BandCol_GpuSolver_ReleaseDeviceMemory(state);
    BandCol_RefineRelease(state);
#endif
    openmx_core_native_free(state->resources,ctx->h_evec);
    openmx_core_native_free(state->resources,ctx->h_transformed_s);
    ctx->h_evec      = NULL;
    ctx->h_evec_dim  = 0;
    ctx->h_evec_count = 0;
#if OPENMX_GPU_HIP
    ctx->h_evec_stride = 0;
    ctx->h_transformed_s     = NULL;
    ctx->h_transformed_s_dim = 0;
    ctx->h_transformed_s_count = 0;
}

static dcomplex *BandCol_GpuSolver_SaveDeviceEigenvectors(BandColState *state, dcomplex *evec_device, int n, int stride)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              evec_count;

    if (evec_device == NULL || n <= 0 || stride <= 0) {
        BandCol_AbortWithMessage("MAGMA dense device eigenvectors are not available in Band_DFT_Col.c.");
    }

    evec_count = (size_t)n * (size_t)stride;

    if (ctx->h_evec_count < evec_count) {
        dcomplex *new_evec = (dcomplex *)openmx_core_native_realloc(state->resources,ctx->h_evec,sizeof(dcomplex) * evec_count);
#else
    ctx->h_evec_cols = 0;
    ctx->h_transformed_s     = NULL;
    ctx->h_transformed_s_dim = 0;
    ctx->h_transformed_s_count = 0;
}

/* Only the first maxn states of the (basis-major, stride n) eigenvector
   matrix are ever consumed: the solver ran with range iu = maxn, and the DM
   kernel reads k < nk = maxn.  Saving the n x maxn panel instead of the full
   n x n matrix cuts both the owner-rank host buffer and the D2H/H2D round
   trip by 1 - maxn/n (roughly 60% here). */
static dcomplex *BandCol_GpuSolver_SaveDeviceEigenvectors(BandColState *state, dcomplex *evec_device, int n, int maxn)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              panel_count;

    if (evec_device == NULL) {
        BandCol_AbortWithMessage("GPUSOLVER device eigenvectors are not available in Band_DFT_Col.c.");
    }
    if (maxn <= 0 || n < maxn) {
        BandCol_AbortWithMessage("Invalid eigenvector panel width in Band_DFT_Col.c.");
    }

    panel_count = (size_t)n * (size_t)maxn;

    if (ctx->h_evec_count < panel_count) {
        dcomplex *new_evec = (dcomplex *)openmx_core_native_realloc(state->resources,ctx->h_evec,sizeof(dcomplex) * panel_count);
#endif /* OPENMX_GPU_HIP */
        if (new_evec == NULL) {
            BandCol_AbortWithMessage("Failed to allocate host eigenvector buffer in Band_DFT_Col.c.");
        }
        ctx->h_evec      = new_evec;
#if OPENMX_GPU_HIP
        ctx->h_evec_count = evec_count;
    }
    ctx->h_evec_dim = n;
    ctx->h_evec_stride = stride;

    if (state->mgpu_host_dense) memcpy(ctx->h_evec,evec_device,sizeof(dcomplex)*evec_count);
    else wait_hipfunc(hipMemcpy(ctx->h_evec, evec_device, sizeof(dcomplex) * evec_count, hipMemcpyDeviceToHost));
#else
        ctx->h_evec_count = panel_count;
    }
    ctx->h_evec_dim = n;
    ctx->h_evec_cols = maxn;

    if (state->mgpu_host_dense) {
        for (int j=0;j<n;++j) memcpy(ctx->h_evec+(size_t)j*maxn,evec_device+(size_t)j*n,(size_t)maxn*sizeof(dcomplex));
        return ctx->h_evec;
    }
    wait_cudafunc(cudaMemcpy2D(ctx->h_evec, sizeof(dcomplex) * (size_t)maxn,
                               evec_device, sizeof(dcomplex) * (size_t)n,
                               sizeof(dcomplex) * (size_t)maxn, (size_t)n,
                               cudaMemcpyDeviceToHost));
#endif
    return ctx->h_evec;
}

static dcomplex *BandCol_GpuSolver_HostEigenvectors(BandColState *state)
{
    return state->gpusolver_ctx.h_evec;
}

#if OPENMX_GPU_HIP
static dcomplex *BandCol_GpuSolver_UploadHostEigenvectors_Hip(BandColState *state, int n)
{
    if (state->mgpu_host_dense) return state->gpusolver_ctx.h_evec;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              evec_count;
    int                 stride;

    if (n <= 0) {
        BandCol_AbortWithMessage("Invalid eigenvector dimension in Band_DFT_Col.c.");
    }
    if (ctx->h_evec == NULL || ctx->h_evec_dim != n || ctx->h_evec_stride <= 0) {
        BandCol_AbortWithMessage("MAGMA dense host eigenvectors are not available in Band_DFT_Col.c.");
    }

    stride = ctx->h_evec_stride;
    evec_count = (size_t)n * (size_t)stride;

    if (ctx->d_evec_count < evec_count) {
        if (ctx->d_evec != NULL) {
            wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_evec));
        }
        wait_hipfunc(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_evec,sizeof(dcomplex) * evec_count));
        ctx->d_evec_count = evec_count;
    }
    ctx->d_evec_dim = n;
    ctx->d_evec_stride = stride;

    wait_hipfunc(hipMemcpy(ctx->d_evec, ctx->h_evec, sizeof(dcomplex) * evec_count, hipMemcpyHostToDevice));
    return ctx->d_evec;
}

static int BandCol_GpuSolver_EigenvectorStride(BandColState *state)
{
    if (state->mgpu_host_dense) return state->host_stride;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;

    if (ctx->d_evec != NULL && 0 < ctx->d_evec_stride) {
        return ctx->d_evec_stride;
    }
    if (ctx->h_evec != NULL && 0 < ctx->h_evec_stride) {
        return ctx->h_evec_stride;
    }
    return ctx->matrix_dim;
#else
/* Re-uploads the n x maxn panel saved above; the consumer must index it with
   stride maxn, not n. */
static dcomplex *BandCol_GpuSolver_UploadHostEigenvectors_Cuda(BandColState *state, int n, int maxn,int *host)
{
    *host=state->mgpu_host_dense;
    if (*host) return state->gpusolver_ctx.h_evec;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              panel_count;

    if (n <= 0 || maxn <= 0) {
        BandCol_AbortWithMessage("Invalid eigenvector dimension in Band_DFT_Col.c.");
    }
    if (ctx->h_evec == NULL || ctx->h_evec_dim != n || ctx->h_evec_cols != maxn) {
        BandCol_AbortWithMessage("GPUSOLVER host eigenvectors are not available in Band_DFT_Col.c.");
    }

    panel_count = (size_t)n * (size_t)maxn;

    if (ctx->d_evec_dim < n || ctx->d_evec_cols != maxn) {
        if (ctx->d_evec != NULL) {
            wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_evec));
        }
        ctx->d_evec=NULL;ctx->d_evec_dim=ctx->d_evec_cols=0;
        if(OpenMX_Resource_GpuMalloc(state->resources,(void**)&ctx->d_evec,sizeof(dcomplex)*panel_count)!=cudaSuccess){
            openmx_gpu_consume_oom();*host=1;return ctx->h_evec;
        }
        ctx->d_evec_dim  = n;
        ctx->d_evec_cols = maxn;
    }

    wait_cudafunc(cudaMemcpy(ctx->d_evec, ctx->h_evec, sizeof(dcomplex) * panel_count, cudaMemcpyHostToDevice));
    return ctx->d_evec;
#endif /* OPENMX_GPU_HIP */
}

static int BandCol_GpuSolver_HasHostTransformedS(BandColState *state, int n)
{
    if (state->mgpu_host_dense) return state->host_n==n;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;

    return (ctx->h_transformed_s != NULL && ctx->h_transformed_s_dim == n);
}

static int BandCol_GpuSolver_HasDeviceTransformedS(BandColState *state, int n)
{
#if OPENMX_GPU_HIP
    if (state->mgpu_host_dense) return state->host_n==n;
#endif
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;

    return (ctx->initialized && ctx->transformed_s_valid && ctx->transformed_s_dim == n);
}

static void BandCol_GpuSolver_SaveTransformedS(BandColState *state, int n)
{
    if (state->mgpu_host_dense) return;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              matrix_count;

    matrix_count = (size_t)n * (size_t)n;

    if (ctx->h_transformed_s_count < matrix_count) {
        dcomplex *new_s = (dcomplex *)openmx_core_native_realloc(state->resources,ctx->h_transformed_s,sizeof(dcomplex) * matrix_count);
        if (new_s == NULL) {
            BandCol_AbortWithMessage("Failed to allocate host transformed-overlap buffer in Band_DFT_Col.c.");
        }
        ctx->h_transformed_s = new_s;
        ctx->h_transformed_s_count = matrix_count;
    }
#if OPENMX_GPU_HIP
    wait_hipfunc(hipMemcpy(ctx->h_transformed_s, ctx->d_S, sizeof(dcomplex) * matrix_count, hipMemcpyDeviceToHost));
#else
    wait_cudafunc(cudaMemcpy(ctx->h_transformed_s, ctx->d_S, sizeof(dcomplex) * matrix_count, cudaMemcpyDeviceToHost));
#endif
    ctx->h_transformed_s_dim = n;
}

static void BandCol_GpuSolver_LoadTransformedS(BandColState *state, int n)
{
#if OPENMX_GPU_HIP
    if (state->mgpu_host_dense) return;
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              matrix_count;
#else
    if (state->mgpu_host_dense) { if (state->host_n!=n) BandCol_AbortWithMessage("Missing MAGMA overlap cache"); return; }
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              matrix_count;
    double              prof_t0 = 0.0;
#endif

    if (!BandCol_GpuSolver_HasHostTransformedS(state, n)) {
        BandCol_AbortWithMessage("Cached transformed overlap is not available in Band_DFT_Col.c.");
    }

    matrix_count = (size_t)n * (size_t)n;
#if OPENMX_GPU_HIP
    BandCol_GpuSolver_EnsureMatrixCapacity(state, n);
    wait_hipfunc(hipMemcpy(ctx->d_S, ctx->h_transformed_s, sizeof(dcomplex) * matrix_count, hipMemcpyHostToDevice));
#else
    BANDCOL_PROF_T0(prof_t0);
    BandCol_GpuSolver_EnsureMatrixCapacity(state, n);
    BANDCOL_PROF_ADD(load_s_alloc, prof_t0);
    BANDCOL_PROF_T0(prof_t0);
    wait_cudafunc(cudaMemcpy(ctx->d_S, ctx->h_transformed_s, sizeof(dcomplex) * matrix_count, cudaMemcpyHostToDevice));
    BANDCOL_PROF_ADD(load_s_h2d, prof_t0);
#endif
    ctx->transformed_s_valid = 1;
    ctx->transformed_s_dim   = n;
}

static void BandCol_GpuSolver_ClearHostEigenvectors(BandColState *state)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;

    openmx_core_native_free(state->resources,ctx->h_evec);
    ctx->h_evec      = NULL;
    ctx->h_evec_dim  = 0;
    ctx->h_evec_count = 0;
#if OPENMX_GPU_HIP
    ctx->h_evec_stride = 0;
#else
    ctx->h_evec_cols = 0;
#endif
}

static void BandCol_GpuSolver_Init(BandColState *state)
{
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;
    int                  current_device;

    OpenMXGpuWait(OpenMXGpuGetDevice(&current_device));

    if (ctx->initialized && ctx->device_id == current_device) {
        return;
    }

    if (ctx->initialized) {
        BandCol_GpuSolver_Destroy(state);
    }

#if OPENMX_GPU_HIP
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&ctx->hipblas));
    ctx->gpusolver = NULL;
#else
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&ctx->cublas));
    OpenMXSolverWait(OpenMX_Resource_SolverCreate(state->resources,&ctx->gpusolver));
#endif

    ctx->initialized = 1;
    ctx->device_id   = current_device;
}

static void BandCol_GpuSolver_EnsureMatrixCapacity(BandColState *state, int n)
{
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;
    size_t               matrix_bytes;
    size_t               vector_bytes;

    if (n <= 0) {
        BandCol_AbortWithMessage("Invalid matrix size in BandCol_GpuSolver_EnsureMatrixCapacity.");
    }

    BandCol_GpuSolver_Init(state);

    if (n <= ctx->matrix_dim) {
        return;
    }
#if !OPENMX_GPU_HIP
    memset(&state->held, 0, sizeof(state->held));
#endif

    if (ctx->d_S != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_S));
    if (ctx->d_H != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_scale != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_scale));
    if (ctx->d_W != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_W));
    if (ctx->d_info != NULL)
        OpenMXGpuWait(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));

    matrix_bytes = sizeof(dcomplex) * (size_t)n * (size_t)n;
    vector_bytes = sizeof(dcomplex) * (size_t)n;

    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_S,matrix_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_H,matrix_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_tmp,matrix_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_scale,vector_bytes));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_W,sizeof(double) * (size_t)n));
    OpenMXGpuWait(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_info,sizeof(int32_t)));

    ctx->matrix_dim          = n;
    ctx->transformed_s_valid = 0;
    ctx->transformed_s_dim   = 0;
}

#if OPENMX_GPU_HIP
static void BandCol_GpuSolver_Eigen_Hip(BandColState *state, dcomplex * d_A, int m, int maxn, double * W_host)
{
    int  info;
    int  mout = 0;
    char msg[256];

    if (m <= 0 || maxn <= 0 || maxn > m || d_A == NULL || W_host == NULL) {
        BandCol_AbortWithMessage("Invalid MAGMA eigensolver dimensions in Band_DFT_Col.c.");
    }

    BandCol_GpuSolver_EnsureMatrixCapacity(state, m);

    if (openmx_gpu_eigensolver_use_hipsolver()) {
        info = openmx_hipsolver_zheevd_gpu(m, maxn, d_A, W_host, &mout);
    } else {
        info = openmx_magma_zheevdx_gpu(m, maxn, d_A, W_host, &mout);
    }

    if (info != 0) {
        snprintf(msg, sizeof(msg), "GPU eigensolver (zheevd/zheevdx) failed in Band_DFT_Col.c: info=%d", info);
        BandCol_AbortWithMessage(msg);
    }
    if (mout != maxn) {
        snprintf(msg, sizeof(msg), "GPU eigensolver returned %d eigenpairs, expected %d in Band_DFT_Col.c.",
                 mout, maxn);
#else
/* the FP64 eigensolver's workspaces; 0 when the device has no room */
static int BandCol_GpuSolver_EnsureWorkspace(BandColState *state, int m, int maxn, dcomplex * d_A, int want_vectors)
{
    BandColGpuSolverCtx * ctx  = &state->gpusolver_ctx;
    cusolverEigMode_t    jobz = want_vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    cublasFillMode_t     uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t   range;
    double               vl      = 0.0;
    double               vu      = 0.0;
    int64_t              h_meig  = 0;
    size_t               d_bytes = 0;
    size_t               h_bytes = 0;

    if (m <= 0 || maxn <= 0 || maxn > m) {
        BandCol_AbortWithMessage("Invalid eigensolver dimensions in BandCol_GpuSolver_EnsureWorkspace.");
    }

    BandCol_GpuSolver_EnsureMatrixCapacity(state, m);

    range = CUSOLVER_EIG_RANGE_I;

    OpenMXSolverWait(cusolverDnXsyevdx_bufferSize(ctx->gpusolver, NULL, jobz, range, uplo, m, CUDA_C_64F,
                                               (cuDoubleComplex *)d_A, m, &vl, &vu, 1L, maxn, &h_meig, CUDA_R_64F,
                                               ctx->d_W, CUDA_C_64F, &d_bytes, &h_bytes));

    if (d_bytes > ctx->d_work_bytes) {
        if (ctx->d_work != NULL)
            wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
        ctx->d_work_bytes = 0;
        ctx->d_work = openmx_eigen_refine_fp64_work(state->resources, d_bytes, state->plan_verbose);
        if (ctx->d_work == NULL) return 0;
        ctx->d_work_bytes = d_bytes;
    }

    if (h_bytes == 0) {
        if (ctx->h_work != NULL)
            openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work       = NULL;
        ctx->h_work_bytes = 0;
    } else if (h_bytes > ctx->h_work_bytes) {
        if (ctx->h_work != NULL)
            openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = openmx_core_native_malloc(state->resources,1,h_bytes,0);
        if (ctx->h_work == NULL) {
            BandCol_AbortWithMessage("Failed to allocate host workspace in BandCol_GpuSolver_EnsureWorkspace.");
        }
        ctx->h_work_bytes = h_bytes;
    }
    return 1;
}

/* The eigenproblem of BandCol_GpuSolver_Eigen_Cuda in LAPACK, always with
   the vectors, when the device has no room for cuSOLVER's workspace. */
static void BandCol_GpuSolver_EigenOnHost(BandColState *state, dcomplex * d_A, int m, int maxn, double * W_host)
{
    size_t const bytes = sizeof(dcomplex) * (size_t)m * (size_t)m;
    dcomplex    *A     = (dcomplex *)openmx_core_native_malloc(state->resources,1,bytes,0);

    if (A == NULL) {
        BandCol_AbortWithMessage("Failed to allocate the host eigenproblem in Band_DFT_Col.c.");
    }
    if (state->plan_verbose) {
        printf("<Band_DFT_Col> solving n=%d on the CPU\n", m);
        fflush(stdout);
    }
    wait_cudafunc(cudaMemcpy(A, d_A, bytes, cudaMemcpyDeviceToHost));
    if (!openmx_dense_cpu_eigen(m, maxn, 1, A, m, W_host)) {
        BandCol_AbortWithMessage("The CPU eigensolver failed in Band_DFT_Col.c.");
    }
    wait_cudafunc(cudaMemcpy(d_A, A, sizeof(dcomplex) * (size_t)m * (size_t)maxn, cudaMemcpyHostToDevice));
    openmx_core_native_free(state->resources,A);
}

static void BandCol_GpuSolver_Eigen_Cuda(BandColState *state, dcomplex * d_A, int m, int maxn, double * W_host, int want_vectors)
{
    BandColGpuSolverCtx * ctx  = &state->gpusolver_ctx;
    cusolverEigMode_t    jobz = want_vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    cublasFillMode_t     uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t   range;
    double               vl     = 0.0;
    double               vu     = 0.0;
    int64_t              h_meig = 0;
    int32_t              info   = 0;
    char                 msg[256];

    if (!BandCol_GpuSolver_EnsureWorkspace(state, m, maxn, d_A, want_vectors)) {
        BandCol_GpuSolver_EigenOnHost(state, d_A, m, maxn, W_host);
        return;
    }
    range = CUSOLVER_EIG_RANGE_I;

    const int profile = openmx_env_flag_at(OPENMX_ENV_GPU_EIGENSOLVER_PROFILE, 0);
    const double started = profile ? MPI_Wtime() : 0.0;
    OpenMXSolverWait(cusolverDnXsyevdx(ctx->gpusolver, NULL, jobz, range, uplo, m, CUDA_C_64F, (cuDoubleComplex *)d_A, m,
                                    &vl, &vu, 1L, maxn, &h_meig, CUDA_R_64F, ctx->d_W, CUDA_C_64F, ctx->d_work,
                                    ctx->d_work_bytes, ctx->h_work, ctx->h_work_bytes, ctx->d_info));

    wait_cudafunc(cudaMemcpy(W_host, ctx->d_W, sizeof(double) * (size_t)maxn, cudaMemcpyDeviceToHost));
    wait_cudafunc(cudaMemcpy(&info, ctx->d_info, sizeof(int32_t), cudaMemcpyDeviceToHost));

    /* Match the HIP solve record after the existing blocking status copy.
       A dispatch decision alone does not prove that a device solve ran. */
    if (profile) {
        const double elapsed = MPI_Wtime() - started;
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        fprintf(stderr, "GPUEIGENPROF rank=%d n=%d maxn=%d type=complex backend=cusolver attempt=1 "
                        "seconds=%.6f info=%d mout=%lld\n",
                rank, m, maxn, elapsed, (int)info, (long long)h_meig);
    }
    if (info != 0) {
        snprintf(msg, sizeof(msg), "cusolverDnXsyevdx failed in Band_DFT_Col.c: info=%d", (int)info);
        BandCol_AbortWithMessage(msg);
    }
    if (h_meig != (int64_t)maxn) {
        snprintf(msg, sizeof(msg), "cusolverDnXsyevdx returned %lld eigenpairs, expected %d in Band_DFT_Col.c.",
                 (long long)h_meig, maxn);
#endif /* OPENMX_GPU_HIP */
        BandCol_AbortWithMessage(msg);
    }
}

static void BandCol_HostEnsure(BandColState *state, int n)
{
    if (state->host_n==n) return;
    openmx_core_native_free(state->resources,state->host_s); openmx_core_native_free(state->resources,state->host_h); openmx_core_native_free(state->resources,state->host_tmp);
    state->host_s=openmx_core_native_malloc(state->resources,1,(size_t)n*n*sizeof(dcomplex),0);
    state->host_h=openmx_core_native_malloc(state->resources,1,(size_t)n*n*sizeof(dcomplex),0);
    state->host_tmp=openmx_core_native_malloc(state->resources,1,(size_t)n*n*sizeof(dcomplex),0);
    if (!state->host_s || !state->host_h || !state->host_tmp)
        BandCol_AbortWithMessage("Cannot allocate MAGMA host dense workspace");
    state->host_n=n;
}

static void BandCol_GpuSolver_PrepareTransformedS(BandColState *state, int build_from_overlap, int n, dcomplex * Ss, double * ko,
                                                 double * koS)
{
    if (state->mgpu_host_dense) {
        BandCol_HostEnsure(state, n);
        if (build_from_overlap) {
            /* Construct_Band_CsHs populated the private full matrix. Ss
               may be only a local ScaLAPACK block on this MPI rank. */
            if (!openmx_mgpu_host_solve(n,n,1,state->host_s,n,ko+1)) BandCol_AbortWithMessage(openmx_mgpu_host_error());
#pragma omp parallel for
            for (int j=0;j<n;++j) {
                if (ko[j+1]<0.0) ko[j+1]=1.0e-10;
                koS[j+1]=ko[j+1];
                const double scale=1.0/sqrt(ko[j+1]);
                for (int i=0;i<n;++i) {
                    state->host_s[(size_t)j*n+i].r*=scale;
                    state->host_s[(size_t)j*n+i].i*=scale;
                }
            }
        }
#if OPENMX_GPU_HIP
        state->gpusolver_ctx.transformed_s_valid=1;
        state->gpusolver_ctx.transformed_s_dim=n;
#endif
        return;
    }
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;
    size_t               matrix_bytes;
    int                  l;

    BandCol_GpuSolver_EnsureMatrixCapacity(state, n);

    if (!build_from_overlap && ctx->transformed_s_valid && ctx->transformed_s_dim == n) {
        return;
    }

    matrix_bytes = sizeof(dcomplex) * (size_t)n * (size_t)n;

    if (build_from_overlap) {
        if (Ss != NULL) {
            OpenMXGpuWait(OpenMXGpuMemcpy(ctx->d_S, Ss, matrix_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE));
        }
#if OPENMX_GPU_HIP
        BandCol_GpuSolver_Eigen_Hip(state, ctx->d_S, n, n, ko + 1);
#else
        BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_S, n, n, ko + 1, 1);
#if OPENMX_GPU_CUDA
        state->forward_positive_n = n;
        for (int j = 1; j <= n; ++j) {
            if (!(ko[j] > 0.0) || !isfinite(ko[j])) {
                state->forward_positive_n = 0;
                if (state->forward_L) {
                    state->forward_L = 0;
                    state->plan_forward_full = 0;
                }
                break;
            }
        }
#endif
#endif

        if (n > ctx->scale_dim) {
            dcomplex *new_scale = (dcomplex *)openmx_core_native_realloc(state->resources,ctx->h_scale,sizeof(dcomplex) * (size_t)n);
            if (new_scale == NULL) {
                BandCol_AbortWithMessage("Failed to allocate overlap scale buffer in Band_DFT_Col.c.");
            }
            ctx->h_scale  = new_scale;
            ctx->scale_dim = n;
        }

        for (l = 1; l <= n; l++) {
            if (ko[l] < 0.0) {
                ko[l] = 1.0e-10;
            }
            koS[l]              = ko[l];
            ctx->h_scale[l - 1].r = 1.0 / sqrt(ko[l]);
            ctx->h_scale[l - 1].i = 0.0;
        }

        OpenMXGpuWait(OpenMXGpuMemcpy(ctx->d_scale, ctx->h_scale, sizeof(dcomplex) * (size_t)n, OPENMX_GPU_COPY_HOST_TO_DEVICE));

#if OPENMX_GPU_HIP
        if (!openmx_gpu_transform ||
            !openmx_gpu_transform(OPENMX_GPU_SCALE_COLUMNS,1,n,n,ctx->d_S,n,ctx->d_scale,0,ctx->d_tmp,n,1,0.0))
        OpenMXBlasWait(hipblasZdgmm(ctx->hipblas, HIPBLAS_SIDE_RIGHT, n, n, (hipDoubleComplex *)ctx->d_S, n,
#else
        if (!openmx_gpu_transform(OPENMX_GPU_SCALE_COLUMNS,1,n,n,ctx->d_S,n,ctx->d_scale,0,ctx->d_tmp,n,1,0.0))
        OpenMXBlasWait(cublasZdgmm(ctx->cublas, CUBLAS_SIDE_RIGHT, n, n, (cuDoubleComplex *)ctx->d_S, n,
#endif
                                  (OpenMXGpuComplex *)ctx->d_scale, 1, (OpenMXGpuComplex *)ctx->d_tmp, n));

        {
            dcomplex * swap_tmp = ctx->d_S;
            ctx->d_S            = ctx->d_tmp;
            ctx->d_tmp          = swap_tmp;
        }

    } else {
        if (Ss != NULL) {
            OpenMXGpuWait(OpenMXGpuMemcpy(ctx->d_S, Ss, matrix_bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE));
        } else if (!(ctx->transformed_s_valid && ctx->transformed_s_dim == n)) {
            BandCol_AbortWithMessage("Device overlap is not ready in BandCol_GpuSolver_PrepareTransformedS.");
        }
    }

    ctx->transformed_s_valid = 1;
    ctx->transformed_s_dim   = n;
}

#if OPENMX_GPU_HIP
static void BandCol_ZgemmLogCpuFallbackOnce(BandColState *state, hipblasStatus_t status, int m, int n, int k)
{

    if (state->ZgemmLogCpuFallbackOnce_logged) {
        return;
    }
    fprintf(stderr,
            "<Band_DFT_Col> GPU ZGEMM (GEMMul8/MAGMA) failed for m=%d,n=%d,k=%d: status=%d. "
            "Falling back to CPU BLAS zgemm.\n",
            m, n, k, (int)status);
    fflush(stderr);
    state->ZgemmLogCpuFallbackOnce_logged = 1;
}

static void BandCol_ZgemmCpu(hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,
                             dcomplex const *A, dcomplex const *B, dcomplex *C)
{
    char transa_cpu = (transa == HIPBLAS_OP_C) ? 'C' : ((transa == HIPBLAS_OP_T) ? 'T' : 'N');
    char transb_cpu = (transb == HIPBLAS_OP_C) ? 'C' : ((transb == HIPBLAS_OP_T) ? 'T' : 'N');
    int mi = m;
    int ni = n;
    int ki = k;
    int lda = m;
    int ldb = k;
    int ldc = m;
    dcomplex alpha = {1.0, 0.0};
    dcomplex beta = {0.0, 0.0};

    zgemm_(&transa_cpu, &transb_cpu, &mi, &ni, &ki, &alpha, (dcomplex *)A, &lda, (dcomplex *)B, &ldb, &beta, C, &ldc);
}

/* ZGEMM on device pointers: GEMMul8 first (which itself falls back to MAGMA when the
   GPU workspace cannot be allocated); if both fail, copy the operands to the host
   and run CPU BLAS zgemm, then copy the result back to the device. */
static void BandCol_GpuSolver_ZgemmDevice(BandColState *state, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,
                                         dcomplex const *d_A, dcomplex const *d_B, dcomplex *d_C)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    hipDoubleComplex     alpha = make_hipDoubleComplex(1.0, 0.0);
    hipDoubleComplex     beta  = make_hipDoubleComplex(0.0, 0.0);
    hipblasStatus_t      status;
    size_t              a_bytes, b_bytes, c_bytes;
    dcomplex           *A, *B, *C;

    status = openmx_gemmul8Zgemm(ctx->hipblas, transa, transb, m, n, k, &alpha, (hipDoubleComplex const *)d_A, m,
                                 (hipDoubleComplex const *)d_B, k, &beta, (hipDoubleComplex *)d_C, m);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        return;
    }

    BandCol_ZgemmLogCpuFallbackOnce(state, status, m, n, k);

    a_bytes = sizeof(dcomplex) * (size_t)m * (size_t)k;
    b_bytes = sizeof(dcomplex) * (size_t)k * (size_t)n;
    c_bytes = sizeof(dcomplex) * (size_t)m * (size_t)n;

    A = (dcomplex *)openmx_core_native_malloc(state->resources,1,a_bytes,0);
    B = (dcomplex *)openmx_core_native_malloc(state->resources,1,b_bytes,0);
    C = (dcomplex *)openmx_core_native_malloc(state->resources,1,c_bytes,0);
    if (A == NULL || B == NULL || C == NULL) {
        BandCol_AbortWithMessage("Out of host memory in CPU ZGEMM fallback in Band_DFT_Col.c.");
    }

    wait_hipfunc(hipMemcpy(A, d_A, a_bytes, hipMemcpyDeviceToHost));
    wait_hipfunc(hipMemcpy(B, d_B, b_bytes, hipMemcpyDeviceToHost));

    BandCol_ZgemmCpu(transa, transb, m, n, k, A, B, C);

    wait_hipfunc(hipMemcpy(d_C, C, c_bytes, hipMemcpyHostToDevice));

    openmx_core_native_free(state->resources,C);
    openmx_core_native_free(state->resources,B);
    openmx_core_native_free(state->resources,A);
}

#include "openmx_band_col_transform_hip.h"
#else
static void BandCol_GpuSolver_Zgemm_OpenACC(BandColState *state, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
                                           dcomplex const * A, dcomplex const * B, dcomplex * C)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    cuDoubleComplex     alpha = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex     beta  = make_cuDoubleComplex(0.0, 0.0);

    BandCol_GpuSolver_Init(state);

#pragma acc data present(A[0 : m * k], B[0 : k * n], C[0 : m * n])
#pragma acc host_data use_device(A, B, C)
    {
        OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, transa, transb, m, n, k, &alpha, (cuDoubleComplex const *)A, m,
                                             (cuDoubleComplex const *)B, k, &beta, (cuDoubleComplex *)C, m));
    }
}

static void BandCol_GpuSolver_EigenHost_Cuda(dcomplex *A, double *ko, int n, int maxn)
{
    int info;

    info = gpusolver_Syevdx_Complex(A, ko, n, maxn);

    for (int i = maxn; i >= 1; i--) {
        ko[i] = ko[i - 1];
    }

    if (info != 0) {
        printf("cusolverDnXsyevdx: info=%d\n", info);
        exit(10);
    }
}

static cudaError_t BandCol_TryDeviceMalloc(BandColState *state, void **ptr, size_t bytes)
{
    cudaError_t status = OpenMX_Resource_GpuMalloc(state->resources,ptr,bytes);

    if (status != cudaSuccess) {
        *ptr = NULL;
        openmx_gpu_consume_oom();
    }
    return status;
}

static void *BandCol_MallocArray(BandColState *state, size_t count, size_t elem_size, const char *label)
{
    void *ptr = openmx_core_native_malloc(state->resources,1,count * elem_size,0);

    if (ptr == NULL) {
        char msg[256];

        snprintf(msg, sizeof(msg), "Failed to allocate %s (%zu bytes) in Band_DFT_Col.c.", label, count * elem_size);
        BandCol_AbortWithMessage(msg);
    }
    return ptr;
}

#include "openmx_band_back_cuda.h"

/* cuSOLVER scratch is not live across either transform. When planning
   reuses those bytes, finish any preceding use and actually free them.
   The next solve allocates the required size through its normal path. */
static void BandCol_BeginTransform(BandColState *state)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    if (ctx->d_work != NULL) {
        wait_cudafunc(cudaDeviceSynchronize());
        wait_cudafunc(OpenMX_Resource_GpuFree(state->resources, ctx->d_work));
        ctx->d_work = NULL;
        ctx->d_work_bytes = 0;
    }
}

/* CUDA Band has no prepared-X residue cache. Do not use the Cluster
   precision/reuse settings for these k-point matrices. */
static void BandCol_DropTransformScratch(BandColGpuSolverCtx *ctx)
{
    cudaStream_t stream;
    OpenMXBlasWait(cublasGetStream(ctx->cublas, &stream));
    wait_cudafunc(cudaStreamSynchronize(stream));
    openmx_gemmul8TrimWorkspaces();
}

static void BandCol_ForwardProducts(BandColState *state, int n)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    cuDoubleComplex *h = (cuDoubleComplex *)ctx->d_H;
    cuDoubleComplex *x = (cuDoubleComplex *)ctx->d_S;
    cuDoubleComplex *tmp = (cuDoubleComplex *)ctx->d_tmp;

#if OPENMX_GPU_CUDA
    /* Only a direct H X, X†(H X) pair. No low-precision history. */
    if (state->forward_L) {
        if (state->plan_forward_full) BandCol_BeginTransform(state);
        OpenMXBlasWait(openmx_band_fast_forward(ctx->cublas, 0, n, x, h, tmp,
                                                state->forward_L, state->plan_forward_full));
        OpenMXBlasWait(openmx_band_fast_forward(ctx->cublas, 1, n, x, tmp, h,
                                                state->forward_L, state->plan_forward_full));
        if (state->plan_forward_full) BandCol_DropTransformScratch(ctx);
        /* The SCF controller combines this flag with MPI_BOR and reruns
           the stopping candidate in the reference phase. */
        openmx_fp32_note_use(OPENMX_FP32_USED);
        return;
    }
#endif

    if (state->plan_forward_full) {
        BandCol_BeginTransform(state);
        OpenMXBlasWait(openmx_gemmul8ZgemmFixedBand(ctx->cublas, 0, n, x, h, tmp));
        OpenMXBlasWait(openmx_gemmul8ZgemmFixedBand(ctx->cublas, 1, n, x, tmp, h));
        BandCol_DropTransformScratch(ctx);
    } else {
        const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
        OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                                          h, n, x, n, &beta, tmp, n));
        OpenMXBlasWait(openmx_gemmul8Zgemm(ctx->cublas, CUBLAS_OP_C, CUBLAS_OP_N, n, n, n, &alpha,
                                          x, n, tmp, n, &beta, h, n));
    }
}

static void BandCol_GpuSolver_BackTransformDevice_Cuda(BandColState *state, int n, int maxn, int panel_only)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    const int rows = openmx_band_back_rows(n, maxn, panel_only,
                                          openmx_env_flag_at(OPENMX_ENV_BAND_RECT_BACK, 0));
    double prof_t0 = 0.0;

    BANDCOL_PROF_T0(prof_t0);
    const int unblocked = state->plan_back_rows == rows;
    if (unblocked) BandCol_BeginTransform(state);
    OpenMXBlasWait(openmx_band_back_product(ctx->cublas, n, rows, unblocked,
                                          (const cuDoubleComplex *)ctx->d_H, (const cuDoubleComplex *)ctx->d_S,
                                          (cuDoubleComplex *)ctx->d_tmp));
    if (unblocked) BandCol_DropTransformScratch(ctx);
    BANDCOL_PROF_ADD(gemm_back, prof_t0);
}

/* After a dense solve of the one-k-point-per-rank path: the GEMMul8
   workspace goes, and the eigenvectors stay on the device or go to the
   host with the device buffers released (the memory model of the path);
   the refined eigensolver's basis stays only for a warm start. */
static void BandCol_AfterDenseSolve_Cuda(BandColState *state, dcomplex *evec_device, int n, int maxn)
{
    double prof_t0 = 0.0;

    if (BandCol_GemmWorkspaceTurnRelease()) {
        openmx_gemmul8ReleaseWorkspaces();
    }
    if (BandCol_GpuPersistentDecide(state)) {
        /* eigenvectors stay device-resident in d_tmp until the DM phase */
        (void)evec_device;
    } else {
        BANDCOL_PROF_T0(prof_t0);
        BandCol_GpuSolver_SaveDeviceEigenvectors(state, evec_device, n, maxn);
        BANDCOL_PROF_ADD(evec_d2h, prof_t0);
        BANDCOL_PROF_T0(prof_t0);
        BandCol_ConstructCache_Reset(state);
        BandCol_GpuSolver_ReleaseDeviceMemory(state);
        /* the basis of the refined eigensolver stays only for a warm start
           of the next step (OPENMX_EIGEN_REFINE_WARM_BAND) */
        if (!openmx_eigen_refine_warm_band_enabled()) BandCol_RefineDropBasis(state);
        BANDCOL_PROF_ADD(release1, prof_t0);
    }
}

/* After pass 1 of a staged refined solve (serialized turns): the device goes
   to the next turn, the basis lives in the host slot */
static void BandCol_AfterStagedTurn(BandColState *state)
{
    if (BandCol_GemmWorkspaceTurnRelease()) {
        openmx_gemmul8ReleaseWorkspaces();
    }
    BandCol_ConstructCache_Reset(state);
    BandCol_GpuSolver_ReleaseDeviceMemory(state);
    BandCol_RefineDropBasis(state);
}

/* Inspect the buffers after pass 1, and again before doing any construction
   for pass 2. The host slot is deliberately independent of a device token. */
static OpenMXBandPass BandCol_PassSnapshot(BandColState *state, int owner, int k, int spin, int n, int maxn)
{
    const BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    const EigenRefineState *ks = &state->kref_state;
    OpenMXBandPass p = {0};
    if (state->pass_mode < OPENMX_PASS_X || owner != 1 || k != 1 || spin != 0 ||
        !state->refine.staged || state->kref_slots != 2 || state->kref_n != n ||
        !state->kref || !state->kref[owner].refined) return p;

    OpenMXGpuWait(OpenMXGpuGetDevice(&p.device));
    p.cycle = state;
    p.generation = state->pass_generation;
    p.step = state->refine.scf_iter;
    p.owner = owner;
    p.k = k;
    p.spin = spin;
    p.n = n;
    p.maxn = maxn;
    p.x = ctx->d_S;
    p.x_ready = ctx->device_id == p.device && ctx->matrix_dim >= n &&
                BandCol_GpuSolver_HasDeviceTransformedS(state, n);
    p.q = state->refine_x;
    p.lambda = ks->lam;
    p.delta_cold = ks->delta_cold;
    p.basis_ready = state->refine_x_n == n && ks->capacity >= n && ks->basis_valid && ks->basis_n == n;
    p.a = ctx->d_H;
    p.a_ready = state->kref[owner].preserved_a && ctx->d_tmp && ctx->d_W;
    return p;
}

static int BandCol_PassMatch(BandColState *state, int owner, int k, int spin, int n, int maxn)
{
    if (!state->held.x_ready) return OPENMX_PASS_NONE;
    const OpenMXBandPass now = BandCol_PassSnapshot(state, owner, k, spin, n, maxn);
    return openmx_band_pass_level(state->pass_mode, &state->held, &now);
}

static void BandCol_CloseFirstPass(BandColState *state, int owner, int k, int spin, int n, int maxn)
{
    state->held = BandCol_PassSnapshot(state, owner, k, spin, n, maxn);
    const int level = openmx_band_pass_level(state->pass_mode, &state->held, &state->held);
    if (level < OPENMX_PASS_X) {
        BandCol_AfterStagedTurn(state);
        return;
    }
    if (BandCol_GemmWorkspaceTurnRelease()) openmx_gemmul8ReleaseWorkspaces();
    BandCol_ConstructCache_Reset(state);
    if (level < OPENMX_PASS_BASIS) BandCol_RefineDropBasis(state);
}

#endif /* OPENMX_GPU_HIP */

/* The forward transform of a k-point's Hamiltonian into d_H: H (uploaded
   from H_in when given, else already on the device) to X^H H X */
static void BandCol_GpuSolver_ForwardTransformDevice(BandColState *state, int n, const dcomplex *H_in)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
#if OPENMX_GPU_HIP
    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim == n)) {
        BandCol_AbortWithMessage("Transformed overlap is not ready in BandCol_GpuSolver_ForwardTransformDevice.");
    }
    if (H_in != NULL) {
        wait_hipfunc(hipMemcpy(ctx->d_H, H_in, sizeof(dcomplex) * (size_t)n * (size_t)n, hipMemcpyHostToDevice));
    }
    BandCol_GpuSolver_ZgemmDevice(state, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, ctx->d_H, ctx->d_S, ctx->d_tmp);
    BandCol_GpuSolver_ZgemmDevice(state, HIPBLAS_OP_C, HIPBLAS_OP_N, n, n, n, ctx->d_S, ctx->d_tmp, ctx->d_H);
}

/* OPENMX_BAND_GEMMUL8_BACKTRANSFORM (default 1): the back transform of the
   eigenvectors through GEMMul8, as the NVIDIA version does, with the solve's
   workspace cap and reserve (openmx_gemmul8ZgemmSolve: the k-point turns
   share the device); 0 the native FP64 hipBLAS ZGEMM.  On gfx1200, whose
   FP64 rate is 1/32 of FP32, the maxn x n x n native product can dominate a
   k-point's solve once the eigensolver is refined. */
static int BandCol_GemmulBackTransformEnabled(BandColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_BACKTRANSFORM, 1);
}

/* C^T = (S V)^T of the first maxn vectors V in d_H: state-major with
   stride maxn into evec_t */
static void BandCol_GpuSolver_BackTransformGemm(BandColState *state, int n, int maxn, dcomplex *evec_t)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    hipDoubleComplex     alpha = make_hipDoubleComplex(1.0, 0.0);
    hipDoubleComplex     beta = make_hipDoubleComplex(0.0, 0.0);

    if (BandCol_GemmulBackTransformEnabled(state)) {
        OpenMXBlasWait(openmx_gemmul8ZgemmSolve(ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_T, maxn, n, n, &alpha,
                                              (const hipDoubleComplex *)ctx->d_H, n,
                                              (const hipDoubleComplex *)ctx->d_S, n, &beta,
                                              (hipDoubleComplex *)evec_t, maxn));
    }
    else {
        OpenMXBlasWait(hipblasZgemm(ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_T, maxn, n, n, &alpha,
                                  (hipDoubleComplex *)ctx->d_H, n, (hipDoubleComplex *)ctx->d_S, n, &beta,
                                  (hipDoubleComplex *)evec_t, maxn));
    }
}

/* The back transform of the first maxn vectors in d_H: C^T = (S V)^T, state-
   major with stride maxn, into the eigenvector buffer */
static dcomplex *BandCol_GpuSolver_BackTransformDevice_Hip(BandColState *state, int n, int maxn)
{
    dcomplex *evec_t = BandCol_GpuSolver_EnsureEigenvectorCapacity(state, n, maxn);

    BandCol_GpuSolver_BackTransformGemm(state, n, maxn, evec_t);
    return evec_t;
}

/* the module's view of the solver context */
#else
    double               prof_t0 = 0.0;

    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim == n)) {
        BandCol_AbortWithMessage("Transformed overlap is not ready in BandCol_GpuSolver_ForwardTransformDevice.");
    }
    BANDCOL_PROF_T0(prof_t0);
    if (H_in != NULL) {
        wait_cudafunc(cudaMemcpy(ctx->d_H, H_in, sizeof(dcomplex) * (size_t)n * (size_t)n, cudaMemcpyHostToDevice));
    }
    BandCol_ForwardProducts(state, n);
    BANDCOL_PROF_ADD(gemm_fwd, prof_t0);
}

/* the module's view of the solver context (handles and workspaces are
   re-created with every turn group) */
#endif /* OPENMX_GPU_HIP */
static OpenMXGpuError BandCol_RefineDeviceMalloc(void *context, void **ptr, size_t bytes)
{
    return BandCol_TryDeviceMalloc((BandColState *)context, ptr, bytes);
}
static void *BandCol_RefineHostAllocate(void *context, size_t count, size_t bytes, const char *label)
{
    return BandCol_MallocArray((BandColState *)context, count, bytes, label);
}

static void BandCol_RefineBindDevice(BandColState *state, EigenRefineDevice *dev)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;

#if OPENMX_GPU_HIP
    memset(dev, 0, sizeof(*dev));
    dev->hipblas = ctx->hipblas;
    dev->d_work = &ctx->d_work;
    dev->d_work_bytes = &ctx->d_work_bytes;
#else
    dev->cublas = ctx->cublas;
    dev->cusolver = ctx->gpusolver;
    dev->stream = 0;
    dev->d_work = &ctx->d_work;
    dev->d_work_bytes = &ctx->d_work_bytes;
    dev->h_work = &ctx->h_work;
    dev->h_work_bytes = &ctx->h_work_bytes;
#endif
    dev->d_info = ctx->d_info;
    dev->allocation_context = state;
    dev->try_malloc_owned = BandCol_RefineDeviceMalloc;
    dev->resources = state->resources;
    dev->host_malloc_owned = BandCol_RefineHostAllocate;
    dev->shared = 1;   /* the k-point owners' turns share the device */
#if !OPENMX_GPU_HIP
    dev->blocked = state->plan_blocked_products;
#endif
}

/* the device basis buffer of the refined solves (n x n complex); 0 when the
   device has no room */
static int BandCol_RefineEnsureDeviceBasis(BandColState *state, int n)
{
    size_t const nn = (size_t)n * (size_t)n;

    if (state->refine_x != NULL && state->refine_x_n != n) BandCol_RefineDropBasis(state);
    if (state->refine_x == NULL) {
        if (BandCol_TryDeviceMalloc(state, (void **)&state->refine_x, sizeof(dcomplex) * nn) != OPENMX_GPU_SUCCESS) {
            if (2 <= level_stdout) {
                printf("<Band_DFT_Col> no room for the %.1f MiB basis of the refined eigensolver; FP64 eigensolver\n",
                       (double)(sizeof(dcomplex) * nn) / (1024.0 * 1024.0));
                fflush(stdout);
            }
            return 0;
        }
        state->refine_x_n = n;
    }
    return 1;
}

#if !OPENMX_GPU_HIP
/* Consume only the just-approved host slot from pass 1. The vector
   allocation, including its device-resident eigenvalue buffer, is complete
   before the first asynchronous copy. No outstanding copy survives pass 2. */
static void BandCol_BasisPrefetch(BandColState *state, BandColKRefineSlot *slot, int n)
{
#if OPENMX_GPU_CUDA
    EigenRefineState *ks = &state->kref_state;
    if (state->basis_mode != 2 || !state->refine.staged || state->pass_level >= OPENMX_PASS_BASIS ||
        !slot->refined || !slot->valid || !slot->pinned || !slot->basis || !slot->lam ||
        slot->saved_step != state->refine.scf_iter || slot->generation != state->pass_generation ||
        !isfinite(slot->delta_cold) || !(slot->delta_cold > 0.0) || !ks->lam || ks->capacity < n ||
        !BandCol_RefineEnsureDeviceBasis(state, n)) return;
    /* cudaMalloc or the solver-scratch release between the DMA and the
       first product can serialize even a nonblocking transfer stream.
       Only preflight a valid pinned host slot. Do not change the GEMM
       policy if scratch is scarce; leave the normal retry path in charge. */
    if (state->plan_forward_full) BandCol_BeginTransform(state);
    cublasStatus_t status = openmx_gemmul8ZreserveBand(state->gpusolver_ctx.cublas,
                                                       n, state->plan_forward_full);
    if (status == CUBLAS_STATUS_ALLOC_FAILED) return;
    OpenMXBlasWait(status);
    cudaError_t rc = openmx_band_basis_begin(&state->basis_transfer, slot->basis, state->refine_x,
                                             sizeof(dcomplex)*(size_t)n*n, slot->lam, ks->lam, (size_t)n);
    if (rc != cudaSuccess) {
        BandCol_BasisDrain(state);
        if (rc == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        else OpenMXGpuWait(rc);
    }
#else
    (void)state; (void)slot; (void)n;
#endif
}

static int BandCol_BasisTake(BandColState *state, const BandColKRefineSlot *slot)
{
#if OPENMX_GPU_CUDA
    int ready = openmx_band_basis_matches(&state->basis_transfer, slot->basis, state->refine_x,
                                           slot->lam, state->kref_state.lam);
    BandCol_BasisDrain(state);
    return ready;
#else
    (void)state; (void)slot;
    return 0;
#endif
}
#endif


#if !OPENMX_GPU_HIP
static void BandCol_KRefReset(BandColState *state)
{
    if (state->kref != NULL) {
        for (int slot = 0; slot < state->kref_slots; slot++) {
            BandCol_BasisReleaseStorage(state, &state->kref[slot]);
        }
        openmx_core_native_free(state->resources,state->kref);
    }
    state->kref = NULL;
    state->kref_slots = 0;
    state->kref_n = 0;
    state->kref_used = 0;
}
#endif
static void BandCol_KRefEnsure(BandColState *state, int slots, int n)
{
    if (state->kref != NULL && (state->kref_slots != slots || state->kref_n != n)) BandCol_KRefReset(state);
    if (state->kref == NULL) {
        state->kref = (BandColKRefineSlot *)BandCol_MallocArray(state, (size_t)slots, sizeof(BandColKRefineSlot),
                                                                 "refined basis slots");
        memset(state->kref, 0, sizeof(BandColKRefineSlot) * (size_t)slots);
        state->kref_slots = slots;
        state->kref_n = n;
    }
}

#if OPENMX_GPU_HIP
/* the budget of the slots of one rank */
static size_t BandCol_RefineBasisLimit(BandColState *state)
{

    if (!state->RefineBasisLimit_checked) {

        double             cap = openmx_env_double_at(OPENMX_ENV_BAND_REFINE_BASIS_MB, 1024.0);
        unsigned long long available_kib = 0;
        int                ranks = openmx_gpu_local_size_noncollective();
        FILE              *file;
        char               line[256];

        state->RefineBasisLimit_checked = 1;
        if (!(cap > 0.0) || cap >= (double)SIZE_MAX / 1048576.0) return 0;
        state->RefineBasisLimit_limit = (size_t)(cap * 1048576.0);
        file = fopen("/proc/meminfo", "r");
        if (file != NULL) {
            while (fgets(line, sizeof(line), file) != NULL) {
                if (sscanf(line, "MemAvailable: %llu kB", &available_kib) == 1) break;
            }
            fclose(file);
            if (ranks < 1) ranks = 1;
            if (0 < available_kib && available_kib / (unsigned)ranks * (1024ULL / 8ULL) < state->RefineBasisLimit_limit)
                state->RefineBasisLimit_limit = (size_t)(available_kib / (unsigned)ranks * (1024ULL / 8ULL));
        }
    }
    return state->RefineBasisLimit_limit;
}
#endif /* OPENMX_GPU_HIP */
/* the slot's host buffers, within the budget; 0 when there is no room */
static int BandCol_KRefSlotAllocate(BandColState *state, BandColKRefineSlot *slot, int n)
{
    size_t const bytes = sizeof(dcomplex) * (size_t)n * (size_t)n + sizeof(double) * (size_t)n;
#if OPENMX_GPU_HIP
    size_t const limit = BandCol_RefineBasisLimit(state);

    if (slot->basis != NULL) return 1;
    if (limit < state->kref_used || bytes > limit - state->kref_used) return 0;
#else
    if (slot->basis != NULL) return 1;
    {
        size_t const limit = state->basis_mode ? state->basis_quota :
                             BandCol_HostCacheLimit(OPENMX_ENV_BAND_REFINE_BASIS_MB, 1024.0);

        if (limit < state->kref_used || bytes > limit - state->kref_used) return 0;
    }
#endif
#if OPENMX_GPU_CUDA
    /* One page-locked allocation owns both arrays. Use the same layout
       for synchronous and asynchronous copies. Pageable fallback retains
       the original two individually owned allocations. */
    if (state->basis_mode) {
        void *buffer = NULL;
        cudaError_t rc = OpenMX_Resource_HostAlloc(state->resources, &buffer, bytes, cudaHostAllocPortable);
        if (rc == cudaSuccess) {
            slot->basis = (dcomplex *)buffer;
            slot->lam = (double *)(slot->basis + (size_t)n*n);
            slot->pinned = 1;
            state->kref_used += bytes;
            return 1;
        }
        if (rc == cudaErrorMemoryAllocation || rc == cudaErrorNotSupported) (void)cudaGetLastError();
        else OpenMXGpuWait(rc);
    }
#endif
    slot->basis = (dcomplex *)openmx_core_native_malloc(state->resources,1,sizeof(dcomplex) * (size_t)n * (size_t)n,0);
    slot->lam = (double *)openmx_core_native_malloc(state->resources,1,sizeof(double) * (size_t)n,0);
    if (slot->basis == NULL || slot->lam == NULL) {
        openmx_core_native_free(state->resources,slot->basis);
        openmx_core_native_free(state->resources,slot->lam);
        slot->basis = NULL;
        slot->lam = NULL;
        return 0;
    }
    state->kref_used += bytes;
    return 1;
}

static void BandCol_KRefSlotFree(BandColState *state, BandColKRefineSlot *slot, int n)
{
    if (slot->basis != NULL) {
        state->kref_used -= sizeof(dcomplex) * (size_t)n * (size_t)n + sizeof(double) * (size_t)n;
    }
#if OPENMX_GPU_HIP
    openmx_core_native_free(state->resources,slot->basis);
    openmx_core_native_free(state->resources,slot->lam);
    slot->basis = NULL;
    slot->lam = NULL;
    slot->valid = 0;
#else
    BandCol_BasisReleaseStorage(state, slot);
#endif
}

#if OPENMX_GPU_HIP
/* A refined solve of a two-pass path on the transformed Hamiltonian in d_H
   (forward transform done by the caller): warm from the slot's basis when
   allowed, with the occupations at mu, then ko[1..maxn] and the slot updated
   (the basis kept on the host when keep is set and there is room).  Returns 1
   when d_H's first maxn columns hold the refined vectors, 0 when the FP64
   eigensolver has to take over (d_H still the Hermitian matrix). */
#else
/* A refined solve of the k-dense path on the transformed Hamiltonian in d_H
   (forward transform done by the caller): warm from the slot's basis when
   allowed, with the occupations at mu, then ko[1..maxn] and the slot updated
   (the basis kept on the host when keep is set and there is room).  Returns 1
   when d_H's first maxn columns hold the refined vectors, 0 when the FP64
   eigensolver has to take over (d_H still the Hermitian matrix). */
#endif
static int BandCol_KDenseRefinedSolve(BandColState *state, int n, int maxn, double *ko, BandColKRefineSlot *slot, int warm_allowed,
                                      double mu, int keep, int pass)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColRefineState  *st = &state->refine;
    EigenRefineDevice   *dev = &state->refine_dev;
    EigenRefineState    *ks = &state->kref_state;
    EigenRefineProblem   pb;
    EigenRefineReport    rep;
    size_t const         nn = (size_t)n * (size_t)n;
    double              *e0, *f0;
    int                  rc;
#if OPENMX_GPU_HIP
    (void)pass;
    const int device_warm = 0, keep_device = 0;
#else
    const int keep_device = pass == 1 && state->pass_mode >= OPENMX_PASS_BASIS && slot == state->kref + 1;
    const int device_warm = pass == 2 && state->pass_level >= OPENMX_PASS_BASIS;
    if (pass == 1) slot->preserved_a = 0;
#endif

    BandCol_RefineBindDevice(state, dev);
    memset(&pb, 0, sizeof(pb));
    memset(&rep, 0, sizeof(rep));
    pb.cplx = 1;
    pb.n = n;
    pb.maxn = maxn;
    pb.iterations = BandCol_RefineIterations(state);
    pb.a = ctx->d_H;
    pb.w = ctx->d_W;
    pb.fp32 = ctx->d_tmp;
    pb.region = sizeof(dcomplex) * nn;
    pb.x = state->refine_x;
    pb.transient = 0;
    pb.warm = (warm_allowed && slot->valid && slot->basis != NULL && ks->lam != NULL && ks->capacity >= n);
#if !OPENMX_GPU_HIP
    pb.preserve_a = keep_device && state->pass_mode == OPENMX_PASS_A;
    if (device_warm) {
        pb.warm = 1;
    } else if (pb.warm && (state->basis_mode || state->pass_mode >= OPENMX_PASS_BASIS)) {
        /* Pass 2 can only consume the current step. Pass 1 can only
           consume the previous step, with its own cold-start floor. */
        const int previous = pass == 1;
        pb.warm = slot->lam && slot->saved_step == st->scf_iter - previous &&
                  slot->generation + previous == state->pass_generation &&
                  isfinite(slot->delta_cold) && slot->delta_cold > 0.0;
        if (pb.warm) ks->delta_cold = slot->delta_cold;
    }
#endif
    pb.defaulted = st->defaulted;
    pb.occupation = BandCol_RefineFermi;
    pb.occupation_ctx = &state->refine_occ;
#if OPENMX_GPU_HIP
    const int prefetched = 0;
#else
    const int prefetched = pass == 2 && state->basis_mode == 2 && BandCol_BasisTake(state, slot);
#endif
    if (pb.warm && !device_warm) {
        if (!prefetched) {
            OpenMXGpuWait(OpenMXGpuMemcpy(state->refine_x, slot->basis, sizeof(dcomplex) * nn, OPENMX_GPU_COPY_HOST_TO_DEVICE));
            OpenMXGpuWait(OpenMXGpuMemcpy(ks->lam, slot->lam, sizeof(double) * (size_t)n, OPENMX_GPU_COPY_HOST_TO_DEVICE));
        }
        ks->basis_valid = 1;
        ks->basis_n = n;
    }
    else if (!pb.warm) {
        ks->basis_valid = 0;
    }
    e0 = (double *)BandCol_MallocArray(state, (size_t)n, sizeof(double), "refinement eigenvalues");
    f0 = (double *)BandCol_MallocArray(state, (size_t)n, sizeof(double), "refinement occupations");
    rc = openmx_eigen_refine_prepare(ks, dev, &pb, e0, &rep);
    if (rc < 0) {
        pb.warm = 0;
        ks->basis_valid = 0;
        rc = openmx_eigen_refine_prepare(ks, dev, &pb, e0, &rep);
    }
    if (rc == 1) {
        state->refine_occ.mu = mu;
        for (int i = 0; i < n; i++) f0[i] = BandCol_RefineFermi(e0[i], i + 1, &state->refine_occ);
        rc = openmx_eigen_refine_finish(ks, dev, &pb, f0, &rep);
    }
    if (rc != 1 && st->persistent < rep.persistent) st->persistent = rep.persistent;
    openmx_core_native_free(state->resources,e0);
    openmx_core_native_free(state->resources,f0);
    if (rc != 1) {
        ks->basis_valid = 0;
        slot->valid = 0;
#if !OPENMX_GPU_HIP
        slot->delta_cold = 0.0;
        slot->preserved_a = 0;
        if (state->basis_mode || state->pass_mode >= OPENMX_PASS_BASIS) ks->delta_cold = 0.0;
#endif
        return 0;
    }
    OpenMXGpuWait(OpenMXGpuMemcpy(ko + 1, ctx->d_W, sizeof(double) * (size_t)maxn, OPENMX_GPU_COPY_DEVICE_TO_HOST));
#if !OPENMX_GPU_HIP
    if (pass == 1) slot->preserved_a = pb.preserve_a;
#endif
    if (keep_device && ks->basis_valid && ks->basis_n == n) {
        /* Reuse the allocation, never its old contents. A failed token
           check falls back to a fresh solve, then the usual host save. */
        slot->valid = 0;
    }
    else if (keep && BandCol_KRefSlotAllocate(state, slot, n)) {
        OpenMXGpuWait(OpenMXGpuMemcpy(slot->basis, state->refine_x, sizeof(dcomplex) * nn, OPENMX_GPU_COPY_DEVICE_TO_HOST));
        OpenMXGpuWait(OpenMXGpuMemcpy(slot->lam, ks->lam, sizeof(double) * (size_t)n, OPENMX_GPU_COPY_DEVICE_TO_HOST));
#if !OPENMX_GPU_HIP
        slot->delta_cold = ks->delta_cold;
        slot->generation = state->pass_generation;
        slot->saved_step = st->scf_iter;
#endif
        slot->valid = 1;
    }
    else {
        BandCol_KRefSlotFree(state, slot, n);
    }
    if (3 <= level_stdout) {
#if OPENMX_GPU_HIP
        printf("<Band_DFT_Col> k-point slot %d: %s, %d refinement steps of %d columns: max |r| %.1e, max |s| %.1e, "
#else
        printf("<Band_DFT_Col> k-point slot %d: %s, refinement step %d of %d columns: max |r| %.1e, max |s| %.1e, "
#endif
               "delta %.1e; Rayleigh-Ritz in %d partially occupied clusters (largest %d)\n",
               (int)(slot - state->kref), pb.warm ? "warm start" : "FP32 eigensolver", pb.iterations, rep.columns,
               rep.max_r, rep.max_s, rep.delta, rep.rr_clusters, rep.rr_largest);
        fflush(stdout);
    }
    st->solved = 1;
    return 1;
}

#if OPENMX_GPU_HIP
/* Pass 1 of a two-pass path for one k-point, its transformed overlap ready:
   the forward transform, the refined solve gated with the previous step's
   chemical potential (the eigenvalues are second order in the vectors'
   error, so this gating is enough for them), ko[1..maxn] for EIGEN and the
   basis kept for pass 2.  The FP64 eigenvalues follow when the refinement
   fails.  Returns 1 when the k-point was handled (refined or not; no
   eigenvectors are built), 0 when the caller is to solve it as usual
   (nothing touched). */
#else
/* Pass 1 of the k-dense path for one k-point: the forward transform, the
   refined solve gated with the previous step's chemical potential (the
   eigenvalues are second order in the vectors' error, so this gating is
   enough for them), ko[1..maxn] for EIGEN and the basis kept for pass 2.  The
   FP64 eigenvalues follow when the refinement fails.  Returns 1 when the
   k-point was handled (refined or not), 0 when the caller is to solve it as
   usual (nothing touched). */
#endif
static int BandCol_KDenseRefinedPass1(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko, int slot_index)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColKRefineSlot  *slot = &state->kref[slot_index];
#if OPENMX_GPU_HIP
    if (!BandCol_RefineEnsureDeviceBasis(state, n)) return 0;
    BandCol_GpuSolver_ForwardTransformDevice(state, n, H_in);
    slot->refined = BandCol_KDenseRefinedSolve(state, n, maxn, ko, slot,
                                               openmx_eigen_refine_warm_band_step(state->refine.scf_iter), state->chemical->chemical_potential, 1, 1);
    if (!slot->refined) {
        BandCol_GpuSolver_Eigen_Hip(state, ctx->d_H, n, maxn, ko + 1);
    }
    return 1;
}

/* Pass 2 for a k-point refined in pass 1: the forward transform again, the
   refinement from pass 1's basis with the occupations at the step's chemical
   potential, the back transform.  Returns the device eigenvectors (state-
   major, stride maxn), of an FP64 solve when the refinement failed. */
#else
    double               prof_t0 = 0.0;

    if (!BandCol_RefineEnsureDeviceBasis(state, n)) return 0;
    BandCol_GpuSolver_ForwardTransformDevice(state, n, H_in);
    BANDCOL_PROF_T0(prof_t0);
    slot->refined = BandCol_KDenseRefinedSolve(state, n, maxn, ko, slot, openmx_eigen_refine_warm_band_step(state->refine.scf_iter),
                                               state->chemical->chemical_potential, 1, 1);
    if (!slot->refined) {
        BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_H, n, maxn, ko + 1, !BandCol_EigenvaluesOnlyNoVectors());
    }
    BANDCOL_PROF_ADD(syevdx, prof_t0);
    return 1;
}

/* Pass 2 for a k-point refined in pass 1: the forward transform again, the
   refinement from pass 1's basis with the occupations at the step's chemical
   potential, the back transform.  Returns the device eigenvectors (d_tmp,
   stride n), of an FP64 solve when the refinement failed. */
#endif /* OPENMX_GPU_HIP */
static dcomplex *BandCol_KDenseRefinedPass2(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko, int slot_index,
                                            double mu)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColKRefineSlot  *slot = &state->kref[slot_index];
#if OPENMX_GPU_HIP
    int                  ok = 0;

    BandCol_GpuSolver_ForwardTransformDevice(state, n, H_in);
#else
    double               prof_t0 = 0.0;
    int                  ok = 0;

    if (state->basis_mode == 2) BandCol_BasisPrefetch(state, slot, n);
    if (state->pass_level < OPENMX_PASS_A) BandCol_GpuSolver_ForwardTransformDevice(state, n, H_in);
    BANDCOL_PROF_T0(prof_t0);
#endif
    if (BandCol_RefineEnsureDeviceBasis(state, n)) {
        ok = BandCol_KDenseRefinedSolve(state, n, maxn, ko, slot, 1, mu, openmx_eigen_refine_warm_band_enabled(), 2);
    }
#if !OPENMX_GPU_HIP
    if (state->basis_mode == 2) BandCol_BasisDrain(state);
#endif
    if (!ok) {
#if OPENMX_GPU_HIP
        BandCol_GpuSolver_Eigen_Hip(state, ctx->d_H, n, maxn, ko + 1);
    }
    return BandCol_GpuSolver_BackTransformDevice_Hip(state, n, maxn);
}

/* The first half of a refined solve of this rank's k-point (every owner
   resident): the forward transform into d_H, then the FP32 solve (or the
   warm start) whose estimates go to ko[1..maxn].  Returns NULL with the
   solve pending (BandCol_RefinedSecondHalf finishes it once the chemical
   potential is known), or, when the refinement is not possible, the device
   eigenvectors of an FP64 solve done instead (stride maxn). */
#else
        BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_H, n, maxn, ko + 1, 1);
    }
    BANDCOL_PROF_ADD(syevdx, prof_t0);
    BandCol_GpuSolver_BackTransformDevice_Cuda(state, n, maxn, 1);
    return ctx->d_tmp;
}

/* The first half of a refined solve of this rank's k-point: the forward
   transform into d_H as in BandCol_GpuSolver_SolveHamiltonianImpl, then the
   FP32 solve (or the warm start) whose estimates go to ko[1..maxn].
   Returns NULL with the solve pending (BandCol_RefinedSecondHalf finishes
   it once the chemical potential is known), or, when the refinement is not
   possible, the device eigenvectors of an FP64 solve done instead. */
#endif /* OPENMX_GPU_HIP */
static dcomplex *BandCol_RefinedFirstHalf(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColRefineState  *st = &state->refine;
    EigenRefineDevice   *dev = &state->refine_dev;
    EigenRefineProblem  *pb = &state->refine_pb;
    EigenRefineReport    rep;
#if OPENMX_GPU_HIP
    size_t const         nn = (size_t)n * (size_t)n;
    int                  rc = 1;

    BandCol_GpuSolver_ForwardTransformDevice(state, n, H_in);
#else
    size_t const         nn = (size_t)n * (size_t)n;
    double               prof_t0 = 0.0;
    int                  rc = 1;

    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim == n)) {
        BandCol_AbortWithMessage("Transformed overlap is not ready in BandCol_RefinedFirstHalf.");
    }
    BANDCOL_PROF_T0(prof_t0);
    if (H_in != NULL) {
        wait_cudafunc(cudaMemcpy(ctx->d_H, H_in, sizeof(dcomplex) * nn, cudaMemcpyHostToDevice));
    }
    BandCol_ForwardProducts(state, n);
    BANDCOL_PROF_ADD(gemm_fwd, prof_t0);
#endif /* OPENMX_GPU_HIP */
    st->pending = 0;
    if (state->refine_x != NULL && state->refine_x_n != n) BandCol_RefineDropBasis(state);
    if (state->refine_x == NULL) {
        if (BandCol_TryDeviceMalloc(state, (void **)&state->refine_x, sizeof(dcomplex) * nn) != OPENMX_GPU_SUCCESS) {
            if (2 <= level_stdout) {
                printf("<Band_DFT_Col> no room for the %.1f MiB basis of the refined eigensolver; FP64 eigensolver%s\n",
                       (double)(sizeof(dcomplex) * nn) / (1024.0 * 1024.0),
                       st->transient ? "" : " for the rest of the SCF cycle");
                fflush(stdout);
            }
            if (!st->transient && st->persistent < 1) st->persistent = 1;
            rc = 0;
        }
        else {
            state->refine_x_n = n;
        }
    }
    if (state->refine_e0_n != n) {
        openmx_core_native_free(state->resources,state->refine_e0);
        state->refine_e0 = (double *)BandCol_MallocArray(state, (size_t)n, sizeof(double), "refinement eigenvalues");
        state->refine_e0_n = n;
    }
    if (rc) {
        BandCol_RefineBindDevice(state, dev);
        memset(pb, 0, sizeof(*pb));
        memset(&rep, 0, sizeof(rep));
        pb->cplx = 1;
        pb->n = n;
        pb->maxn = maxn;
        pb->iterations = BandCol_RefineIterations(state);
        pb->a = ctx->d_H;
        pb->w = ctx->d_W;
        pb->fp32 = ctx->d_tmp;
        pb->region = sizeof(dcomplex) * nn;
        pb->x = state->refine_x;
        pb->transient = st->transient;
        pb->warm = (openmx_eigen_refine_warm_band_step(st->scf_iter) && state->refine_state.basis_valid &&
                    state->refine_state.basis_n == n && !st->transient);
        pb->defaulted = st->defaulted;
        pb->occupation = BandCol_RefineFermi;
        pb->occupation_ctx = &state->refine_occ;
        if (3 <= level_stdout) {
            printf("<Band_DFT_Col> this rank's k-point: %s, %d refinement steps (OPENMX_EIGEN_REFINE)\n",
                   pb->warm ? "warm start from the previous vectors" : "FP32 eigensolver", pb->iterations);
            fflush(stdout);
        }
        rc = openmx_eigen_refine_prepare(&state->refine_state, dev, pb, state->refine_e0, &rep);
        if (rc < 0) {
            pb->warm = 0;
            rc = openmx_eigen_refine_prepare(&state->refine_state, dev, pb, state->refine_e0, &rep);
        }
        if (rc != 1 && st->persistent < rep.persistent) st->persistent = rep.persistent;
    }
    if (rc == 1) {
        for (int l = 1; l <= maxn; l++) ko[l] = state->refine_e0[l - 1];
        st->pending = 1;
        return NULL;
    }

    /* FP64 after all: d_H still holds the Hermitian matrix */
    state->refine_state.basis_valid = 0;
#if OPENMX_GPU_HIP
    BandCol_GpuSolver_Eigen_Hip(state, ctx->d_H, n, maxn, ko + 1);
    return BandCol_GpuSolver_BackTransformDevice_Hip(state, n, maxn);
}

/* The second half: the refinement with the occupations at mu, the refined
   eigenvalues to ko[1..maxn] and the back transform.  Returns the device
   eigenvectors (stride maxn), of an FP64 solve when the refinement failed. */
#else
    BANDCOL_PROF_T0(prof_t0);
    BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_H, n, maxn, ko + 1, 1);
    BANDCOL_PROF_ADD(syevdx, prof_t0);
    BandCol_GpuSolver_BackTransformDevice_Cuda(state, n, maxn, 1);
    return ctx->d_tmp;
}

/* The second half: the refinement with the occupations at mu, the refined
   eigenvalues to ko[1..maxn] and the back transform.  Returns the device
   eigenvectors (d_tmp), of an FP64 solve when the refinement failed. */
#endif
static dcomplex *BandCol_RefinedSecondHalf(BandColState *state, int n, int maxn, double *ko, double mu)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    BandColRefineState  *st = &state->refine;
    EigenRefineProblem  *pb = &state->refine_pb;
    EigenRefineReport    rep;
    double              *f0 = (double *)BandCol_MallocArray(state, (size_t)n, sizeof(double), "refinement occupations");
#if !OPENMX_GPU_HIP
    double               prof_t0 = 0.0;
#endif
    int                  rc;

    memset(&rep, 0, sizeof(rep));
    state->refine_occ.mu = mu;
    for (int i = 0; i < n; i++) f0[i] = BandCol_RefineFermi(state->refine_e0[i], i + 1, &state->refine_occ);
#if !OPENMX_GPU_HIP
    BANDCOL_PROF_T0(prof_t0);
#endif
    rc = openmx_eigen_refine_finish(&state->refine_state, &state->refine_dev, pb, f0, &rep);
    openmx_core_native_free(state->resources,f0);
    st->pending = 0;
    if (rc != 1 && st->persistent < rep.persistent) st->persistent = rep.persistent;
    if (rc == 1) {
        OpenMXGpuWait(OpenMXGpuMemcpy(ko + 1, ctx->d_W, sizeof(double) * (size_t)maxn, OPENMX_GPU_COPY_DEVICE_TO_HOST));
        if (3 <= level_stdout) {
            printf("<Band_DFT_Col> refinement step %d of %d columns: max |r| %.1e, max |s| %.1e, delta %.1e; "
                   "Rayleigh-Ritz in %d partially occupied clusters (largest %d, chained within %.1e)\n",
                   pb->iterations, rep.columns, rep.max_r, rep.max_s, rep.delta, rep.rr_clusters, rep.rr_largest,
                   rep.chain);
            fflush(stdout);
        }
        st->solved = 1;
    }
    else {
        /* d_H still holds the Hermitian matrix */
        state->refine_state.basis_valid = 0;
#if OPENMX_GPU_HIP
        BandCol_GpuSolver_Eigen_Hip(state, ctx->d_H, n, maxn, ko + 1);
    }
    return BandCol_GpuSolver_BackTransformDevice_Hip(state, n, maxn);
}

/* ------------------------------------------------------------------ */

/* After pass 1 of a staged refined solve: the device goes to the next turn
   (unless the buffers persist), the basis lives in the host slot */
static void BandCol_AfterStagedTurn(BandColState *state)
{
    if (BandCol_GemmWorkspaceTurnRelease()) {
        openmx_gemmul8ReleaseWorkspaces();
    }
    else {
        openmx_gemmul8TrimWorkspaces();
    }
    if (!BandCol_GpuPersistentDecide(state)) {
        BandCol_ConstructCache_Reset(state);
        BandCol_GpuSolver_ReleaseDeviceMemory(state);
    }
    BandCol_RefineDropBasis(state);
}

/* After a dense solve of the one-k-point-per-rank path that built the
   eigenvectors: the GEMMul8 workspace goes, and the eigenvectors stay on the
   device or go to the host with the device buffers released, as after the
   FP64 solve */
static void BandCol_AfterDenseSolve_Hip(BandColState *state, dcomplex *evec_device, int n)
{
    if (state->mgpu_host_dense) return;
    if (BandCol_GemmWorkspaceTurnRelease()) {
        openmx_gemmul8ReleaseWorkspaces();
    }
    else {
        openmx_gemmul8TrimWorkspaces();
    }
    if (BandCol_GpuPersistentDecide(state)) {
        (void)evec_device;
    } else {
        BandCol_GpuSolver_SaveDeviceEigenvectors(state, evec_device, n, BandCol_GpuSolver_EigenvectorStride(state));
        BandCol_ConstructCache_Reset(state);
        BandCol_GpuSolver_ReleaseDeviceMemory(state);
    }
#else
        BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_H, n, maxn, ko + 1, 1);
    }
    BANDCOL_PROF_ADD(syevdx, prof_t0);
    BandCol_GpuSolver_BackTransformDevice_Cuda(state, n, maxn, 1);
    return ctx->d_tmp;
#endif /* OPENMX_GPU_HIP */
}

static dcomplex *BandCol_GpuSolver_SolveHamiltonianImpl(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko, dcomplex *C_out,
                                                       int build_eigenvectors)
{
    if (state->mgpu_host_dense) {
        BandCol_HostEnsure(state, n);
        if (!openmx_mgpu_host_zgemm(OPENMX_BLAS_OP_N,OPENMX_BLAS_OP_N,n,n,n,state->host_h,n,state->host_s,n,state->host_tmp,n) ||
            !openmx_mgpu_host_zgemm(OPENMX_BLAS_OP_C,OPENMX_BLAS_OP_N,n,n,n,state->host_s,n,state->host_tmp,n,state->host_h,n) ||
            !openmx_mgpu_host_solve(n,maxn,1,state->host_h,n,ko+1)) BandCol_AbortWithMessage(openmx_mgpu_host_error());
        if (!build_eigenvectors) return NULL;
        memset(state->host_tmp,0,(size_t)n*n*sizeof(dcomplex));
#if OPENMX_GPU_HIP
        if (!openmx_mgpu_host_zgemm(HIPBLAS_OP_T,HIPBLAS_OP_T,maxn,n,n,state->host_h,n,state->host_s,n,state->host_tmp,maxn))
            BandCol_AbortWithMessage(openmx_mgpu_host_error());
        if (C_out) memcpy(C_out,state->host_tmp,(size_t)n*maxn*sizeof(dcomplex));
        state->host_stride=maxn;
        return state->host_tmp;
    }

    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;
    size_t               matrix_bytes;
    dcomplex            *evec_t;
    const int             tdbg = BandCol_SolveTimingEnabled(state);
    double                tt0 = 0.0, tt1 = 0.0, tt2 = 0.0, tt3 = 0.0, tt4 = 0.0, tt5 = 0.0;
#else
        if (!openmx_mgpu_host_zgemm(CUBLAS_OP_T,CUBLAS_OP_T,maxn,n,n,state->host_h,n,state->host_s,n,state->host_tmp,n))
            BandCol_AbortWithMessage(openmx_mgpu_host_error());
        if (C_out) memcpy(C_out,state->host_tmp,(size_t)n*n*sizeof(dcomplex));
        return state->host_tmp;
    }
    BandColGpuSolverCtx * ctx = &state->gpusolver_ctx;
    size_t               matrix_bytes;
    double               prof_t0 = 0.0;
    const int            want_vectors = build_eigenvectors || !BandCol_EigenvaluesOnlyNoVectors();
#endif

    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim == n)) {
        BandCol_AbortWithMessage("Transformed overlap is not ready in BandCol_GpuSolver_SolveHamiltonian.");
    }

    matrix_bytes = sizeof(dcomplex) * (size_t)n * (size_t)n;

#if OPENMX_GPU_HIP
    if (tdbg) dtime(&tt0);

    if (H_in != NULL) {
        wait_hipfunc(hipMemcpy(ctx->d_H, H_in, matrix_bytes, hipMemcpyHostToDevice));
    }

    if (tdbg) { wait_hipfunc(hipDeviceSynchronize()); dtime(&tt1); }

    BandCol_GpuSolver_ZgemmDevice(state, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, ctx->d_H, ctx->d_S, ctx->d_tmp);

    if (tdbg) { wait_hipfunc(hipDeviceSynchronize()); dtime(&tt2); }

    BandCol_GpuSolver_ZgemmDevice(state, HIPBLAS_OP_C, HIPBLAS_OP_N, n, n, n, ctx->d_S, ctx->d_tmp, ctx->d_H);

    if (tdbg) { wait_hipfunc(hipDeviceSynchronize()); dtime(&tt3); }

    BandCol_GpuSolver_Eigen_Hip(state, ctx->d_H, n, maxn, ko + 1);

    if (tdbg) { wait_hipfunc(hipDeviceSynchronize()); dtime(&tt4); }

    if (!build_eigenvectors) {
        if (tdbg) {
            printf("SOLVE_TIMING h2d=%.3f zgemm1=%.3f zgemm2=%.3f zheevd=%.3f (novec)\n",
                   tt1 - tt0, tt2 - tt1, tt3 - tt2, tt4 - tt3);
            fflush(stdout);
        }
        return NULL;
    }

    evec_t = BandCol_GpuSolver_EnsureEigenvectorCapacity(state, n, maxn);
    BandCol_GpuSolver_BackTransformGemm(state, n, maxn, evec_t);

    if (C_out != NULL) {
        wait_hipfunc(hipMemcpy(C_out, evec_t, sizeof(dcomplex) * (size_t)n * (size_t)maxn,
                                 hipMemcpyDeviceToHost));
    }

    if (tdbg) {
        wait_hipfunc(hipDeviceSynchronize());
        dtime(&tt5);
        printf("SOLVE_TIMING h2d=%.3f zgemm1=%.3f zgemm2=%.3f zheevd=%.3f back=%.3f\n",
               tt1 - tt0, tt2 - tt1, tt3 - tt2, tt4 - tt3, tt5 - tt4);
        fflush(stdout);
    }

    return evec_t;
#else
    BANDCOL_PROF_T0(prof_t0);

    if (H_in != NULL) {
        wait_cudafunc(cudaMemcpy(ctx->d_H, H_in, matrix_bytes, cudaMemcpyHostToDevice));
    }

    BandCol_ForwardProducts(state, n);

    BANDCOL_PROF_ADD(gemm_fwd, prof_t0);
    BANDCOL_PROF_T0(prof_t0);

    BandCol_GpuSolver_Eigen_Cuda(state, ctx->d_H, n, maxn, ko + 1, want_vectors);

    BANDCOL_PROF_ADD(syevdx, prof_t0);

    if (!build_eigenvectors) {
        return NULL;
    }

    BandCol_GpuSolver_BackTransformDevice_Cuda(state, n, maxn, C_out == NULL);

    if (C_out != NULL) {
        wait_cudafunc(cudaMemcpy(C_out, ctx->d_tmp, matrix_bytes, cudaMemcpyDeviceToHost));
    }

    return ctx->d_tmp;
#endif /* OPENMX_GPU_HIP */
}

static void BandCol_GpuSolver_SolveHamiltonian(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko, dcomplex *C_out)
{
    BandCol_GpuSolver_SolveHamiltonianImpl(state, n, maxn, H_in, ko, C_out, C_out != NULL);
}

static dcomplex *BandCol_GpuSolver_SolveHamiltonianDeviceOnly(BandColState *state, int n, int maxn, const dcomplex *H_in, double *ko)
{
    return BandCol_GpuSolver_SolveHamiltonianImpl(state, n, maxn, H_in, ko, NULL, 1);
}

static dcomplex *BandCol_GpuSolver_SolveHamiltonianDeviceInput(BandColState *state, int n, int maxn, double *ko)
{
    return BandCol_GpuSolver_SolveHamiltonianImpl(state, n, maxn, NULL, ko, NULL, 1);
}

#if !OPENMX_GPU_HIP
static void BandCol_GpuSolver_SolveEigenvaluesDeviceOnly(BandColState *state, int n, int maxn,
                                                          const dcomplex *H_in,
                                                          double *ko)
{
    BandCol_GpuSolver_SolveHamiltonianImpl(state, n, maxn, H_in, ko, NULL, 0);
}

static void BandCol_GpuSolver_SolveEigenvaluesDeviceInput(BandColState *state, int n, int maxn,
                                                           double *ko)
{
    BandCol_GpuSolver_SolveHamiltonianImpl(state, n, maxn, NULL, ko, NULL, 0);
}
#endif
static dcomplex *BandCol_GpuSolver_DeviceEigenvectors(BandColState *state)
{
#if OPENMX_GPU_HIP
    if (state->mgpu_host_dense) return state->host_tmp;
    return state->gpusolver_ctx.d_evec;
#else
    return state->gpusolver_ctx.d_tmp;
#endif
}

static int BandCol_LastConstructOnDevice(BandColState *state)
{
    return state->last_construct_on_device;
}

#if OPENMX_GPU_HIP
static void BandCol_ConstructDenseCsHs_HIP(BandColState *state, int need_s, int n, double k1, double k2, double k3, const double *S1,
#else
static void BandCol_ConstructDenseCsHs_OpenACC(BandColState *state, int need_s, int n, double k1, double k2, double k3, const double *S1,
#endif
                                               const double *H1)
{
    BandColConstructCache *cache = &state->construct_cache;
    BandColGpuSolverCtx *   ctx = &state->gpusolver_ctx;
    BandColConstructEntry *entries = cache->dense_entries_dev;
    double *phase_r = cache->dense_phase_r;
    double *phase_i = cache->dense_phase_i;
    int count = cache->dense_count;
    int phase_count = cache->dense_phase_count;
    int h_count = cache->h_count;
    long long matrix_count = (long long)n * (long long)n;
    dcomplex *d_H;
    dcomplex *d_S;

    if (entries == NULL && 0 < count) {
        BandCol_AbortWithMessage("The dense construct cache is not device-resident in Band_DFT_Col.c.");
    }

    BandCol_GpuSolver_EnsureMatrixCapacity(state, n);

    d_H = ctx->d_H;
    d_S = ctx->d_S;

    for (int p = 0; p < phase_count; ++p) {
        double kRn = k1 * (double)cache->dense_phase_l1[p] + k2 * (double)cache->dense_phase_l2[p] +
                     k3 * (double)cache->dense_phase_l3[p];
        phase_i[p] = sin(2.0 * PI * kRn);
        phase_r[p] = cos(2.0 * PI * kRn);
    }

#if OPENMX_GPU_HIP
    if ((size_t)LLONG_MAX < (size_t)matrix_count) {
        BandCol_AbortWithMessage("Dense matrix size exceeds HIP loop limit in Band_DFT_Col.c.");
    }

    if (BandCol_BuildDenseCsHs_HIP(need_s, count, h_count, phase_count, n, entries, phase_r, phase_i,
                                   H1, S1, d_H, d_S) != 0) {
        /* Likely out of GPU memory: drop this rank's cached GEMMul8 workspace and retry. */
        openmx_gemmul8ReleaseWorkspaces();
        if (BandCol_BuildDenseCsHs_HIP(need_s, count, h_count, phase_count, n, entries, phase_r, phase_i,
                                       H1, S1, d_H, d_S) != 0) {
            BandCol_AbortWithMessage("Band_DFT_Col HIP dense matrix generation failed.");
        }
    }

    state->last_construct_on_device = 1;
}

static void BandCol_DenseCollectExactExchange(BandColState *state, int n, int states, int spin,
    double k1, double k2, double k3, double weight_sum, const dcomplex *evec, int stride,
    int on_host, const double *occupation)
{
    if (!Exact_Exchange_Collecting(state->exact_exchange)) return;
    dcomplex *panel = NULL;
    if (evec == NULL || stride < states)
        BandCol_AbortWithMessage("Missing band eigenvectors for exact exchange.");
    if (!on_host) {
        panel = BandCol_MallocArray(state, (size_t)n * states, sizeof(*panel), "exchange eigenvectors");
        wait_hipfunc(hipMemcpy2D(panel, sizeof(*panel) * (size_t)states,
                                 evec, sizeof(*panel) * (size_t)stride,
                                 sizeof(*panel) * (size_t)states, (size_t)n, hipMemcpyDeviceToHost));
        evec = panel;
        stride = states;
    }
    Exact_Exchange_Collect_K(state->exact_exchange, spin, k1,k2,k3,weight_sum, n,states,stride,
                             evec, occupation);
#else
    OpenMXGpuWorkers construct_workers;
    openmx_gpu_workers_scope(&construct_workers,(size_t)n);
    if (construct_workers.count>1) {
        int done=0;
#pragma acc data copyin(phase_r[0:phase_count],phase_i[0:phase_count],H1[0:h_count])
        {
            done=openmx_gpu_scatter(n,count,7,(const int*)entries,h_count,
                acc_deviceptr((void*)H1),phase_count,acc_deviceptr(phase_r),acc_deviceptr(phase_i),0,d_H);
            if (need_s) {
#pragma acc data copyin(S1[0:h_count])
                {
                    done &= openmx_gpu_scatter(n,count,7,(const int*)entries,h_count,
                        acc_deviceptr((void*)S1),phase_count,acc_deviceptr(phase_r),acc_deviceptr(phase_i),0,d_S);
                }
            }
        }
        if (done) {
            state->last_construct_on_device = 1;
            return;
        }
    }

    if (need_s) {
#pragma acc parallel loop deviceptr(d_H, d_S)
        for (long long idx = 0; idx < matrix_count; ++idx) {
            d_H[idx].r = 0.0;
            d_H[idx].i = 0.0;
            d_S[idx].r = 0.0;
            d_S[idx].i = 0.0;
        }

#pragma acc data copyin(phase_r[0 : phase_count], phase_i[0 : phase_count], H1[0 : h_count], S1[0 : h_count])
        {
#pragma acc parallel loop deviceptr(d_H, d_S, entries)
            for (int idx = 0; idx < count; ++idx) {
                const int h_index = entries[idx].h_index;
                const int index0 = entries[idx].index0;
                const int index1 = entries[idx].index1;
                const int phase_index = entries[idx].phase_index;
                const double pr = phase_r[phase_index];
                const double pi = phase_i[phase_index];
                const double h_real = H1[h_index] * pr;
                const double h_imag = H1[h_index] * pi;
                const double s_real = S1[h_index] * pr;
                const double s_imag = S1[h_index] * pi;

#pragma acc atomic update
                d_H[index0].r += h_real;
#pragma acc atomic update
                d_H[index0].i += h_imag;

                if (0 <= index1) {
#pragma acc atomic update
                    d_H[index1].r += h_real;
#pragma acc atomic update
                    d_H[index1].i += -h_imag;
                }

#pragma acc atomic update
                d_S[index0].r += s_real;
#pragma acc atomic update
                d_S[index0].i += s_imag;

                if (0 <= index1) {
#pragma acc atomic update
                    d_S[index1].r += s_real;
#pragma acc atomic update
                    d_S[index1].i += -s_imag;
                }
            }
        }
    } else {
#pragma acc parallel loop deviceptr(d_H)
        for (long long idx = 0; idx < matrix_count; ++idx) {
            d_H[idx].r = 0.0;
            d_H[idx].i = 0.0;
        }

#pragma acc data copyin(phase_r[0 : phase_count], phase_i[0 : phase_count], H1[0 : h_count])
        {
#pragma acc parallel loop deviceptr(d_H, entries)
            for (int idx = 0; idx < count; ++idx) {
                const int h_index = entries[idx].h_index;
                const int index0 = entries[idx].index0;
                const int index1 = entries[idx].index1;
                const int phase_index = entries[idx].phase_index;
                const double pr = phase_r[phase_index];
                const double pi = phase_i[phase_index];
                const double h_real = H1[h_index] * pr;
                const double h_imag = H1[h_index] * pi;

#pragma acc atomic update
                d_H[index0].r += h_real;
#pragma acc atomic update
                d_H[index0].i += h_imag;

                if (0 <= index1) {
#pragma acc atomic update
                    d_H[index1].r += h_real;
#pragma acc atomic update
                    d_H[index1].i += -h_imag;
                }
            }
        }
    }

#pragma acc wait
    state->last_construct_on_device = 1;
}

/* The exchange matrix of a hybrid functional at one k point, added to the
   dense Hamiltonian that Construct_Band_CsHs has just built on the device
   (docs/EXX_IMPLEMENTATION_GUIDE.md, section 6.5). The host fills K(k), and
   the device adds it. The copy goes to d_tmp: between the construction of H
   and its solve that buffer holds nothing that is read later. Does nothing
   without an exchange matrix. */
static void BandCol_DenseAddExactExchange(BandColState *state, int spin, double k1, double k2, double k3, int n)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    const long long matrix_count = (long long)n * (long long)n;
    dcomplex *exchange, *d_H, *d_K;
    double start;

    if (!Exact_Exchange_Active(state->exact_exchange)) return;

    d_H = ctx->d_H;
    d_K = ctx->d_tmp;
    if (!state->last_construct_on_device || d_H == NULL || d_K == NULL) {
        BandCol_AbortWithMessage("The dense Hamiltonian of the exact exchange is not on the device in Band_DFT_Col.c.");
    }

    exchange = (dcomplex *)BandCol_MallocArray(state, (size_t)matrix_count, sizeof(dcomplex), "exchange matrix of a k point");
    BandCol_ZeroComplex(exchange, (size_t)matrix_count);
    /* one process holds the whole matrix: a 1 x 1 grid with one block of n */
    Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin, k1, k2, k3, n, exchange, n, n, n, 1, 1, 0, 0);

    start = MPI_Wtime();
    wait_cudafunc(cudaMemcpy(d_K, exchange, sizeof(dcomplex) * (size_t)matrix_count, cudaMemcpyHostToDevice));
    openmx_core_native_free(state->resources, exchange);

#pragma acc parallel loop deviceptr(d_H, d_K)
    for (long long idx = 0; idx < matrix_count; ++idx) {
        d_H[idx].r += d_K[idx].r;
        d_H[idx].i += d_K[idx].i;
    }
#pragma acc wait
    Exact_Exchange_Device_Addition(state->exact_exchange, MPI_Wtime() - start);
}

/* The density matrix of a hybrid functional from the vectors of one k point
   on the dense path of the device (docs/EXX_IMPLEMENTATION_GUIDE.md, section
   6.3). evec is the panel of the first maxn states, basis-major with the
   leading dimension stride, on the host (host_vectors) or on the device; a
   panel of the device is copied to the host. occ_weight[s]^2 is the weight
   of the k point times the occupation of state s. Does nothing outside a
   collection. */
static void BandCol_DenseCollectExactExchange(BandColState *state, int n, int maxn, int spin, double k1, double k2,
                                              double k3, double weight_sum, const dcomplex *evec, int stride,
                                              int host_vectors, const double *occ_weight)
{
    dcomplex *panel = NULL;

    if (!Exact_Exchange_Collecting(state->exact_exchange)) return;

    if (evec == NULL || maxn <= 0 || stride < maxn) {
        BandCol_AbortWithMessage("The dense eigenvectors of the exact exchange are not available in Band_DFT_Col.c.");
    }
    if (!host_vectors) {
        panel = (dcomplex *)BandCol_MallocArray(state, (size_t)n * (size_t)maxn, sizeof(dcomplex),
                                                "eigenvector panel of the exact exchange");
        wait_cudafunc(cudaMemcpy2D(panel, sizeof(dcomplex) * (size_t)maxn, evec, sizeof(dcomplex) * (size_t)stride,
                                   sizeof(dcomplex) * (size_t)maxn, (size_t)n, cudaMemcpyDeviceToHost));
        evec = panel;
        stride = maxn;
    }
    Exact_Exchange_Collect_K(state->exact_exchange, spin, k1, k2, k3, weight_sum, n, maxn, stride, evec,
                             occ_weight);
#endif /* OPENMX_GPU_HIP */
    openmx_core_native_free(state->resources, panel);
}

typedef struct {
  BandColState *state;
  int SCF_iter;
  int knum_i;
  int knum_j;
  int knum_k;
  int SpinP_switch;
  int ParDM_flag;
  double ***** nh;
  double ***** ImNL;
  double **** CntOLP;
  double ***** CDM;
  double ***** EDM;
  double *Eele0;
  double *Eele1;
  int * MP;
  int * order_GA;
  double * ko;
  double * koS;
  double *** EIGEN;
  double * H1;
  double * S1;
  double * CDM1;
  double * EDM1;
  dcomplex ** EVec1;
  dcomplex * Ss;
  dcomplex * Cs;
  dcomplex * Hs;
  int *** k_op;
  int * T_k_op;
  int ** T_k_ID;
  double * T_KGrids1;
  double * T_KGrids2;
  double * T_KGrids3;
  int myworld1;
  int * NPROCS_ID1;
  int * Comm_World1;
  int * NPROCS_WD1;
  int * Comm_World_StartID1;
  MPI_Comm * MPI_CommWD1;
  int myworld2;
  int * NPROCS_ID2;
  int * NPROCS_WD2;
  int * Comm_World2;
  int * Comm_World_StartID2;
  MPI_Comm * MPI_CommWD2;
  const OpenMXElectronicViews *electronic;
} Band_DFT_Col_arguments;
static double Band_DFT_Col_owned(BandColState *state, int SCF_iter, int knum_i, int knum_j, int knum_k, int SpinP_switch, int ParDM_flag, double ***** nh,
                    double ***** ImNL, double **** CntOLP, double ***** CDM, double ***** EDM, double Eele0[2],
                    double Eele1[2], int * MP, int * order_GA, double * ko, double * koS, double *** EIGEN, double * H1,
                    double * S1, double * CDM1, double * EDM1, dcomplex ** EVec1, dcomplex * Ss, dcomplex * Cs,
                    dcomplex * Hs, int *** k_op, int * T_k_op, int ** T_k_ID, double * T_KGrids1, double * T_KGrids2,
                    double * T_KGrids3, int myworld1, int * NPROCS_ID1, int * Comm_World1, int * NPROCS_WD1,
                    int * Comm_World_StartID1, MPI_Comm * MPI_CommWD1, int myworld2, int * NPROCS_ID2, int * NPROCS_WD2,
                    int * Comm_World2, int * Comm_World_StartID2, MPI_Comm * MPI_CommWD2, const OpenMXElectronicViews *electronic, OpenMXSolverInvocation *solver_owner);
static int Band_DFT_Col_operation(OpenMXSolverInvocation *owner,void *arguments,double *result)
{
  Band_DFT_Col_arguments *a=(Band_DFT_Col_arguments*)arguments;
  *result=Band_DFT_Col_owned(a->state, a->SCF_iter,a->knum_i,a->knum_j,a->knum_k,a->SpinP_switch,a->ParDM_flag,a->nh,a->ImNL,a->CntOLP,a->CDM,a->EDM,a->Eele0,a->Eele1,a->MP,a->order_GA,a->ko,a->koS,a->EIGEN,a->H1,a->S1,a->CDM1,a->EDM1,a->EVec1,a->Ss,a->Cs,a->Hs,a->k_op,a->T_k_op,a->T_k_ID,a->T_KGrids1,a->T_KGrids2,a->T_KGrids3,a->myworld1,a->NPROCS_ID1,a->Comm_World1,a->NPROCS_WD1,a->Comm_World_StartID1,a->MPI_CommWD1,a->myworld2,a->NPROCS_ID2,a->NPROCS_WD2,a->Comm_World2,a->Comm_World_StartID2,a->MPI_CommWD2,a->electronic,owner);
  return 1;
}
double Band_DFT_Col(BandColState *state, int SCF_iter, int knum_i, int knum_j, int knum_k, int SpinP_switch, int ParDM_flag, double ***** nh,
                    double ***** ImNL, double **** CntOLP, double ***** CDM, double ***** EDM, double Eele0[2],
                    double Eele1[2], int * MP, int * order_GA, double * ko, double * koS, double *** EIGEN, double * H1,
                    double * S1, double * CDM1, double * EDM1, dcomplex ** EVec1, dcomplex * Ss, dcomplex * Cs,
                    dcomplex * Hs, int *** k_op, int * T_k_op, int ** T_k_ID, double * T_KGrids1, double * T_KGrids2,
                    double * T_KGrids3, int myworld1, int * NPROCS_ID1, int * Comm_World1, int * NPROCS_WD1,
                    int * Comm_World_StartID1, MPI_Comm * MPI_CommWD1, int myworld2, int * NPROCS_ID2, int * NPROCS_WD2,
                    int * Comm_World2, int * Comm_World_StartID2, MPI_Comm * MPI_CommWD2, const OpenMXElectronicViews *electronic)
{
  Band_DFT_Col_arguments arguments={state,SCF_iter,knum_i,knum_j,knum_k,SpinP_switch,ParDM_flag,nh,ImNL,CntOLP,CDM,EDM,Eele0,Eele1,MP,order_GA,ko,koS,EIGEN,H1,S1,CDM1,EDM1,EVec1,Ss,Cs,Hs,k_op,T_k_op,T_k_ID,T_KGrids1,T_KGrids2,T_KGrids3,myworld1,NPROCS_ID1,Comm_World1,NPROCS_WD1,Comm_World_StartID1,MPI_CommWD1,myworld2,NPROCS_ID2,NPROCS_WD2,Comm_World2,Comm_World_StartID2,MPI_CommWD2,electronic};
  return OpenMX_Solver_Run(Band_DFT_Col_operation,&arguments);
}

static double Band_DFT_Col_owned(BandColState *state, int SCF_iter, int knum_i, int knum_j, int knum_k, int SpinP_switch, int ParDM_flag, double ***** nh,
                    double ***** ImNL, double **** CntOLP, double ***** CDM, double ***** EDM, double Eele0[2],
                    double Eele1[2], int * MP, int * order_GA, double * ko, double * koS, double *** EIGEN, double * H1,
                    double * S1, double * CDM1, double * EDM1, dcomplex ** EVec1, dcomplex * Ss, dcomplex * Cs,
                    dcomplex * Hs, int *** k_op, int * T_k_op, int ** T_k_ID, double * T_KGrids1, double * T_KGrids2,
                    double * T_KGrids3, int myworld1, int * NPROCS_ID1, int * Comm_World1, int * NPROCS_WD1,
                    int * Comm_World_StartID1, MPI_Comm * MPI_CommWD1, int myworld2, int * NPROCS_ID2, int * NPROCS_WD2,
                    int * Comm_World2, int * Comm_World_StartID2, MPI_Comm * MPI_CommWD2, const OpenMXElectronicViews *electronic, OpenMXSolverInvocation *solver_owner)
{

  double ******iDM=electronic->iDM;

#if OPENMX_GPU_HIP
    openmx_mgpu_band_scope input_scope={0};
    openmx_mgpu_band_scope_select(&input_scope,0,0,0);
#endif
    int        i, j, k, l, m, n, p, wan, MaxN, i0, ks;
    int        i1, i1s, j1, ia, jb, lmax, kmin, kmax, po, po1, spin, s1, e1;
    int        num2, RnB, l1, l2, l3, loop_num, ns, ne;
    int        ct_AN, h_AN, wanA, tnoA, wanB, tnoB;
    int        MA_AN, GA_AN, Anum, num_kloop0;
    int        T_knum, S_knum, E_knum, kloop, kloop0;
    double     av_num, lumos;
    double     time0;
#if !OPENMX_GPU_HIP
    double     prof_t0 = 0.0;
#endif
    int        LB_AN, GB_AN, Bnum;
    double     k1, k2, k3, Fkw;
    double     sum, sumi, sum_weights;
    double     Num_State;
    double     My_Num_State;
    double     FermiF, tmp1;
    double     tmp, eig, kw, EV_cut0;
    double     x, Dnum, Dnum2, AcP, ChemP_MAX, ChemP_MIN;
    int *      is1, *ie1;
    int *      is2, *ie2;
    int *      My_NZeros;
    int *      SP_NZeros;
    int *      SP_Atoms;

    int      all_knum;
    dcomplex Ctmp1, Ctmp2;
    int      ii, ij, ik;
    int      BM, BN, BK;
    double   u2, v2, uv, vu;
    double   d1, d2, d3, d4, ReA, ImA;
    double   My_Eele1[2];
    double   TZ, dum, sumE, kRn, si, co;
    double   Resum, ResumE, Redum, Redum2;
    double   Imsum, ImsumE, Imdum, Imdum2;
    double   TStime, TEtime, SiloopTime, EiloopTime;
    double   Stime = 0.0, Etime = 0.0, Stime0, Etime0;
    double   Stime1, Etime1;
    double   FermiEps = 1.0e-13;
    double   x_cut    = 60.0;
    double   My_Eele0[2];

    char   file_EV[YOUSO10];
    FILE * fp_EV;
    char   buf[fp_bsize]; /* setvbuf */
    int    AN, Rn, size_H1;
    int    parallel_mode;
    int    numprocs0, myid0;
    int    ID, ID0, ID1;
    int    numprocs1, myid1;
    int    numprocs2, myid2;
    int    Num_Comm_World1;
    int    Num_Comm_World2;

    int         tag = 999, IDS, IDR;
    MPI_Status  stat;
    MPI_Request request;

    double time1, time2 = 0.0, time3 = 0.0;
    double time4 = 0.0, time5 = 0.0, time6;
    double time7, time8, time9;
    double time10, time11, time12;
    double time81, time82, time83;
    double time84, time85;
    double time51, time11A = 0.0, time11B = 0.0;

    MPI_Comm mpi_comm_rows = MPI_COMM_NULL, mpi_comm_cols = MPI_COMM_NULL;
    int      mpi_comm_rows_int = 0, mpi_comm_cols_int = 0;
    int      mpi_eigen_comms_ready = 0;
    int      info, ig, jg, il, jl, prow, pcol, brow, bcol;
    int      ZERO = 0, ONE = 1;
    dcomplex alpha = {1.0, 0.0};
    dcomplex beta  = {0.0, 0.0};

    int    LOCr, LOCc, node, irow, icol;
    double mC_spin_i1, C_spin_i1;

    int     Max_Num_Snd_EV, Max_Num_Rcv_EV;
    int *   Num_Snd_EV, *Num_Rcv_EV;
    int *   index_Snd_i, *index_Snd_j, *index_Rcv_i, *index_Rcv_j;
    double *EVec_Snd, *EVec_Rcv;
    int     max_tno;
    int     owns_dense_k_rank;
    int     owns_global_dense_rank;
    int     transformed_s_ready;
    int     use_gpusolver_dense;
#if OPENMX_GPU_HIP
    int     use_setham_packed_cache = 0;
    int *   gpu_k_order = NULL;
#else
    int     gpu_turn_limit = 1;
#endif
    dcomplex **k_evec_cache = NULL;
    size_t k_cache_bytes = 0, k_cache_used = 0, k_cache_limit = 0;
    int k_cache_hits = 0, k_overlap_hits = 0;
#if !OPENMX_GPU_HIP
    int     use_setham_packed_cache = 0;
#endif
    int *   setham_order_GA = NULL;
    double *setham_S1 = NULL;
    double *setham_H1 = NULL;

    /* for time */
    dtime(&TStime);

#if OPENMX_GPU_HIP
    if (scf_eigen_lib_flag == GPUSOLVER && SCF_iter == 1) {
        BandCol_KOverlapReset(state);
        BandCol_ConstructCache_Reset(state);
#else
    /* Geometry changes and a new input both start a new SCF sequence. */
    if (SCF_iter <= 1) {
        BandCol_KOverlapReset(state);
        if (scf_eigen_lib_flag == GPUSOLVER) BandCol_ConstructCache_Reset(state);
#endif
    }

    time1  = 0.0;
    time2  = 0.0;
    time3  = 0.0;
    time4  = 0.0;
    time5  = 0.0;
    time6  = 0.0;
    time7  = 0.0;
    time8  = 0.0;
    time9  = 0.0;
    time10 = 0.0;
    time11 = 0.0;
    time12 = 0.0;
    time81 = 0.0;
    time82 = 0.0;
    time83 = 0.0;
    time84 = 0.0;
    time85 = 0.0;
    time51 = 0.0;

    double        part1      = 0.0;
    double        part2_1    = 0.0;
    double        part2_2    = 0.0;
    double        part2_3    = 0.0;
    double        part2_4    = 0.0;
    double        part2_5    = 0.0;
    double        part3      = 0.0;
    double        part4      = 0.0;
    double        partmul    = 0.0;

    double        starttime, endtime;

    /* MPI */
    MPI_Comm_size(mpi_comm_level1, &numprocs0);
    MPI_Comm_rank(mpi_comm_level1, &myid0);

#if OPENMX_GPU_HIP
    if (SCF_iter == 1 && myid0 == 0) {
        extern void openmx_gpu_zheevd_selftest(const char *label);

        if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0)) {
            openmx_gpu_zheevd_selftest("band_top");
        }
    }
#endif
    MPI_Barrier(mpi_comm_level1);

    Num_Comm_World1 = SpinP_switch + 1;

    /***********************************************
         for pallalel calculations in myworld1
    ***********************************************/

    MPI_Comm_size(MPI_CommWD1[myworld1], &numprocs1);
    MPI_Comm_rank(MPI_CommWD1[myworld1], &myid1);

    MPI_Comm_rank(MPI_CommWD2[myworld2], &myid2);

    /****************************************************
     find the number of basis functions, n
    ****************************************************/

    n       = 0;
    max_tno = 0;
    for (i = 1; i <= atomnum; i++) {
        wanA = WhatSpecies[i];
        tnoA = Spe_Total_CNO[wanA];
        n += tnoA;
        if (max_tno < tnoA)
            max_tno = tnoA;
    }
    /* The turn plan of this call replaces the previous call's. */
    OpenMX_GpuPhaseNeed_Register(state->phase_needs, "plan_band_col", 0U);
#if OPENMX_GPU_HIP
    BandCol_RefineConfigure(state);
    use_gpusolver_dense = (scf_eigen_lib_flag == GPUSOLVER && (openmx_mgpu_host_required() || Band_DFT_Col_GpuSwitchNum() <= n) &&
                           BandCol_HipDenseFits(state, n,myid1==0));
#else
    /* with a hybrid functional the dense path of one device adds the
       exchange matrix to d_H (BandCol_DenseAddExactExchange); when the device
       has no room, or MAGMA is requested, BandCol_CudaDenseFits returns 0 and
       the exchange matrix is added to the host matrix Hs below */
    use_gpusolver_dense = (scf_eigen_lib_flag == GPUSOLVER &&
                           (openmx_mgpu_host_required() || Band_DFT_Col_GpuSwitchNum() <= n));

    /* the refined eigensolver: its switch (collective, once), and no
       refined solve until this call's first halves say so */
    BandCol_RefineConfigure(state);
    state->refine.last_refined = 0;
#endif

    /****************************************************
     find TZ
    ****************************************************/

    TZ = 0.0;
    for (i = 1; i <= atomnum; i++) {
        wan = WhatSpecies[i];
        TZ += Spe_Core_Charge[wan];
    }

    /***********************************************
       find the number of states to be solved
    ***********************************************/

    lumos = 0.4 * ((double)TZ - (double)system_charge) / 2.0;
    if (lumos < 50.0)
        lumos = 100.0;
    MaxN = (TZ - system_charge) / 2 + (int)lumos;
    if (n < MaxN)
        MaxN = n;

    /***********************************************
       allocation of arrays
    ***********************************************/

    My_NZeros=OpenMX_Solver_Int(solver_owner,"My_NZeros",((size_t)1) * numprocs0);
    SP_NZeros=OpenMX_Solver_Int(solver_owner,"SP_NZeros",((size_t)1) * numprocs0);
    SP_Atoms=OpenMX_Solver_Int(solver_owner,"SP_Atoms",((size_t)1) * numprocs0);
#if !OPENMX_GPU_HIP
    if (use_gpusolver_dense) {
        /* preflight with the same per-rank requirement model as the turn
           ladder; the sizing probe fills MP/order_GA exactly like the later
           Get_OneD_HS_Col(1, ...) packing calls do */
        int probe_size_H1 = Get_OneD_HS_Col(0, nh[0], &tmp, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

        use_gpusolver_dense = BandCol_CudaDenseFits(state, SCF_iter, n, MaxN, probe_size_H1, myid0);
    }
#endif
    /***********************************************
                k-points by regular mesh
    ***********************************************/

    if (way_of_kpoint == 1) {

        /**************************************************************
         k_op[i][j][k]: weight of DOS
                     =0   no calc.
                     =1   G-point
                     =2   which has k<->-k point
            Now, only the relation, E(k)=E(-k), is used.

        Future release: k_op will be used for symmetry operation
        *************************************************************/

        for (i = 0; i < knum_i; i++) {
            for (j = 0; j < knum_j; j++) {
                for (k = 0; k < knum_k; k++) {
                    k_op[i][j][k] = -999;
                }
            }
        }

        for (i = 0; i < knum_i; i++) {
            for (j = 0; j < knum_j; j++) {
                for (k = 0; k < knum_k; k++) {
                    if (k_op[i][j][k] == -999) {
                        k_inversion(i, j, k, knum_i, knum_j, knum_k, &ii, &ij, &ik);
                        if (i == ii && j == ij && k == ik) {
                            k_op[i][j][k] = 1;
                        }

                        else {
                            k_op[i][j][k]    = 2;
                            k_op[ii][ij][ik] = 0;
                        }
                    }
                } /* k */
            } /* j */
        } /* i */

        /***********************************
           one-dimentionalize for MPI
        ************************************/

        T_knum = 0;
        for (i = 0; i < knum_i; i++) {
            for (j = 0; j < knum_j; j++) {
                for (k = 0; k < knum_k; k++) {
                    if (0 < k_op[i][j][k]) {
                        T_knum++;
                    }
                }
            }
        }

        /* set T_KGrids1,2,3 and T_k_op */

        T_knum = 0;
        for (i = 0; i < knum_i; i++) {

            if (knum_i == 1)
                k1 = 0.0;
            else
                k1 = -0.5 + (2.0 * (double)i + 1.0) / (2.0 * (double)knum_i) + Shift_K_Point;

            for (j = 0; j < knum_j; j++) {

                if (knum_j == 1)
                    k2 = 0.0;
                else
                    k2 = -0.5 + (2.0 * (double)j + 1.0) / (2.0 * (double)knum_j) - Shift_K_Point;

                for (k = 0; k < knum_k; k++) {

                    if (knum_k == 1)
                        k3 = 0.0;
                    else
                        k3 = -0.5 + (2.0 * (double)k + 1.0) / (2.0 * (double)knum_k) + 2.0 * Shift_K_Point;

                    if (0 < k_op[i][j][k]) {

                        T_KGrids1[T_knum] = k1;
                        T_KGrids2[T_knum] = k2;
                        T_KGrids3[T_knum] = k3;
                        T_k_op[T_knum]    = k_op[i][j][k];

                        T_knum++;
                    }
                }
            }
        }

        if (myid0 == Host_ID && 0 < level_stdout) {

            printf(" KGrids1: ");
            fflush(stdout);
            for (i = 0; i <= knum_i - 1; i++) {
                if (knum_i == 1)
                    k1 = 0.0;
                else
                    k1 = -0.5 + (2.0 * (double)i + 1.0) / (2.0 * (double)knum_i) + Shift_K_Point;
                printf("%9.5f ", k1);
                fflush(stdout);
            }
            printf("\n");
            fflush(stdout);

            printf(" KGrids2: ");
            fflush(stdout);

            for (i = 0; i <= knum_j - 1; i++) {
                if (knum_j == 1)
                    k2 = 0.0;
                else
                    k2 = -0.5 + (2.0 * (double)i + 1.0) / (2.0 * (double)knum_j) - Shift_K_Point;
                printf("%9.5f ", k2);
                fflush(stdout);
            }
            printf("\n");
            fflush(stdout);

            printf(" KGrids3: ");
            fflush(stdout);
            for (i = 0; i <= knum_k - 1; i++) {
                if (knum_k == 1)
                    k3 = 0.0;
                else
                    k3 = -0.5 + (2.0 * (double)i + 1.0) / (2.0 * (double)knum_k) + 2.0 * Shift_K_Point;
                printf("%9.5f ", k3);
                fflush(stdout);
            }
            printf("\n");
            fflush(stdout);
        }

    }

    /***********************************************
                  Monkhorst-Pack k-points
    ***********************************************/

    else if (way_of_kpoint == 2) {

        T_knum = num_non_eq_kpt;

        for (k = 0; k < num_non_eq_kpt; k++) {
            T_KGrids1[k] = NE_KGrids1[k];
            T_KGrids2[k] = NE_KGrids2[k];
            T_KGrids3[k] = NE_KGrids3[k];
            T_k_op[k]    = NE_T_k_op[k];
        }
    }

    /***********************************************
                 Gamma-centered k-points
    ***********************************************/

    else if (way_of_kpoint == 3) {

        for (i = 0; i < knum_i; i++) {
            for (j = 0; j < knum_j; j++) {
                for (k = 0; k < knum_k; k++) {
                    k_op[i][j][k] = -999;
                }
            }
        }

        for (i = 0; i < knum_i; i++) {
            for (j = 0; j < knum_j; j++) {
                for (k = 0; k < knum_k; k++) {
                    if (k_op[i][j][k] == -999) {

                        if (i == 0 || 2 * i == knum_i)
                            ii = i;
                        else
                            ii = knum_i - i;

                        if (j == 0 || 2 * j == knum_j)
                            ij = j;
                        else
                            ij = knum_j - j;

                        if (k == 0 || 2 * k == knum_k)
                            ik = k;
                        else
                            ik = knum_k - k;

                        if ((i == 0 || 2 * i == knum_i) && (j == 0 || 2 * j == knum_j)
                            && (k == 0 || 2 * k == knum_k)) {
                            k_op[i][j][k] = 1;
                        }
                        else {
                            k_op[i][j][k]     = 2;
                            k_op[ii][ij][ik] = 0;
                        }
                    }
                } /* k */
            }     /* j */
        }         /* i */

        /***********************************
           one-dimentionalize for MPI
        ************************************/

        /* set T_KGrids1,2,3 and T_k_op */

        T_knum = 0;
        for (i = 0; i < knum_i; i++) {
            if (knum_i == 1)
                k1 = 0.0;
            else
                k1 = ((double)i) / ((double)knum_i) + Shift_K_Point;

            for (j = 0; j < knum_j; j++) {

                if (knum_j == 1)
                    k2 = 0.0;
                else
                    k2 = ((double)j) / ((double)knum_j) - Shift_K_Point;

                for (k = 0; k < knum_k; k++) {
                    if (knum_k == 1)
                        k3 = 0.0;
                    else
                        k3 = ((double)k) / ((double)knum_k) + 2.0 * Shift_K_Point;

                    if (0 < k_op[i][j][k]) {
                        T_KGrids1[T_knum] = k1;
                        T_KGrids2[T_knum] = k2;
                        T_KGrids3[T_knum] = k3;
                        T_k_op[T_knum]    = k_op[i][j][k];
                        T_knum++;
                    }
                }
            }
        }

        if (myid0 == Host_ID && 0 < level_stdout) {

            printf(" KGrids1: ");
            fflush(stdout);
            for (i = 0; i <= knum_i - 1; i++) {
                if (knum_i == 1)
                    k1 = 0.0;
                else
                    k1 = ((double)i) / ((double)knum_i) + Shift_K_Point;
                printf("%9.5f ", k1);
                fflush(stdout);
            }

            printf("\n");
            fflush(stdout);
            printf(" KGrids2: ");
            fflush(stdout);
            for (i = 0; i <= knum_j - 1; i++) {
                if (knum_j == 1)
                    k2 = 0.0;
                else
                    k2 = ((double)i) / ((double)knum_j) - Shift_K_Point;
                printf("%9.5f ", k2);
                fflush(stdout);
            }

            printf("\n");
            fflush(stdout);
            printf(" KGrids3: ");
            fflush(stdout);

            for (i = 0; i <= knum_k - 1; i++) {
                if (knum_k == 1)
                    k3 = 0.0;
                else
                    k3 = ((double)i) / ((double)knum_k) + 2.0 * Shift_K_Point;
                printf("%9.5f ", k3);
                fflush(stdout);
            }
            printf("\n");
            fflush(stdout);
        }
    }

    /***********************************************
              calculate the sum of weights
    ***********************************************/

    sum_weights = 0.0;
    for (k = 0; k < T_knum; k++) {
        sum_weights += (double)T_k_op[k];
    }

    /***********************************************
             allocate k-points into processors
    ***********************************************/

    if (numprocs1 < T_knum) {

        /* set parallel_mode */
        parallel_mode = 0;

        /* allocation of kloop to ID */

        for (ID = 0; ID < numprocs1; ID++) {
            tmp    = (double)T_knum / (double)numprocs1;
            S_knum = (int)((double)ID * (tmp + 1.0e-12));
            E_knum = (int)((double)(ID + 1) * (tmp + 1.0e-12)) - 1;
            if (ID == (numprocs1 - 1))
                E_knum = T_knum - 1;
            if (E_knum < 0)
                E_knum = 0;

            for (k = S_knum; k <= E_knum; k++) {
                /* ID in the first level world */
                T_k_ID[myworld1][k] = ID;
            }
        }

        /* find own informations */

        tmp    = (double)T_knum / (double)numprocs1;
        S_knum = (int)((double)myid1 * (tmp + 1.0e-12));
        E_knum = (int)((double)(myid1 + 1) * (tmp + 1.0e-12)) - 1;
        if (myid1 == (numprocs1 - 1))
            E_knum = T_knum - 1;
        if (E_knum < 0)
            E_knum = 0;

        num_kloop0 = E_knum - S_knum + 1;

        MPI_Comm_size(MPI_CommWD2[myworld2], &numprocs2);
        MPI_Comm_rank(MPI_CommWD2[myworld2], &myid2);
    }

    else {

        /* set parallel_mode */
        parallel_mode = 1;
        num_kloop0    = 1;

        Num_Comm_World2 = T_knum;
        MPI_Comm_size(MPI_CommWD2[myworld2], &numprocs2);
        MPI_Comm_rank(MPI_CommWD2[myworld2], &myid2);

        S_knum = myworld2;

        /* allocate k-points into processors */

        for (k = 0; k < T_knum; k++) {
            /* ID in the first level world */
            T_k_ID[myworld1][k] = Comm_World_StartID2[k];
        }
    }

    /****************************************************
     find all_knum
     if (all_knum==1), all the calculation will be made
     by the first diagonalization loop, and the second
     diagonalization will be skipped.
    ****************************************************/

    MPI_Allreduce(&num_kloop0, &all_knum, 1, MPI_INT, MPI_PROD, mpi_comm_level1);

    if (SpinP_switch == 1 && numprocs0 == 1 && all_knum == 1) {
        all_knum = 0;
    }

#if OPENMX_GPU_HIP
    owns_dense_k_rank = (use_gpusolver_dense && Set_Hamiltonian_OpenMP_Rank_Is_Selected());
    owns_global_dense_rank = (all_knum == 1 && owns_dense_k_rank);
    if (use_gpusolver_dense && all_knum != 1) {
        const int turns = Num_Comm_World1 * T_knum;
        int interleave_k = 1;
        gpu_k_order=OpenMX_Solver_Int(solver_owner,"gpu_k_order",((size_t)1)*(size_t)turns);
        if (gpu_k_order == NULL)
            BandCol_AbortWithMessage("Cannot allocate GPU k-point turn order.");
        for (int point=0; point<turns; ++point) gpu_k_order[point] = point;
        /* the order makes the turn groups of both passes: the root's
           OPENMX_BAND_COL_INTERLEAVE_K (default 1) holds for every rank */
        if (myid0 == Host_ID) {
            interleave_k = openmx_env_flag_at(OPENMX_ENV_BAND_COL_INTERLEAVE_K, interleave_k);
        }
        MPI_Bcast(&interleave_k, 1, MPI_INT, Host_ID, mpi_comm_level1);
        if (interleave_k) {
            int *owners=OpenMX_Solver_Int(solver_owner,"owners",((size_t)1)*(size_t)turns);
            int *next = (int*)openmx_core_native_malloc(state->resources,(size_t)numprocs0,sizeof(int),1);
            int turn = 0;
            if (owners == NULL || next == NULL)
                BandCol_AbortWithMessage("Cannot allocate GPU k-point owner cursors.");
            for (int point=0; point<turns; ++point) owners[point] = INT_MAX;
            if (owns_dense_k_rank) {
                for (int channel=0; channel<Num_Comm_World1; ++channel) {
                    if (numprocs0 != 1 && channel != myworld1) continue;
                    for (int point=S_knum; point<S_knum+num_kloop0; ++point)
                        owners[channel*T_knum+point] = myid0;
                }
            }
            MPI_Allreduce(MPI_IN_PLACE, owners, turns, MPI_INT, MPI_MIN, mpi_comm_level1);
            for (int point=0; point<turns; ++point) {
                if (owners[point] == INT_MAX)
                    BandCol_AbortWithMessage("Missing GPU k-point owner.");
            }
            /* Adjacent k points belong to the same rank. Interleave owners
               to use the concurrency admitted by the GPU memory guard. */
            while (turn < turns) {
                for (int owner=0; owner<numprocs0; ++owner) {
                    while (next[owner] < turns && owners[next[owner]] != owner) ++next[owner];
                    if (next[owner] < turns) gpu_k_order[turn++] = next[owner]++;
                }
            }
            openmx_core_native_free(state->resources,next);
        }
    }

    if (use_gpusolver_dense && all_knum != 1) {
#else
    owns_dense_k_rank = (use_gpusolver_dense && Set_Hamiltonian_OpenACC_Rank_Is_Selected());
    owns_global_dense_rank = (all_knum == 1 && owns_dense_k_rank);
    if (owns_dense_k_rank && all_knum != 1) {
#endif /* OPENMX_GPU_HIP */
        BandCol_KOverlapPrepare(state, n, T_knum);
        if (MaxN > 0 && (size_t)n <= SIZE_MAX / (size_t)MaxN / sizeof(dcomplex)) {
            k_cache_bytes = (size_t)n * (size_t)MaxN * sizeof(dcomplex);
            k_cache_limit = BandCol_HostCacheLimit(OPENMX_ENV_BAND_COL_KCACHE_MB, 1024.0);
            if (k_cache_bytes <= k_cache_limit)
                k_evec_cache = (dcomplex**)openmx_core_native_malloc(state->resources,(size_t)Num_Comm_World1 * T_knum,sizeof(dcomplex*),1);
        }
    }
    use_setham_packed_cache =
        (use_gpusolver_dense && all_knum == 1 && Set_Hamiltonian_GpuSolver_Packed_CacheReady(state->hamiltonian_cache) &&
         Set_Hamiltonian_GpuSolver_Packed_OrderMode(state->hamiltonian_cache) == 0);
    if (use_setham_packed_cache) {
        size_H1 = Set_Hamiltonian_GpuSolver_Packed_Size(state->hamiltonian_cache);
        Set_Hamiltonian_GpuSolver_SetMP(MP);
        if (Set_Hamiltonian_GpuSolver_Packed_OwnsCache(state->hamiltonian_cache)) {
            setham_order_GA = Set_Hamiltonian_GpuSolver_Packed_OrderGA(state->hamiltonian_cache);
            setham_S1 = Set_Hamiltonian_GpuSolver_Packed_Overlap(state->hamiltonian_cache);
        }
    }

#if OPENMX_GPU_HIP
    // Set the device to be used by HIP and OpenMP target offload.
    if (use_gpusolver_dense && Set_Hamiltonian_OpenMP_Rank_Is_Selected()) {
        set_hip_default_device_from_local_rank_noncollective();
    }

    /* the paths of the refined eigensolver in this call, alike on every rank:
       one k-point per rank with every owner resident (all turns in one
       group), the same in serialized turn groups (staged), or the k-dense
       path; a single rank of a spin-polarized run keeps FP64 */
    {
        const int refine_base = (!(SpinP_switch == 1 && numprocs0 == 1) && ParDM_flag == 0 &&
                                 openmx_eigen_refine_size_ok(n));
        const int serialize_turns = BandCol_SerializeGpuSolverGpuTurns();
        const int total_turns = Num_Comm_World1 * T_knum;
        const int turn_group = serialize_turns ? BandCol_GpuTurnGroupForScf(SCF_iter) : total_turns;
        int refine_fits = 0;

        if (use_gpusolver_dense) {
            const int turns = (all_knum == 1) ? ((total_turns <= turn_group) ? total_turns : turn_group)
                                              : BandCol_MaxConcurrentKGpuTurns(n);

            refine_fits = BandCol_RefineFits(state, refine_base, n, MaxN, turns,
                                             (all_knum == 1) ? owns_global_dense_rank : owns_dense_k_rank);
        }
        BandCol_RefineBeginStep(state, SCF_iter, refine_fits && all_knum == 1 && total_turns <= turn_group,
                                refine_fits && all_knum != 1, refine_fits && all_knum == 1 && turn_group < total_turns);
        if (state->refine.kdense || state->refine.staged) BandCol_KRefEnsure(state, total_turns, n);
        /* the basis the resident path keeps on the device between its steps
           serves only that path's warm start: a call on another path (or in
           FP64) gives its memory back at once instead of at the end of the
           cycle */
        if (!state->refine.last_refined) BandCol_RefineDropBasis(state);
    }

    /***********************************************
                hipblasmp & hipsolverMp initialize
    ***********************************************/
#else
    // Set the device to be used by OpenACC and CUDA
    if (use_gpusolver_dense && Set_Hamiltonian_OpenACC_Rank_Is_Selected()) {
        // CUDA
        set_cuda_default_device_from_local_rank_noncollective();

        // OpenACC
        set_openacc_nvidia_device_from_local_rank_noncollective();
    }

    /***********************************************
                cublasmp & cusolverMp initialize
    ***********************************************/
#endif /* OPENMX_GPU_HIP */

    // Options opts = {
    //     .m = n,
    //     .n = n,
    //     .k = n,
    //     .mbA = nblk,
    //     .nbA = nblk,
    //     .mbB = nblk,
    //     .nbB = nblk,
    //     .mbC = nblk,
    //     .nbC = nblk,
    //     .ia = 1,
    //     .ja = 1,
    //     .ib = 1,
    //     .jb = 1,
    //     .ic = 1,
    //     .jc = 1,
    //     .grid_layout = 'R'
    // };

    // Options2 opts2;

    // Options3 opts3 = {
    //     .n = n,
    //     .mbA = nblk,
    //     .nbA = nblk,
    //     .mbQ = nblk,
    //     .nbQ = nblk,
    //     .ia = 1,
    //     .ja = 1,
    //     .iq = 1,
    //     .jq = 1,
    // };

    // Options4 opts4;
    // if (all_knum == 1) {
#if OPENMX_GPU_HIP
    //     init_hipblasmp(myworld2, MPI_CommWD2, &opts, &opts2);
#else
    //     init_cublasmp(myworld2, MPI_CommWD2, &opts, &opts2);
#endif
    //     init_gpusolvermp(myworld2, MPI_CommWD2, &opts2, &opts3, &opts4);
    // }

    if (all_knum != 1 && use_gpusolver_dense) {
        if (n != na_cols || n != na_rows) {
            BandCol_AbortWithMessage("GPUSOLVER band path requires full dense matrices in Band_DFT_Col.c.");
        }
    } else if (!use_gpusolver_dense) {
        MPI_Comm_split(MPI_CommWD2[myworld2], my_pcol, my_prow, &mpi_comm_rows);
        MPI_Comm_split(MPI_CommWD2[myworld2], my_prow, my_pcol, &mpi_comm_cols);

        mpi_comm_rows_int     = MPI_Comm_c2f(mpi_comm_rows);
        mpi_comm_cols_int     = MPI_Comm_c2f(mpi_comm_cols);
        mpi_eigen_comms_ready = 1;
    }

    /****************************************************
      if (parallel_mode==1 && all_knum==1)
       make is1, ie1, is2, ie2
    ****************************************************/

    if (all_knum == 1) {

        /* allocation */

        is1=OpenMX_Solver_Int(solver_owner,"is1",((size_t)1) * numprocs2);
        ie1=OpenMX_Solver_Int(solver_owner,"ie1",((size_t)1) * numprocs2);

        is2=OpenMX_Solver_Int(solver_owner,"is2",((size_t)1) * numprocs2);
        ie2=OpenMX_Solver_Int(solver_owner,"ie2",((size_t)1) * numprocs2);

        Num_Snd_EV=OpenMX_Solver_Int(solver_owner,"Num_Snd_EV",((size_t)1) * numprocs2);
        Num_Rcv_EV=OpenMX_Solver_Int(solver_owner,"Num_Rcv_EV",((size_t)1) * numprocs2);

        /* make is1 and ie1 */

        if (numprocs2 <= n) {

            av_num = (double)n / (double)numprocs2;

            for (ID = 0; ID < numprocs2; ID++) {
                is1[ID] = (int)(av_num * (double)ID) + 1;
                ie1[ID] = (int)(av_num * (double)(ID + 1));
            }

            is1[0]             = 1;
            ie1[numprocs2 - 1] = n;

        }

        else {

            for (ID = 0; ID < n; ID++) {
                is1[ID] = ID + 1;
                ie1[ID] = ID + 1;
            }
            for (ID = n; ID < numprocs2; ID++) {
                is1[ID] = 1;
                ie1[ID] = 0;
            }
        }

        /* make is2 and ie2 */

        if (numprocs2 <= MaxN) {

            av_num = (double)MaxN / (double)numprocs2;

            for (ID = 0; ID < numprocs2; ID++) {
                is2[ID] = (int)(av_num * (double)ID) + 1;
                ie2[ID] = (int)(av_num * (double)(ID + 1));
            }

            is2[0]             = 1;
            ie2[numprocs2 - 1] = MaxN;
        }

        else {
            for (ID = 0; ID < MaxN; ID++) {
                is2[ID] = ID + 1;
                ie2[ID] = ID + 1;
            }
            for (ID = MaxN; ID < numprocs2; ID++) {
                is2[ID] = 1;
                ie2[ID] = 0;
            }
        }

        /****************************************************************
           making data structure of MPI communicaition for eigenvectors
        ****************************************************************/

        for (ID = 0; ID < numprocs2; ID++) {
            Num_Snd_EV[ID] = 0;
            Num_Rcv_EV[ID] = 0;
        }

        for (i = 0; i < na_rows; i++) {

            ig = np_rows * nblk * ((i) / nblk) + (i) % nblk + ((np_rows + my_prow) % np_rows) * nblk + 1;

            po = 0;
            for (ID = 0; ID < numprocs2; ID++) {
                if (is2[ID] <= ig && ig <= ie2[ID]) {
                    po  = 1;
                    ID0 = ID;
                    break;
                }
            }

            if (po == 1)
                Num_Snd_EV[ID0] += na_cols;
        }

        for (ID = 0; ID < numprocs2; ID++) {
            IDS = (myid2 + ID) % numprocs2;
            IDR = (myid2 - ID + numprocs2) % numprocs2;
            if (ID != 0) {
                MPI_Isend(&Num_Snd_EV[IDS], 1, MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
                MPI_Recv(&Num_Rcv_EV[IDR], 1, MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
                MPI_Wait(&request, &stat);
            } else {
                Num_Rcv_EV[IDR] = Num_Snd_EV[IDS];
            }
        }

        Max_Num_Snd_EV = 0;
        Max_Num_Rcv_EV = 0;
        for (ID = 0; ID < numprocs2; ID++) {
            if (Max_Num_Snd_EV < Num_Snd_EV[ID])
                Max_Num_Snd_EV = Num_Snd_EV[ID];
            if (Max_Num_Rcv_EV < Num_Rcv_EV[ID])
                Max_Num_Rcv_EV = Num_Rcv_EV[ID];
        }

        Max_Num_Snd_EV++;
        Max_Num_Rcv_EV++;

        index_Snd_i=OpenMX_Solver_Int(solver_owner,"index_Snd_i",((size_t)1) * Max_Num_Snd_EV);
        index_Snd_j=OpenMX_Solver_Int(solver_owner,"index_Snd_j",((size_t)1) * Max_Num_Snd_EV);
        EVec_Snd=OpenMX_Solver_Real(solver_owner,"EVec_Snd",((size_t)1) * Max_Num_Snd_EV * 2);
        index_Rcv_i=OpenMX_Solver_Int(solver_owner,"index_Rcv_i",((size_t)1) * Max_Num_Rcv_EV);
        index_Rcv_j=OpenMX_Solver_Int(solver_owner,"index_Rcv_j",((size_t)1) * Max_Num_Rcv_EV);
        EVec_Rcv=OpenMX_Solver_Real(solver_owner,"EVec_Rcv",((size_t)1) * Max_Num_Rcv_EV * 2);

    } /* if (all_knum==1) */

    /****************************************************
       PrintMemory
    ****************************************************/

    if (state->Band_DFT_Col_owned_firsttime && openmx_memory_enabled(state->memory_log)) {
        openmx_memory_record(state->memory_log, "Band_DFT_Col: My_NZeros", sizeof(int) * numprocs0);
        openmx_memory_record(state->memory_log, "Band_DFT_Col: SP_NZeros", sizeof(int) * numprocs0);
        openmx_memory_record(state->memory_log, "Band_DFT_Col: SP_Atoms", sizeof(int) * numprocs0);
        if (all_knum == 1) {
            openmx_memory_record(state->memory_log, "Band_DFT_Col: is1", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: ie1", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: is2", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: ie2", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: Num_Snd_EV", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: Num_Rcv_EV", sizeof(int) * numprocs2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: index_Snd_i", sizeof(int) * Max_Num_Snd_EV);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: index_Snd_j", sizeof(int) * Max_Num_Snd_EV);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: EVec_Snd", sizeof(double) * Max_Num_Snd_EV * 2);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: index_Rcv_i", sizeof(int) * Max_Num_Rcv_EV);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: index_Rcv_j", sizeof(int) * Max_Num_Rcv_EV);
            openmx_memory_record(state->memory_log, "Band_DFT_Col: EVec_Rcv", sizeof(double) * Max_Num_Rcv_EV * 2);
        }
    }

    /****************************************************
       communicate T_k_ID
    ****************************************************/

    if (numprocs0 == 1 && SpinP_switch == 1) {
        for (k = 0; k < T_knum; k++) {
            T_k_ID[1][k] = T_k_ID[0][k];
        }
    } else {
        for (spin = 0; spin <= SpinP_switch; spin++) {
            ID = Comm_World_StartID1[spin];
            MPI_Bcast(&T_k_ID[spin][0], T_knum, MPI_INT, ID, mpi_comm_level1);
        }
    }

    /****************************************************
       store in each processor all the matrix elements
          for overlap and Hamiltonian matrices
    ****************************************************/

    if (measure_time)
        dtime(&Stime);

    if (measure_time)
        dtime(&starttime);

    /* spin=myworld1 */

    spin = myworld1;

    /* set S1 */

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_T0(prof_t0);
#endif
    if (use_setham_packed_cache) {
        if (Set_Hamiltonian_GpuSolver_Packed_OwnsCache(state->hamiltonian_cache)) {
            if (setham_order_GA == NULL || setham_S1 == NULL) {
                BandCol_AbortWithMessage("Set_Hamiltonian packed overlap cache is missing in Band_DFT_Col.c.");
            }
        }
    }
    else if (SCF_iter == 1 || all_knum != 1) {
        size_H1 = Get_OneD_HS_Col(1, CntOLP, S1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    }

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_ADD(geths, prof_t0);
#endif
    transformed_s_ready = 0;

diagonalize1:

    /* set H1 */

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_T0(prof_t0);
#endif
    if (use_setham_packed_cache) {
        int cache_spin = (SpinP_switch == 0) ? 0 : spin;

        if (Set_Hamiltonian_GpuSolver_Packed_OwnsCache(state->hamiltonian_cache)) {
            setham_H1 = Set_Hamiltonian_GpuSolver_Packed_H(state->hamiltonian_cache, cache_spin);
            if (setham_H1 == NULL) {
                BandCol_AbortWithMessage("Set_Hamiltonian packed Hamiltonian cache is missing in Band_DFT_Col.c.");
            }
        }
    }
    else if (SpinP_switch == 0) {
        size_H1 = Get_OneD_HS_Col(1, nh[0], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    } else if (1 < numprocs0) {

        size_H1 = Get_OneD_HS_Col(1, nh[0], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
        size_H1 = Get_OneD_HS_Col(1, nh[1], CDM1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

        if (myworld1) {
            for (i = 0; i < size_H1; i++) {
                H1[i] = CDM1[i];
            }
        }
    } else {
        size_H1 = Get_OneD_HS_Col(1, nh[spin], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    }

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_ADD(geths, prof_t0);

    /* the refined eigensolver takes the one-k-point-per-rank path when every
       rank's buffers may stay on the device between its two halves: the
       turns run concurrently, or as one group of the serialized schedule.
       A single rank's spin loop re-enters BeginStep and clears the first
       spin's pending/slot state; keep both spins on the FP64 path. */
    const int refine_possible = use_gpusolver_dense && !(SpinP_switch == 1 && numprocs0 == 1) &&
                                openmx_eigen_refine_size_ok(n);
    state->basis_mode = 0;
    state->basis_quota = 0;
#if OPENMX_GPU_CUDA
    state->forward_L = 0;
    if (SCF_iter == 1) state->forward_positive_n = 0;
#endif
    if (use_gpusolver_dense) {
        /* whether this call may refine (see BandCol_RefineBeginStep): the
           FP64 stage ends with its SCF cycle, and the k-dense path starts at
           the second step */
        if (SCF_iter == 1) state->refine.final_stage = 0;
        const int refine_may_run = refine_possible && ParDM_flag == 0 && state->exact_exchange == NULL &&
                                   (all_knum == 1 || 2 <= SCF_iter) && 0 < BandCol_RefineIterations(state) &&
                                   !state->refine.final_stage && !state->refine.force_fp64;
        /* in FP64 are the Hamiltonians unless refined, and always the overlap
           matrices that are not kept from an earlier step */
        const int fp64_solves = !refine_may_run || SCF_iter == 1 ||
                                (all_knum == 1 ? !BandCol_GpuSolver_HasHostTransformedS(state, n)
                                               : BandCol_KOverlapMissing(state, S_knum, num_kloop0));

        if (!refine_may_run) BandCol_RefineDropBasis(state);
        const long basis = openmx_env_long_at(OPENMX_ENV_BAND_BASIS_ASYNC, 0);
        if (basis == 1 || basis == 2) state->basis_mode = (int)basis;
#if OPENMX_GPU_CUDA
        /* A request is scoped to this step and is confirmed by every
           owner in the existing wave reduction. Start only with a checked
           positive overlap from this geometry. The global FP64 confirmation
           phase always disables this policy. */
        const long requested_L = openmx_env_long_at(OPENMX_ENV_BAND_FORWARD_MODULI, 0);
        if (requested_L >= 12 && requested_L <= 15 && SCF_iter > 1 &&
            SCF_iter < state->scf_control->max_iterations && refine_may_run && openmx_fp32_enabled() &&
            !state->mgpu_host_dense && SpinP_switch == 0 && all_knum == 1 && T_knum == 2 &&
            !xanes_calc && !empty_occupation_flag && !empty_states_flag && !Cnt_switch &&
            !openmx_env_long_at(OPENMX_ENV_BAND_PASS_REUSE, 0) && !state->basis_mode &&
            !openmx_env_flag_at(OPENMX_ENV_BAND_RECT_BACK, 0)) {
            int devices = 0;
            if (!owns_dense_k_rank || (state->forward_positive_n == n &&
                cudaGetDeviceCount(&devices) == cudaSuccess && devices == 1 &&
                openmx_band_fast_workspace(n, (int)requested_L, 1) != 0))
                state->forward_L = (int)requested_L;
        }
#endif
        gpu_turn_limit = BandCol_AutoGpuTurnLimit(state,
            BandCol_GpuRequestedMaxTurns(), n, MaxN, size_H1,
            owns_dense_k_rank, myid0, Num_Comm_World1 * T_knum, refine_may_run, fp64_solves);
        /* the bases stay on the device only when one group holds every owner */
        if (gpu_turn_limit < Num_Comm_World1 * T_knum) BandCol_RefineDropBasis(state);
    }

    BandCol_RefineBeginStep(state, SCF_iter,
                            refine_possible &&
                            all_knum == 1 && ParDM_flag == 0 &&
                            Num_Comm_World1 * T_knum <= gpu_turn_limit,
                            refine_possible &&
                            all_knum != 1 && ParDM_flag == 0,
                            refine_possible &&
                            all_knum == 1 && ParDM_flag == 0 &&
                            gpu_turn_limit < Num_Comm_World1 * T_knum);
    if (!state->refine.staged || SpinP_switch != 0 || all_knum != 1 ||
        Num_Comm_World1 * T_knum != 2 || gpu_turn_limit != 1) state->basis_mode = 0;
    if (state->basis_mode && state->kref_used > state->basis_quota) BandCol_KRefReset(state);
    if (state->refine.kdense || state->refine.staged) BandCol_KRefEnsure(state, Num_Comm_World1 * T_knum, n);
    if (state->refine.staged) {
        const long mode = openmx_env_long_at(OPENMX_ENV_BAND_PASS_REUSE, 0);
        if (OPENMX_PASS_REORDER <= mode && mode <= OPENMX_PASS_A) {
            state->pass_mode = openmx_band_pass_mode((int)mode, state->refine.staged, SCF_iter, SpinP_switch,
                                                     all_knum, Num_Comm_World1 * T_knum, gpu_turn_limit);
        }
    }
#endif /* OPENMX_GPU_HIP */
    if (measure_time) {
        dtime(&Etime);
        time1 += Etime - Stime;
    }

    /****************************************************
                         start kloop
    ****************************************************/

    dtime(&SiloopTime);

#if OPENMX_GPU_HIP
    if (SCF_iter == 1 && myid0 == 0 && use_gpusolver_dense) {
        extern void openmx_gpu_zheevd_selftest(const char *label);

        if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0)) {
            openmx_gpu_zheevd_selftest("band_entry");
        }
    }

    if (all_knum != 1 && use_gpusolver_dense) {
        const int max_concurrent_gpu_turns = BandCol_MaxConcurrentKGpuTurns(n);
#else
    if (all_knum != 1 && use_gpusolver_dense) {
        const int max_concurrent_gpu_turns = gpu_turn_limit;
#endif
        const int total_gpu_turns = Num_Comm_World1 * T_knum;

        for (int group_first = 0; group_first < total_gpu_turns; group_first += max_concurrent_gpu_turns) {
            const int group_last =
#if OPENMX_GPU_HIP
                (group_first + max_concurrent_gpu_turns < total_gpu_turns) ?
                (group_first + max_concurrent_gpu_turns) : total_gpu_turns;

            MPI_Barrier(mpi_comm_level1);

            for (int gpu_turn = group_first; gpu_turn < group_last; gpu_turn++) {
                dcomplex *evec_device;
                int construct_on_device;

                if (!owns_dense_k_rank || gpu_k_order[gpu_turn] / T_knum != spin) {
                    continue;
                }

                kloop = gpu_k_order[gpu_turn] % T_knum;
                if (kloop < S_knum || S_knum + num_kloop0 <= kloop) {
                    continue;
                }

                openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#else
                (group_first + max_concurrent_gpu_turns < total_gpu_turns)
                    ? (group_first + max_concurrent_gpu_turns)
                    : total_gpu_turns;
            int group_ran_gpu_turn = 0;

            MPI_Barrier(mpi_comm_level1);

            for (int gpu_turn = group_first; gpu_turn < group_last; gpu_turn++) {
                int       construct_on_device;

                if (!owns_dense_k_rank || gpu_turn / T_knum != spin) {
                    continue;
                }

                kloop = gpu_turn % T_knum;
                if (kloop < S_knum || S_knum + num_kloop0 <= kloop) {
                    continue;
                }

                openmx_mgpu_scope_state mgpu_scope =
                    openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, kloop);
#endif /* OPENMX_GPU_HIP */

                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];

                /* make S and H */

                Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                    use_setham_packed_cache ? setham_S1 : S1,
                                    use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs, n,
                                    use_gpusolver_dense, owns_global_dense_rank);
                construct_on_device = BandCol_LastConstructOnDevice(state);
#if !OPENMX_GPU_HIP
                /* the exchange matrix of a hybrid functional at this k point */
                BandCol_DenseAddExactExchange(state, spin, k1, k2, k3, n);
#endif

                /* for blas */

                /* diagonalize S */

                if (measure_time)
                    dtime(&Stime);

                if (BandCol_KOverlapRestore(state, kloop, k1, k2, k3, ko, koS)) {
                    ++k_overlap_hits;
                } else {
                    BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                    BandCol_KOverlapSave(state, kloop, k1, k2, k3, koS);
                }

                if (measure_time) {
                    dtime(&Etime);
                    time2 += Etime - Stime;
                }

                /****************************************************
                 1.0/sqrt(ko[l]) * U^t * H * U * 1.0/sqrt(ko[l])
                ****************************************************/

                if (measure_time)
                    dtime(&Stime);

#if OPENMX_GPU_HIP
                /* a refined pass 1 builds no vectors (pass 2 does, from its
                   basis), so it has nothing for the eigenvector cache */
                {
                    const int refined_pass1 =
                        state->refine.kdense &&
                        BandCol_KDenseRefinedPass1(state, n, MaxN, construct_on_device ? NULL : Hs, ko, spin * T_knum + kloop);

                    if (!refined_pass1) {
                        if (construct_on_device) {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                        } else {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                        }
                        if (k_evec_cache != NULL && k_cache_bytes <= k_cache_limit - k_cache_used) {
                            size_t slot = (size_t)spin * T_knum + kloop;
                            k_evec_cache[slot] = (dcomplex*)openmx_core_native_malloc(state->resources,1,k_cache_bytes,0);
                            if (k_evec_cache[slot] != NULL) {
                                if(state->mgpu_host_dense)memcpy(k_evec_cache[slot],evec_device,k_cache_bytes);
                                else wait_hipfunc(hipMemcpy(k_evec_cache[slot],evec_device,k_cache_bytes,hipMemcpyDeviceToHost));
                                k_cache_used += k_cache_bytes;
                            }
                        }
                    }
                    BandCol_GpuSolver_ReleaseDeviceMemory(state);
                    if (refined_pass1) {
                        /* the basis lives in the host slot until pass 2; the
                           products' unblocked scratch goes with the turn */
                        BandCol_RefineDropBasis(state);
                        openmx_gemmul8TrimWorkspaces();
                    }
                }
#else
                size_t cache_slot = (size_t)spin * T_knum + kloop;
                int refined_pass1 = state->refine.kdense &&
                    BandCol_KDenseRefinedPass1(state, n, MaxN, construct_on_device ? NULL : Hs, ko, (int)cache_slot);
                dcomplex *host_panel = NULL;
                if (k_evec_cache != NULL && !refined_pass1) {
                    size_t limit = BandCol_HostCacheLimit(OPENMX_ENV_BAND_COL_KCACHE_MB, 1024.0);
                    if (limit > k_cache_limit) limit = k_cache_limit;
                    if (k_cache_used <= limit && k_cache_bytes <= limit - k_cache_used)
                        host_panel = (dcomplex*)openmx_core_native_malloc(state->resources,1,k_cache_bytes,0);
                }
                if (refined_pass1) {
                    /* the refined pass 2 recomputes the vectors from the kept basis */
                } else if (host_panel != NULL) {
                    dcomplex *evec_device = BandCol_GpuSolver_SolveHamiltonianImpl(state,
                        n, MaxN, construct_on_device ? NULL : Hs, ko, NULL, 1);
                    /* Device eigenvectors are basis-major with stride n;
                       keep only the MaxN states consumed by the DM pass. */
                    if (state->mgpu_host_dense) {
                        for (int j=0;j<n;++j) memcpy(host_panel+(size_t)j*MaxN,evec_device+(size_t)j*n,(size_t)MaxN*sizeof(dcomplex));
                    } else wait_cudafunc(cudaMemcpy2D(host_panel, sizeof(dcomplex) * (size_t)MaxN,
                                              evec_device, sizeof(dcomplex) * (size_t)n,
                                              sizeof(dcomplex) * (size_t)MaxN, (size_t)n,
                                              cudaMemcpyDeviceToHost));
                    k_evec_cache[cache_slot] = host_panel;
                    k_cache_used += k_cache_bytes;
                } else if (construct_on_device) {
                    BandCol_GpuSolver_SolveEigenvaluesDeviceInput(state, n, MaxN, ko);
                } else {
                    BandCol_GpuSolver_SolveEigenvaluesDeviceOnly(state, n, MaxN, Hs, ko);
                }
                group_ran_gpu_turn = 1;
#endif /* OPENMX_GPU_HIP */

                if (measure_time) {
                    dtime(&Etime);
                    time3 += Etime - Stime;
                }

                for (int l = 1; l <= MaxN; l++) {
                    EIGEN[spin][kloop][l] = ko[l];
                }

                if (3 <= level_stdout && 0 <= kloop) {
                    printf(" myid0=%2d spin=%2d kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, spin, kloop,
                           T_KGrids1[kloop], T_KGrids2[kloop], T_KGrids3[kloop]);
                    for (i1 = 1; i1 <= n; i1++) {
                        if (SpinP_switch == 0)
                            printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n", i1, EIGEN[0][kloop][i1],
                                   EIGEN[0][kloop][i1]);
                        else
                            printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n", i1, EIGEN[0][kloop][i1],
                                   EIGEN[1][kloop][i1]);
                    }
                }

                if (measure_time)
                    dtime(&Stime);

                if (measure_time) {
                    dtime(&Etime);
                    time5 += Etime - Stime;
                }
#if OPENMX_GPU_HIP
            } /* gpu_turn */
#else
                openmx_mgpu_band_scope_leave(mgpu_scope);
            } /* gpu_turn */

            /* The auto turn limit already budgets each concurrent rank for its
               full per-turn footprint, so buffers can stay resident while this
               rank works through its turns of the group; release them before
               the next group so waiting ranks see the memory. */
            if (group_ran_gpu_turn) {
                if (BandCol_GemmWorkspaceTurnRelease()) {
                    openmx_gemmul8ReleaseWorkspaces();
                }
                BandCol_GpuSolver_ReleaseDeviceMemory(state);
                BandCol_RefineDropBasis(state);
            }
#endif
        } /* group_first */
    } else {
        for (kloop0 = 0; kloop0 < num_kloop0; kloop0++) {
            if (use_gpusolver_dense) {
                int my_gpu_turn;
                kloop = S_knum + kloop0;

#if OPENMX_GPU_HIP
                openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#endif
                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];

                /* make S and H */
                double starttimesh = 0.0, endtimesh = 0.0;
                if (measure_time) {
                    dtime(&starttimesh);
                }

	                my_gpu_turn = spin * T_knum + kloop;
#if OPENMX_GPU_HIP
                const int serialize_gpu_turns = BandCol_SerializeGpuSolverGpuTurns();
                const int gpu_turn_group = serialize_gpu_turns ? BandCol_GpuTurnGroupForScf(SCF_iter) : 1;
                const int first_gpu_turn = serialize_gpu_turns ? 0 : my_gpu_turn;
                const int last_gpu_turn = serialize_gpu_turns ? Num_Comm_World1 * T_knum : (my_gpu_turn + 1);
#else
	                const int total_gpu_turns = Num_Comm_World1 * T_knum;
	                const int serialize_gpu_turns =
	                    BandCol_SerializeGpuSolverGpuTurns() || gpu_turn_limit < total_gpu_turns;
	                const int gpu_turn_group = serialize_gpu_turns ? gpu_turn_limit : 1;
	                const int first_gpu_turn = serialize_gpu_turns ? 0 : my_gpu_turn;
	                const int last_gpu_turn = serialize_gpu_turns ? total_gpu_turns : (my_gpu_turn + 1);
#endif
	                for (int gpu_turn = first_gpu_turn; gpu_turn < last_gpu_turn; gpu_turn++) {
	                    if (serialize_gpu_turns && gpu_turn % gpu_turn_group == 0) {
	                        MPI_Barrier(mpi_comm_level1);
	                    }

	                    if (owns_global_dense_rank && my_gpu_turn == gpu_turn) {
#if OPENMX_GPU_HIP
                        dcomplex *evec_device;
                        const int persistent_s = BandCol_GpuPersistentDecide(state);
                        const int device_s_ready = persistent_s && BandCol_GpuSolver_HasDeviceTransformedS(state, n);
                        const int host_s_ready = BandCol_GpuSolver_HasHostTransformedS(state, n);
                        const int build_s = (SCF_iter == 1) || (!device_s_ready && !host_s_ready);
                        const int construct_scf_iter = build_s ? 1 : SCF_iter;

                        Construct_Band_CsHs(state, spin, construct_scf_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                            use_setham_packed_cache ? setham_S1 : S1,
                                            use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs,
                                            n, use_gpusolver_dense, owns_global_dense_rank);
                        const int construct_on_device = BandCol_LastConstructOnDevice(state);
#else
	                        openmx_mgpu_scope_state mgpu_scope =
	                            openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, kloop);
	                        dcomplex *evec_device;
	                        const int build_s = (SCF_iter == 1) || !BandCol_GpuSolver_HasHostTransformedS(state, n);
                        const int construct_scf_iter = build_s ? 1 : SCF_iter;

                        Construct_Band_CsHs(state, spin, construct_scf_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                            use_setham_packed_cache ? setham_S1 : S1,
                                            use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs,
                                            n, use_gpusolver_dense, owns_global_dense_rank);
                        const int construct_on_device = BandCol_LastConstructOnDevice(state);

                        /* the exchange matrix of a hybrid functional at this k point */
                        BandCol_DenseAddExactExchange(state, spin, k1, k2, k3, n);
#endif /* OPENMX_GPU_HIP */

                        if (measure_time) {
                            dtime(&endtimesh);

                            if (myid0 == 0) {
                                printf("make S and H: %.7f (sec)\n", endtimesh - starttimesh);
                            }
                        }

                        if (measure_time) {
                            dtime(&endtime);
                            part1 += endtime - starttime;
                            if (SCF_iter != 1) {
                                state->Band_DFT_Col_owned_part1sum += part1;
                            }
                        }

                        if (measure_time)
                            dtime(&Stime);

                        if (build_s) {
#if OPENMX_GPU_HIP
                            BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                            /* A persistent device cache is already the object
                               consumed by both ZGEMMs.  Copying another n*n
                               matrix to pageable host memory wastes bandwidth
                               and, on MI300A/XNACK, creates avoidable mapped
                               pages.  Keep a host fallback only when device
                               buffers will be released between SCFs. */
                            if (!persistent_s) {
                                BandCol_GpuSolver_SaveTransformedS(state, n);
                            }
                        } else if (!device_s_ready) {
                            BandCol_GpuSolver_LoadTransformedS(state, n);
                        }
                        transformed_s_ready = 1;

                        if (BandCol_CacheTraceEnabled(state)) {
                            printf("<Band_DFT> transformed-S cache rank=%d k=%d SCF=%d: %s%s\n",
                                   myid0, kloop, SCF_iter,
                                   build_s ? "build" : "hit",
                                   build_s ? (persistent_s ? " (device-only)" : " (host fallback saved)")
                                           : (device_s_ready ? " (device)" : " (host reload)"));
                            fflush(stdout);
                        }
#else
                            BANDCOL_PROF_T0(prof_t0);
                            BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                            BandCol_GpuSolver_SaveTransformedS(state, n);
                            BANDCOL_PROF_ADD(prep_s, prof_t0);
                        } else if (!(BandCol_GpuPersistentDecide(state) && BandCol_GpuSolver_HasDeviceTransformedS(state, n))) {
                            BandCol_GpuSolver_LoadTransformedS(state, n);
                        }
                        transformed_s_ready = 1;
#endif /* OPENMX_GPU_HIP */

                        if (SCF_iter == 1 && measure_time) {
                            dtime(&Etime);
                            time2 += Etime - Stime;
                            part2_1 += Etime - Stime;
                            part2_2 += Etime - Stime;
                        }

                        if (measure_time)
                            dtime(&Stime);

#if OPENMX_GPU_HIP
                        {
                            /* refined: pass 1 of the staged solve (the basis to
                               the host slot, no vectors), or the first half of
                               a solve every owner keeps resident until the
                               chemical potential is known (pending: nothing is
                               released) */
                            const int staged_pass1 =
                                state->refine.staged &&
                                BandCol_KDenseRefinedPass1(state, n, MaxN, construct_on_device ? NULL : Hs, ko, my_gpu_turn);

                            evec_device = NULL;
                            if (!staged_pass1) {
                                if (state->refine.last_refined) {
                                    evec_device = BandCol_RefinedFirstHalf(state, n, MaxN, construct_on_device ? NULL : Hs, ko);
                                } else if (construct_on_device) {
                                    evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                                } else {
                                    evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                                }
                            }

                            if (staged_pass1) {
                                BandCol_AfterStagedTurn(state);
                            } else if (evec_device != NULL) {
                                if (BandCol_GemmWorkspaceTurnRelease()) {
                                    openmx_gemmul8ReleaseWorkspaces();
                                }

                                if (BandCol_GpuPersistentDecide(state)) {
                                    (void)evec_device;
                                } else {
                                    BandCol_GpuSolver_SaveDeviceEigenvectors(state, evec_device, n,
                                                                             BandCol_GpuSolver_EigenvectorStride(state));
                                    BandCol_ConstructCache_Reset(state);
                                    BandCol_GpuSolver_ReleaseDeviceMemory(state);
                                }
                            }
#else
                        if (state->refine.staged) {
                            /* the staged refined eigensolver (serialized turns):
                               pass 1 as on the k-dense path, the basis to the
                               host, the device released for the next turn; the
                               vectors come from pass 2 once the chemical
                               potential of all k-points is known */
                            if (!BandCol_KDenseRefinedPass1(state, n, MaxN, construct_on_device ? NULL : Hs, ko, my_gpu_turn)) {
                                if (construct_on_device) BandCol_GpuSolver_SolveEigenvaluesDeviceInput(state, n, MaxN, ko);
                                else BandCol_GpuSolver_SolveEigenvaluesDeviceOnly(state, n, MaxN, Hs, ko);
                            }
                            evec_device = NULL;
                            BandCol_CloseFirstPass(state, my_gpu_turn, kloop, spin, n, MaxN);
                        } else if (state->refine.last_refined) {
                            /* the refined eigensolver: the FP32 solve (or the
                               warm start) now, the refinement once the chemical
                               potential of all k-points is known; NULL while
                               the solve is pending */
                            evec_device = BandCol_RefinedFirstHalf(state, n, MaxN, construct_on_device ? NULL : Hs, ko);
                        } else if (construct_on_device) {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                        } else {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                        }
                        if (evec_device != NULL) {
                            BandCol_AfterDenseSolve_Cuda(state, evec_device, n, MaxN);
#endif /* OPENMX_GPU_HIP */
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time3 += Etime - Stime;
                            part2_3 += Etime - Stime;
                        }

                        if (measure_time)
                            dtime(&Stime);

                        for (l = 1; l <= MaxN; l++) {
                            EIGEN[spin][kloop][l] = ko[l];
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time4 += Etime - Stime;
                            part2_4 += Etime - Stime;
                        }

                        if (measure_time) {
                            dtime(&starttime);
                            dtime(&endtime);
                            partmul = endtime - starttime;
                        }
#if !OPENMX_GPU_HIP
                        openmx_mgpu_band_scope_leave(mgpu_scope);
#endif
                    }
                }
	                if (!serialize_gpu_turns) {
	                    MPI_Barrier(mpi_comm_level1);
	                }

	            } else {
                kloop = S_knum + kloop0;

#if OPENMX_GPU_HIP
                openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#endif
                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];

                /* make S and H */

                Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                    use_setham_packed_cache ? setham_S1 : S1,
                                    use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Cs, Hs, n,
                                    use_gpusolver_dense, owns_global_dense_rank);
#if !OPENMX_GPU_HIP
                /* the exchange matrix of a hybrid functional at this k point */
                Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin, k1, k2, k3, n, Hs, na_rows, na_cols,
                                           nblk, np_rows, np_cols, my_prow, my_pcol);
#endif

                if (measure_time) {
                    dtime(&endtime);
                    part1 += endtime - starttime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part1sum += part1;
                    }
                }

#if !OPENMX_GPU_HIP
                // #pragma acc update device(Hs[0 : na_rows * na_cols], Cs[0 : na_rows * na_cols])
#endif
                /* diagonalize S */

                if (measure_time)
                    dtime(&Stime);

                if (parallel_mode == 0 || (SCF_iter == 1 || all_knum != 1)) {
                    if (scf_eigen_lib_flag == 1) {
                        F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)
                        (&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);
                    } else if (scf_eigen_lib_flag == 2 || scf_eigen_lib_flag == GPUSOLVER) {

#ifndef kcomp
                        int mpiworld;
                        mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
                        F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
                        (&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &na_cols, &mpi_comm_rows_int,
                         &mpi_comm_cols_int, &mpiworld);
#endif
                    }
                }

                if (measure_time) {
                    dtime(&Etime);
                    time2 += Etime - Stime;
                    part2_1 += Etime - Stime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part2_1sum += part2_1;
                    }
                }

                if (measure_time) {
                    dtime(&Stime);
                }

                if (SCF_iter == 1 || all_knum != 1) {

                    if (3 <= level_stdout) {
                        printf(" myid0=%2d spin=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, spin, kloop,
                               T_KGrids1[kloop], T_KGrids2[kloop], T_KGrids3[kloop]);
                        for (i1 = 1; i1 <= n; i1++) {
                            printf("  Eigenvalues of OLP  %2d  %15.12f\n", i1, ko[i1]);
                        }
                    }

                    /* minus eigenvalues to 1.0e-10 */

#if !OPENMX_GPU_HIP
                    // #pragma acc kernels
                    // #pragma acc loop independent
#endif
                    for (l = 1; l <= n; l++) {
                        if (ko[l] < 0.0) {
                            ko[l] = 1.0e-10;
                        }
                        koS[l] = ko[l];
                    }

                    /* calculate S*1/sqrt(ko) */

#if !OPENMX_GPU_HIP
                    // #pragma acc kernels
                    // #pragma acc loop independent
#endif
                    for (l = 1; l <= n; l++) {
                        ko[l] = 1.0 / sqrt(ko[l]);
                    }

                    /* S * 1.0/sqrt(ko[l]) */

#if !OPENMX_GPU_HIP
                    // #pragma acc kernels
                    // #pragma acc loop independent
#endif
                    for (j = 0; j < na_cols; j++) {
                        const int jg = np_cols * nblk * (j / nblk) + (j % nblk) + ((np_cols + my_pcol) % np_cols) * nblk + 1;
                        const double scale = ko[jg];
                        dcomplex * restrict col = &Ss[j * na_rows];

                        for (i = 0; i < na_rows; i++) {
                            col[i].r *= scale;
                            col[i].i *= scale;
                        }
                    }
                }

                // printf("Ss[1][1] = %.7f Ss[1][2] = %.7f Ss[1][3] = %.7f\n", Ss[0].r, Ss[n].r, Ss[2 * n].r);
                // sleep(100);
                // exit(-1);

                /****************************************************
             1.0/sqrt(ko[l]) * U^t * H * U * 1.0/sqrt(ko[l])
            ****************************************************/

                if (measure_time) {
                    dtime(&Etime);
                    part2_2 += Etime - Stime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part2_2sum += part2_2;
                    }
                }

                if (measure_time)
                    dtime(&Stime);

                /* pzgemm */

                /* H * U * 1.0/sqrt(ko[l]) */

#if OPENMX_GPU_HIP
                // hipblasmp_zgemm(HIPBLAS_OP_N, HIPBLAS_OP_N, Hs, Ss, Cs, &opts, &opts2);
#else
                // cublasmp_zgemm(CUBLAS_OP_N, CUBLAS_OP_N, Hs, Ss, Cs, &opts, &opts2);
#endif

                BandCol_ZeroComplex(Cs, (size_t)na_rows_max * (size_t)na_cols_max);

                Cblacs_barrier(ictxt2, "A");
                F77_NAME(pzgemm, PZGEMM)
                ("N", "N", &n, &n, &n, &alpha, Hs, &ONE, &ONE, descH, Ss, &ONE, &ONE, descS, &beta, Cs, &ONE, &ONE,
                 descC);

                // printf("BLAS_C[1][1] = %.7f BLAS_C[1][2] = %.7f BLAS_C[1][3] = %.7f\n", Cs[0].r, Cs[n].r, Cs[2 * n].r);

                /* 1.0/sqrt(ko[l]) * U^+ H * U * 1.0/sqrt(ko[l]) */

#if OPENMX_GPU_HIP
                // hipblasmp_zgemm(HIPBLAS_OP_C, HIPBLAS_OP_N, Ss, Cs, Hs, &opts, &opts2);
#else
                // cublasmp_zgemm(CUBLAS_OP_C, CUBLAS_OP_N, Ss, Cs, Hs, &opts, &opts2);
#endif

                BandCol_ZeroComplex(Hs, (size_t)na_rows * (size_t)na_cols);

                Cblacs_barrier(ictxt2, "C");
                F77_NAME(pzgemm, PZGEMM)
                ("C", "N", &n, &n, &n, &alpha, Ss, &ONE, &ONE, descS, Cs, &ONE, &ONE, descC, &beta, Hs, &ONE, &ONE,
                 descH);

                if (measure_time) {
                    dtime(&Etime);
                    time3 += Etime - Stime;
                    part2_3 += Etime - Stime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part2_3sum += part2_3;
                    }
                }

                /* diagonalize H' */

                if (measure_time)
                    dtime(&Stime);

                if (scf_eigen_lib_flag == 1) {
                    F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)
                    (&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);
                } else if (scf_eigen_lib_flag == 2 || scf_eigen_lib_flag == GPUSOLVER) {

#ifndef kcomp
                    int mpiworld;
                    mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
                    F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
                    (&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &na_cols, &mpi_comm_rows_int,
                     &mpi_comm_cols_int, &mpiworld);
#endif
                }

                if (measure_time) {
                    dtime(&Etime);
                    time4 += Etime - Stime;
                    part2_4 += Etime - Stime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part2_4sum += part2_4;
                    }
                }

#if !OPENMX_GPU_HIP
                //             if (numprocs0 < n / 2) {
                // //#pragma acc update self(ko[0 : n + 1])
                //             }
#endif
                for (l = 1; l <= MaxN; l++) {
                    EIGEN[spin][kloop][l] = ko[l];
                }

                if (3 <= level_stdout && 0 <= kloop) {
                    printf(" myid0=%2d spin=%2d kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, spin, kloop,
                           T_KGrids1[kloop], T_KGrids2[kloop], T_KGrids3[kloop]);
                    for (i1 = 1; i1 <= n; i1++) {
                        if (SpinP_switch == 0)
                            printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n", i1, EIGEN[0][kloop][i1],
                                   EIGEN[0][kloop][i1]);
                        else
                            printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n", i1, EIGEN[0][kloop][i1],
                                   EIGEN[1][kloop][i1]);
                    }
                }

                /**************************************************
              if (all_knum==1), wave functions are calculated.
            **************************************************/

                if (measure_time)
                    dtime(&Stime);

                if (all_knum == 1) {
#if OPENMX_GPU_HIP
                    // hipblasmp_zgemm(HIPBLAS_OP_T, HIPBLAS_OP_T, Cs, Ss, Hs, &opts, &opts2);
#else
                    // cublasmp_zgemm(CUBLAS_OP_T, CUBLAS_OP_T, Cs, Ss, Hs, &opts, &opts2);
                    // #pragma acc update self(Ss[0 : na_rows * na_cols], Hs[0 : na_rows * na_cols], Cs[0 : na_rows * na_cols])
#endif

                    BandCol_ZeroComplex(Hs, (size_t)na_rows * (size_t)na_cols);
                    F77_NAME(pzgemm, PZGEMM)
                    ("T", "T", &n, &n, &n, &alpha, Cs, &ONE, &ONE, descS, Ss, &ONE, &ONE, descC, &beta, Hs, &ONE, &ONE,
                     descH);
                    Cblacs_barrier(ictxt2, "A");
                }
            }

            if (all_knum == 1 && !use_gpusolver_dense) {
                /* MPI communications of Hs and store them to EVec1 */

                for (ID = 0; ID < numprocs2; ID++) {

                    IDS = (myid2 + ID) % numprocs2;
                    IDR = (myid2 - ID + numprocs2) % numprocs2;

                    k = 0;
                    for (i = 0; i < na_rows; i++) {

                        ig = np_rows * nblk * ((i) / nblk) + (i) % nblk + ((np_rows + my_prow) % np_rows) * nblk + 1;
                        if (is2[IDS] <= ig && ig <= ie2[IDS]) {

                            for (j = 0; j < na_cols; j++) {
                                jg = np_cols * nblk * ((j) / nblk) + (j) % nblk +
                                     ((np_cols + my_pcol) % np_cols) * nblk + 1;

                                index_Snd_i[k]      = ig;
                                index_Snd_j[k]      = jg;
                                EVec_Snd[2 * k]     = Hs[j * na_rows + i].r;
                                EVec_Snd[2 * k + 1] = Hs[j * na_rows + i].i;

                                k++;
                            }
                        }
                    }

                    if (ID != 0) {

                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Isend(index_Snd_i, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
                        }
                        if (Num_Rcv_EV[IDR] != 0) {
                            MPI_Recv(index_Rcv_i, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
                        }
                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Wait(&request, &stat);
                        }

                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Isend(index_Snd_j, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
                        }
                        if (Num_Rcv_EV[IDR] != 0) {
                            MPI_Recv(index_Rcv_j, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
                        }
                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Wait(&request, &stat);
                        }

                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Isend(EVec_Snd, Num_Snd_EV[IDS] * 2, MPI_DOUBLE, IDS, 999, MPI_CommWD2[myworld2],
                                      &request);
                        }
                        if (Num_Rcv_EV[IDR] != 0) {
                            MPI_Recv(EVec_Rcv, Num_Rcv_EV[IDR] * 2, MPI_DOUBLE, IDR, 999, MPI_CommWD2[myworld2], &stat);
                        }
                        if (Num_Snd_EV[IDS] != 0) {
                            MPI_Wait(&request, &stat);
                        }

                    } else {
                        for (k = 0; k < Num_Snd_EV[IDS]; k++) {
                            index_Rcv_i[k] = index_Snd_i[k];
                            index_Rcv_j[k] = index_Snd_j[k];

                            EVec_Rcv[2 * k]     = EVec_Snd[2 * k];
                            EVec_Rcv[2 * k + 1] = EVec_Snd[2 * k + 1];
                        }
                    }

                    for (k = 0; k < Num_Rcv_EV[IDR]; k++) {

                        ig = index_Rcv_i[k];
                        jg = index_Rcv_j[k];
                        m  = (jg - 1) * (ie2[myid2] - is2[myid2] + 1) + ig - is2[myid2];

                        EVec1[spin][m].r = EVec_Rcv[2 * k];
                        EVec1[spin][m].i = EVec_Rcv[2 * k + 1];
                    }

                } /* ID */
            }

            if (measure_time) {
                dtime(&Etime);
                time5 += Etime - Stime;
                if (scf_eigen_lib_flag == ELPA2 || (use_gpusolver_dense && owns_global_dense_rank)) {
                    part2_5 += Etime - Stime;
                    if (SCF_iter != 1) {
                        state->Band_DFT_Col_owned_part2_5sum += part2_5;
                    }
                }
            }
        } /* kloop0 */

        // if (measure_time == 1) {
        //     MPI_Allreduce(MPI_IN_PLACE, &time2, 1, MPI_DOUBLE, MPI_MAX, MPI_CommWD2[myworld2]);
        //     MPI_Allreduce(MPI_IN_PLACE, &time3, 1, MPI_DOUBLE, MPI_MAX, MPI_CommWD2[myworld2]);
        //     MPI_Allreduce(MPI_IN_PLACE, &time4, 1, MPI_DOUBLE, MPI_MAX, MPI_CommWD2[myworld2]);
        //     MPI_Allreduce(MPI_IN_PLACE, &time5, 1, MPI_DOUBLE, MPI_MAX, MPI_CommWD2[myworld2]);
        // }
    }

    if (measure_time)
        dtime(&EiloopTime);

    if (SpinP_switch == 1 && numprocs0 == 1 && spin == 0) {
        spin++;
        goto diagonalize1;
    }

#if OPENMX_GPU_HIP
    /****************************************************
      the refined eigensolver of the one-k-point-per-rank
      path, on every rank: the estimates (or pass 1's
      refined eigenvalues) of all k-points give a chemical
      potential, with which the owners finish their solves
      (every owner resident) or solve pass 2 in the same
      serialized turn groups (staged)
    ****************************************************/

    if (all_knum == 1 && (state->refine.staged || state->refine.last_refined)) {
        const int serialize_gpu_turns = BandCol_SerializeGpuSolverGpuTurns();
        const int total_gpu_turns = Num_Comm_World1 * T_knum;
        const int gpu_turn_group = serialize_gpu_turns ? BandCol_GpuTurnGroupForScf(SCF_iter) : total_gpu_turns;
        const int my_spin = myworld1, my_kloop = S_knum;
        const int my_gpu_turn = my_spin * T_knum + my_kloop;
        double    refine_mu;

        for (int spin_b = 0; spin_b <= SpinP_switch; spin_b++) {
            for (int kloop_b = 0; kloop_b < T_knum; kloop_b++) {
                ID = Comm_World_StartID1[spin_b] + T_k_ID[spin_b][kloop_b];
                MPI_Bcast(&EIGEN[spin_b][kloop_b][0], MaxN + 1, MPI_DOUBLE, ID, mpi_comm_level1);
            }
        }
        refine_mu = BandCol_RefineChemP(EIGEN, T_knum, MaxN, SpinP_switch, T_k_op, sum_weights, TZ);

        if (state->refine.staged) {

            if (!state->Band_DFT_Col_owned_announced && myid0 == Host_ID && 2 <= level_stdout) {
                printf("<Band_DFT_Col> refined eigensolver in serialized GPU turns (%d owners in groups of %d): pass 1 "
                       "with the previous chemical potential, pass 2 from its basis\n", total_gpu_turns,
                       gpu_turn_group);
                fflush(stdout);
                state->Band_DFT_Col_owned_announced = 1;
            }
            for (int gpu_turn = 0; gpu_turn < total_gpu_turns; gpu_turn++) {
                if (gpu_turn % gpu_turn_group == 0) {
                    MPI_Barrier(mpi_comm_level1);
                }
                if (owns_global_dense_rank && my_gpu_turn == gpu_turn) {
                    dcomplex *evec_device;
                    const int persistent_s = BandCol_GpuPersistentDecide(state);
                    const int device_s_ready = persistent_s && BandCol_GpuSolver_HasDeviceTransformedS(state, n);
                    const int host_s_ready = BandCol_GpuSolver_HasHostTransformedS(state, n);
                    const int build_s = (!device_s_ready && !host_s_ready);
                    int       construct_on_device;

                    openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,my_kloop);

                    k1 = T_KGrids1[my_kloop];
                    k2 = T_KGrids2[my_kloop];
                    k3 = T_KGrids3[my_kloop];
                    Construct_Band_CsHs(state, spin, build_s ? 1 : SCF_iter, all_knum,
                                        use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                        use_setham_packed_cache ? setham_S1 : S1,
                                        use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs, n,
                                        use_gpusolver_dense, owns_global_dense_rank);
                    construct_on_device = BandCol_LastConstructOnDevice(state);
                    if (build_s) {
                        BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                        if (!persistent_s) BandCol_GpuSolver_SaveTransformedS(state, n);
                    } else if (!device_s_ready) {
                        BandCol_GpuSolver_LoadTransformedS(state, n);
                    }
                    if (state->kref != NULL && state->kref[my_gpu_turn].refined) {
                        evec_device = BandCol_KDenseRefinedPass2(state, n, MaxN, construct_on_device ? NULL : Hs, ko,
                                                                 my_gpu_turn, refine_mu);
                    } else if (construct_on_device) {
                        evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                    } else {
                        evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                    }
                    BandCol_AfterDenseSolve_Hip(state, evec_device, n);
                    BandCol_RefineDropBasis(state);
                    for (l = 1; l <= MaxN; l++) {
                        EIGEN[my_spin][my_kloop][l] = ko[l];
                    }
                }
            }
            MPI_Barrier(mpi_comm_level1);
        }
        else {
            if (owns_global_dense_rank && state->refine.pending) {
                dcomplex *evec_device = BandCol_RefinedSecondHalf(state, n, MaxN, ko, refine_mu);

                BandCol_AfterDenseSolve_Hip(state, evec_device, n);
                /* the basis stays only for a warm start of the next step */
                if (!openmx_eigen_refine_warm_band_enabled()) BandCol_RefineDropBasis(state);
                for (l = 1; l <= MaxN; l++) {
                    EIGEN[my_spin][my_kloop][l] = ko[l];
                }
            }
#else
    /* the staged refined eigensolver (serialized GPU turns, optional device reuse): the chemical potential from the estimates of pass 1, then the
       owners take their turns again for pass 2 */
    if (state->refine.staged) {
        const int total_gpu_turns = Num_Comm_World1 * T_knum;
        const int gpu_turn_group = (0 < gpu_turn_limit) ? gpu_turn_limit : 1;

        double mu;

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (kloop = 0; kloop < T_knum; kloop++) {
                ID = Comm_World_StartID1[spin] + T_k_ID[spin][kloop];
                MPI_Bcast(&EIGEN[spin][kloop][0], MaxN + 1, MPI_DOUBLE, ID, mpi_comm_level1);
            }
        }
        mu = BandCol_RefineChemP(EIGEN, T_knum, MaxN, SpinP_switch, T_k_op, sum_weights, TZ);
        if (!state->Band_DFT_Col_owned_announced && myid0 == 0 && 2 <= level_stdout) {
            printf("<Band_DFT_Col> refined eigensolver in serialized GPU turns (%d owners in groups of %d): "
                   "%s\n", total_gpu_turns, gpu_turn_group,
                   state->pass_mode > 0 ? "last owner can retain device data between the passes" :
                                          "the bases stay on the host between the passes");
            fflush(stdout);
            state->Band_DFT_Col_owned_announced = 1;
        }
        for (int ord = 0; ord < total_gpu_turns; ord++) {
            const int gpu_turn = openmx_band_pass_owner(state->pass_mode, ord);
            if (ord % gpu_turn_group == 0) {
                MPI_Barrier(mpi_comm_level1);
            }
            if (owns_global_dense_rank && myworld1 * T_knum + S_knum == gpu_turn) {
                openmx_mgpu_scope_state mgpu_scope =
                    openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, S_knum);
                dcomplex *evec_device;
                int       construct_on_device;

                spin = myworld1;
                kloop = S_knum;
                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];
                state->pass_level = BandCol_PassMatch(state, gpu_turn, kloop, spin, n, MaxN);
                if (state->pass_level == OPENMX_PASS_A) {
                    construct_on_device = 1;
                } else {
                    Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                        use_setham_packed_cache ? setham_S1 : S1,
                                        use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs, n,
                                        use_gpusolver_dense, owns_global_dense_rank);
                    construct_on_device = BandCol_LastConstructOnDevice(state);
                    /* Construction may have reallocated the device matrices. */
                    state->pass_level = BandCol_PassMatch(state, gpu_turn, kloop, spin, n, MaxN);
                    if (state->pass_level < OPENMX_PASS_X &&
                        !(BandCol_GpuPersistentDecide(state) && BandCol_GpuSolver_HasDeviceTransformedS(state, n))) {
                        BandCol_GpuSolver_LoadTransformedS(state, n);
                    }
                }
                if (state->kref != NULL && state->kref[gpu_turn].refined) {
                    evec_device = BandCol_KDenseRefinedPass2(state, n, MaxN, construct_on_device ? NULL : Hs, ko, gpu_turn, mu);
                } else if (construct_on_device) {
                    evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                } else {
                    evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                }
                BandCol_AfterDenseSolve_Cuda(state, evec_device, n, MaxN);
                /* the host slot keeps the basis for the next step's warm start */
                BandCol_RefineDropBasis(state);
                state->pass_level = OPENMX_PASS_NONE;
                memset(&state->held, 0, sizeof(state->held));
                for (l = 1; l <= MaxN; l++) {
                    EIGEN[spin][kloop][l] = ko[l];
                }
                openmx_mgpu_band_scope_leave(mgpu_scope);
            }
        }
        BandCol_RefineEndStep(state);
    }

    /* the refined eigensolver (OPENMX_EIGEN_REFINE): the estimates of the
       first halves give the chemical potential the refinement's occupations
       need, then the owners finish their solves */
    if (state->refine.last_refined) {
        double mu;

        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (kloop = 0; kloop < T_knum; kloop++) {
                ID = Comm_World_StartID1[spin] + T_k_ID[spin][kloop];
                MPI_Bcast(&EIGEN[spin][kloop][0], MaxN + 1, MPI_DOUBLE, ID, mpi_comm_level1);
            }
        }
        mu = BandCol_RefineChemP(EIGEN, T_knum, MaxN, SpinP_switch, T_k_op, sum_weights, TZ);
        if (owns_global_dense_rank && state->refine.pending) {
            openmx_mgpu_scope_state mgpu_scope =
                openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, S_knum);
            dcomplex *evec_device;

            spin = myworld1;
            kloop = S_knum;
            evec_device = BandCol_RefinedSecondHalf(state, n, MaxN, ko, mu);
            BandCol_AfterDenseSolve_Cuda(state, evec_device, n, MaxN);
            for (l = 1; l <= MaxN; l++) {
                EIGEN[spin][kloop][l] = ko[l];
            }
            openmx_mgpu_band_scope_leave(mgpu_scope);
#endif /* OPENMX_GPU_HIP */
        }
        BandCol_RefineEndStep(state);
    }

    /****************************************************
       MPI:

       EIGEN
    ****************************************************/

    if (measure_time) {
        MPI_Barrier(mpi_comm_level1);
        dtime(&Stime);
    }

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_T0(prof_t0);
#endif
    for (spin = 0; spin <= SpinP_switch; spin++) {
        for (kloop = 0; kloop < T_knum; kloop++) {

            /* get ID in the zeroth world */
            ID = Comm_World_StartID1[spin] + T_k_ID[spin][kloop];
            MPI_Bcast(&EIGEN[spin][kloop][0], MaxN + 1, MPI_DOUBLE, ID, mpi_comm_level1);
        }
    }

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_ADD(eig_bcast, prof_t0);
    BANDCOL_PROF_T0(prof_t0);
#endif
    if (measure_time) {
        dtime(&Etime);
        time6 += Etime - Stime;
    }

    if (measure_time) {
        dtime(&Stime);
    }

    /**************************************
           find chemical potential
    **************************************/

    /* for XANES */
    if (xanes_calc == 1) {

        for (spin = 0; spin <= SpinP_switch; spin++) {

            po        = 0;
            loop_num  = 0;
            ChemP_MAX = 20.0;
            ChemP_MIN = -20.0;

            do {

                loop_num++;

                state->chemical->chemical_potential     = 0.50 * (ChemP_MAX + ChemP_MIN);
                Num_State = 0.0;

                for (kloop = 0; kloop < T_knum; kloop++) {

                    for (l = 1; l <= MaxN; l++) {

                        x = (EIGEN[spin][kloop][l] - state->chemical->chemical_potential) * Beta;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        FermiF = FermiFunc(x, spin, l, &l, &x);
                        Num_State += FermiF * (double)T_k_op[kloop];
                    }
                }

                if (SpinP_switch == 0)
                    Num_State = 2.0 * Num_State / sum_weights;
                else
                    Num_State = Num_State / sum_weights;
                Dnum = HOMO_XANES[spin] - Num_State;

                if (0.0 <= Dnum)
                    ChemP_MIN = state->chemical->chemical_potential;
                else
                    ChemP_MAX = state->chemical->chemical_potential;
                if (fabs(Dnum) < 1.0e-12)
                    po = 1;

            } while (po == 0 && loop_num < 1000);

            state->chemical->xanes[spin]  = state->chemical->chemical_potential;
            Cluster_HOMO[spin] = HOMO_XANES[spin];

        } /* spin loop */

        /* set ChemP */

        if (SpinP_switch == 0) {
            state->chemical->chemical_potential = state->chemical->xanes[0];
        } else {
            state->chemical->chemical_potential = 0.5 * (state->chemical->xanes[0] + state->chemical->xanes[1]);
        }

    } /* end of if (xanes_calc==1) */

    /* start of else for if (xanes_calc==1) */

    else {

        if (measure_time)
            dtime(&Stime);

        double Beta_trial1;

        /* first, find ChemP at 1200 K */

        Beta_trial1 = 1.0 / kB / (1200.0 / eV2Hartree);

        po        = 0;
        loop_num  = 0;
        ChemP_MAX = 20.0;
        ChemP_MIN = -20.0;

        do {

            loop_num++;

            state->chemical->chemical_potential     = 0.50 * (ChemP_MAX + ChemP_MIN);
            Num_State = 0.0;

            for (kloop = 0; kloop < T_knum; kloop++) {
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (l = 1; l <= MaxN; l++) {

                        x = (EIGEN[spin][kloop][l] - state->chemical->chemical_potential) * Beta_trial1;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        FermiF = FermiFunc(x, spin, l, &l, &x);

                        Num_State += FermiF * (double)T_k_op[kloop];
                    }
                }
            }

            if (SpinP_switch == 0)
                Num_State = 2.0 * Num_State / sum_weights;
            else
                Num_State = Num_State / sum_weights;

            Dnum = TZ - Num_State - system_charge;

            if (0.0 <= Dnum)
                ChemP_MIN = state->chemical->chemical_potential;
            else
                ChemP_MAX = state->chemical->chemical_potential;
            if (fabs(Dnum) < 1.0e-12)
                po = 1;

        } while (po == 0 && loop_num < 1000);

        /* second, find ChemP at the temperatue, starting from the previously found ChemP. */

        po        = 0;
        loop_num  = 0;
        ChemP_MAX = 20.0;
        ChemP_MIN = -20.0;

        do {

            loop_num++;

            if (loop_num != 1) {
                state->chemical->chemical_potential = 0.50 * (ChemP_MAX + ChemP_MIN);
            }

            Num_State = 0.0;

            for (kloop = 0; kloop < T_knum; kloop++) {
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (l = 1; l <= MaxN; l++) {

                        x = (EIGEN[spin][kloop][l] - state->chemical->chemical_potential) * Beta;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        FermiF = FermiFunc(x, spin, l, &l, &x);

                        Num_State += FermiF * (double)T_k_op[kloop];
                    }
                }
            }

            if (SpinP_switch == 0)
                Num_State = 2.0 * Num_State / sum_weights;
            else
                Num_State = Num_State / sum_weights;

            Dnum = TZ - Num_State - system_charge;

            if (0.0 <= Dnum)
                ChemP_MIN = state->chemical->chemical_potential;
            else
                ChemP_MAX = state->chemical->chemical_potential;
            if (fabs(Dnum) < 1.0e-12)
                po = 1;
        } while (po == 0 && loop_num < 1000);

    } /* end of else for if (xanes_calc==1) */

    /* for the NEGF calculation */
    if (Solver == 4 && TRAN_ChemP_Band == 0)
        state->chemical->chemical_potential = 0.5 * (ChemP_e[0] + ChemP_e[1]);

    /****************************************************
             band energy in a finite temperature
    ****************************************************/

    /* The adopted spectrum and the final chemical potential are already
       replicated. Use precisely the occupations that enter Eele0 here,
       without a second spectrum scan or any controller collectives. */
    OpenMXScfScreening *screening=state->screening;
    const int thermal=screening->active && !screening->non_fermi;
    double thermal_count=0.0, thermal_slope=0.0, thermal_tail=0.0;

    Eele0[0] = 0.0;
    Eele0[1] = 0.0;

    for (kloop = 0; kloop < T_knum; kloop++) {
        for (spin = 0; spin <= SpinP_switch; spin++) {
            for (l = 1; l <= MaxN; l++) {

                if (xanes_calc == 1)
                    x = (EIGEN[spin][kloop][l] - state->chemical->xanes[spin]) * Beta;
                else
                    x = (EIGEN[spin][kloop][l] - state->chemical->chemical_potential) * Beta;

                if (x <= -x_cut)
                    x = -x_cut;
                if (x_cut <= x)
                    x = x_cut;
                FermiF = FermiFunc(x, spin, l, &l, &x);

                if (thermal) {
                    thermal_count += FermiF * T_k_op[kloop];
                    thermal_slope += FermiF * (1.0-FermiF) * T_k_op[kloop];
                    if (l==MaxN && MaxN<n) thermal_tail=fmax(thermal_tail,FermiF);
                }
                Eele0[spin] += FermiF * EIGEN[spin][kloop][l] * (double)T_k_op[kloop];
            }
        }
    }

    if (thermal) {
        const double factor=(SpinP_switch==0 ? 2.0 : 1.0)/sum_weights;
        openmx_scf_screening_spectrum(screening,SCF_iter,Beta,state->chemical->chemical_potential,
                                      factor,TZ-system_charge,thermal_count,thermal_slope,thermal_tail);
    }

    if (SpinP_switch == 0) {
        Eele0[0] = Eele0[0] / sum_weights;
        Eele0[1] = Eele0[0];
    } else {
        Eele0[0] = Eele0[0] / sum_weights;
        Eele0[1] = Eele0[1] / sum_weights;
    }

    state->energies->band = Eele0[0] + Eele0[1];

    if (2 <= level_stdout) {
        printf("myid0=%2d ChemP=%lf, Eele0[0]=%lf, Eele0[1]=%lf\n", myid0, state->chemical->chemical_potential, Eele0[0], Eele0[1]);
    }

    if (measure_time) {
        dtime(&Etime);
        time7 += Etime - Stime;
        part3 += Etime - Stime;
        if (SCF_iter != 1) {
            state->Band_DFT_Col_owned_part3sum += part3;
        }
    }

#if !OPENMX_GPU_HIP
    BANDCOL_PROF_ADD(chemp, prof_t0);
#endif
    /****************************************************
           if all_knum==1, calculate CDM and EDM
    ****************************************************/

    if (measure_time)
        dtime(&Stime);

    if (all_knum == 1) {

        if (measure_time)
            dtime(&Stime0);

        /* initialize CDM1 and EDM1 */

        for (i = 0; i < size_H1; i++) {
            CDM1[i] = 0.0;
            EDM1[i] = 0.0;
        }

        /* calculate CDM and EDM */

        spin  = myworld1;
        kloop = S_knum;

#if OPENMX_GPU_HIP
        openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#endif
        k1 = T_KGrids1[kloop];
        k2 = T_KGrids2[kloop];
        k3 = T_KGrids3[kloop];

        /* weight of k-point */

        kw = (double)T_k_op[kloop];

        if (use_gpusolver_dense) {
#if !OPENMX_GPU_HIP
            BANDCOL_PROF_T0(prof_t0);
#endif
            if (owns_global_dense_rank) {
                double *occ_weight;

                BandCol_DMWorkspace_Ensure(state, max_tno, MaxN);
                occ_weight = state->dm_workspace.OccWeight;

                for (k = 0; k < MaxN; k++) {
                    occ_weight[k] = 0.0;
                }

                for (ID = 0; ID < numprocs2; ID++) {
                    for (k = is2[ID]; k <= ie2[ID]; k++) {
                        eig = EIGEN[spin][kloop][k];

                        if (xanes_calc == 1)
                            x = (eig - state->chemical->xanes[spin]) * Beta;
                        else
                            x = (eig - state->chemical->chemical_potential) * Beta;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        FermiF = FermiFunc(x, spin, k, &k, &x);

                        occ_weight[k - 1] = sqrt(kw * FermiF);

                        if (FermiF < FermiEps) {
                            break;
                        }
                    }
                }
            }

#if !OPENMX_GPU_HIP
            BANDCOL_PROF_ADD(occw, prof_t0);
#endif
            if (measure_time) {
                dtime(&Etime0);
                time81 += Etime0 - Stime0;
                dtime(&Stime0);
            }

	            {
	                int my_gpu_turn = spin * T_knum + kloop;
#if OPENMX_GPU_HIP
                const int serialize_gpu_turns = BandCol_SerializeGpuSolverGpuTurns();
                const int gpu_turn_group = serialize_gpu_turns ? BandCol_GpuTurnGroupForScf(SCF_iter) : 1;
                const int first_gpu_turn = 0;
                const int last_gpu_turn = Num_Comm_World1 * T_knum;
#else
	                const int total_gpu_turns = Num_Comm_World1 * T_knum;
	                const int serialize_gpu_turns =
	                    BandCol_SerializeGpuSolverGpuTurns() || gpu_turn_limit < total_gpu_turns;
	                const int gpu_turn_group = serialize_gpu_turns ? gpu_turn_limit : 1;
	                const int first_gpu_turn = serialize_gpu_turns ? 0 : my_gpu_turn;
	                const int last_gpu_turn = serialize_gpu_turns ? total_gpu_turns : (my_gpu_turn + 1);
#endif

	                for (int gpu_turn = first_gpu_turn; gpu_turn < last_gpu_turn; gpu_turn++) {
	                    if (serialize_gpu_turns && gpu_turn % gpu_turn_group == 0) {
	                        MPI_Barrier(mpi_comm_level1);
	                    }

#if OPENMX_GPU_HIP
                    openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,gpu_turn%T_knum);
                    /* the DM vote of every rank and turn, before the panel upload:
                       the owner's direct device DM needs its entries, the weights
                       and, unless persistent on the device, the panel */
                    const int dm_owner = owns_global_dense_rank && my_gpu_turn == gpu_turn;
                    const int dm_persistent = dm_owner && BandCol_GpuPersistentDecide(state);
                    const int dense_dm_host = BandCol_DMVote("Band_DFT_Col density matrix (dense)",
                        dm_owner ? size_H1 : 0, dm_owner ? MaxN : 0,
                        dm_persistent && !state->mgpu_host_dense ? 0 : (size_t)n * (size_t)MaxN * sizeof(dcomplex));
                    if (dm_owner) {
                        int dm_done = 0;

                        if (!dense_dm_host) {
                            dcomplex *evec_device;

                            if (dm_persistent) {
                                evec_device = BandCol_GpuSolver_DeviceEigenvectors(state);
                            } else {
                                evec_device = BandCol_GpuSolver_UploadHostEigenvectors_Hip(state, n);
                            }

                            dm_done = BandCol_AccumulateDenseTransposedDM_Device(state, n, MaxN, spin, kloop, k1, k2, k3, evec_device,
                                                                       BandCol_GpuSolver_EigenvectorStride(state),
                                                                       MP, use_setham_packed_cache ? setham_order_GA : order_GA, EIGEN,
                                                                       state->dm_workspace.OccWeight, CDM1, EDM1,
                                                                       size_H1, 1,mpi_comm_level1,state->mgpu_host_dense,
                                                                       BandCol_DMHostRecovery()) == 0;
                            if (!dm_done && !BandCol_DMHostRecovery()) {
                                BandCol_AbortWithMessage("Band_DFT_Col HIP density matrix generation failed.");
                            }
                        }
                        /* the host SIMD DM: the vote, or declined direct attempts */
                        if (!dm_done) {
                            if (dm_persistent)
                                BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3,
                                                    BandCol_GpuSolver_DeviceEigenvectors(state),
                                                    BandCol_GpuSolver_EigenvectorStride(state), state->mgpu_host_dense,
                                                    MP, EIGEN, state->dm_workspace.OccWeight, CDM1, EDM1);
                            else
                                BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3,
                                                    state->gpusolver_ctx.h_evec, state->gpusolver_ctx.h_evec_stride, 1,
                                                    MP, EIGEN, state->dm_workspace.OccWeight, CDM1, EDM1);
                        }
                        BandCol_DenseCollectExactExchange(state, n, MaxN, spin, k1,k2,k3, sum_weights,
                            dm_persistent ? BandCol_GpuSolver_DeviceEigenvectors(state) : state->gpusolver_ctx.h_evec,
                            dm_persistent ? BandCol_GpuSolver_EigenvectorStride(state) : state->gpusolver_ctx.h_evec_stride,
                            !dm_persistent || state->mgpu_host_dense, state->dm_workspace.OccWeight);
                        if (!dm_persistent) {
                            BandCol_GpuSolver_ClearHostEigenvectors(state);
                            BandCol_GpuSolver_ReleaseDeviceMemory(state);
                        }
                    } else if (!dense_dm_host) { BandCol_AccumulateDenseTransposedDM_Device(state, n,0,spin,0,0,0,0,NULL,0,MP,order_GA,EIGEN,NULL,
                            CDM1,EDM1,size_H1,1,mpi_comm_level1,1,BandCol_DMHostRecovery()); }
#else
	                    {
                        const int dm_owner=owns_global_dense_rank && my_gpu_turn==gpu_turn;
	                        openmx_mgpu_scope_state mgpu_scope =
	                            openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, kloop);
	                        dcomplex *evec_device=NULL;
	                        int       evec_stride=n,dm_host=state->mgpu_host_dense;
                        /* the DM vote of every rank and turn, before the panel
                           upload: the owner's direct device DM needs its entries,
                           the weights and, unless persistent, the uploaded panel */
                        const int dm_persistent = dm_owner && BandCol_GpuPersistentDecide(state);
                        const int dense_dm_host = BandCol_DMVote("Band_DFT_Col density matrix (dense)",
                            dm_owner ? size_H1 : 0, dm_owner ? MaxN : 0,
                            dm_persistent ? 0 : (size_t)n * (size_t)MaxN * sizeof(dcomplex));
                        /* a hybrid functional collects the density matrix of
                           this k point from the same vectors and weights:
                           the panel that stayed on the device, or the one
                           that went to the host after the solve */
                        if (dm_owner) {
                            if (dm_persistent)
                                BandCol_DenseCollectExactExchange(state, n, MaxN, spin, k1, k2, k3, sum_weights,
                                                                  BandCol_GpuSolver_DeviceEigenvectors(state), n, 0,
                                                                  state->dm_workspace.OccWeight);
                            else
                                BandCol_DenseCollectExactExchange(state, n, MaxN, spin, k1, k2, k3, sum_weights,
                                                                  state->gpusolver_ctx.h_evec,
                                                                  state->gpusolver_ctx.h_evec_cols, 1,
                                                                  state->dm_workspace.OccWeight);
                        }
                        if(dm_owner && !dense_dm_host){

                        if (BandCol_GpuPersistentDecide(state)) {
                            /* d_tmp keeps the full basis-major matrix, stride n */
                            evec_device = BandCol_GpuSolver_DeviceEigenvectors(state);
                            evec_stride = n;
                        } else {
                            /* the round-tripped panel holds only the maxn
                               consumed states, stride MaxN */
                            BANDCOL_PROF_T0(prof_t0);
                            evec_device = BandCol_GpuSolver_UploadHostEigenvectors_Cuda(state, n, MaxN,&dm_host);
                            evec_stride = MaxN;
                            BANDCOL_PROF_ADD(evec_h2d, prof_t0);
                        }

                        }
                        BANDCOL_PROF_T0(prof_t0);
                        int dm_done = 0;
                        if (!dense_dm_host)
                            dm_done = BandCol_AccumulateDenseTransposedDM_OpenACC(state, n, dm_owner?MaxN:0, spin, kloop, k1, k2, k3, evec_device,
                                                                    evec_stride,
                                                                    MP, use_setham_packed_cache ? setham_order_GA : order_GA, EIGEN,
                                                                    state->dm_workspace.OccWeight, CDM1, EDM1,
                                                                    size_H1, 1,mpi_comm_level1,dm_host,BandCol_DMHostRecovery());
                        /* the host SIMD DM: the vote, or a declined direct attempt */
                        if (dm_owner && !dm_done) {
                            if (dm_persistent)
                                BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3,
                                                    BandCol_GpuSolver_DeviceEigenvectors(state), n, 0, MP, EIGEN, CDM1, EDM1);
                            else
                                BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3,
                                                    state->gpusolver_ctx.h_evec, state->gpusolver_ctx.h_evec_cols, 1,
                                                    MP, EIGEN, CDM1, EDM1);
                        }
                        BANDCOL_PROF_ADD(dm_kernel, prof_t0);
                        if (dm_owner && !BandCol_GpuPersistentDecide(state)) {
                            BANDCOL_PROF_T0(prof_t0);
                            BandCol_GpuSolver_ClearHostEigenvectors(state);
                            BandCol_GpuSolver_ReleaseDeviceMemory(state);
                            BANDCOL_PROF_ADD(release2, prof_t0);
                        }
	                        openmx_mgpu_band_scope_leave(mgpu_scope);
	                    }
#endif /* OPENMX_GPU_HIP */
	                }
	                if (!serialize_gpu_turns) {
	                    MPI_Barrier(mpi_comm_level1);
	                }
	            }

            if (measure_time) {
                dtime(&Etime0);
                time82 += Etime0 - Stime0;
                dtime(&Stime0);
            }
        } else {
            /* pre-calculation of the Fermi function */

            po   = 0;
            kmin = is2[myid2];
            kmax = ie2[myid2];

            for (k = is2[myid2]; k <= ie2[myid2]; k++) {

                eig = EIGEN[spin][kloop][k];

                if (xanes_calc == 1)
                    x = (eig - state->chemical->xanes[spin]) * Beta;
                else
                    x = (eig - state->chemical->chemical_potential) * Beta;

                if (x <= -x_cut)
                    x = -x_cut;
                if (x_cut <= x)
                    x = x_cut;
                FermiF = FermiFunc(x, spin, k, &k, &x);

                tmp1 = sqrt(kw * FermiF);

                for (i1 = 1; i1 <= n; i1++) {
                    i = (i1 - 1) * (ie2[myid2] - is2[myid2] + 1) + k - is2[myid2];

                    EVec1[spin][i].r *= tmp1;
                    EVec1[spin][i].i *= tmp1;
                }

                /* find kmax */

                if (FermiF < FermiEps && po == 0) {
                    kmax = k;
                    po   = 1;
                }
            }

            if (measure_time) {
                dtime(&Etime0);
                time81 += Etime0 - Stime0;
                dtime(&Stime0);
            }

#if OPENMX_GPU_HIP
            if (kmin <= kmax)
                Exact_Exchange_Collect_K(state->exact_exchange, spin, k1,k2,k3, sum_weights,
                    n, kmax-kmin+1, ie2[myid2]-is2[myid2]+1,
                    &EVec1[spin][kmin-is2[myid2]], NULL);

            int gpu_dm_done = 0;

            int dm_requested=BandCol_UseGpuFallbackDM(n),dm_collective=dm_requested;
            MPI_Allreduce(MPI_IN_PLACE,&dm_collective,1,MPI_INT,MPI_MAX,mpi_comm_level1);
            /* the vote of every rank (dm_collective is Allreduce'd), then the
               direct device attempt; a declined attempt accumulates on the
               host SIMD path below */
            if(dm_collective && !BandCol_DMOnHost(n,dm_requested && kmin<=kmax?kmax-kmin+1:0,size_H1)){
                int nk=dm_requested && kmin<=kmax?kmax-kmin+1:0;
                if(nk){BandCol_DMWorkspace_Ensure(state, max_tno,nk);for(int k=0;k<nk;k++)state->dm_workspace.OccWeight[k]=1;}
                gpu_dm_done=BandCol_AccumulateDenseTransposedDM_Device(state, n,nk,spin,kloop,k1,k2,k3,EVec1[spin],
                    ie2[myid2]-is2[myid2]+1,MP,order_GA,EIGEN,state->dm_workspace.OccWeight,
                    CDM1,EDM1,size_H1,kmin,mpi_comm_level1,1,BandCol_DMHostRecovery())==0 && nk>0;
#else
            /* a hybrid functional collects the density matrix of this k point
               from the states of this process, which carry their weights */
            if (state->exact_exchange != NULL && kmin <= kmax) {
                Exact_Exchange_Collect_K(state->exact_exchange, spin, k1, k2, k3, sum_weights, n, kmax - kmin + 1,
                                         ie2[myid2] - is2[myid2] + 1,
                                         &EVec1[spin][(size_t)(kmin - is2[myid2])], NULL);
            }

            int gpu_dm_done = 0;

            /* the vote and the device attempt of every rank; a rank whose
               attempt declines accumulates on the host SIMD path below */
            if(BandCol_UseGpuFallbackDM(n) && !BandCol_DMOnHost(n,kmin<=kmax?kmax-kmin+1:0,size_H1)){
                int nk=kmin<=kmax?kmax-kmin+1:0;
                int stride=ie2[myid2]-is2[myid2]+1;
                if(nk){BandCol_DMWorkspace_Ensure(state, max_tno,nk);for(int j=0;j<nk;j++)state->dm_workspace.OccWeight[j]=1;}
                openmx_mgpu_scope_state dm_scope=openmx_mgpu_band_scope_enter(!gpusolver2_flag,T_knum,kloop);
                gpu_dm_done=BandCol_AccumulateDenseTransposedDM_OpenACC(state, n,nk,spin,kloop,k1,k2,k3,
                    nk?EVec1[spin]+kmin-is2[myid2]:NULL,stride,MP,order_GA,EIGEN,
                    state->dm_workspace.OccWeight,CDM1,EDM1,size_H1,kmin,mpi_comm_level1,1,BandCol_DMHostRecovery()) && nk>0;
                openmx_mgpu_band_scope_leave(dm_scope);
#endif /* OPENMX_GPU_HIP */
            }

            if (!gpu_dm_done && kmin <= kmax) {
                const int nk      = kmax - kmin + 1;
                double * TmpEIGEN_local;
                double **ReEVec0_local;
                double **ImEVec0_local;
                double **ReEVec1_local;
                double **ImEVec1_local;

                BandCol_DMWorkspace_Ensure(state, max_tno, nk);

                TmpEIGEN_local = state->dm_workspace.TmpEIGEN;
                ReEVec0_local  = state->dm_workspace.ReEVec0;
                ImEVec0_local  = state->dm_workspace.ImEVec0;
                ReEVec1_local  = state->dm_workspace.ReEVec1;
                ImEVec1_local  = state->dm_workspace.ImEVec1;

                BandCol_DMWorkspace_SetPointers(&state->dm_workspace, max_tno, nk);

                {
                    const double * src = &EIGEN[spin][kloop][kmin];
                    for (int k = 0; k < nk; ++k)
                        TmpEIGEN_local[k] = src[k];
                }

                const int simd_mode = OpenMX_HostSimdMode();
                const int stride = ie2[myid2] - is2[myid2] + 1;
                double *  pre = NULL, *pim = NULL;
                size_t    pstride = 0, panel = 0;
                /* kmin = is2[myid2]: the rank's first owned band */
                BandCol_DM_Panels(simd_mode, max_tno, nk, &EVec1[spin][(size_t)(kmin - is2[myid2])], (size_t)stride,
                                  NULL, MP, &pre, &pim, &pstride, &panel);
                double *  re1T      = pre ? NULL : BandCol_DM_Panel(simd_mode, max_tno, nk);
                double *  im1T      = pre ? NULL : BandCol_DM_Panel(simd_mode, max_tno, nk);
                size_t    p      = 0;

                for (int GA_AN = 1; GA_AN <= atomnum; ++GA_AN) {
                    const int wanA = WhatSpecies[GA_AN];
                    const int tnoA = Spe_Total_CNO[wanA];
                    const int Anum = MP[GA_AN];

                    for (int i = 0; i < tnoA; ++i) {
                        const size_t     base = (size_t)(Anum + i - 1) * stride - is2[myid2] + kmin;
                        const dcomplex * v    = &EVec1[spin][base];
                        double * restrict r   = ReEVec0_local[i];
                        double * restrict im  = ImEVec0_local[i];
                        for (int k = 0; k < nk; ++k) {
                            r[k]  = v[k].r;
                            im[k] = v[k].i;
                        }
                    }

                    for (int LB_AN = 0; LB_AN <= FNAN[GA_AN]; ++LB_AN) {
                        const int GB_AN = natn[GA_AN][LB_AN];
                        const int Rn    = ncn[GA_AN][LB_AN];
                        const int wanB  = WhatSpecies[GB_AN];
                        const int tnoB  = Spe_Total_CNO[wanB];
                        const int Bnum  = MP[GB_AN];

                        const int    l1  = atv_ijk[Rn][1];
                        const int    l2  = atv_ijk[Rn][2];
                        const int    l3  = atv_ijk[Rn][3];
                        const double kRn = k1 * l1 + k2 * l2 + k3 * l3;
                        const double si  = sin(2.0 * PI * kRn);
                        const double co  = cos(2.0 * PI * kRn);

                        BandCol_DM_Block(tnoA, tnoB, nk, ReEVec0_local, ImEVec0_local, ReEVec1_local, ImEVec1_local,
                                         &EVec1[spin][(size_t)(Bnum - 1) * stride - is2[myid2] + kmin], (size_t)stride,
                                         NULL, TmpEIGEN_local, co, si, CDM1 + p, EDM1 + p, simd_mode, re1T, im1T,
                                         pre ? pre + (size_t)(GB_AN - 1) * panel : NULL,
                                         pim ? pim + (size_t)(GB_AN - 1) * panel : NULL, pstride);
                        p += (size_t)tnoA * (size_t)tnoB;
                    } /* LB_AN */
                } /* GA_AN */
                free(re1T);
                free(im1T);
                free(pre);
                free(pim);
            }

            if (measure_time) {
                dtime(&Etime0);
                time82 += Etime0 - Stime0;
                dtime(&Stime0);
            }
        }

        /* sum of CDM1 and EDM1 by Allreduce in MPI */

#if OPENMX_GPU_HIP
        /* CDM1 and EDM1 are no longer needed in their rank-local form.  Reduce
           directly into them so the large matrix-element buffers are not
           copied through H1 after every SCF. */
        MPI_Allreduce(MPI_IN_PLACE, CDM1, size_H1, MPI_DOUBLE, MPI_SUM,
                      MPI_CommWD1[myworld1]);
        MPI_Allreduce(MPI_IN_PLACE, EDM1, size_H1, MPI_DOUBLE, MPI_SUM,
                      MPI_CommWD1[myworld1]);
#else
        BANDCOL_PROF_T0(prof_t0);

        MPI_Allreduce(CDM1, H1, size_H1, MPI_DOUBLE, MPI_SUM, MPI_CommWD1[myworld1]);
        for (i = 0; i < size_H1; i++)
            CDM1[i] = H1[i];

        MPI_Allreduce(EDM1, H1, size_H1, MPI_DOUBLE, MPI_SUM, MPI_CommWD1[myworld1]);
        for (i = 0; i < size_H1; i++)
            EDM1[i] = H1[i];

        BANDCOL_PROF_ADD(allreduce_dm, prof_t0);
#endif

        if (measure_time) {
            dtime(&Etime0);
            time83 += Etime0 - Stime0;
            dtime(&Stime0);
        }

        /* store DM1 to a proper place in CDM and EDM */

#if !OPENMX_GPU_HIP
        BANDCOL_PROF_T0(prof_t0);
#endif
        p = 0;
        for (GA_AN = 1; GA_AN <= atomnum; GA_AN++) {

            MA_AN = F_G2M[GA_AN];
            wanA  = WhatSpecies[GA_AN];
            tnoA  = Spe_Total_CNO[wanA];
            Anum  = MP[GA_AN];
            ID    = G2ID[GA_AN];

            for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
                GB_AN = natn[GA_AN][LB_AN];
                wanB  = WhatSpecies[GB_AN];
                tnoB  = Spe_Total_CNO[wanB];
                Bnum  = MP[GB_AN];

                if (myid0 == ID) {

                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {

                            CDM[spin][MA_AN][LB_AN][i][j] = CDM1[p];
                            EDM[spin][MA_AN][LB_AN][i][j] = EDM1[p];

                            /* increment of p */
                            p++;
                        }
                    }
                } else {
                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {
                            /* increment of p */
                            p++;
                        }
                    }
                }

            } /* LB_AN */
        } /* GA_AN */

#if !OPENMX_GPU_HIP
        BANDCOL_PROF_ADD(store_dm, prof_t0);
#endif
        if (measure_time) {
            dtime(&Etime0);
            time84 += Etime0 - Stime0;
            dtime(&Stime0);
        }

        /* if necessary, MPI communication of CDM and EDM */

        if (1 < numprocs0 && SpinP_switch == 1) {

            /* set spin */

            if (myworld1 == 0) {
                spin = 1;
            } else {
                spin = 0;
            }

            /* communicate CDM1 and EDM1 */

            for (i = 0; i <= 1; i++) {

                IDS = Comm_World_StartID1[i % 2];
                IDR = Comm_World_StartID1[(i + 1) % 2];

                if (myid0 == IDS) {
                    MPI_Isend(&CDM1[0], size_H1, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &request);
                }

                if (myid0 == IDR) {
                    MPI_Recv(&H1[0], size_H1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Wait(&request, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Isend(&EDM1[0], size_H1, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &request);
                }

                if (myid0 == IDR) {
                    MPI_Recv(&S1[0], size_H1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Wait(&request, &stat);
                }
            }

            MPI_Bcast(&H1[0], size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);
            MPI_Bcast(&S1[0], size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);

            /* put CDM1 and EDM1 into CDM and EDM */

            k = 0;
            for (GA_AN = 1; GA_AN <= atomnum; GA_AN++) {

                MA_AN = F_G2M[GA_AN];
                wanA  = WhatSpecies[GA_AN];
                tnoA  = Spe_Total_CNO[wanA];

                for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {

                    GB_AN = natn[GA_AN][LB_AN];
                    wanB  = WhatSpecies[GB_AN];
                    tnoB  = Spe_Total_CNO[wanB];

                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {

                            if (1 <= MA_AN && MA_AN <= Matomnum) {
                                CDM[spin][MA_AN][LB_AN][i][j] = H1[k];
                                EDM[spin][MA_AN][LB_AN][i][j] = S1[k];
                            }

                            k++;
                        }
                    }
                }
            }
        }

        if (measure_time) {
            dtime(&Etime0);
            time85 += Etime0 - Stime0;
        }

    } /* if (all_knum==1) */

    if (measure_time) {
        dtime(&Etime);
        time8 += Etime - Stime;
        part4 += Etime - Stime;
        if (SCF_iter != 1) {
            state->Band_DFT_Col_owned_part4sum += part4;
        }
    }

    dtime(&EiloopTime);

    if (myid0 == Host_ID && 0 < level_stdout) {
        printf("<Band_DFT>  Eigen, time=%lf\n", EiloopTime - SiloopTime);
#if OPENMX_GPU_HIP
        if (SCF_iter == 1 && BandCol_CacheTraceEnabled(state)) {
            printf("<Band_DFT>  timing scope: Eigen includes occupation/ChemP%s.\n",
                   (all_knum == 1) ? " and density-matrix collectives" : "");
        }
        fflush(stdout);
    }

    /* Debug hook: exit cleanly after a requested SCF eigen phase so profilers
       flush without running the (irrelevant here) force calculation.  The old
       OPENMX_ABORT_AFTER_EIGEN=1 remains an alias for SCF 1. */
    {
        const int abort_after_scf = BandCol_AbortAfterEigenScf();
        if (0 < abort_after_scf && abort_after_scf <= SCF_iter) {
            fflush(stdout);
            fflush(stderr);
            MPI_Barrier(mpi_comm_level1);
            MPI_Finalize();
            exit(0);
        }
#else
        fflush(stdout);
#endif
    }

    dtime(&SiloopTime);

    /****************************************************
     ****************************************************
       diagonalization for calculating density matrix
     ****************************************************
    ****************************************************/

    if (all_knum != 1) {
        /* spin=myworld1 */

        spin = myworld1;

    diagonalize2:

        /* set S1 */

        size_H1 = Get_OneD_HS_Col(1, CntOLP, S1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

        /* set H1 */

        if (SpinP_switch == 0) {
            size_H1 = Get_OneD_HS_Col(1, nh[0], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
        } else if (1 < numprocs0) {
            size_H1 = Get_OneD_HS_Col(1, nh[0], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
            size_H1 = Get_OneD_HS_Col(1, nh[1], CDM1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

            if (myworld1) {
                for (i = 0; i < size_H1; i++) {
                    H1[i] = CDM1[i];
                }
            }
        } else {
            size_H1 = Get_OneD_HS_Col(1, nh[spin], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
        }

        /* initialize CDM1 and EDM1 */

        for (i = 0; i < size_H1; i++) {
            CDM1[i] = 0.0;
            EDM1[i] = 0.0;
        }

        /* initialize CDM, EDM, and iDM */

        for (MA_AN = 1; MA_AN <= Matomnum; MA_AN++) {
            GA_AN = M2G[MA_AN];
            wanA  = WhatSpecies[GA_AN];
            tnoA  = Spe_Total_CNO[wanA];
            Anum  = MP[GA_AN];
            for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
                GB_AN = natn[GA_AN][LB_AN];
                wanB  = WhatSpecies[GB_AN];
                tnoB  = Spe_Total_CNO[wanB];
                Bnum  = MP[GB_AN];

                for (i = 0; i < tnoA; i++) {
                    for (j = 0; j < tnoB; j++) {
                        CDM[spin][MA_AN][LB_AN][i][j] = 0.0;
                        EDM[spin][MA_AN][LB_AN][i][j] = 0.0;

                        iDM[0][0][MA_AN][LB_AN][i][j] = 0.0;
                        iDM[0][1][MA_AN][LB_AN][i][j] = 0.0;
                    }
                }
            }
        }

        /* for kloop */

        if (use_gpusolver_dense) {
#if OPENMX_GPU_HIP
            const int max_concurrent_gpu_turns = BandCol_MaxConcurrentKGpuTurns(n);
#else
            const int max_concurrent_gpu_turns = gpu_turn_limit;
#endif
            const int total_gpu_turns = Num_Comm_World1 * T_knum;

            for (int group_first = 0; group_first < total_gpu_turns; group_first += max_concurrent_gpu_turns) {
                const int group_last =
#if OPENMX_GPU_HIP
                    (group_first + max_concurrent_gpu_turns < total_gpu_turns) ?
                    (group_first + max_concurrent_gpu_turns) : total_gpu_turns;
#else
                    (group_first + max_concurrent_gpu_turns < total_gpu_turns)
                        ? (group_first + max_concurrent_gpu_turns)
                        : total_gpu_turns;
                int group_ran_gpu_turn = 0;
#endif

                MPI_Barrier(mpi_comm_level1);

                for (int gpu_turn = group_first; gpu_turn < group_last; gpu_turn++) {
                    int kloop;
#if OPENMX_GPU_HIP
                    dcomplex *evec_device;
                    int construct_on_device;
#else
                    int       construct_on_device;
                    dcomplex *evec_device=NULL;
                    int evec_stride = n;
#endif
                    double k1;
                    double k2;
                    double k3;

#if OPENMX_GPU_HIP
                    kloop = gpu_k_order[gpu_turn] % T_knum;
                    openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
                    if (!owns_dense_k_rank || gpu_k_order[gpu_turn] / T_knum != spin ||
                        kloop < S_knum || S_knum + num_kloop0 <= kloop) {
                        /* the DM vote of every rank and turn (the owner casts it
                           after its solve, below) */
                        if (!BandCol_DMVote("Band_DFT_Col density matrix (dense)", 0, 0, 0))
                            BandCol_AccumulateDenseTransposedDM_Device(state, n,0,spin,0,0,0,0,NULL,0,MP,order_GA,EIGEN,NULL,
                                CDM1,EDM1,size_H1,1,mpi_comm_level1,1,BandCol_DMHostRecovery());
                        continue;
                    }

                    openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#else
                    kloop=gpu_turn%T_knum;
                    const int dm_owner=owns_dense_k_rank && gpu_turn/T_knum==spin &&
                        S_knum<=kloop && kloop<S_knum+num_kloop0;

                    openmx_mgpu_scope_state mgpu_scope =
                        openmx_mgpu_band_scope_enter(!gpusolver2_flag, T_knum, kloop);
#endif

                    k1 = T_KGrids1[kloop];
                    k2 = T_KGrids2[kloop];
                    k3 = T_KGrids3[kloop];

#if OPENMX_GPU_HIP
                    size_t cache_slot = (size_t)spin * T_knum + kloop;
                    if (k_evec_cache != NULL && k_evec_cache[cache_slot] != NULL) {
                        BandCol_GpuSolver_Init(state);
                        evec_device = BandCol_GpuSolver_EnsureEigenvectorCapacity(state, n, MaxN);
                        if(state->mgpu_host_dense)memcpy(evec_device,k_evec_cache[cache_slot],k_cache_bytes);
                        else wait_hipfunc(hipMemcpy(evec_device,k_evec_cache[cache_slot],k_cache_bytes,hipMemcpyHostToDevice));
                        openmx_core_native_free(state->resources,k_evec_cache[cache_slot]);
                        k_evec_cache[cache_slot] = NULL;
                        memcpy(ko + 1, EIGEN[spin][kloop] + 1, sizeof(double) * (size_t)MaxN);
                        ++k_cache_hits;
                    } else {
                        /* make S and H */

                        Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                            use_setham_packed_cache ? setham_S1 : S1,
                                            use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs, n,
                                            use_gpusolver_dense, owns_global_dense_rank);
                        construct_on_device = BandCol_LastConstructOnDevice(state);

                        /* diagonalize S */

                        if (measure_time)
                            dtime(&Stime);

                        if (BandCol_KOverlapRestore(state, kloop, k1, k2, k3, ko, koS)) {
                            ++k_overlap_hits;
                        } else {
                            BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                            BandCol_KOverlapSave(state, kloop, k1, k2, k3, koS);
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time9 += Etime - Stime;
                        }

                        /* a cache hit restored the overlap eigenvalues too */
                        if (3 <= level_stdout) {
                            printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, kloop, T_KGrids1[kloop],
                                   T_KGrids2[kloop], T_KGrids3[kloop]);
                            for (i1 = 1; i1 <= n; i1++)
                                printf("  Eigenvalues of OLP  %2d  %15.12f\n", i1, ko[i1]);
                        }

                        /****************************************************
                              1/sqrt(ko) * U^t * H * U * 1/sqrt(ko)
                        ****************************************************/

                        if (n != na_rows_max || n != na_cols_max) {
                            BandCol_AbortWithMessage("GPUSOLVER DM path requires full dense matrices in Band_DFT_Col.c.");
                        }

                        if (measure_time)
                            dtime(&Stime);

                        if (state->refine.kdense && state->kref != NULL && state->kref[cache_slot].refined) {
                            /* pass 2 of a k-point refined in pass 1: from its
                               basis, with the step's chemical potential (the
                               density matrix weights stay those of EIGEN, the
                               eigenvalues of pass 1) */
                            evec_device = BandCol_KDenseRefinedPass2(state, n, MaxN, construct_on_device ? NULL : Hs, ko,
                                                                     (int)cache_slot, state->chemical->chemical_potential);
                        } else if (construct_on_device) {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                        } else {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time10 += Etime - Stime;
                        }

                    }

                    if (3 <= level_stdout && 0 <= kloop) {
                        printf("  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n", kloop, T_KGrids1[kloop], T_KGrids2[kloop],
                               T_KGrids3[kloop]);
                        for (i1 = 1; i1 <= n; i1++) {
                            printf("  Eigenvalues of Kohn-Sham(DM) spin=%2d i1=%2d %15.12f\n", spin, i1, ko[i1]);
                        }
                    }

                    /****************************************************
                                   calculate DM and EDM
                    ****************************************************/

                    if (measure_time)
                        dtime(&Stime);

                    /* weight of k-point */

                    double kw = (double)T_k_op[kloop];

                    int po   = 0;
                    int kmax = MaxN;

                    BandCol_DMWorkspace_Ensure(state, max_tno, MaxN);
                    double *occ_weight = state->dm_workspace.OccWeight;

                    if (measure_time)
                        dtime(&Stime1);

                    for (int k = 1; k <= MaxN; k++) {

                        double eig = EIGEN[spin][kloop][k];
                        double x;

                        if (xanes_calc == 1)
                            x = (eig - state->chemical->xanes[spin]) * Beta;
                        else
                            x = (eig - state->chemical->chemical_potential) * Beta;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        double FermiF = FermiFunc(x, spin, k, &k, &x);

                        occ_weight[k - 1] = sqrt(kw * FermiF);

                        /* find kmax */

                        if (FermiF < FermiEps && po == 0) {
                            kmax = k;
                            po   = 1;
                        }
                    }

                    if (measure_time) {
                        dtime(&Etime1);
                        time11A += Etime1 - Stime1;
                        dtime(&Stime1);
                    }

                    BandCol_DenseCollectExactExchange(state, n, MaxN, spin, k1,k2,k3, sum_weights,
                        evec_device, BandCol_GpuSolver_EigenvectorStride(state), state->mgpu_host_dense, occ_weight);
                    {
                        /* the owner's DM vote (entries, weights and, in the MAGMA
                           host mode, the panel), then the direct device attempts,
                           and the host SIMD DM when either declines */
                        const int dense_dm_host = BandCol_DMVote("Band_DFT_Col density matrix (dense)", size_H1, MaxN,
                            state->mgpu_host_dense ? (size_t)n * (size_t)MaxN * sizeof(dcomplex) : 0);
                        int dm_done = 0;
                        if (!dense_dm_host) {
                            dm_done = BandCol_AccumulateDenseTransposedDM_Device(state, n, MaxN, spin, kloop, k1, k2, k3, evec_device,
                                                                   BandCol_GpuSolver_EigenvectorStride(state),
                                                                   MP, use_setham_packed_cache ? setham_order_GA : order_GA,
                                                                   EIGEN, occ_weight, CDM1, EDM1, size_H1, 1,mpi_comm_level1,state->mgpu_host_dense,
                                                                   BandCol_DMHostRecovery()) == 0;
                            if (!dm_done && !BandCol_DMHostRecovery()) {
                                BandCol_AbortWithMessage("Band_DFT_Col HIP density matrix generation failed.");
                            }
                        }
                        if (!dm_done)
                            BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3, evec_device,
                                                BandCol_GpuSolver_EigenvectorStride(state), state->mgpu_host_dense,
                                                MP, EIGEN, occ_weight, CDM1, EDM1);
                    }
                    BandCol_GpuSolver_ReleaseDeviceMemory(state);
                    if (state->refine.kdense) {
                        /* the basis waits in the host slot for the next step */
                        BandCol_RefineDropBasis(state);
                        openmx_gemmul8TrimWorkspaces();
                    }
#else
                    if(dm_owner){
                    size_t cache_slot = (size_t)spin * T_knum + kloop;
                    if (k_evec_cache != NULL && k_evec_cache[cache_slot] != NULL) {
                        /* Reuse the existing dense scratch allocation, so
                           cache hits do not increase the device budget. */
                        if (state->mgpu_host_dense) {
                            BandCol_HostEnsure(state, n);
                            evec_device=state->host_tmp;
                            memcpy(evec_device,k_evec_cache[cache_slot],k_cache_bytes);
                        } else {
                            BandCol_GpuSolver_EnsureMatrixCapacity(state, n);
                            evec_device = state->gpusolver_ctx.d_tmp;
                            wait_cudafunc(cudaMemcpy(evec_device,k_evec_cache[cache_slot],k_cache_bytes,cudaMemcpyHostToDevice));
                        }
                        openmx_core_native_free(state->resources,k_evec_cache[cache_slot]);
                        k_evec_cache[cache_slot] = NULL;
                        evec_stride = MaxN;
                        memcpy(ko + 1, EIGEN[spin][kloop] + 1, sizeof(double) * (size_t)MaxN);
                        ++k_cache_hits;
                    } else {
                        /* make S and H */

                        Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                            use_setham_packed_cache ? setham_S1 : S1,
                                            use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Ss, Hs, n,
                                            use_gpusolver_dense, owns_global_dense_rank);
                        construct_on_device = BandCol_LastConstructOnDevice(state);

                        /* the exchange matrix of a hybrid functional at this k point */
                        BandCol_DenseAddExactExchange(state, spin, k1, k2, k3, n);

                        /* diagonalize S */

                        if (measure_time)
                            dtime(&Stime);

                        if (BandCol_KOverlapRestore(state, kloop, k1, k2, k3, ko, koS)) {
                            ++k_overlap_hits;
                        } else {
                            BandCol_GpuSolver_PrepareTransformedS(state, 1, n, construct_on_device ? NULL : Ss, ko, koS);
                            BandCol_KOverlapSave(state, kloop, k1, k2, k3, koS);
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time9 += Etime - Stime;
                        }

                        if (3 <= level_stdout) {
                            printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, kloop,
                                   T_KGrids1[kloop], T_KGrids2[kloop], T_KGrids3[kloop]);
                            for (i1 = 1; i1 <= n; i1++) {
                                printf("  Eigenvalues of OLP  %2d  %15.12f\n", i1, ko[i1]);
                            }
                        }

                        /****************************************************
                              1/sqrt(ko) * U^t * H * U * 1/sqrt(ko)
                        ****************************************************/

                        if (n != na_rows_max || n != na_cols_max) {
                            BandCol_AbortWithMessage("GPUSOLVER DM path requires full dense matrices in Band_DFT_Col.c.");
                        }

                        if (measure_time)
                            dtime(&Stime);

                        if (state->kref != NULL && state->kref[cache_slot].refined) {
                            evec_device = BandCol_KDenseRefinedPass2(state, n, MaxN, construct_on_device ? NULL : Hs, ko,
                                                                     (int)cache_slot, state->chemical->chemical_potential);
                        } else if (construct_on_device) {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceInput(state, n, MaxN, ko);
                        } else {
                            evec_device = BandCol_GpuSolver_SolveHamiltonianDeviceOnly(state, n, MaxN, Hs, ko);
                        }

                        if (measure_time) {
                            dtime(&Etime);
                            time10 += Etime - Stime;
                        }

                    }

                    if (3 <= level_stdout && 0 <= kloop) {
                        printf("  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n", kloop, T_KGrids1[kloop],
                               T_KGrids2[kloop], T_KGrids3[kloop]);
                        for (i1 = 1; i1 <= n; i1++) {
                            printf("  Eigenvalues of Kohn-Sham(DM) spin=%2d i1=%2d %15.12f\n", spin, i1, ko[i1]);
                        }
                    }

                    /****************************************************
                                   calculate DM and EDM
                    ****************************************************/

                    if (measure_time)
                        dtime(&Stime);

                    /* weight of k-point */

                    double kw = (double)T_k_op[kloop];

                    int po   = 0;
                    int kmax = MaxN;

                    BandCol_DMWorkspace_Ensure(state, max_tno, MaxN);
                    double *occ_weight = state->dm_workspace.OccWeight;

                    if (measure_time)
                        dtime(&Stime1);

                    for (int k = 1; k <= MaxN; k++) {

                        double eig = EIGEN[spin][kloop][k];
                        double x;

                        if (xanes_calc == 1)
                            x = (eig - state->chemical->xanes[spin]) * Beta;
                        else
                            x = (eig - state->chemical->chemical_potential) * Beta;

                        if (x <= -x_cut)
                            x = -x_cut;
                        if (x_cut <= x)
                            x = x_cut;
                        double FermiF = FermiFunc(x, spin, k, &k, &x);

                        occ_weight[k - 1] = sqrt(kw * FermiF);

                        /* find kmax */

                        if (FermiF < FermiEps && po == 0) {
                            kmax = k;
                            po   = 1;
                        }
                    }

                    if (measure_time) {
                        dtime(&Etime1);
                        time11A += Etime1 - Stime1;
                        dtime(&Stime1);
                    }

                    /* a hybrid functional collects the density matrix of this
                       k point from the same vectors and weights */
                    BandCol_DenseCollectExactExchange(state, n, MaxN, spin, k1, k2, k3, sum_weights, evec_device,
                                                      evec_stride, state->mgpu_host_dense, occ_weight);

                    }
                    {
                        /* the DM vote of every rank and turn, after the solve:
                           the owner's entries and weights, plus the host panel in
                           the MAGMA host mode; then the direct device attempt, and
                           the host SIMD DM on the owner when either declines */
                        const int dense_dm_host = BandCol_DMVote("Band_DFT_Col density matrix (dense)",
                            dm_owner ? size_H1 : 0, dm_owner ? MaxN : 0,
                            state->mgpu_host_dense ? (size_t)n * (size_t)MaxN * sizeof(dcomplex) : 0);
                        int dm_done = 0;
                        if (!dense_dm_host)
                            dm_done = BandCol_AccumulateDenseTransposedDM_OpenACC(state, n, dm_owner?MaxN:0, spin, kloop, k1, k2, k3, evec_device, evec_stride,
                                                                MP, use_setham_packed_cache ? setham_order_GA : order_GA,
                                                                EIGEN, state->dm_workspace.OccWeight, CDM1, EDM1, size_H1, 1,mpi_comm_level1,state->mgpu_host_dense,
                                                                BandCol_DMHostRecovery());
                        if (dm_owner && !dm_done)
                            BandCol_DenseDMHost(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3, evec_device, evec_stride,
                                                state->mgpu_host_dense, MP, EIGEN, CDM1, EDM1);
                    }
                    if(dm_owner)group_ran_gpu_turn = 1;
#endif /* OPENMX_GPU_HIP */

                    if (measure_time) {
                        dtime(&Etime1);
                        time11B += Etime1 - Stime1;

                        dtime(&Etime);
                        time11 += Etime - Stime;
                    }

#if OPENMX_GPU_HIP
                } /* gpu_turn */
            } /* group_first */

        } else {
            int collective_dm=BandCol_UseGpuFallbackDM(n),dm_kloops=num_kloop0;
            MPI_Allreduce(MPI_IN_PLACE,&collective_dm,1,MPI_INT,MPI_MAX,mpi_comm_level1);
            /* the vote of every rank before its k points (collective_dm is
               Allreduce'd); the device DM then needs no collective, a declined
               attempt accumulates that k point on the host SIMD path */
            if(collective_dm && BandCol_DMOnHost(n,MaxN,size_H1))collective_dm=0;
            if(collective_dm)MPI_Allreduce(MPI_IN_PLACE,&dm_kloops,1,MPI_INT,MPI_MAX,mpi_comm_level1);
            for (kloop0 = 0; kloop0 < dm_kloops; kloop0++) {
                if(kloop0>=num_kloop0){ BandCol_AccumulateDenseTransposedDM_Device(state, n,0,spin,0,0,0,0,NULL,0,MP,order_GA,EIGEN,NULL,
                            CDM1,EDM1,size_H1,1,mpi_comm_level1,1,BandCol_DMHostRecovery()); continue; }
                kloop = kloop0 + S_knum;

                openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#else
                    openmx_mgpu_band_scope_leave(mgpu_scope);
                } /* gpu_turn */

                /* Release once per concurrency group (see the first
                   diagonalization loop for the memory-budget argument). */
                if (group_ran_gpu_turn) {
                    if (BandCol_GemmWorkspaceTurnRelease()) {
                        openmx_gemmul8ReleaseWorkspaces();
                    }
                    BandCol_GpuSolver_ReleaseDeviceMemory(state);
                    BandCol_RefineDropBasis(state);
                }
            } /* group_first */
            /* the k-dense refined solves of this step decide the stage for all ranks */
            if (state->refine.kdense) BandCol_RefineEndStep(state);

        } else {
            /* the vote of every rank before its k points; the device DM then
               needs no collective (a declined attempt accumulates that k point
               on the host SIMD path), so the empty turns of the k-point groups
               with fewer points are kept only as no-ops */
            const int collective_dm=BandCol_UseGpuFallbackDM(n) && !BandCol_DMOnHost(n,MaxN,size_H1);
            int dm_kloops=num_kloop0;
            if(collective_dm)MPI_Allreduce(MPI_IN_PLACE,&dm_kloops,1,MPI_INT,MPI_MAX,mpi_comm_level1);
            for (kloop0 = 0; kloop0 < dm_kloops; kloop0++) {

                /* K-point groups can own unequal numbers of points. */
                if(kloop0>=num_kloop0){
                    BandCol_AccumulateDenseTransposedDM_OpenACC(state, n,0,spin,0,0,0,0,NULL,0,
                        MP,order_GA,EIGEN,NULL,CDM1,EDM1,size_H1,1,mpi_comm_level1,1,BandCol_DMHostRecovery());
                    continue;
                }

                kloop = kloop0 + S_knum;
#endif /* OPENMX_GPU_HIP */

                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];

                /* make S and H */

                Construct_Band_CsHs(state, spin, SCF_iter, all_knum, use_setham_packed_cache ? setham_order_GA : order_GA, MP,
                                    use_setham_packed_cache ? setham_S1 : S1,
                                    use_setham_packed_cache ? setham_H1 : H1, k1, k2, k3, Cs, Hs, n,
                                    use_gpusolver_dense, owns_global_dense_rank);
#if !OPENMX_GPU_HIP
                /* the exchange matrix of a hybrid functional at this k point */
                Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin, k1, k2, k3, n, Hs, na_rows, na_cols,
                                           nblk, np_rows, np_cols, my_prow, my_pcol);

                // #pragma acc update device(Hs[0 : na_rows * na_cols], Cs[0 : na_rows * na_cols])
#endif

                /* diagonalize S */

                if (measure_time)
                    dtime(&Stime);

                if (scf_eigen_lib_flag == 1) {
                    F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)
                    (&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);
                } else if (scf_eigen_lib_flag == 2 || scf_eigen_lib_flag == GPUSOLVER) {

#ifndef kcomp
                    int mpiworld;
                    mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
                    F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
                    (&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &na_cols, &mpi_comm_rows_int,
                     &mpi_comm_cols_int, &mpiworld);
#endif
                }

                if (measure_time) {
                    dtime(&Etime);
                    time9 += Etime - Stime;
                }

                if (3 <= level_stdout) {
                    printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n", myid0, kloop, T_KGrids1[kloop],
                           T_KGrids2[kloop], T_KGrids3[kloop]);
                    for (i1 = 1; i1 <= n; i1++) {
                        printf("  Eigenvalues of OLP  %2d  %15.12f\n", i1, ko[i1]);
                    }
                }

                /* minus eigenvalues to 1.0e-14 */

#if !OPENMX_GPU_HIP
                // #pragma acc kernels
                // #pragma acc loop independent
#endif
                for (l = 1; l <= n; l++) {
                    if (ko[l] < 0.0) {
                        ko[l] = 1.0e-10;
                    }
                }

                /* calculate S*1/sqrt(ko) */

#if !OPENMX_GPU_HIP
                // #pragma acc kernels
                // #pragma acc loop independent
#endif
                for (l = 1; l <= n; l++) {
                    ko[l] = 1.0 / sqrt(ko[l]);
                }

                /* S * 1.0/sqrt(ko[l])  */

#if !OPENMX_GPU_HIP
                // #pragma acc kernels
                // #pragma acc loop independent
#endif
                for (j = 0; j < na_cols; j++) {
                    const int jg = np_cols * nblk * (j / nblk) + (j % nblk) + ((np_cols + my_pcol) % np_cols) * nblk + 1;
                    const double scale = ko[jg];
                    dcomplex * restrict col = &Ss[j * na_rows];

                    for (i = 0; i < na_rows; i++) {
                        col[i].r *= scale;
                        col[i].i *= scale;
                    }
                }

                /****************************************************
                      1/sqrt(ko) * U^t * H * U * 1/sqrt(ko)
                ****************************************************/

                /* pzgemm */

                /* H * U * 1/sqrt(ko) */

#if OPENMX_GPU_HIP
                // hipblasmp_zgemm(HIPBLAS_OP_N, HIPBLAS_OP_N, Hs, Ss, Cs, &opts, &opts2);
#else
                // cublasmp_zgemm(CUBLAS_OP_N, CUBLAS_OP_N, Hs, Ss, Cs, &opts, &opts2);
#endif

                BandCol_ZeroComplex(Cs, (size_t)na_rows_max * (size_t)na_cols_max);

                Cblacs_barrier(ictxt2, "A");
                F77_NAME(pzgemm, PZGEMM)
                ("N", "N", &n, &n, &n, &alpha, Hs, &ONE, &ONE, descH, Ss, &ONE, &ONE, descS, &beta, Cs, &ONE, &ONE,
                 descC);

                /* 1/sqrt(ko) * U^+ H * U * 1/sqrt(ko) */

#if OPENMX_GPU_HIP
                // hipblasmp_zgemm(HIPBLAS_OP_C, HIPBLAS_OP_N, Ss, Cs, Hs, &opts, &opts2);
#else
                // cublasmp_zgemm(CUBLAS_OP_C, CUBLAS_OP_N, Ss, Cs, Hs, &opts, &opts2);
#endif

                BandCol_ZeroComplex(Hs, (size_t)na_rows * (size_t)na_cols);

                Cblacs_barrier(ictxt2, "C");
                F77_NAME(pzgemm, PZGEMM)
                ("C", "N", &n, &n, &n, &alpha, Ss, &ONE, &ONE, descS, Cs, &ONE, &ONE, descC, &beta, Hs, &ONE, &ONE,
                 descH);

                /* diagonalize H' */

                if (measure_time)
                    dtime(&Stime);

                if (scf_eigen_lib_flag == 1) {
                    F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)
                    (&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);
                } else if (scf_eigen_lib_flag == 2 || scf_eigen_lib_flag == GPUSOLVER) {

#ifndef kcomp
                    int mpiworld;
                    mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
                    F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
                    (&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &na_cols, &mpi_comm_rows_int,
                     &mpi_comm_cols_int, &mpiworld);
#endif
                }

                if (measure_time) {
                    dtime(&Etime);
                    time10 += Etime - Stime;
                }

                if (3 <= level_stdout && 0 <= kloop) {
                    printf("  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n", kloop, T_KGrids1[kloop], T_KGrids2[kloop],
                           T_KGrids3[kloop]);
                    for (i1 = 1; i1 <= n; i1++) {
                        printf("  Eigenvalues of Kohn-Sham(DM) spin=%2d i1=%2d %15.12f\n", spin, i1, ko[i1]);
                    }
                }

                /****************************************************
                  transformation to the original eigenvectors.
                   NOTE JRCAT-244p and JAIST-2122p
                ****************************************************/

#if OPENMX_GPU_HIP
                // hipblasmp_zgemm(HIPBLAS_OP_T, HIPBLAS_OP_T, Cs, Ss, Hs, &opts, &opts2);
#else
                // cublasmp_zgemm(CUBLAS_OP_T, CUBLAS_OP_T, Cs, Ss, Hs, &opts, &opts2);
#endif

                BandCol_ZeroComplex(Hs, (size_t)na_rows * (size_t)na_cols);
                F77_NAME(pzgemm, PZGEMM)
                ("T", "T", &MaxN, &n, &n, &alpha, Cs, &ONE, &ONE, descS, Ss, &ONE, &ONE, descC, &beta, Hs, &ONE,
                 &ONE, descH);
                Cblacs_barrier(ictxt2, "A");
                if (na_rows < MaxN || na_cols < n) {
                    BandCol_AbortWithMessage("CPU all_knum!=1 DM path requires local dense eigenvectors in Band_DFT_Col.c.");
                }

                /****************************************************
                               calculate DM and EDM
                ****************************************************/

                if (measure_time)
                    dtime(&Stime);

                /* weight of k-point */

                kw = (double)T_k_op[kloop];

                po   = 0;
                kmax = MaxN;

                BandCol_DMWorkspace_Ensure(state, max_tno, MaxN);
                double *occ_weight = state->dm_workspace.OccWeight;

                if (measure_time)
                    dtime(&Stime1);

                for (k = 1; k <= MaxN; k++) {

                    eig = EIGEN[spin][kloop][k];

                    if (xanes_calc == 1)
                        x = (eig - state->chemical->xanes[spin]) * Beta;
                    else
                        x = (eig - state->chemical->chemical_potential) * Beta;

                    if (x <= -x_cut)
                        x = -x_cut;
                    if (x_cut <= x)
                        x = x_cut;
                    FermiF = FermiFunc(x, spin, k, &k, &x);

                    occ_weight[k - 1] = sqrt(kw * FermiF);

                    /* find kmax */

                    if (FermiF < FermiEps && po == 0) {
                        kmax = k;
                        po   = 1;
                    }
                }

                if (measure_time) {
                    dtime(&Etime1);
                    time11A += Etime1 - Stime1;
                    dtime(&Stime1);
                }

#if OPENMX_GPU_HIP
                Exact_Exchange_Collect_K(state->exact_exchange, spin, k1,k2,k3, sum_weights,
                                         n, MaxN, na_rows, Hs, occ_weight);
                {
                    int gpu_dm_done = 0;

                    if(collective_dm){
                        int active=BandCol_UseGpuFallbackDM(n);
                        gpu_dm_done=BandCol_AccumulateDenseTransposedDM_Device(state, n,active?MaxN:0,spin,kloop,k1,k2,k3,Hs,
                            na_rows,MP,order_GA,EIGEN,occ_weight,CDM1,EDM1,size_H1,1,mpi_comm_level1,1,
                            BandCol_DMHostRecovery())==0 && active;
#else
                /* a hybrid functional collects the density matrix of this k
                   point from the same vectors and weights */
                if (state->exact_exchange != NULL) {
                    Exact_Exchange_Collect_K(state->exact_exchange, spin, k1, k2, k3, sum_weights, n, MaxN, na_rows,
                                             Hs, occ_weight);
                }

                {
                    int gpu_dm_done = 0;

                    if(collective_dm){
                        openmx_mgpu_scope_state dm_scope=openmx_mgpu_band_scope_enter(!gpusolver2_flag,T_knum,kloop);
                        gpu_dm_done=BandCol_AccumulateDenseTransposedDM_OpenACC(state, n,MaxN,spin,kloop,k1,k2,k3,Hs,na_rows,
                            MP,order_GA,EIGEN,occ_weight,CDM1,EDM1,size_H1,1,mpi_comm_level1,1,BandCol_DMHostRecovery());
                        openmx_mgpu_band_scope_leave(dm_scope);
#endif /* OPENMX_GPU_HIP */
                    }
                    if (!gpu_dm_done) {
                        BandCol_AccumulateDenseTransposedDM(state, n, MaxN, max_tno, spin, kloop, k1, k2, k3, Hs, na_rows,
                                                            MP, EIGEN, occ_weight, CDM1, EDM1);
                    }
                }

                if (measure_time) {
                    dtime(&Etime1);
                    time11B += Etime1 - Stime1;

                    dtime(&Etime);
                    time11 += Etime - Stime;
                }
            } /* kloop0 */
        }

        /*******************************************************
             sum of CDM1 and EDM1 by Allreduce in MPI
        *******************************************************/

        if (measure_time)
            dtime(&Stime);

        MPI_Allreduce(&CDM1[0], &H1[0], size_H1, MPI_DOUBLE, MPI_SUM, MPI_CommWD1[myworld1]);
        MPI_Allreduce(&EDM1[0], &S1[0], size_H1, MPI_DOUBLE, MPI_SUM, MPI_CommWD1[myworld1]);

        /* CDM and EDM */

        k = 0;
        for (GA_AN = 1; GA_AN <= atomnum; GA_AN++) {

            MA_AN = F_G2M[GA_AN];
            wanA  = WhatSpecies[GA_AN];
            tnoA  = Spe_Total_CNO[wanA];
            ID    = G2ID[GA_AN];

            for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {

                GB_AN = natn[GA_AN][LB_AN];
                wanB  = WhatSpecies[GB_AN];
                tnoB  = Spe_Total_CNO[wanB];

                if (myid0 == ID) {

                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {
                            CDM[spin][MA_AN][LB_AN][i][j] = H1[k];
                            EDM[spin][MA_AN][LB_AN][i][j] = S1[k];
                            k++;
                        }
                    }
                }

                else {
                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {
                            k++;
                        }
                    }
                }
            }
        }

        if (measure_time) {
            dtime(&Etime);
            time12 += Etime - Stime;
        }

        if (SpinP_switch == 1 && numprocs0 == 1 && spin == 0) {
            spin++;
            goto diagonalize2;
        }

        /* if necessary, MPI communication of CDM and EDM */

        if (1 < numprocs0 && SpinP_switch == 1) {

            /* set spin */

            if (myworld1 == 0) {
                spin = 1;
            } else {
                spin = 0;
            }

            /* communicate CDM1 and EDM1 */

            for (i = 0; i <= 1; i++) {

                IDS = Comm_World_StartID1[i % 2];
                IDR = Comm_World_StartID1[(i + 1) % 2];

                if (myid0 == IDS) {
                    MPI_Isend(&H1[0], size_H1, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &request);
                }

                if (myid0 == IDR) {
                    MPI_Recv(&CDM1[0], size_H1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Wait(&request, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Isend(&S1[0], size_H1, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &request);
                }

                if (myid0 == IDR) {
                    MPI_Recv(&EDM1[0], size_H1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &stat);
                }

                if (myid0 == IDS) {
                    MPI_Wait(&request, &stat);
                }
            }

            MPI_Bcast(&CDM1[0], size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);
            MPI_Bcast(&EDM1[0], size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);

            /* put CDM1 and EDM1 into CDM and EDM */

            k = 0;
            for (GA_AN = 1; GA_AN <= atomnum; GA_AN++) {

                MA_AN = F_G2M[GA_AN];
                wanA  = WhatSpecies[GA_AN];
                tnoA  = Spe_Total_CNO[wanA];

                for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {

                    GB_AN = natn[GA_AN][LB_AN];
                    wanB  = WhatSpecies[GB_AN];
                    tnoB  = Spe_Total_CNO[wanB];

                    for (i = 0; i < tnoA; i++) {
                        for (j = 0; j < tnoB; j++) {

                            if (1 <= MA_AN && MA_AN <= Matomnum) {
                                CDM[spin][MA_AN][LB_AN][i][j] = CDM1[k];
                                EDM[spin][MA_AN][LB_AN][i][j] = EDM1[k];
                            }

                            k++;
                        }
                    }
                }
            }
        }

#if OPENMX_GPU_HIP
        /* every rank: the k-dense refined solves of this step decide the
           stage (spin of a single rank is excluded, so this runs once) */
        if (state->refine.kdense) {
            BandCol_RefineEndStep(state);
        }
#endif
    } /* if (all_knum!=1) */

    /****************************************************
             normalization of CDM, EDM, and iDM
    ****************************************************/

    dtime(&EiloopTime);

    if (myid0 == Host_ID && 0 < level_stdout) {
        printf("<Band_DFT>  DM, time=%lf\n", EiloopTime - SiloopTime);
        fflush(stdout);
    }

    dum = 1.0 / sum_weights;

    for (spin = 0; spin <= SpinP_switch; spin++) {
        for (MA_AN = 1; MA_AN <= Matomnum; MA_AN++) {
            GA_AN = M2G[MA_AN];
            wanA  = WhatSpecies[GA_AN];
            tnoA  = Spe_Total_CNO[wanA];
            Anum  = MP[GA_AN];
            for (LB_AN = 0; LB_AN <= FNAN[GA_AN]; LB_AN++) {
                GB_AN = natn[GA_AN][LB_AN];
                wanB  = WhatSpecies[GB_AN];
                tnoB  = Spe_Total_CNO[wanB];
                Bnum  = MP[GB_AN];

                for (i = 0; i < tnoA; i++) {
                    for (j = 0; j < tnoB; j++) {
                        CDM[spin][MA_AN][LB_AN][i][j]    = CDM[spin][MA_AN][LB_AN][i][j] * dum;
                        EDM[spin][MA_AN][LB_AN][i][j]    = EDM[spin][MA_AN][LB_AN][i][j] * dum;
                        iDM[0][spin][MA_AN][LB_AN][i][j] = iDM[0][spin][MA_AN][LB_AN][i][j] * dum;
                    }
                }
            }
        }
    }

    /****************************************************
                         bond-energies
    ****************************************************/

    My_Eele1[0] = 0.0;
    My_Eele1[1] = 0.0;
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
                    for (spin = 0; spin <= SpinP_switch; spin++) {
                        My_Eele1[spin] += CDM[spin][MA_AN][j][k][l] * nh[spin][MA_AN][j][k][l];
                    }
                }
            }
        }
    }

    /* MPI, My_Eele1 */
    MPI_Barrier(mpi_comm_level1);
    for (spin = 0; spin <= SpinP_switch; spin++) {
        MPI_Allreduce(&My_Eele1[spin], &Eele1[spin], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
    }

    if (SpinP_switch == 0) {
        Eele1[1] = Eele1[0];
    }

    if (3 <= level_stdout && myid0 == Host_ID) {
        printf("Eele00=%15.12f Eele01=%15.12f\n", Eele0[0], Eele0[1]);
        printf("Eele10=%15.12f Eele11=%15.12f\n", Eele1[0], Eele1[1]);
    }

    /****************************************************
                          output
    ****************************************************/

    if (myid0 == Host_ID) {

        strcpy(file_EV, ".EV");
        fnjoint(filepath, filename, file_EV);

        if ((fp_EV = fopen(file_EV, "w")) != NULL) {

            setvbuf(fp_EV, buf, _IOFBF, fp_bsize);

            fprintf(fp_EV, "\n");
            fprintf(fp_EV, "***********************************************************\n");
            fprintf(fp_EV, "***********************************************************\n");
            fprintf(fp_EV, "           Eigenvalues (Hartree) of SCF KS-eq.           \n");
            fprintf(fp_EV, "***********************************************************\n");
            fprintf(fp_EV, "***********************************************************\n\n");
            fprintf(fp_EV, "   Chemical Potential (Hartree) = %18.14f\n", state->chemical->chemical_potential);
            fprintf(fp_EV, "   Number of States             = %18.14f\n", Num_State);
            fprintf(fp_EV, "   Eigenvalues\n");
            fprintf(fp_EV, "              Up-spin           Down-spin\n");

            for (kloop = 0; kloop < T_knum; kloop++) {

#if OPENMX_GPU_HIP
                openmx_mgpu_band_scope_select(&input_scope,scf_eigen_lib_flag==GPUSOLVER && !gpusolver2_flag,T_knum,kloop);
#endif
                k1 = T_KGrids1[kloop];
                k2 = T_KGrids2[kloop];
                k3 = T_KGrids3[kloop];

                if (0 < T_k_op[kloop]) {

                    fprintf(fp_EV, "\n");
                    fprintf(fp_EV, "   kloop=%i\n", kloop);
                    fprintf(fp_EV, "   k1=%10.5f k2=%10.5f k3=%10.5f\n\n", k1, k2, k3);
                    for (l = 1; l <= MaxN; l++) {
                        if (SpinP_switch == 0) {
                            fprintf(fp_EV, "%5d  %18.14f %18.14f\n", l, EIGEN[0][kloop][l], EIGEN[0][kloop][l]);
                        } else if (SpinP_switch == 1) {
                            fprintf(fp_EV, "%5d  %18.14f %18.14f\n", l, EIGEN[0][kloop][l], EIGEN[1][kloop][l]);
                        }
                    }
                }
            }
            fclose(fp_EV);
        } else {
            printf("Failure of saving the EV file.\n");
        }
    }

#if OPENMX_GPU_HIP
    // Destroy hipblasmp & hipsolverMp
    // if (all_knum == 1) {
    //     destroy_gpusolvermp(&opts4);
    //     destroy_hipblasmp(&opts2);
#else
    // Destroy cublasmp & cusolverMp
    // if (all_knum == 1) {
    //     destroy_gpusolvermp(&opts4);
    //     destroy_cublasmp(&opts2);
#endif
    // }

    /****************************************************
                         free arrays
    ****************************************************/

    if (all_knum == 1) {

        ;

        ;

        ;
    }

#if OPENMX_GPU_HIP
    ;
#endif
    if (k_evec_cache != NULL) {
        for (size_t point = 0; point < (size_t)Num_Comm_World1 * T_knum; ++point)
            openmx_core_native_free(state->resources,k_evec_cache[point]);
        openmx_core_native_free(state->resources,k_evec_cache);
    }
#if OPENMX_GPU_HIP
    if (use_gpusolver_dense && all_knum != 1 && BandCol_CacheTraceEnabled(state))
        printf("BAND_COL_CACHE rank=%d SCF=%d evec_hits=%d overlap_hits=%d evec=%.1f MiB overlap=%.1f MiB\n",
               myid0, SCF_iter, k_cache_hits, k_overlap_hits,
               k_cache_used / 1048576.0, state->k_overlap_used / 1048576.0);
#else
    if (use_gpusolver_dense && all_knum != 1 && BandCol_CacheTraceEnabled()) {
        printf("BAND_COL_CACHE rank=%d SCF=%d evec_hits=%d overlap_hits=%d evec=%.1f MiB overlap=%.1f MiB\n",
               myid0, SCF_iter, k_cache_hits, k_overlap_hits,
               k_cache_used / 1048576.0, state->k_overlap_used / 1048576.0);
        fflush(stdout);
    }
#endif

    /* for PrintMemory and allocation */
    state->Band_DFT_Col_owned_firsttime = 0;

    /* for elapsed time */

    if (measure_time) {
        printf("myid0=%2d time1 =%9.4f\n", myid0, time1);
        fflush(stdout);
        printf("myid0=%2d time2 =%9.4f\n", myid0, time2);
        fflush(stdout);
        printf("myid0=%2d time3 =%9.4f\n", myid0, time3);
        fflush(stdout);
        printf("myid0=%2d time4 =%9.4f\n", myid0, time4);
        fflush(stdout);
        printf("myid0=%2d time5 =%9.4f\n", myid0, time5);
        fflush(stdout);
        printf("myid0=%2d time6 =%9.4f\n", myid0, time6);
        fflush(stdout);
        printf("myid0=%2d time7 =%9.4f\n", myid0, time7);
        fflush(stdout);
        printf("myid0=%2d time8 =%9.4f\n", myid0, time8);
        fflush(stdout);
        printf("myid0=%2d time81=%9.4f\n", myid0, time81);
        fflush(stdout);
        printf("myid0=%2d time82=%9.4f\n", myid0, time82);
        fflush(stdout);
        printf("myid0=%2d time83=%9.4f\n", myid0, time83);
        fflush(stdout);
        printf("myid0=%2d time84=%9.4f\n", myid0, time84);
        fflush(stdout);
        printf("myid0=%2d time85=%9.4f\n", myid0, time85);
        fflush(stdout);
        printf("myid0=%2d time9 =%9.4f\n", myid0, time9);
        fflush(stdout);
        printf("myid0=%2d time10=%9.4f\n", myid0, time10);
        fflush(stdout);
        printf("myid0=%2d time11=%9.4f\n", myid0, time11);
        fflush(stdout);
        printf("myid0=%2d time11A=%9.4f\n", myid0, time11A);
        fflush(stdout);
        printf("myid0=%2d time11B=%9.4f\n", myid0, time11B);
        fflush(stdout);
        printf("myid0=%2d time12=%9.4f\n", myid0, time12);
        fflush(stdout);
    }

    // double part1avescf1   = get_max_value(part1);
    // double part21avescf1  = get_max_value(part2_1);
    // double part22avescf1  = get_max_value(part2_2);
    // double part23avescf1  = get_max_value(part2_3);
    // double part24avescf1  = get_max_value(part2_4);
    // double part25avescf1  = get_max_value(part2_5);
    // double part3avescf1   = get_max_value(part3);
    // double part4avescf1   = get_max_value(part4);
    // double partmulavescf1 = get_max_value(partmul);

    // double part1sumscftotalm1   = get_max_value(part1sum);
    // double part21sumscftotalm1  = get_max_value(part2_1sum);
    // double part22sumscftotalm1  = get_max_value(part2_2sum);
    // double part23sumscftotalm1  = get_max_value(part2_3sum);
    // double part24sumscftotalm1  = get_max_value(part2_4sum);
    // double part25sumscftotalm1  = get_max_value(part2_5sum);
    // double part3sumscftotalm1   = get_max_value(part3sum);
    // double part4sumscftotalm1   = get_max_value(part4sum);
    // double partmulsumscftotalm1 = get_max_value(partmulsum);

    // if (measure_time && SCF_iter == 1 && myid0 == 0) {
    //     printf("myid0=%2d part1 =%9.4f\n", myid0, part1avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part21 =%9.4f\n", myid0, part21avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part22 =%9.4f\n", myid0, part22avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part23 =%9.4f\n", myid0, part23avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part24 =%9.4f\n", myid0, part24avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part25 =%9.4f\n", myid0, part25avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part3 =%9.4f\n", myid0, part3avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d part4 =%9.4f\n", myid0, part4avescf1);
    //     fflush(stdout);
    //     printf("myid0=%2d partmul =%9.4f\n", myid0, partmulavescf1);
    //     fflush(stdout);
    //     double total = part1avescf1 + part21avescf1 + part22avescf1 + part23avescf1 + part24avescf1 + part25avescf1 +
    //                    part3avescf1 + part4avescf1;

    //     printf("myid0=%2d total =%9.4f\n", myid0, total);
    //     fflush(stdout);
    // }

    // if (measure_time && SCF_iter != 1 && myid0 == 0) {
    //     printf("myid0=%2d part1ave =%9.4f\n", myid0, part1sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part21ave =%9.4f\n", myid0, part21sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part22ave =%9.4f\n", myid0, part22sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part23ave =%9.4f\n", myid0, part23sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part24ave =%9.4f\n", myid0, part24sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part25ave =%9.4f\n", myid0, part25sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part3ave =%9.4f\n", myid0, part3sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d part4ave =%9.4f\n", myid0, part4sumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);
    //     printf("myid0=%2d partmul =%9.4f\n", myid0, partmulsumscftotalm1 / (double)(SCF_iter - 1));
    //     fflush(stdout);

    //     double total = part1sumscftotalm1 + part21sumscftotalm1 + part22sumscftotalm1 + part23sumscftotalm1 +
    //                    part24sumscftotalm1 + part25sumscftotalm1 + part3sumscftotalm1 + part4sumscftotalm1;

    //     printf("myid0=%2d total =%9.4f\n", myid0, total / (double)(SCF_iter - 1));
    //     fflush(stdout);
    // }

    if (mpi_eigen_comms_ready) {
        MPI_Comm_free(&mpi_comm_rows);
        MPI_Comm_free(&mpi_comm_cols);
    }

#if OPENMX_GPU_HIP
    /* Honour the same retention policy at the SCF boundary as at each turn.
       Unconditionally freeing here made OPENMX_BAND_GEMMUL8_TURN_RELEASE=0
       ineffective and forced all cached-SCF k-point ranks to allocate their
       ~1-GiB workspaces simultaneously on the next ZGEMM. */
    if (BandCol_GemmWorkspaceScfRelease()) {
        openmx_gemmul8ReleaseWorkspaces();
    }
#else
    if (BandCol_ProfileEnabled()) {
        BandColProfileCounters *pf = &state->prof;
        fprintf(stderr,
                "BANDPROF id=%d it=%d geths=%.3f ccache=%.3f cgpu=%.3f prepS=%.3f lsAl=%.3f lsH2D=%.3f gemmF=%.3f "
                "syevdx=%.3f gemmB=%.3f evD2H=%.3f rel1=%.3f bcast=%.3f chemp=%.3f occw=%.3f evH2D=%.3f dmk=%.3f "
                "rel2=%.3f ar=%.3f store=%.3f\n",
                myid0, SCF_iter, pf->geths, pf->construct_cache, pf->construct_gpu, pf->prep_s, pf->load_s_alloc,
                pf->load_s_h2d, pf->gemm_fwd, pf->syevdx, pf->gemm_back, pf->evec_d2h, pf->release1, pf->eig_bcast,
                pf->chemp, pf->occw, pf->evec_h2d, pf->dm_kernel, pf->release2, pf->allreduce_dm, pf->store_dm);
        memset(&state->prof, 0, sizeof(state->prof));
    }
#endif

    MPI_Barrier(mpi_comm_level1);
    dtime(&TEtime);
    time0 = TEtime - TStime;
#if OPENMX_GPU_HIP
    openmx_mgpu_band_scope_close(&input_scope);
#endif
    return time0;
}

static int BandCol_OwnsDenseMatrix(int all_knum, int owns_global_dense_rank)
{
    if (all_knum==1) return owns_global_dense_rank;
#if OPENMX_GPU_HIP
    return Set_Hamiltonian_OpenMP_Rank_Is_Selected();
#else
    return Set_Hamiltonian_OpenACC_Rank_Is_Selected();
#endif
}

/* Use the same collective capacity decision as the diagonalization.
   Recomputing it here can disagree with an earlier host fallback. */
static void Construct_Band_CsHs(BandColState *state, int spin, int SCF_iter, int all_knum, int *order_GA,
                                int *MP, double *S1, double *H1, double k1, double k2, double k3,
                                dcomplex *Cs, dcomplex *Hs, int n, int use_gpusolver_dense,
                                int owns_global_dense_rank)
{
    const int need_s = (SCF_iter == 1 || all_knum != 1);
    const int dense_gpusolver_owner = use_gpusolver_dense && BandCol_OwnsDenseMatrix(all_knum,owns_global_dense_rank);
#if !OPENMX_GPU_HIP
    double prof_t0 = 0.0;
    (void)spin; /* CUDA adds exchange after construction. */
#endif
    state->last_construct_on_device = 0;

    if (use_gpusolver_dense && !dense_gpusolver_owner) {
        return;
    }

    if (dense_gpusolver_owner && state->mgpu_host_dense) {
        /* The cooperative owner needs the complete matrix even when its
           ScaLAPACK descriptor describes only a local MPI block. H1 and S1
           are already globally packed in AN/LB_AN/i/j order. */
        size_t h_index = 0;
        BandCol_HostEnsure(state, n);
        Cs=state->host_s;
        Hs=state->host_h;
        BandCol_ZeroComplex(Hs, (size_t)n * n);
        if (need_s) BandCol_ZeroComplex(Cs, (size_t)n * n);
        for (int AN = 1; AN <= atomnum; ++AN) {
            const int GA = order_GA[AN];
            const int tnoA = Spe_Total_CNO[WhatSpecies[GA]];
            for (int LB = 0; LB <= FNAN[GA]; ++LB) {
                const int GB = natn[GA][LB], Rn = ncn[GA][LB];
                const int tnoB = Spe_Total_CNO[WhatSpecies[GB]];
                const double phase = 2.0 * PI * (k1 * atv_ijk[Rn][1] +
                    k2 * atv_ijk[Rn][2] + k3 * atv_ijk[Rn][3]);
                const double co = cos(phase), si = sin(phase);
                for (int i = 0; i < tnoA; ++i) {
                    for (int j = 0; j < tnoB; ++j, ++h_index) {
                        const size_t index = (size_t)(MP[GB] + j - 1) * n + MP[GA] + i - 1;
                        Hs[index].r += H1[h_index] * co;
                        Hs[index].i += H1[h_index] * si;
                        if (need_s) {
                            Cs[index].r += S1[h_index] * co;
                            Cs[index].i += S1[h_index] * si;
                        }
                    }
                }
            }
        }
#if OPENMX_GPU_HIP
        Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin, k1,k2,k3,n,
                                   Hs,n,n,n,1,1,0,0);
        return;
    }

    BandCol_ConstructCache_Ensure(state, order_GA, MP, n, dense_gpusolver_owner);

    if (dense_gpusolver_owner) {
        BandCol_ConstructDenseCsHs_HIP(state, need_s, n, k1, k2, k3, S1, H1);
        if (Exact_Exchange_Active(state->exact_exchange)) {
            BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
            const size_t count = (size_t)n * n;
            dcomplex *exchange = BandCol_MallocArray(state, count, sizeof(*exchange), "dense exchange matrix");
            BandCol_ZeroComplex(exchange, count);
            Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin, k1,k2,k3,n,
                                      exchange,n,n,n,1,1,0,0);
            const double start = MPI_Wtime();
            wait_hipfunc(Exact_Exchange_HIP_Add(NULL, 2*n, n, (double*)ctx->d_H,
                                               (double*)ctx->d_tmp, (const double*)exchange));
            openmx_core_native_free(state->resources, exchange);
            Exact_Exchange_Device_Addition(state->exact_exchange, MPI_Wtime() - start);
        }
#else
        return;
    }

    BANDCOL_PROF_T0(prof_t0);
    BandCol_ConstructCache_Ensure(state, order_GA, MP, n, dense_gpusolver_owner && !state->mgpu_host_dense);
    BANDCOL_PROF_ADD(construct_cache, prof_t0);

    if (dense_gpusolver_owner && !state->mgpu_host_dense) {
        BANDCOL_PROF_T0(prof_t0);
        BandCol_ConstructDenseCsHs_OpenACC(state, need_s, n, k1, k2, k3, S1, H1);
        BANDCOL_PROF_ADD(construct_gpu, prof_t0);
#endif /* OPENMX_GPU_HIP */
        return;
    }

    {
        const BandColConstructEntry *entries = state->construct_cache.local_entries;
        const int count = state->construct_cache.local_count;
        int prev_l1 = 0x7fffffff, prev_l2 = 0x7fffffff, prev_l3 = 0x7fffffff;
        double co = 0.0, si = 0.0;

        BandCol_ZeroComplex(Hs, (size_t)na_rows * (size_t)na_cols);
        if (need_s) {
            BandCol_ZeroComplex(Cs, (size_t)na_rows * (size_t)na_cols);
        }

        for (int idx = 0; idx < count; ++idx) {
            const BandColConstructEntry *entry = &entries[idx];
            const int h_index = entry->h_index;

            if (entry->l1 != prev_l1 || entry->l2 != prev_l2 || entry->l3 != prev_l3) {
                double kRn = k1 * (double)entry->l1 + k2 * (double)entry->l2 + k3 * (double)entry->l3;
                si = sin(2.0 * PI * kRn);
                co = cos(2.0 * PI * kRn);
                prev_l1 = entry->l1;
                prev_l2 = entry->l2;
                prev_l3 = entry->l3;
            }

            if (need_s) {
                Cs[entry->index0].r += S1[h_index] * co;
                Cs[entry->index0].i += S1[h_index] * si;
            }

            Hs[entry->index0].r += H1[h_index] * co;
            Hs[entry->index0].i += H1[h_index] * si;
        }
    }
#if OPENMX_GPU_HIP
    Exact_Exchange_Add_Band_Hs(state->exact_exchange, spin,k1,k2,k3,n,Hs,
                               na_rows,na_cols,nblk,np_rows,np_cols,my_prow,my_pcol);
#endif
}

static double get_max_value(double local_value)
{
    double global_max;
    MPI_Allreduce(&local_value, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global_max;
}

/* Run-boundary reset: geometry and device state must not survive into the
   next -runtest input, whose host allocations can reuse the same addresses.
   Called on every rank before Free_Arrays(0) frees the current system. */
static void BandCol_ReleaseCaches(BandColState *state)
{
    OpenMX_GpuPhaseNeed_Register(state->phase_needs, "plan_band_col", 0U);
    openmx_core_native_free(state->resources,state->host_s); openmx_core_native_free(state->resources,state->host_h); openmx_core_native_free(state->resources,state->host_tmp);
    state->host_s=state->host_h=state->host_tmp=NULL; state->host_n=0;
    state->mgpu_host_dense=0;
    BandCol_KOverlapReset(state);
#if OPENMX_GPU_HIP
    state->host_stride=0;
    (void)BandCol_ReleaseDMDeviceWorkspace_HIP();
#endif
    BandCol_ConstructCache_Reset(state);
    BandCol_DMWorkspace_Reset(state);
    BandCol_DMEntryCache_Reset(state);
    BandCol_GpuSolver_Destroy(state);
#if OPENMX_GPU_HIP
    BandCol_RefineResetStage(state);
#else
    /* The next input owns a fresh refinement policy and no prior basis. */
    const BandColRefineState initial = {-1, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    state->refine = initial;
#endif
}
