/* Private to Band_DFT_Col.c. Included after the shared declarations. */

static void BandCol_GpuSolver_Zgemm_OpenMP(BandColState *state, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,
                                           dcomplex const * A, dcomplex const * B, dcomplex * C)
{
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    hipDoubleComplex     alpha = make_hipDoubleComplex(1.0, 0.0);
    hipDoubleComplex     beta  = make_hipDoubleComplex(0.0, 0.0);
    hipblasStatus_t      status = HIPBLAS_STATUS_SUCCESS;

    BandCol_GpuSolver_Init(state);

#pragma omp target data map(present, alloc: A[0 : m * k], B[0 : k * n], C[0 : m * n])
    {
#pragma omp target data use_device_ptr(A, B, C)
        {
            status = openmx_gemmul8Zgemm(ctx->hipblas, transa, transb, m, n, k, &alpha, (hipDoubleComplex const *)A, m,
                                         (hipDoubleComplex const *)B, k, &beta, (hipDoubleComplex *)C, m);
        }

        if (status != HIPBLAS_STATUS_SUCCESS) {
            BandCol_ZgemmLogCpuFallbackOnce(state, status, m, n, k);
#pragma omp target update from(A[0 : m * k], B[0 : k * n])
            BandCol_ZgemmCpu(transa, transb, m, n, k, A, B, C);
#pragma omp target update to(C[0 : m * n])
        }
    }
}

static void BandCol_GpuSolver_EigenHost_Hip(BandColState *state, dcomplex *A, double *ko, int n, int maxn)
{
    dcomplex *d_A = NULL;
    size_t bytes;
    int info;
    int mout = 0;
    char msg[256];

    if (n <= 0 || maxn <= 0 || maxn > n || A == NULL || ko == NULL) {
        BandCol_AbortWithMessage("Invalid MAGMA host eigensolver dimensions in Band_DFT_Col.c.");
    }

    bytes = sizeof(dcomplex) * (size_t)n * (size_t)n;
    wait_hipfunc(OpenMX_Resource_GpuMalloc(state->resources,(void **)&d_A,bytes));
    wait_hipfunc(hipMemcpy(d_A, A, bytes, hipMemcpyHostToDevice));

    info = openmx_magma_zheevdx_gpu(n, maxn, d_A, ko, &mout);

    wait_hipfunc(hipMemcpy(A, d_A, bytes, hipMemcpyDeviceToHost));
    wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,d_A));

    if (info != 0) {
        snprintf(msg, sizeof(msg), "magma_zheevdx_gpu failed in Band_DFT_Col.c host path: info=%d", info);
        BandCol_AbortWithMessage(msg);
    }
    if (mout != maxn) {
        snprintf(msg, sizeof(msg), "magma_zheevdx_gpu returned %d eigenpairs, expected %d in Band_DFT_Col.c host path.",
                 mout, maxn);
        BandCol_AbortWithMessage(msg);
    }

    for (int i = maxn; i >= 1; i--) {
        ko[i] = ko[i - 1];
    }
}

static dcomplex *BandCol_GpuSolver_EnsureEigenvectorCapacity(BandColState *state, int n, int stride)
{
    if(state->mgpu_host_dense){
        if(n<=0 || stride<=0 || stride>n)BandCol_AbortWithMessage("Invalid host eigenvector stride");
        BandCol_HostEnsure(state, n);state->host_stride=stride;return state->host_tmp;
    }
    BandColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t              evec_count;

    if (n <= 0 || stride <= 0) {
        BandCol_AbortWithMessage("Invalid eigenvector buffer dimensions in Band_DFT_Col.c.");
    }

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
    return ctx->d_evec;
}

static int BandCol_SolveTimingEnabled(BandColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_SOLVE_TIMING, 0);
}

/* ------------------------------------------------------------------ */
/* The refined FP32 eigensolver (eigen_refine_gpu.cu) on the dense GPU
   paths of the SCF solves.  OPENMX_EIGEN_REFINE=K (0: off), unset: on by
   default on GPUs whose FP64 throughput is a small fraction of their FP32
   one when the complex GEMMul8 products are on; the global root's device
   decides for all ranks.  The refinement's occupations need the chemical
   potential of all k-points, which the solver only knows once the
   eigenvalues are gathered:
   - one k-point per rank with every owner's buffers resident at once (the
     GPU turns of all owners in one group): every owner solves in FP32 (or
     starts from its previous vectors), the estimates are gathered, a
     chemical potential found on them, and the owners finish their
     refinements (two halves of one solve);
   - one k-point per rank in serialized GPU turn groups (the default of a
     GPU shared by many ranks, "staged") and the k-dense path (several
     k-points per rank): pass 1 refines with the previous step's chemical
     potential and keeps the basis on the host, pass 2 starts from it with
     the step's chemical potential and builds the vectors; from the second
     SCF step on.
   An SCF that ends on a refined step is solved once more in FP64
   (Band_DFT_Col_RefineForceFP64 around a repeated call, which recomputes the
   density matrices), and the last step scf.maxIter allows is FP64 in any
   case.  Ported from the NVIDIA version (openmx4.0_gpu, Band_DFT_Col.c). */

/* The two-pass solves keep, per k-point and spin, the basis of the latest
   refined solve on the host (the device buffers go with every turn): pass 2
   starts its refinement from it, and the next SCF step's pass 1 as well when
   OPENMX_EIGEN_REFINE_WARM_BAND is on.  The budget is
   OPENMX_BAND_REFINE_BASIS_MB per rank (default 1024), at most 1/8 of the
   node's available memory over its ranks. */






static void BandCol_RefineDropBasis(BandColState *state)
{
    if (state->refine_x != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,state->refine_x));
    state->refine_x = NULL;
    state->refine_x_n = 0;
    state->refine_state.basis_valid = 0;
    state->kref_state.basis_valid = 0;
}

static void BandCol_KRefReset(BandColState *state)
{
    if (state->kref != NULL) {
        for (int slot = 0; slot < state->kref_slots; slot++) {
            openmx_core_native_free(state->resources,state->kref[slot].basis);
            openmx_core_native_free(state->resources,state->kref[slot].lam);
        }
        openmx_core_native_free(state->resources,state->kref);
    }
    state->kref = NULL;
    state->kref_slots = 0;
    state->kref_n = 0;
    state->kref_used = 0;
}

/* the run boundary (BandCol_GpuSolver_Destroy) */
static void BandCol_RefineRelease(BandColState *state)
{
    openmx_eigen_refine_state_release(&state->refine_state);
    openmx_eigen_refine_state_release(&state->kref_state);
    BandCol_KRefReset(state);
    openmx_eigen_refine_device_release(&state->refine_dev);
    BandCol_RefineDropBasis(state);
    openmx_core_native_free(state->resources,state->refine_e0);
    state->refine_e0 = NULL;
    state->refine_e0_n = 0;
}

/* the run boundary only (Band_DFT_Col_Release_GPU_Caches, every rank; not
   BandCol_GpuSolver_Destroy, which a device change of one rank also calls):
   the stage of the next input starts over, so a refinement turned off for
   the rest of a run does not reach the next input of -runtest/-runtestL */
static void BandCol_RefineResetStage(BandColState *state)
{
    const BandColRefineState BandCol_refine_initial = {-1, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    state->refine = BandCol_refine_initial;
}

/* every rank, once: OPENMX_EIGEN_REFINE, or the default the global root's
   device implies, and OPENMX_EIGEN_REFINE_UNTIL, the global root's for all
   ranks alike (a stage that differed between the ranks would take them
   into different collectives) */
static void BandCol_RefineConfigure(BandColState *state)
{
    BandColRefineState *st = &state->refine;
    double config[3] = {0.0, 0.0, 0.0};
    int    myid;

    /* The input veto must not become a cached policy for later inputs. */
    if (!openmx_fp32_enabled()) return;
    if (0 <= st->iterations) return;
    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (myid == Host_ID) {
        int ratio = 0;

        config[0] = (double)openmx_eigen_refine_configure(1, 2 <= level_stdout, &ratio);
        config[1] = (double)ratio;
        config[2] = openmx_eigen_refine_until();
    }
    MPI_Bcast(config, 3, MPI_DOUBLE, Host_ID, mpi_comm_level1);
    st->iterations = (int)config[0];
    st->defaulted = (0.0 < config[1]);
    st->until = config[2];
}

static int BandCol_RefineIterations(BandColState *state)
{
    return (openmx_fp32_enabled() && 0 < state->refine.iterations) ? state->refine.iterations : 0;
}

/* every rank: whether a dense owner's device has room for what a refined
   solve adds to the FP64 one (the basis, the FP32 eigensolver's workspace,
   the product blocks when they exceed the n x n scratch) for the turns that
   solve at once; base is this rank's view of whether the call may refine at
   all (OPENMX_EIGEN_REFINE_MIN_N is read per rank), folded into the common
   verdict so that every rank takes the collective and the same path; a
   refinement that would not fit leaves the step in FP64 */
static int BandCol_RefineFits(BandColState *state, int base, int n, int maxn, int turns, int owns_dense)
{
    if (state->mgpu_host_dense) return 0;
    size_t const nn = (size_t)n * (size_t)n;
    size_t required = 0;
    int          local_fit = base ? 1 : 0, fit = 0;

    if (BandCol_RefineIterations(state) <= 0) return 0;
    if (turns < 1) turns = 1;
    if (local_fit && owns_dense) {
        /* only the owners ask (the query creates the FP32 solver's handle) */
        size_t extra = sizeof(dcomplex) * nn + openmx_eigen_refine_fp32_work_bytes(1, n);
        size_t free_bytes = 0, total_bytes = 0;

        if (3 * (size_t)maxn > (size_t)n) extra += 3 * sizeof(dcomplex) * (size_t)n * (size_t)maxn;
        /* the basis the resident one-k-point path keeps on the device for
           the next step's warm start (that path's owners alike) is the one
           their next solves use, and it is taken from the free memory
           already: not counted twice */
        if (state->refine_x != NULL && state->refine_x_n == n) extra -= sizeof(dcomplex) * nn;

        /* the room the FP64 path leaves: its own budget is checked by
           BandCol_HipDenseFits, with the turns' FP64 buffers allocated
           later, so the refinement's share comes on top of the reserve */
        const size_t reserve = (size_t)512 * 1024 * 1024;
        const size_t matrices = 5 * sizeof(dcomplex) * nn;
        if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != 0 || free_bytes < reserve ||
            extra > SIZE_MAX - matrices || (extra + matrices) > (free_bytes - reserve) / (size_t)turns)
            local_fit = 0;
        else
            required = (extra + matrices) * (size_t)turns + reserve;
    }
    MPI_Allreduce(&local_fit, &fit, 1, MPI_INT, MPI_MIN, mpi_comm_level1);
    if (fit && owns_dense && OpenMX_GpuPhaseNeed_MaxPrefixed(state->phase_needs, "plan_band_col") < required)
        OpenMX_GpuPhaseNeed_Register(state->phase_needs, "plan_band_col", required);
    return fit;
}

/* every rank, before the k-point loops of a call: possible says whether the
   call takes the one-k-point-per-rank path with every owner resident,
   possible_staged the same path in serialized turn groups, possible_kdense
   the k-dense path */
static void BandCol_RefineBeginStep(BandColState *state, int SCF_iter, int possible, int possible_kdense, int possible_staged)
{
    if (state->mgpu_host_dense || state->exact_exchange != NULL)
        possible=possible_kdense=possible_staged=0;
    BandColRefineState *st = &state->refine;
    int common;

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
    /* the occupations of the refinement are the plain Fermi function of one
       chemical potential: XANES and emptied orbitals or states keep the
       FP64 eigensolver */
    /* Configure and reset a new cycle before consulting its stage flags. */
    common = (0 < BandCol_RefineIterations(state) && !st->final_stage && !st->force_fp64 &&
              Cnt_switch == 0 && SCF_iter < state->scf_control->max_iterations && xanes_calc == 0 &&
              empty_occupation_flag == 0 && empty_states_flag == 0);
    st->last_refined = (possible && common);
    /* the two-pass solves gate their first pass with the previous step's
       chemical potential, so they start at the second step */
    st->kdense = (possible_kdense && 2 <= SCF_iter && common);
    st->staged = (possible_staged && 2 <= SCF_iter && common);
    if (state->kref != NULL) {
        for (int slot = 0; slot < state->kref_slots; slot++) state->kref[slot].refined = 0;
    }
}

/* every rank, after the refined solves of a call: the owners' solves decide
   the stage for all ranks alike */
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

void Band_DFT_Col_ExactExchange(BandColState *state, OpenMXExactExchangeState *exact_exchange)
{
    state->exact_exchange = exact_exchange;
}

void Band_DFT_Col_RefineForceFP64(BandColState *state, int on)
{
    state->refine.force_fp64 = on;
}

/* the end of an SCF cycle: the warm-start bases go (the device one and the
   host slots), so the forces and the next cycle's first step start with the
   memory free */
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

static hipError_t BandCol_TryDeviceMalloc(BandColState *state, void **ptr, size_t bytes)
{
    hipError_t status = OpenMX_Resource_GpuMalloc(state->resources,ptr,(bytes == 0) ? 1 : bytes);

    if (status != hipSuccess) {
        *ptr = NULL;
        openmx_gpu_consume_oom();
    }
    return status;
}

static void *BandCol_MallocArray(BandColState *state, size_t count, size_t elem_size, const char *label)
{
    void *ptr = openmx_core_native_malloc(state->resources,1,(count * elem_size == 0) ? 1 : count * elem_size,0);

    if (ptr == NULL) {
        char msg[256];

        snprintf(msg, sizeof(msg), "Failed to allocate %s (%zu bytes) in Band_DFT_Col.c.", label, count * elem_size);
        BandCol_AbortWithMessage(msg);
    }
    return ptr;
}
