/* Private to Cluster_DFT_NonCol.c. Included after the shared declarations. */

/* ------------------------------------------------------------------
   The refined FP32 eigensolver (eigen_refine_gpu.h) in the root dense path.

   OPENMX_EIGEN_REFINE=K (0: off): every step of an SCF cycle solves the
   transformed Hamiltonian for all 2n pairs in FP32 (rocSOLVER) or starts
   from the previous step's vectors, and refines the MaxN wanted ones by K
   Ogita-Aishima steps with GEMMul8 products.  Unset, K = 2 on GPUs whose
   FP64 throughput is a small fraction of their FP32 one (FP32:FP64 of at
   least 8: the RDNA and consumer GCN parts; CDNA keeps FP64), as long as
   the complex GEMMul8 products are on; the root rank's device decides for
   all ranks.

   The vectors inside the fully occupied clusters stay FP32 mixtures, which
   the energy density matrix rebuilt after the SCF would see, so an SCF that
   ends on a refined step, by its stop condition or by scf.maxIter, has that
   step's Hamiltonian solved once more in FP64 (mode "fp64", one eigensolve;
   Cluster_DFT_NonCol_RefineLastRefined tells DFT.c), and the last step
   scf.maxIter allows is FP64 in any case.  OPENMX_EIGEN_REFINE_UNTIL=T
   (default 0, off) hands the rest of the cycle to the FP64 eigensolver once
   the printed NormRD falls below T instead.  A refinement that cannot take
   place (no room for its buffers, a Rayleigh-Ritz cluster beyond its size
   limit, a failing solve) solves the step in FP64 and leaves the rest of
   the SCF cycle to the FP64 eigensolver; a refinement on by default whose
   products fell back to plain hipBLAS FP64 ends for the rest of the run.
   Orbital optimization (Cnt_switch) keeps the FP64 eigensolver.  Ported
   from the NVIDIA version (openmx4.0_gpu, Cluster_DFT_NonCol.c). */

/* the run boundary (Cluster_DFT_NonCol_Release_GPU_Caches): the stage as at
   the start of a run, the environment read again at the next solve, so that
   a refinement ended for the rest of a run (a native fallback of its
   products) does not stay off for the later inputs of -runtest/-runtestL.
   Not at the release before the forces, where "the rest of the run" holds. */
static void ClusterNonCol_RefineStageReset(ClusterNonColState *state)
{
    ClusterNonColRefineStage const initial = {-1, 0.0, 0, 0, 0, 0, 0};

    state->refine = initial;
    state->refine_state.basis_valid = 0;
}

/* every rank, once, before the first root dense solve: OPENMX_EIGEN_REFINE,
   or the default the root rank's device implies, for all ranks alike */
static void ClusterNonCol_RefineConfigure(ClusterNonColState *state)
{
    ClusterNonColRefineStage *st = &state->refine;
    int myid, config[2] = {0, 0};   /* iterations, FP32:FP64 ratio when defaulted on */

    /* The input veto must not become a cached policy for later inputs. */
    if (!openmx_fp32_enabled()) return;
    if (0 <= st->iterations) return;
    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (myid == Host_ID) config[0] = openmx_eigen_refine_configure(1, 2 <= level_stdout, &config[1]);
    MPI_Bcast(config, 2, MPI_INT, Host_ID, mpi_comm_level1);
    st->iterations = config[0];
    st->defaulted = (0 < config[1]);
    st->until = openmx_eigen_refine_until();
}

/* the steps of the refinement, 0 when it is off or not configured yet */
static int ClusterNonCol_RefineIterations(ClusterNonColState *state)
{
    return (openmx_fp32_enabled() && 0 < state->refine.iterations) ? state->refine.iterations : 0;
}

/* every rank, before each root dense solve: a new SCF cycle starts refined.
   The last step scf.maxIter allows is always FP64, as the energy density
   matrix after the SCF comes from it whether the SCF converged or not.
   Orbital optimization (Cnt_switch) restarts the step count within a cycle
   and has stop rules of its own, so it keeps the FP64 eigensolver. */
static void ClusterNonCol_RefineBeginSolve(ClusterNonColState *state, int SCF_iter, int n2)
{
    ClusterNonColRefineStage *st = &state->refine;

    ClusterNonCol_RefineConfigure(state);
    if (SCF_iter == 1) {
        st->final_stage = 0;
        st->cycle_refined = 0;
        state->refine_state.basis_valid = 0;   /* a new cycle may come with a new geometry */
    }
    st->last_refined = (Solver == 2 && 0 < ClusterNonCol_RefineIterations(state) && !st->final_stage && Cnt_switch == 0 &&
                        SCF_iter < state->scf_control->max_iterations && openmx_eigen_refine_size_ok(n2));
}

/* DFT.c: whether the latest eigensolve was a refined FP32 one (the same on
   every rank).  An SCF that ends on such a solve, by its stop condition or
   by scf.maxIter, has the same Hamiltonian solved once more in FP64 (mode
   "fp64" of Cluster_DFT_NonCol, one eigensolve without the density matrix)
   so that the vectors kept for the post-SCF energy density matrix are FP64
   ones; the density matrix of the step, refined to 1e-11, stands. */
int Cluster_DFT_NonCol_RefineLastRefined(ClusterNonColState *state)
{
    return state->refine.last_refined;
}

/* DFT.c, after the mixing of an SCF step that goes on: normrd is the printed
   NormRD */
void Cluster_DFT_NonCol_RefineAfterMixing(ClusterNonColState *state, double normrd)
{
    ClusterNonColRefineStage *st = &state->refine;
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

/* Fermi occupations of the solver: f(e) for a state with 1-based index
   (orbitals emptied by index) at the chemical potential mu */

static double ClusterNonCol_RefineFermi(double e, int index, void *ctx)
{
    double x = (e - ((ClusterNonColOccupationCtx *)ctx)->mu) * Beta;

    if (x <= -60.0) x = -60.0;
    if (60.0 <= x) x = 60.0;
    return FermiFunc_NC(x, index);
}

/* Fermi occupations f[0..n) of the ascending eigenvalues e[0..n) for
   TZ - system_charge electrons over the lowest maxn states, as the solver's
   chemical-potential search sets them; *mu_out receives the potential */
static void ClusterNonCol_RefineOccupations(const double *e, int n, int maxn, double *f, double *mu_out)
{
    double TZ = 0.0, lo = e[0] - 1.0, hi = e[maxn - 1] + 1.0, mu = 0.0;
    ClusterNonColOccupationCtx ctx;

    for (int i = 1; i <= atomnum; i++) TZ += Spe_Core_Charge[WhatSpecies[i]];
    for (int it = 0; it < 200; it++) {
        double count = 0.0;

        mu = 0.5 * (lo + hi);
        ctx.mu = mu;
        for (int i = 0; i < maxn; i++) count += ClusterNonCol_RefineFermi(e[i], i + 1, &ctx);
        if (0.0 <= (TZ - count) - system_charge) lo = mu;
        else hi = mu;
    }
    ctx.mu = mu;
    for (int i = 0; i < n; i++) f[i] = ClusterNonCol_RefineFermi(e[i], i + 1, &ctx);
    *mu_out = mu;
}

/* every rank, at the first SCF step of the root dense path: the states it
   solves.  The FP64 solve takes all n2, as the occupied ones are not known
   yet; a refined one, whose FP32 solve yields all n2 eigenvalues anyway,
   refines the lowest TZ - system_charge + max(400, 0.2 n2) only -- the margin
   of the later steps -- which keeps the product blocks within the scratch
   of the later steps instead of three more n2 x n2 matrices on a GPU the
   other ranks share.  OPENMX_EIGEN_REFINE_FIRST_ALL=1 refines all n2. */
static int ClusterNonCol_RefineFirstStepStates(ClusterNonColState *state, int n2, double TZ)
{

    double lumos = 0.2 * (double)n2;
    double states;

    ClusterNonCol_RefineConfigure(state);
    if (Solver != 2 || ClusterNonCol_RefineIterations(state) <= 0 || Cnt_switch != 0 || state->scf_control->max_iterations <= 1 ||
        !openmx_eigen_refine_size_ok(n2) || (openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_FIRST_ALL, 0))) return n2;
    if (lumos < 400.0) lumos = 400.0;
    states = ceil(TZ - system_charge) + lumos;
    return (states < (double)n2) ? (int)states : n2;
}

/* OPENMX_CLUSTER_PROFILE=1 (as in Cluster_DFT_Col.c): the cumulative wall
   time of the phases of the root dense solve on its owner rank, one
   NCCLUSTERPROF line per solve with a density matrix, in the format of the
   NVIDIA version that tools/summarize_forward_variants.py reads: the
   transformed overlap (rebuilt at the first SCF step; its upload and the
   device buffers of the solve every step), the gather of the Hamiltonian
   blocks, the forward transform with the assembly of Hs2, the eigensolver,
   the back transform, the release (the vectors to the host, the basis
   parked on the host, the device buffers and the GEMMul8 workspaces given
   back) and the density matrices.  The device is synchronized around each
   phase, so the times are not those of an unprofiled run. */

static int ClusterNonCol_ProfileEnabled(ClusterNonColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_PROFILE, 0);
}

/* charges the time since *t0 to phase (none if negative) after synchronizing
   the device, and restarts *t0 */
static void ClusterNonCol_ProfileLap(ClusterNonColState *state, int phase, double *t0)
{
    double now;

    wait_hipfunc(hipDeviceSynchronize());
    now = MPI_Wtime();
    if (0 <= phase) state->prof[phase] += now - *t0;
    *t0 = now;
}

static void ClusterNonCol_ProfileReport(ClusterNonColState *state, int myid, int n2, int MaxN, double dm_seconds)
{
    if (myid != Host_ID || !ClusterNonCol_ProfileEnabled(state)) return;

    state->prof[NCPROF_DM] += dm_seconds;
    state->prof_solves++;
    printf("NCCLUSTERPROF rank=%d solves=%ld n2=%d maxn=%d overlap=%.6f gather=%.6f forward=%.6f eigen=%.6f "
           "back=%.6f release=%.6f dm=%.6f (s, cumulative)\n",
           myid, state->prof_solves, n2, MaxN, state->prof[NCPROF_OVERLAP],
           state->prof[NCPROF_GATHER], state->prof[NCPROF_FORWARD], state->prof[NCPROF_EIGEN],
           state->prof[NCPROF_BACK], state->prof[NCPROF_RELEASE], state->prof[NCPROF_DM]);
    fflush(stdout);
}

/* OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE (then OPENMX_BAND_GEMMUL8_TURN_RELEASE,
   as in the NVIDIA version): the GEMMul8 workspaces go back at the end of
   every turn of the root dense solve (its density matrix done), so that the
   capped workspace of the transforms and the density matrix does not hold
   the shared device through the grid stages of the step either; 0 keeps
   the capped workspace for the next solve and frees only the full-size
   scratch of the unblocked products.  Default: release on all devices. The
   cluster override takes precedence over the band setting. */
static int ClusterNonCol_GemmWorkspaceTurnRelease(void)
{
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_GEMMUL8_TURN_RELEASE, openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1));
}

/* The device side of the root dense solve: the Hamiltonian blocks are
   gathered into device matrices, transformed, assembled into Hs2, solved,
   back-transformed and handed to the density matrix without leaving the
   device.  d_A (n2 x n2 complex) first holds six of the gathered n x n
   blocks and the staging of the gather in its eight n x n slots, then Hs2,
   its eigenvectors, and the state-major vectors of the density matrix; d_S
   the transformed overlap (n x n); d_arena the two remaining blocks during
   the forward stage, the FP32 scratch and the product blocks of a refined
   solve, the transposed vectors of the back transform, and the buffers of
   the density matrix; d_x the refined basis kept for the next step's warm
   start.  The buffers are given back after the density matrix of every
   step, since the GPU is shared with the other ranks and the grid stages,
   and the basis waits on the host (h_x, page-locked) for the next step;
   OPENMX_CLUSTER_NC_DEVICE_KEEP=1 keeps them on the device instead, until
   the forces, memory pressure, the end of a run or a change of the problem.
   This is the default on MI300A, where the device and CPU share ample HBM;
   other GPUs keep the per-step release default.  Explicit 0/1 overrides it.
   OPENMX_CLUSTER_NC_DEVICE_SOLVE=0 keeps the former host-staged solve. */

/* Host buffers of the root dense solve that last between its calls,
   page-locked when the pinning succeeds: the transformed overlap of the
   current geometry (uploaded every step, as the device buffers are given
   back), and the vectors of the latest solve, the first MaxN states of every
   basis function (state k of basis i at k + i MaxN), which the stash lends
   to the energy density matrix after the SCF.  They go at the run boundary
   (with the refined basis's h_x) or with a change of the problem size. */

static void ClusterNonCol_HostStagingRelease(ClusterNonColState *state)
{
    ClusterNonColHostStage *hs = &state->host_stage;
    ClusterNonColDeviceSolve *ds = &state->dsolve;

    ClusterNonCol_HostFree(state, hs->S, hs->S_pinned);
    ClusterNonCol_HostFree(state, hs->evec, hs->evec_pinned);
    memset(hs, 0, sizeof(*hs));
    ClusterNonCol_HostFree(state, ds->h_x, ds->h_x_pinned);
    ds->h_x = NULL;
    ds->h_x_elems = 0;
    ds->h_x_valid = 0;
    ds->h_x_pinned = 0;
}

/* the transformed overlap's buffer for n (a new one, not valid, when n changed) */
static double *ClusterNonCol_HostStageS(ClusterNonColState *state, int n)
{
    ClusterNonColHostStage *hs = &state->host_stage;

    if (hs->S == NULL || hs->n != n) {
        ClusterNonCol_HostFree(state, hs->S, hs->S_pinned);
        hs->S = (double *)ClusterNonCol_HostAlloc(state,
            ClusterNonCol_CheckedMulCount(ClusterNonCol_CheckedMulCount((size_t)n, (size_t)n, "cached transformed overlap"),
                                          sizeof(double), "cached transformed overlap"),
            &hs->S_pinned);
        if (hs->S == NULL) ClusterNonCol_AbortWithMessage("Out of memory in Cluster_DFT_NonCol.c: cached transformed overlap");
        hs->n = n;
        hs->S_valid = 0;
    }
    return hs->S;
}

/* the vectors' buffer for elems complex (grown when short; the stash, which
   borrows it, is released before every solve) */
static dcomplex *ClusterNonCol_HostStageEVec(ClusterNonColState *state, size_t elems)
{
    ClusterNonColHostStage *hs = &state->host_stage;

    if (hs->evec == NULL || hs->evec_elems < elems) {
        ClusterNonCol_HostFree(state, hs->evec, hs->evec_pinned);
        hs->evec = (dcomplex *)ClusterNonCol_HostAlloc(state,
            ClusterNonCol_CheckedMulCount(elems, sizeof(dcomplex), "root dense eigenvectors"), &hs->evec_pinned);
        if (hs->evec == NULL) ClusterNonCol_AbortWithMessage("Out of memory in Cluster_DFT_NonCol.c: root dense eigenvectors");
        hs->evec_elems = elems;
    }
    return hs->evec;
}

/* the state-major vectors the latest device solve left in d_A (leading
   dimension n2) when they cover rows states, else NULL */
static const void *ClusterNonCol_DeviceDenseEVec(ClusterNonColState *state, int n2, int rows)
{
    const ClusterNonColDeviceSolve *ds = &state->dsolve;

    if (ds->d_A != NULL && ds->n2 == n2 && 0 < ds->dense_rows && rows <= ds->dense_rows) return ds->d_A;
    return NULL;
}

/* the hipBLAS handle of the device solve (NULL without one) */
static hipblasHandle_t ClusterNonCol_DeviceSolveHandle(ClusterNonColState *state)
{
    return state->dsolve.hipblas;
}

/* the arena of the device solve, idle once the vectors are back-transformed:
   the scratch of the density matrix (NULL without one) */
static void *ClusterNonCol_DeviceSolveScratch(ClusterNonColState *state, size_t *bytes)
{
    *bytes = (state->dsolve.d_arena != NULL) ? state->dsolve.arena_bytes : 0;
    return state->dsolve.d_arena;
}

static int ClusterNonCol_DeviceSolveEnabled(ClusterNonColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_NC_DEVICE_SOLVE, 1);
}

static hipError_t ClusterNonCol_TryDeviceMalloc(ClusterNonColState *state, void **ptr, size_t bytes)
{
    hipError_t status = OpenMX_Resource_GpuMalloc(state->resources,ptr,(bytes == 0) ? 1 : bytes);

    if (status != hipSuccess) {
        *ptr = NULL;
        openmx_gpu_consume_oom();
    }
    return status;
}

static void *ClusterNonCol_RefineHostMalloc(ClusterNonColState *state, size_t count, size_t elem, const char *label)
{
    void *ptr = ClusterNonCol_MallocArray(state, count, elem, label);

    memset(ptr, 0, (count * elem == 0) ? 1 : count * elem);
    return ptr;
}

static void ClusterNonCol_DeviceFree(ClusterNonColState *state, void **ptr)
{
    if (*ptr != NULL) {
        wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,*ptr));
        *ptr = NULL;
    }
}

/* the large device buffers of the solve go back (the handle and the small
   buffers stay) */
static void ClusterNonCol_DeviceSolveDrop(ClusterNonColState *state)
{
    ClusterNonColDeviceSolve *ds = &state->dsolve;

    ClusterNonCol_DeviceFree(state, &ds->d_A);
    ClusterNonCol_DeviceFree(state, (void **)&ds->d_S);
    ClusterNonCol_DeviceFree(state, &ds->d_arena);
    ClusterNonCol_DeviceFree(state, &ds->d_x);
    ClusterNonCol_DeviceFree(state, &ds->d_work);
    ds->d_work_bytes = 0;
    ds->arena_bytes = 0;
    ds->S_valid = 0;
    ds->x_on_device = 0;
    ds->dense_rows = 0;
}

static void ClusterNonCol_DeviceSolveRelease(ClusterNonColState *state)
{
    ClusterNonColDeviceSolve *ds = &state->dsolve;

    openmx_eigen_refine_state_release(&state->refine_state);
    ClusterNonCol_DeviceSolveDrop(state);
    ClusterNonCol_DeviceFree(state, (void **)&ds->d_w);
    ClusterNonCol_DeviceFree(state, (void **)&ds->d_info);
    /* the page-locked basis buffer stays for the next SCF cycle (pinning
       505 MB anew would cost every MD step); it goes at the run boundary */
    ds->h_x_valid = 0;
    ds->n = ds->n2 = 0;
    if (ds->hipblas != NULL) {
        (void)OpenMX_Resource_BlasDestroy(state->resources,ds->hipblas);
        ds->hipblas = NULL;
    }
}

static int ClusterNonCol_DeviceSolveKeep(ClusterNonColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_NC_DEVICE_KEEP, openmx_gpu_is_mi300a());
}

/* device bytes the root solve holds between its calls (the fit test counts
   them as free: the next solve reuses them) */
static size_t ClusterNonCol_DeviceSolveHeldBytes(ClusterNonColState *state)
{
    const ClusterNonColDeviceSolve *ds = &state->dsolve;
    size_t const nn2 = (size_t)ds->n2 * (size_t)ds->n2;
    size_t bytes = ds->arena_bytes + ds->d_work_bytes;

    if (ds->d_A != NULL) bytes += nn2 * 16;
    if (ds->d_S != NULL) bytes += (size_t)ds->n * (size_t)ds->n * sizeof(double);
    if (ds->d_x != NULL) bytes += nn2 * 16;
    return bytes;
}

/* the refined basis of the latest solve to the host (h_x) for the next
   step's warm start */
static void ClusterNonCol_DeviceSolveParkBasis(ClusterNonColState *state)
{
    ClusterNonColDeviceSolve *ds = &state->dsolve;

    if (ds->d_x != NULL && ds->x_on_device && state->refine_state.basis_valid &&
        state->refine_state.basis_n == ds->n2) {
        size_t const elems = (size_t)ds->n2 * (size_t)ds->n2;

        if (ds->h_x == NULL || ds->h_x_elems < elems) {
            ClusterNonCol_HostFree(state, ds->h_x, ds->h_x_pinned);
            ds->h_x = (dcomplex *)ClusterNonCol_HostAlloc(state,
                ClusterNonCol_CheckedMulCount(elems, sizeof(dcomplex), "refined basis host copy"), &ds->h_x_pinned);
            if (ds->h_x == NULL) ClusterNonCol_AbortWithMessage("Out of memory in Cluster_DFT_NonCol.c: refined basis host copy");
            ds->h_x_elems = elems;
        }
        wait_hipfunc(hipMemcpy(ds->h_x, ds->d_x, elems * sizeof(dcomplex), hipMemcpyDeviceToHost));
        ds->h_x_valid = 1;
    }
}

/* the end of a root solve's step, its density matrix done: the large device
   buffers go back, the refined basis to the host for the next warm start,
   and the GEMMul8 workspaces of the turn (OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE;
   without it the full-size scratch of the unblocked products only) */
static void ClusterNonCol_DeviceSolveEndStep(ClusterNonColState *state)
{
    int const profile = ClusterNonCol_ProfileEnabled(state);
    double t0 = 0.0;

    if (profile) ClusterNonCol_ProfileLap(state, -1, &t0);
    if (!ClusterNonCol_DeviceSolveKeep(state)) {
        ClusterNonCol_DeviceSolveParkBasis(state);
        ClusterNonCol_DeviceSolveDrop(state);
    }
    if (ClusterNonCol_GemmWorkspaceTurnRelease()) openmx_gemmul8ReleaseWorkspaces();
    else openmx_gemmul8TrimWorkspaces();
    if (profile) ClusterNonCol_ProfileLap(state, NCPROF_RELEASE, &t0);
}

/* the device buffers a kept solve still holds (OPENMX_CLUSTER_NC_DEVICE_KEEP=1)
   go back on demand, the basis parked on the host */
static void ClusterNonCol_DeviceSolveGiveBack(ClusterNonColState *state)
{
    const ClusterNonColDeviceSolve *ds = &state->dsolve;

    if (ds->d_A == NULL && ds->d_S == NULL && ds->d_arena == NULL && ds->d_x == NULL && ds->d_work == NULL) return;
    ClusterNonCol_DeviceSolveParkBasis(state);
    ClusterNonCol_DeviceSolveDrop(state);
}

/* the arena of a solve of maxn states: the FP32 scratch of a refined solve
   ((2 n2^2 + n2 + 1) floats), its three product blocks when they are fewer
   than all states (the first SCF step's blocks for all states take a
   buffer of their own), the transposed vectors of the back transform, and
   the two n x n blocks the forward stage keeps outside d_A */
static size_t ClusterNonCol_ArenaBytes(int n, int n2, int maxn, int refine)
{
    size_t const nn2 = (size_t)n2 * (size_t)n2;
    size_t const blocks = (size_t)2 * (size_t)n * (size_t)n * sizeof(double);
    size_t bytes = (size_t)16 * (size_t)maxn * (size_t)n2;

    if (refine) {
        size_t const fp32 = ((size_t)2 * nn2 + (size_t)n2 + 1) * sizeof(float);
        size_t const block = ((size_t)n2 * (size_t)maxn * 2 * sizeof(double) + 511u) / 512u * 512u;

        if (bytes < fp32) bytes = fp32;
        if (maxn < n2 && bytes < 3 * block) bytes = 3 * block;
    }
    if (bytes < blocks) bytes = blocks;
    return (bytes + 4095u) / 4096u * 4096u;
}

/* the buffers of a solve of maxn of n2 states, refine or not; 0 when the
   device has no room for them (the host-staged solve takes over, and what
   this call allocated goes back) */
static int ClusterNonCol_DeviceSolveEnsure(ClusterNonColState *state, int n, int n2, int maxn, int refine)
{
    ClusterNonColDeviceSolve *ds = &state->dsolve;
    size_t const nn2 = (size_t)n2 * (size_t)n2;
    size_t const arena_need = ClusterNonCol_ArenaBytes(n, n2, maxn, refine);
    size_t need = 0, free_bytes = 0, total_bytes = 0;
    size_t reserve = (size_t)256 * 1024 * 1024;


    reserve = openmx_env_mib_bytes_at(OPENMX_ENV_CLUSTER_GPU_DIAG_RESERVE_MB, reserve / (1024ULL * 1024ULL));
    /* a refined solve also needs the GEMMul8 products' blocked workspace (256
       MiB) beside its buffers */
    if (refine) reserve += (size_t)256 * 1024 * 1024;
    if (ds->n2 != n2 || ds->n != n) ClusterNonCol_DeviceSolveRelease(state);
    if (ds->hipblas == NULL && OpenMX_Resource_BlasCreate(state->resources,&ds->hipblas) != HIPBLAS_STATUS_SUCCESS) {
        ds->hipblas = NULL;
        return 0;
    }
    if (ds->d_A == NULL) need += nn2 * 16;
    if (ds->d_S == NULL) need += (size_t)n * (size_t)n * sizeof(double);
    if (ds->arena_bytes < arena_need) need += arena_need;
    if (refine && ds->d_x == NULL) need += nn2 * 16;
    if (ds->d_w == NULL) need += (size_t)n2 * sizeof(double);
    /* the FP32 solver's workspace of a cold refined solve */
    if (refine && ds->d_work == NULL) need += openmx_eigen_refine_fp32_work_bytes(1, n2);
    if (0 < need) {
        if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != 0 || free_bytes < need + reserve) {

            if (!state->DeviceSolveEnsure_warned) {
                printf("<Cluster_DFT_NonCol> the device solve needs %.1f MiB more (%.1f MiB free, reserve %.1f MiB); "
                       "host-staged solve\n", (double)need / 1048576.0, (double)free_bytes / 1048576.0,
                       (double)reserve / 1048576.0);
                fflush(stdout);
                state->DeviceSolveEnsure_warned = 1;
            }
            ClusterNonCol_DeviceSolveDrop(state);
            return 0;
        }
    }
    ds->n = n;
    ds->n2 = n2;
    if (ds->arena_bytes < arena_need) {
        ClusterNonCol_DeviceFree(state, &ds->d_arena);
        ds->arena_bytes = 0;
        if (ClusterNonCol_TryDeviceMalloc(state, &ds->d_arena, arena_need) != hipSuccess) goto no_room;
        ds->arena_bytes = arena_need;
    }
    if (ds->d_A == NULL && ClusterNonCol_TryDeviceMalloc(state, &ds->d_A, nn2 * 16) != hipSuccess) goto no_room;
    if (ds->d_S == NULL) {
        if (ClusterNonCol_TryDeviceMalloc(state, (void **)&ds->d_S, (size_t)n * (size_t)n * sizeof(double)) != hipSuccess)
            goto no_room;
        ds->S_valid = 0;
    }
    if (ds->d_w == NULL && ClusterNonCol_TryDeviceMalloc(state, (void **)&ds->d_w, (size_t)n2 * sizeof(double)) != hipSuccess)
        goto no_room;
    if (ds->d_info == NULL && ClusterNonCol_TryDeviceMalloc(state, (void **)&ds->d_info, sizeof(int32_t)) != hipSuccess)
        goto no_room;
    if (refine && ds->d_x == NULL) {
        if (ClusterNonCol_TryDeviceMalloc(state, &ds->d_x, nn2 * 16) != hipSuccess) goto no_room;
        ds->x_on_device = 0;
    }
    return 1;

no_room:
    ClusterNonCol_DeviceSolveDrop(state);
    return 0;
}

/* The refined solve of d_A (n2 x n2 complex, Hs2): on success the refined
   vectors are in the first maxn columns of d_A and ko[1..maxn] holds the
   refined eigenvalues.  Returns 1, 0 (d_A must be reloaded: the caller
   solves Hs2 in FP64, *persistent says for how long), or -1 when the warm
   start found the previous vectors too far from the matrix (nothing
   changed). */
static hipError_t ClusterNonCol_RefineDeviceMalloc(void *context, void **ptr, size_t bytes)
{
    return ClusterNonCol_TryDeviceMalloc((ClusterNonColState *)context, ptr, bytes);
}
static void *ClusterNonCol_RefineHostAllocate(void *context, size_t count, size_t bytes, const char *label)
{
    return ClusterNonCol_RefineHostMalloc((ClusterNonColState *)context, count, bytes, label);
}

static int ClusterNonCol_RefinedSolveDevice(ClusterNonColState *state, int n2, int maxn, double *ko, int transient, int warm, int *persistent)
{
    ClusterNonColDeviceSolve *ds = &state->dsolve;
    EigenRefineDevice dev;
    EigenRefineProblem pb;
    EigenRefineReport rep;
    ClusterNonColOccupationCtx occ = {0.0};
    double *e0 = (double *)ClusterNonCol_MallocArray(state, (size_t)n2, sizeof(double), "refinement eigenvalues");
    double *f0 = (double *)ClusterNonCol_MallocArray(state, (size_t)n2, sizeof(double), "refinement occupations");
    int rc;

    memset(&dev, 0, sizeof(dev));
    dev.hipblas = ds->hipblas;
    dev.d_work = &ds->d_work;
    dev.d_work_bytes = &ds->d_work_bytes;
    dev.d_info = ds->d_info;
    dev.allocation_context = state;
    dev.try_malloc_owned = ClusterNonCol_RefineDeviceMalloc;
    dev.resources = state->resources;
    dev.host_malloc_owned = ClusterNonCol_RefineHostAllocate;

    memset(&pb, 0, sizeof(pb));
    pb.cplx = 1;
    pb.n = n2;
    pb.maxn = maxn;
    pb.iterations = ClusterNonCol_RefineIterations(state);
    pb.a = ds->d_A;
    pb.w = ds->d_w;
    pb.fp32 = ds->d_arena;
    pb.region = ds->arena_bytes;
    pb.x = ds->d_x;
    pb.transient = transient;
    pb.warm = warm;
    pb.defaulted = state->refine.defaulted;
    pb.occupation = ClusterNonCol_RefineFermi;
    pb.occupation_ctx = &occ;

    memset(&rep, 0, sizeof(rep));
    *persistent = 0;
    rc = openmx_eigen_refine_prepare(&state->refine_state, &dev, &pb, e0, &rep);
    if (rc == 1) {
        ClusterNonCol_RefineOccupations(e0, n2, maxn, f0, &occ.mu);
        rc = openmx_eigen_refine_finish(&state->refine_state, &dev, &pb, f0, &rep);
    }
    openmx_core_native_free(state->resources,e0);
    openmx_core_native_free(state->resources,f0);
    *persistent = rep.persistent;
    if (rc == 1) {
        wait_hipfunc(hipMemcpy(ko + 1, ds->d_w, (size_t)maxn * sizeof(double), hipMemcpyDeviceToHost));
        if (3 <= level_stdout) {
            printf("<Cluster_DFT_NonCol> refined %d columns: max |r| %.1e, max |s| %.1e, delta %.1e; Rayleigh-Ritz in "
                   "%d partially occupied clusters (largest %d, chained within %.1e)\n",
                   rep.columns, rep.max_r, rep.max_s, rep.delta, rep.rr_clusters, rep.rr_largest, rep.chain);
            fflush(stdout);
        }
    }
    return rc;
}

/* the products of the device forward transform: GEMMul8 with the solve
   reserve of the bridge (the solve's own buffers are on the device by now,
   and the general reserve would send the products to plain FP64), then
   native hipBLAS */
static hipblasStatus_t ClusterNonCol_TryDeviceDgemmSolve(ClusterNonColState *state, hipblasHandle_t handle, hipblasOperation_t transa,
                                                        hipblasOperation_t transb, int m, int n, int k,
                                                        const double *A, const double *B, double *C,
                                                        const char *where)
{
    const double alpha = 1.0;
    const double beta = 0.0;
    hipblasStatus_t status;
    const long long native_before = openmx_gemmul8NativeCalls(0);

    const int lda = transa == HIPBLAS_OP_N ? m : k;
    const int ldb = transb == HIPBLAS_OP_N ? k : n;
    status = openmx_gemmul8DgemmSolve(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ClusterNonCol_LogGemmBackendOnce(state, "D", openmx_gemmul8NativeCalls(0) == native_before ?
                                       "GEMMul8" : "native hipBLAS", m, n, k);
        return status;
    }

    ClusterNonCol_LogGemmRetry(where, "D", status, m, n, k);
    status = hipblasDgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ClusterNonCol_LogGemmBackendOnce(state, "D", "native hipBLAS", m, n, k);
    }
    return status;
}

/* The forward transform S^T M S of the real blocks d_mats[0..count) on the
   device, in place, with d_C (n x n) as the scratch: the products of the
   host-staged transform (ClusterNonCol_TransformRealDenseMatricesGPU) on
   blocks that stay on the device, in the same order and shapes, so every
   block is that transform's to the bit as long as both run GEMMul8.  A block
   whose product fails in GEMMul8 and in native hipBLAS (which then wrote
   nothing) is transformed on the CPU with the host copy S. */
static void ClusterNonCol_TransformDeviceMatrices(ClusterNonColState *state, hipblasHandle_t handle, int n, const double *d_S, const double *S,
                                                  double **d_mats, int count, double *d_C)
{
    size_t const nn = ClusterNonCol_CheckedMulCount((size_t)n, (size_t)n, "device transform block");

    for (int i = 0; i < count; i++) {
        hipblasStatus_t status;
        int done = 0;   /* the products that succeeded */

        status = ClusterNonCol_TryDeviceDgemmSolve(state, handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, d_mats[i], d_S, d_C,
                                                   "ClusterNonCol_TransformDeviceMatrices:H*S");
        if (status == HIPBLAS_STATUS_SUCCESS) {
            done = 1;
            status = ClusterNonCol_TryDeviceDgemmSolve(state, handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, d_S, d_C,
                                                       d_mats[i], "ClusterNonCol_TransformDeviceMatrices:S^T*(H*S)");
        }
        if (status != HIPBLAS_STATUS_SUCCESS) {
            double *M = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "transform block on the CPU");
            double *work = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "transform work on the CPU");

            ClusterNonCol_LogGemmCpuFallback("ClusterNonCol_TransformDeviceMatrices", "D", "native hipBLAS", status,
                                             n, n, n);
            wait_hipfunc(hipDeviceSynchronize());
            if (done == 0) {
                wait_hipfunc(hipMemcpy(M, d_mats[i], nn * sizeof(double), hipMemcpyDeviceToHost));
                ClusterNonCol_DgemmCPU(HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, M, S, work);
            }
            else {
                wait_hipfunc(hipMemcpy(work, d_C, nn * sizeof(double), hipMemcpyDeviceToHost));
            }
            ClusterNonCol_DgemmCPU(HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, S, work, M);
            wait_hipfunc(hipMemcpy(d_mats[i], M, nn * sizeof(double), hipMemcpyHostToDevice));
            openmx_core_native_free(state->resources,work);
            openmx_core_native_free(state->resources,M);
        }
    }
}
