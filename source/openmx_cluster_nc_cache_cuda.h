/* Private to Cluster_DFT_NonCol.c. Included after the shared declarations. */

void Cluster_DFT_NonCol_DemoteGpuSolverCachedEVec(ClusterNonColState *state)
{
    dcomplex *dense_evec = state->CachedGpuSolverDenseEVec;
    int n2 = state->CachedGpuSolverDenseN2;

    if (dense_evec != NULL && state->CachedGpuSolverDenseOnDevice) {
        size_t evec_count = ClusterNonCol_CheckedMulCount((size_t)n2, (size_t)n2,
                                                          "cached GPUSOLVER dense eigenvectors");

        /* Preserve the vectors for the final post-SCF scatter, then drop the
           mapping onto the arena segment (the arena itself keeps the device
           memory reserved until the pre-Force release). */
#pragma acc update self(dense_evec[0 : evec_count])
        ClusterNonCol_ArenaUnmap(dense_evec);
        state->CachedGpuSolverDenseOnDevice = 0;
    }
}

/* Reuse the host eigenvectors for the final force EDM before the legacy
   scatter releases them. Otherwise a capacity solve would end with four
   serial CPU sums over every occupied state and every sparse matrix entry. */
int Cluster_DFT_NonCol_MgpuCachedEDM(ClusterNonColState *state, int n, int size_H1, int *MP, double *ko,
                                   double *****EDM, double *elapsed)
{
    const int n2 = 2*n;
    const size_t count = (size_t)size_H1*4;
    int myid, valid = 0;
    double start, end;
    *elapsed = 0.0;
    if (!state->mgpu_host_dense) return 0;
    MPI_Comm_rank(mpi_comm_level1,&myid);
    if (myid==Host_ID)
        valid = (state->CachedGpuSolverDenseEVec != NULL &&
                 state->CachedGpuSolverDenseN2 == n2 &&
                 !state->CachedGpuSolverDenseOnDevice);
    MPI_Bcast(&valid,1,MPI_INT,Host_ID,mpi_comm_level1);
    if (!valid) return 0;
    if (count>INT_MAX) ClusterNonCol_AbortWithMessage("Post-SCF EDM exceeds MPI count limit");
    dtime(&start);
    const int previous = openmx_mgpu_scope_enter(1);
    ClusterNonCol_RootDMWorkspace_Ensure(state, n2,count);
    ClusterNonColRootDMWorkspace *ws=&state->root_dm_workspace;
    if (myid==Host_ID) {
        memset(ws->dm_buffer,0,count*sizeof(double));
        ClusterNonCol_DMEntryCache_Ensure(state, MP,n);
        ClusterNonColDMEntryCache *cache=&state->dm_entry_cache;
        if (cache->entry_count!=size_H1) ClusterNonCol_AbortWithMessage("Post-SCF EDM entry count mismatch");
        const int occupied=ClusterNonCol_PrecomputeOccupations(state->chemical, 1,n2,ko,ws->occ,ws->occ_e);
        if (occupied>0) {
            dcomplex *pm=ClusterNonCol_MallocArray(state, (size_t)n2*n2,sizeof(dcomplex),"host force EDM");
            if (!OpenMX_MgpuDensityHost(n2,occupied,ws->occ_e,state->CachedGpuSolverDenseEVec,pm))
                ClusterNonCol_AbortWithMessage(openmx_mgpu_host_error());
#pragma omp parallel for
            for (int p=0;p<size_H1;++p) {
                size_t ia=cache->basis0[p],ib=cache->basis1[p];
                ws->dm_buffer[p]=pm[ia+ib*n2].r;
                ws->dm_buffer[(size_t)size_H1+p]=pm[ia+n+(ib+n)*n2].r;
                ws->dm_buffer[(size_t)size_H1*2+p]=pm[ia+(ib+n)*n2].r;
                ws->dm_buffer[(size_t)size_H1*3+p]=pm[ia+(ib+n)*n2].i;
            }
            openmx_core_native_free(state->resources,pm);
        }
    }
    MPI_Bcast(ws->dm_buffer,(int)count,MPI_DOUBLE,Host_ID,mpi_comm_level1);
    ClusterNonCol_StoreEDMBuffer(myid,size_H1,MP,EDM,ws->dm_buffer);
    openmx_mgpu_scope_leave(previous);
    dtime(&end);
    *elapsed=end-start;
    return 1;
}

double Cluster_DFT_NonCol_ScatterGpuSolverCachedEVec(ClusterNonColState *state, int n2, int *is2, int *ie2, dcomplex *EVec1)
{
    int myid, numprocs;
    int valid = 0;
    double elapsed = 0.0;

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    if (myid == Host_ID) {
        valid = (state->CachedGpuSolverDenseEVec != NULL &&
                 state->CachedGpuSolverDenseN2 == n2);
    }
    MPI_Bcast(&valid, 1, MPI_INT, Host_ID, mpi_comm_level1);

    if (valid) {
        elapsed = ClusterNonCol_ScatterDenseEVecToLocal(state, myid, numprocs, n2, is2, ie2,
                                                        state->CachedGpuSolverDenseEVec,
                                                        state->CachedGpuSolverDenseOnDevice, EVec1);
    }

    ClusterNonCol_ReleaseGpuSolverCachedEVec(state, myid);

    return elapsed;
}

/* GPU GEMM wrappers (added by H.Kawai, ported from 3.9.9 GPU) */
static cublasHandle_t ClusterNonCol_CublasHandle(ClusterNonColState *state)
{
    /* One cached handle per selected device instead of a create/destroy pair
       around every GEMM (14 calls and a transpose per SCF iteration in the
       root dense path). */
    struct HandleCache { cublasHandle_t handle; int device; };
    struct HandleCache *cache=(struct HandleCache*)OpenMX_Resource_State(
        state->resources,"dense-gemm-handle",sizeof(struct HandleCache));
    int current_device = -1;

    wait_cudafunc(cudaGetDevice(&current_device));
    if (cache->handle != NULL && cache->device == current_device) {
        return cache->handle;
    }
    if (cache->handle != NULL) {
        OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,cache->handle));
        cache->handle = NULL;
    }
    OpenMXBlasWait(OpenMX_Resource_BlasCreate(state->resources,&cache->handle));
    cache->device = current_device;
    return cache->handle;
}

static int ClusterNonCol_GemmWorkspaceTurnRelease(void)
{
    /* Releasing the GEMMul8 workspace once the diagonalization is done keeps
       it from occupying the shared device through the grid/force phases of
       the SCF step; opt out with OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE=0
       (falls back to the band-path knob for a single switch). */
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_GEMMUL8_TURN_RELEASE, openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1));
}

/* Persistent cuSOLVER state for the root dense zheevx.  The shared
   gpusolver_Syevdx_Complex_openacc helper creates a fresh handle, stream and
   multi-GiB device workspace on every call; at one call per SCF iteration
   that churn is pure overhead, so cache them across iterations instead. */

static void ClusterNonCol_GpuEigenCtx_Release(ClusterNonColState *state)
{
    ClusterNonColGpuEigenCtx *ctx = &state->gpu_eigen_ctx;

    if (!ctx->inited) return;

    if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    if (ctx->d_info != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_info));
    openmx_core_native_free(state->resources,ctx->h_work);
    OpenMXSolverWait(OpenMX_Resource_SolverDestroy(state->resources,ctx->handle));
    wait_cudafunc(OpenMX_Resource_StreamDestroy(state->resources,ctx->stream));
    memset(ctx, 0, sizeof(*ctx));
}

static void ClusterNonCol_RefineRelease(ClusterNonColState *state);

/* Pre-Force release: the dense arena and the cached zheevdx workspace can
   hold many GiB of the shared device between SCF cycles; return them before
   Force() runs. */
void Cluster_DFT_NonCol_Release_GPU_Solver(ClusterNonColState *state)
{
    ClusterNonCol_DenseArena_Release(state);
    ClusterNonCol_GpuEigenCtx_Release(state);
    ClusterNonCol_RefineRelease(state);
}

static ClusterNonColGpuEigenCtx *ClusterNonCol_GpuEigenCtx_Get(ClusterNonColState *state)
{
    ClusterNonColGpuEigenCtx *ctx = &state->gpu_eigen_ctx;
    int current_device = -1;

    wait_cudafunc(cudaGetDevice(&current_device));
    if (ctx->inited && ctx->device != current_device) {
        ClusterNonCol_GpuEigenCtx_Release(state);
    }
    if (!ctx->inited) {
        OpenMXSolverWait(OpenMX_Resource_SolverCreate(state->resources,&ctx->handle));
        wait_cudafunc(OpenMX_Resource_StreamCreate(state->resources,&ctx->stream,cudaStreamNonBlocking));
        OpenMXSolverWait(cusolverDnSetStream(ctx->handle, ctx->stream));
        wait_cudafunc(OpenMX_Resource_GpuMalloc(state->resources,(void **)&ctx->d_info,sizeof(int32_t)));
        ctx->device = current_device;
        ctx->inited = 1;
    }
    return ctx;
}

/* Ensure the cached zheevdx workspaces cover an (n, maxn) solve.  A_dev and
   W_dev are DEVICE pointers.  Returns 0 (with *need_bytes_out set) when the
   device workspace cannot be allocated, leaving the context consistent; the
   GPU-diag preflight uses this to reserve the full-range workspace up front
   at the size cusolver actually reports. */
static int ClusterNonCol_EigenWorkspace_TryEnsure(ClusterNonColState *state, void *A_dev, double *W_dev, int n, int maxn,
                                                  size_t *need_bytes_out)
{
    ClusterNonColGpuEigenCtx *ctx = ClusterNonCol_GpuEigenCtx_Get(state);
    cusolverEigMode_t const   jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t const    uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t const  range = (n == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;
    double vl = 0.0, vu = 0.0;
    int64_t h_meig = 0;
    size_t d_bytes = 0;
    size_t h_bytes = 0;

    if (need_bytes_out != NULL) *need_bytes_out = 0;
    if (ctx->last_n == n && ctx->last_maxn == maxn) return 1;

    OpenMXSolverWait(cusolverDnXsyevdx_bufferSize(ctx->handle, NULL, jobz, range, uplo, n, CUDA_C_64F, A_dev, n,
                                               &vl, &vu, 1L, (int64_t)maxn, &h_meig, CUDA_R_64F, W_dev,
                                               CUDA_C_64F, &d_bytes, &h_bytes));

    if (ctx->d_work_bytes < d_bytes) {
        if (ctx->d_work != NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
        ctx->d_work = NULL;
        ctx->d_work_bytes = 0;
        if (0 < d_bytes && ClusterNonCol_TryDeviceMalloc(state, &ctx->d_work, d_bytes) != cudaSuccess) {
            if (need_bytes_out != NULL) *need_bytes_out = d_bytes;
            return 0;
        }
        ctx->d_work_bytes = d_bytes;
    }
    if (ctx->h_work_bytes < h_bytes) {
        openmx_core_native_free(state->resources,ctx->h_work);
        ctx->h_work = ClusterNonCol_MallocArray(state, h_bytes, 1u, "cuSOLVER host workspace");
        ctx->h_work_bytes = h_bytes;
    }
    ctx->last_n = n;
    ctx->last_maxn = maxn;
    return 1;
}

/* In-place zheevx on OpenACC-present data: the eigenvectors land in the first
   maxn columns of A and ko[1..maxn] receives the eigenvalues shifted by one,
   exactly like EigenBand_lapack_openacc.  Workspace sizes are re-queried only
   when the problem size changes. */
static int ClusterNonCol_ZheevdxPresent(ClusterNonColState *state, dcomplex *A, double *W, int n, int maxn)
{
    ClusterNonColGpuEigenCtx *ctx = ClusterNonCol_GpuEigenCtx_Get(state);
    cusolverEigMode_t const   jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t const    uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t const  range = (n == maxn) ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;
    double vl = 0.0, vu = 0.0;
    int64_t h_meig = 0;
    int32_t info = 0;

#pragma acc data      present(A[0 : (size_t)n * (size_t)n], W[0 : n + 1])
#pragma acc host_data use_device(A, W)
    {
        size_t need_bytes = 0;

        if (!ClusterNonCol_EigenWorkspace_TryEnsure(state, A, W, n, maxn, &need_bytes)) {
            info=1;
        } else {
            OpenMXSolverWait(cusolverDnXsyevdx(ctx->handle, NULL, jobz, range, uplo, n, CUDA_C_64F, A, n, &vl, &vu,
                                   1L, (int64_t)maxn, &h_meig, CUDA_R_64F, W, CUDA_C_64F, ctx->d_work,
                                   ctx->d_work_bytes, ctx->h_work, ctx->h_work_bytes, ctx->d_info));
            wait_cudafunc(cudaMemcpyAsync(&info,ctx->d_info,sizeof(info),cudaMemcpyDeviceToHost,ctx->stream));
            wait_cudafunc(cudaStreamSynchronize(ctx->stream));
        }
    }

    if (info<0) ClusterNonCol_AbortWithMessage("Invalid argument to ClusterNonCol_ZheevdxPresent.");
    if (info!=0 || h_meig!=maxn) return 0;
    int bad=0;
    const size_t count=(size_t)n*maxn;
#pragma acc parallel loop present(W[0:n+1], A[0:count]) reduction(max:bad)
    for (size_t k=0;k<count;k++) {
        if (!isfinite(A[k].r) || !isfinite(A[k].i) || (k<(size_t)maxn && !isfinite(W[k]))) bad=1;
    }
    if (bad) return 0;
#pragma acc serial present(W[0:n+1])
    {
        for (int i=maxn;i>=1;i--) W[i]=W[i-1];
        for (int i=maxn+1;i<=n;i++) W[i]=1.0e5;
    }
    return 1;
}

/* The refined FP32 eigensolver (eigen_refine_gpu.c) in the root dense path.

   OPENMX_EIGEN_REFINE=K (0: off): every step of an SCF cycle solves the
   Hamiltonian eigenproblem for all 2n pairs in FP32 (or starts from the
   previous step's vectors) and refines the MaxN wanted ones by K steps.
   Unset, K = 2 on GPUs whose FP64 throughput is a small fraction of their
   FP32 one (cudaDevAttrSingleToDoublePrecisionPerfRatio of at least 8:
   GeForce, RTX PRO 6000 Blackwell and the like report 32 or 64, A100 and
   H100 2), as long as the complex GEMMul8 products are on; the root rank's
   device decides for all ranks.  On an RTX 5080 with 18 ranks,
   sidia333_nc_cluster (2n = 5616) took 197.9 s instead of 247.4 s before
   the warm start, the eigensolver 847 ms instead of 3183 ms per step, with
   the same SCF steps and Utot 1e-12 Ha off.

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
   products fell back to plain cuBLAS FP64 ends for the rest of the run.
   Orbital optimization (Cnt_switch) keeps the FP64 eigensolver. */

/* every rank, once, before the first root dense solve: OPENMX_EIGEN_REFINE,
   or the default the root rank's device implies, for all ranks alike */
static void ClusterNonCol_RefineConfigure(ClusterNonColState *state)
{
    ClusterNonColRefineState *st = &state->refine;
    int myid, config[2] = {0, 0};   /* iterations, FP32:FP64 ratio when defaulted on */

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

/* the steps of the refinement, 0 when it is off or not configured yet */
static int ClusterNonCol_RefineIterations(ClusterNonColState *state)
{
    return (openmx_fp32_enabled() && 0 < state->refine.iterations) ? state->refine.iterations : 0;
}

static void ClusterNonCol_RefineRelease(ClusterNonColState *state)
{
    openmx_eigen_refine_state_release(&state->refine_state);
    openmx_eigen_refine_device_release(&state->refine_dev);
}

/* every rank, before each root dense solve: a new SCF cycle starts refined.
   The last step scf.maxIter allows is always FP64, as the energy density
   matrix after the SCF comes from it whether the SCF converged or not.
   Orbital optimization (Cnt_switch) restarts the step count within a cycle
   and has stop rules of its own, so it keeps the FP64 eigensolver. */
static void ClusterNonCol_RefineBeginSolve(ClusterNonColState *state, int SCF_iter, int n2)
{
    ClusterNonColRefineState *st = &state->refine;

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
    ClusterNonColRefineState *st = &state->refine;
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

/* The refined solve of A (n x n complex, present): see eigen_refine_gpu.h
   for the buffers (fp32, region, x) and the warm start; on success the
   refined vectors are in the first maxn columns of A and W[1..maxn] holds
   the refined eigenvalues, as in ClusterNonCol_ZheevdxPresent.  Returns 1,
   0 (A still holds the Hermitian matrix: the caller solves it in FP64,
   *persistent says for how long), or -1 when the warm start found the
   previous vectors too far from A (nothing changed). */
static cudaError_t ClusterNonCol_RefineDeviceMalloc(void *context, void **ptr, size_t bytes)
{
    return ClusterNonCol_TryDeviceMalloc((ClusterNonColState *)context, ptr, bytes);
}
static void *ClusterNonCol_RefineHostAllocate(void *context, size_t count, size_t bytes, const char *label)
{
    return ClusterNonCol_MallocArray((ClusterNonColState *)context, count, bytes, label);
}

static int ClusterNonCol_RefinedEigenPresent(ClusterNonColState *state, dcomplex *A, double *W, int n, int maxn, int iterations, void *fp32,
                                             size_t region, dcomplex *x, int transient, int warm, int *persistent)
{
    ClusterNonColGpuEigenCtx *ctx = ClusterNonCol_GpuEigenCtx_Get(state);
    EigenRefineDevice *dev = &state->refine_dev;
    EigenRefineProblem pb;
    EigenRefineReport rep;
    ClusterNonColOccupationCtx occ = {0.0};
    double *e0 = (double *)ClusterNonCol_MallocArray(state, (size_t)n, sizeof(double), "refinement eigenvalues");
    double *f0 = (double *)ClusterNonCol_MallocArray(state, (size_t)n, sizeof(double), "refinement occupations");
    int rc;

    dev->cublas = ClusterNonCol_CublasHandle(state);
    dev->cusolver = ctx->handle;
    dev->stream = ctx->stream;
    dev->d_work = &ctx->d_work;
    dev->d_work_bytes = &ctx->d_work_bytes;
    dev->h_work = &ctx->h_work;
    dev->h_work_bytes = &ctx->h_work_bytes;
    dev->d_info = ctx->d_info;
    dev->allocation_context = state;
    dev->try_malloc_owned = ClusterNonCol_RefineDeviceMalloc;
    dev->resources = state->resources;
    dev->host_malloc_owned = ClusterNonCol_RefineHostAllocate;

    memset(&pb, 0, sizeof(pb));
    pb.cplx = 1;
    pb.n = n;
    pb.maxn = maxn;
    pb.iterations = iterations;
    pb.a = acc_deviceptr(A);
    pb.w = (double *)acc_deviceptr(W) + 1;
    pb.fp32 = fp32;
    pb.region = region;
    pb.x = x;
    pb.transient = transient;
    pb.warm = warm;
    pb.defaulted = state->refine.defaulted;
    pb.occupation = ClusterNonCol_RefineFermi;
    pb.occupation_ctx = &occ;

    *persistent = 0;
    rc = openmx_eigen_refine_prepare(&state->refine_state, dev, &pb, e0, &rep);
    if (rc == 1) {
        ClusterNonCol_RefineOccupations(e0, n, maxn, f0, &occ.mu);
        rc = openmx_eigen_refine_finish(&state->refine_state, dev, &pb, f0, &rep);
    }
    openmx_core_native_free(state->resources,e0);
    openmx_core_native_free(state->resources,f0);
    *persistent = rep.persistent;
    if (rc == 1 && 3 <= level_stdout) {
        printf("<Cluster_DFT_NonCol> refinement step %d of %d columns: max |r| %.1e, max |s| %.1e, delta %.1e; "
               "Rayleigh-Ritz in %d partially occupied clusters (largest %d, chained within %.1e)\n",
               iterations, rep.columns, rep.max_r, rep.max_s, rep.delta, rep.rr_clusters, rep.rr_largest, rep.chain);
        fflush(stdout);
    }
    return rc;
}

static void ClusterNonCol_GEMMul8Dgemm_OpenACC(ClusterNonColState *state, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
                                               int k, double const * A, double const * B, double * C)
{
    const int lda = transa == CUBLAS_OP_N ? m : k;
    const int ldb = transb == CUBLAS_OP_N ? k : n;
    cublasHandle_t handle = ClusterNonCol_CublasHandle(state);

#pragma acc data      present(A[0 : (size_t)m * k], B[0 : (size_t)k * n], C[0 : (size_t)m * n])
#pragma acc host_data use_device(A, B, C)
    {
        double const alpha = 1.0;
        double const beta  = 0.0;

        OpenMXBlasWait(openmx_gemmul8Dgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m));
    }
}

static void ClusterNonCol_GEMMul8Zgemm_OpenACC(ClusterNonColState *state, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
                                               int k, dcomplex const * A, dcomplex const * B, dcomplex * C)
{
    const int lda = transa == CUBLAS_OP_N ? m : k;
    const int ldb = transb == CUBLAS_OP_N ? k : n;
    cublasHandle_t handle = ClusterNonCol_CublasHandle(state);

#pragma acc data      present(A[0 : (size_t)m * k], B[0 : (size_t)k * n], C[0 : (size_t)m * n])
#pragma acc host_data use_device(A, B, C)
    {
        cuDoubleComplex const alpha = make_cuDoubleComplex(1.0, 0.0);
        cuDoubleComplex const beta  = make_cuDoubleComplex(0.0, 0.0);

        OpenMXBlasWait(openmx_gemmul8Zgemm(handle, transa, transb, m, n, k, &alpha, (cuDoubleComplex const *)A, lda,
                                          (cuDoubleComplex const *)B, ldb, &beta, (cuDoubleComplex *)C, m));
    }
}

/* OPENMX_CLUSTER_PROFILE=1 (as in Cluster_DFT_Col.c): cumulative wall time of
   the phases of the root dense solve on its owner rank, one NCCLUSTERPROF
   line per solve: the transformed overlap (rebuilt at SCF_iter 1 and after a
   size change), the gather of the Hamiltonian blocks, the forward transform
   with the assembly of Hs2, the eigensolver, the back transform, the
   release (eigenvalue download, remapping and the release of the GEMMul8
   workspace) and the density matrices.  The device is synchronized around
   each phase, so the times are not those of an unprofiled run. */

static int ClusterNonCol_ProfileEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_PROFILE, 0);
}

/* charges the time since *t0 to phase (none if negative) after synchronizing
   the device, and restarts *t0 */
static void ClusterNonCol_ProfileLap(ClusterNonColState *state, int phase, double *t0)
{
    double now;

    wait_cudafunc(cudaDeviceSynchronize());
    now = MPI_Wtime();
    if (0 <= phase) state->prof[phase] += now - *t0;
    *t0 = now;
}

static void ClusterNonCol_ProfileReport(ClusterNonColState *state, int myid, int n2, int MaxN, double dm_seconds)
{
    if (myid != Host_ID || !ClusterNonCol_ProfileEnabled()) return;

    state->prof[NCPROF_DM] += dm_seconds;
    state->prof_solves++;
    printf("NCCLUSTERPROF rank=%d solves=%ld n2=%d maxn=%d overlap=%.6f gather=%.6f forward=%.6f eigen=%.6f "
           "back=%.6f release=%.6f dm=%.6f (s, cumulative)\n",
           myid, state->prof_solves, n2, MaxN, state->prof[NCPROF_OVERLAP],
           state->prof[NCPROF_GATHER], state->prof[NCPROF_FORWARD], state->prof[NCPROF_EIGEN],
           state->prof[NCPROF_BACK], state->prof[NCPROF_RELEASE], state->prof[NCPROF_DM]);
    fflush(stdout);
}

/* OPENMX_GEMM_SAMPLE_DIR=<existing directory>, as in Cluster_DFT_Col.c: writes
   the transformed Hamiltonian the eigensolver receives, Hs2 (n2 x n2 complex,
   column-major, real and imaginary parts interleaved), for the SCF steps
   listed in OPENMX_GEMM_SAMPLE_ITERS (comma separated, default "1"), as
   Hs2_scf<step>.bin.  The files feed the offline eigensolver precision study
   tests/eigen_precision_probe.cu.  Returns 1 when it wrote a file. */
static int ClusterNonCol_SampleHamiltonian(int SCF_iter, dcomplex *Hs2, int n2, int MaxN)
{
    const char *dir = openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_DIR);
    const char *list = openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_ITERS);
    size_t count = (size_t)n2 * (size_t)n2;
    char path[4096];
    int wanted = 0;
    FILE *fp;

    if (dir == NULL || dir[0] == '\0') return 0;
    if (list == NULL || list[0] == '\0') list = "1";

    while (*list != '\0' && !wanted) {
        char *end;
        long step = strtol(list, &end, 10);
        if (end == list) break;
        wanted = (step == SCF_iter);
        list = (*end == ',') ? end + 1 : end;
    }
    if (!wanted) return 0;

#pragma acc update self(Hs2[0 : count]) if_present
    snprintf(path, sizeof(path), "%s/Hs2_scf%03d.bin", dir, SCF_iter);
    fp = fopen(path, "wb");
    if (fp == NULL || fwrite(Hs2, sizeof(dcomplex), count, fp) != count || fclose(fp) != 0) {
        char msg[4200];
        snprintf(msg, sizeof(msg), "Cluster_DFT_NonCol.c: could not write the sampled matrix %s", path);
        ClusterNonCol_AbortWithMessage(msg);
    }
    printf("<Cluster_DFT_NonCol> sampled %s (n2=%d, MaxN=%d)\n", path, n2, MaxN);
    fflush(stdout);
    return 1;
}

/* Back transform of the root dense solve, on device pointers.  On entry the
   n2 x n2 segment zv holds the eigenvectors of the transformed problem in
   its first MaxN columns; on return it holds dense_evec, state l in the
   original basis on row l,

       dense_evec[l + i n2] = sum_j zv[j + l n2] Ss2[i + j n2],   l < MaxN,

   and zeros on the rows from MaxN on.  Ss2 = diag(S, S) carries the real
   transformed overlap S (n x n) on both spin blocks, so a complex GEMM
   against the n2 x n2 Ss2 does four times the work of the product.  Here
   the vectors are transposed into vt (MaxN x n2); the real view of vt
   (2 MaxN x n2, the real and imaginary parts of a state on consecutive
   rows) times S^T is the real view of a spin half of dense_evec, one real
   GEMM per half.  Being real GEMMs, they follow the GEMMul8 settings of the
   real products (OPENMX_GEMMUL8_NUM_MOD_D, _FASTMODE_D, _DISABLE_D), like
   the forward transform; the complex settings (_Z) no longer apply here. */
static void ClusterNonCol_BackTransform(ClusterNonColState *state, dcomplex *zv, dcomplex *vt, double const *S, int n, int n2, int MaxN)
{
    cublasHandle_t handle = ClusterNonCol_CublasHandle(state);
    cuDoubleComplex const one  = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex const zero = make_cuDoubleComplex(0.0, 0.0);
    double const alpha = 1.0;
    double const beta  = 0.0;

    /* vt = zv(:, 0:MaxN)^T; the second operand (zv again, scaled by 0) only
       completes the call */
    if (!openmx_gpu_transform(OPENMX_GPU_TRANSPOSE,1,MaxN,n2,zv,n2,NULL,0,vt,MaxN,0,0.0))
    OpenMXBlasWait(cublasZgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, MaxN, n2, &one, (cuDoubleComplex const *)zv, n2,
                              &zero, (cuDoubleComplex const *)zv, n2, (cuDoubleComplex *)vt, MaxN));

    if (MaxN < n2) {
        /* the rows of the unsolved states are never computed; clear them so
           no consumer ever sees stale values */
if (!openmx_gpu_transform(OPENMX_GPU_ZERO,1,n2-MaxN,n2,NULL,0,NULL,0,(dcomplex*)zv+MaxN,n2,0,0.0)) {
#pragma acc parallel loop collapse(2) deviceptr(zv)
        for (int col = 0; col < n2; col++) {
            for (int row = MaxN; row < n2; row++) {
                zv[(size_t)row + (size_t)col * (size_t)n2].r = 0.0;
                zv[(size_t)row + (size_t)col * (size_t)n2].i = 0.0;
            }
        }
}

    }

    for (int half = 0; half < 2; half++) {
        size_t const col = (size_t)half * (size_t)n;

        OpenMXBlasWait(openmx_gemmul8Dgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 2 * MaxN, n, n, &alpha,
                                          (double const *)vt + 2 * (size_t)MaxN * col, 2 * MaxN, S, n, &beta,
                                          (double *)zv + 2 * (size_t)n2 * col, 2 * n2));
    }
}
