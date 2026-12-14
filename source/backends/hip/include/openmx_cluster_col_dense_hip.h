/* Private to Cluster_DFT_Col.c. Included after the shared declarations. */

/* OPENMX_GEMMUL8_FORWARD_UNBLOCKED (the NVIDIA name and parsing: on unless
   the value starts with a character other than '1'): the two products of
   the forward transform take the full GEMMul8 workspace when the device has
   room for it; 0 restores the capped products of the blocked path. */
static int ClusterCol_ForwardUnblocked(ClusterColState *state)
{
    (void)state;
    return openmx_env_flag_at(OPENMX_ENV_GEMMUL8_FORWARD_UNBLOCKED, 1);
}

/* OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE (unset: OPENMX_BAND_GEMMUL8_TURN_RELEASE;
   both unset: 1, including APUs): at the
   end of each root dense solve the owner releases all of its GEMMul8
   workspaces (1), so that the grid stages of the SCF step find that memory
   on a GPU shared by many ranks, or only the scratch above the cap of the
   blocked path (0), keeping the capped workspace for the next solve. */
static int ClusterCol_GemmWorkspaceTurnRelease(void)
{
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_GEMMUL8_TURN_RELEASE, openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1));
}

/* the owner, after the solves of a root dense path (their streams done) */
static void ClusterCol_GemmWorkspaceTurnEnd(void)
{
    const int    release = ClusterCol_GemmWorkspaceTurnRelease();
    const size_t held = openmx_gemmul8WorkspaceBytes();

    if (release) openmx_gemmul8ReleaseWorkspaces();
    else openmx_gemmul8TrimWorkspaces();
    if (ClusterCol_GpuVerbose()) {
        printf("<Cluster_DFT_Col> end of the dense solve: %s GEMMul8 workspaces, %.1f of %.1f MiB returned "
               "(OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE=%d)\n", release ? "released the" : "trimmed the",
               (double)(held - openmx_gemmul8WorkspaceBytes()) / (1024.0 * 1024.0),
               (double)held / (1024.0 * 1024.0), release);
        fflush(stdout);
    }
}

/* OPENMX_CLUSTER_GPU_RETAIN_SCRATCH, after an SCF solve (mode "scf"; its
   density matrix is done by then): unset or nonzero keeps the owner's
   scratch for the next step (the default here: the admission of every step
   counts it as resident, and Set_Density_Grid_GPU returns only library
   workspaces under pressure); 0 returns it after every SCF step; "auto"
   returns it when it is at least 512 MiB and less than half of the device is
   free (the default of the NVIDIA version).  The scratch is d_H, d_tmp
   (whose latest eigenvectors the density matrix has used), the refined
   solve's device workspace, and the warm-start bases, which wait on the
   host for the next step (ClusterCol_RefineParkBases); the transformed
   overlap d_S and d_W stay, and the admission of the next step allocates the
   scratch again (ClusterCol_TryEnsureMatrixCapacity). */
static void ClusterCol_TrimScratch(ClusterColState *state)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    const char *retain = openmx_env_at(OPENMX_ENV_CLUSTER_GPU_RETAIN_SCRATCH);
    const int automatic = (retain != NULL && strcasecmp(retain, "auto") == 0);
    size_t panel, bytes, free_bytes = 0, total_bytes = 0;
    int device = -1;

    if (!automatic && openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_RETAIN_SCRATCH, 1)) return;
    if (!ctx->initialized || ctx->matrix_dim <= 0) return;
    if (hipGetDevice(&device) != hipSuccess || device != ctx->device_id) return;
    panel = sizeof(double) * (size_t)ctx->matrix_dim * (size_t)ctx->matrix_dim;
    bytes = (ctx->d_H != NULL ? panel : 0) + (ctx->d_tmp != NULL ? panel : 0) + ctx->d_work_bytes;
    for (int spin = 0; spin < 2; spin++) {
        if (state->refine_x[spin] != NULL)
            bytes += sizeof(double) * (size_t)state->refine_x_n * (size_t)state->refine_x_n;
    }
    if (bytes == 0) return;
    if (automatic && (bytes < 512ULL * 1024ULL * 1024ULL || OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != 0 ||
                      total_bytes / 2 <= free_bytes)) return;

    wait_hipfunc(hipStreamSynchronize(ctx->stream));
    ClusterCol_RefineParkBases(state);
    if (ctx->d_H != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_work != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    ctx->d_H = ctx->d_tmp = NULL;
    ctx->d_work = NULL;
    ctx->d_work_bytes = 0;
    state->DeviceEvecSpin = -1;   /* the density matrix used them already */
    if (ClusterCol_GpuVerbose()) {
        printf("<Cluster_DFT_Col> Released %.1f MiB of SCF scratch; retained the transformed overlap (n=%d).\n",
               (double)bytes / (1024.0 * 1024.0), ctx->matrix_dim);
        fflush(stdout);
    }
}

/* The eigenpairs of the transformed Hamiltonian in d_H and their back
   transform into C, on the owner.  shared: another dense owner solves on
   this device at the same time (two spin worlds on one GPU), so the forward
   transform keeps to the capped GEMMul8 workspace, as the refined solve's
   products do (EigenRefineDevice.shared). */
static void ClusterCol_GpuSolver_SolveHamiltonianDevice(ClusterColState *state, int n, int maxn, double *ko_spin, double *C, int spin,
                                                        int shared)
{
    /* OPENMX_CLUSTER_PROFILE=1: besides the CLUSTER_PROFILE line of each SCF
       step, the cumulative wall time of the phases of this rank's solves,
       one CLUSTERPROF line per solve in the form of the NVIDIA version
       (forward transform, eigensolver, back transform, eigenvector download;
       its error indicator does not exist here and stays 0).  The stream is
       synchronized around each phase. */

    const ClusterColDetailTimers before = state->detail_timers;
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t dense_count = ClusterCol_CheckedMulCount((size_t)n,(size_t)n,"Hamiltonian");
    size_t evec_count = ClusterCol_CheckedMulCount((size_t)n,(size_t)maxn,"eigenvectors");
    size_t evec_bytes = ClusterCol_CheckedMulCount(evec_count,sizeof(double),"eigenvector bytes");
    double alpha = 1.0;
    double beta = 0.0;
    double stime = 0.0;

    /* Small products do not amortize the INT8 conversion/launch overhead.
       The bridge retains scf.gemmul8.enable and its memory-safe fallback. */
    int use_gemm = n >= 2048 && (openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_GEMM, 1));
    /* The forward products take the full GEMMul8 workspace when the device
       has room for it beyond the solve reserve (openmx_gemmul8DgemmUnblocked,
       which otherwise takes the capped workspace at the same precision):
       under the 256 MiB cap every block of a blocked product rescales its
       operands (in the NVIDIA version the transform went from 810 to 421 ms
       at n = 13000 on an A100).  The results are those of the capped
       products bit for bit while the full workspace fits the cap.  The
       scratch goes right after the transform: the eigensolvers allocate
       their own workspaces (MAGMA inside its call, rocSOLVER in the refined
       solve), which the memory admission budgets without it. */
    int unblocked = use_gemm && !shared && ClusterCol_ForwardUnblocked(state);

    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim==n)){
        ClusterCol_AbortWithMessage("Transformed overlap is not ready in Cluster_DFT_Col.c.");
    }

    if (state->detail_timers.active) dtime(&stime);
    if (use_gemm) {
        wait_hipfunc(ClusterCol_SymmetrizeLower_HIP(n,ctx->d_H,ctx->stream));
        if (unblocked) {
            OpenMXBlasWait(openmx_gemmul8DgemmUnblocked(ctx->hipblas,HIPBLAS_OP_N,HIPBLAS_OP_N,n,n,n,
                                                      &alpha,ctx->d_H,n,ctx->d_S,n,&beta,ctx->d_tmp,n));
            OpenMXBlasWait(openmx_gemmul8DgemmUnblocked(ctx->hipblas,HIPBLAS_OP_T,HIPBLAS_OP_N,n,n,n,
                                                      &alpha,ctx->d_S,n,ctx->d_tmp,n,&beta,ctx->d_H,n));
            wait_hipfunc(hipStreamSynchronize(ctx->stream));
            openmx_gemmul8TrimWorkspaces();
        }
        else {
            OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas,HIPBLAS_OP_N,HIPBLAS_OP_N,n,n,n,
                                             &alpha,ctx->d_H,n,ctx->d_S,n,&beta,ctx->d_tmp,n));
            OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas,HIPBLAS_OP_T,HIPBLAS_OP_N,n,n,n,
                                             &alpha,ctx->d_S,n,ctx->d_tmp,n,&beta,ctx->d_H,n));
        }
    }
    else {
        OpenMXBlasWait(hipblasDsymm(ctx->hipblas,HIPBLAS_SIDE_LEFT,HIPBLAS_FILL_MODE_LOWER,n,n,
                                  &alpha,ctx->d_H,n,ctx->d_S,n,&beta,ctx->d_tmp,n));
        OpenMXBlasWait(hipblasDgemm(ctx->hipblas,HIPBLAS_OP_T,HIPBLAS_OP_N,n,n,n,
                                  &alpha,ctx->d_S,n,ctx->d_tmp,n,&beta,ctx->d_H,n));
    }
    if (state->detail_timers.active) {
        wait_hipfunc(hipStreamSynchronize(ctx->stream));
        ClusterCol_DetailTimer_Add(state, &state->detail_timers.h_transform_gemm, stime);
    }

    {
        int refined = 0;

        if (0 <= spin && state->refine.last_refined) {
            double rstime = 0.0;

            if (state->detail_timers.active) dtime(&rstime);
            refined = ClusterCol_RefinedEigenDevice(state, spin, n, maxn, ko_spin);
            if (state->detail_timers.active) ClusterCol_DetailTimer_Add(state, &state->detail_timers.syevdx, rstime);
            if (!refined) {
                /* the products' full-size scratch goes before the FP64 solve */
                wait_hipfunc(hipStreamSynchronize(ctx->stream));
                openmx_gemmul8TrimWorkspaces();
            }
        }
        if (!refined) ClusterCol_GpuSolver_EigenDevice_Hip(state, ctx->d_H,n,maxn,ko_spin+1,&state->detail_timers.syevdx);
    }

    if (state->detail_timers.active) dtime(&stime);
    if (use_gemm) {
        OpenMXBlasWait(openmx_gemmul8Dgemm(ctx->hipblas,HIPBLAS_OP_T,HIPBLAS_OP_T,maxn,n,n,
                                      &alpha,ctx->d_H,n,ctx->d_S,n,&beta,ctx->d_tmp,maxn));
    }
    else {
        OpenMXBlasWait(hipblasDgemm(ctx->hipblas,HIPBLAS_OP_T,HIPBLAS_OP_T,maxn,n,n,
                                  &alpha,ctx->d_H,n,ctx->d_S,n,&beta,ctx->d_tmp,maxn));
    }
    if (state->detail_timers.active) {
        wait_hipfunc(hipStreamSynchronize(ctx->stream));
        ClusterCol_DetailTimer_Add(state, &state->detail_timers.backtransform, stime);
        dtime(&stime);
    }
    wait_hipfunc(hipMemcpyAsync(C,ctx->d_tmp,evec_bytes,hipMemcpyDeviceToHost,ctx->stream));
    wait_hipfunc(hipStreamSynchronize(ctx->stream));
    if (state->detail_timers.active) {
        const ClusterColDetailTimers *t = &state->detail_timers;
        int rank;

        ClusterCol_DetailTimer_Add(state, &state->detail_timers.evec_copyout, stime);
        state->profile_seconds[0] += t->h_transform_gemm - before.h_transform_gemm;
        state->profile_seconds[1] += t->syevdx - before.syevdx;
        state->profile_seconds[2] += t->backtransform - before.backtransform;
        state->profile_seconds[3] += t->evec_copyout - before.evec_copyout;
        state->profile_solves++;
        MPI_Comm_rank(mpi_comm_level1,&rank);
        printf("CLUSTERPROF rank=%d solves=%ld n=%d forward=%.6f eigen=%.6f back=%.6f evec_d2h=%.6f "
               "indicator=%.6f (s, cumulative)\n",
               rank,state->profile_solves,n,state->profile_seconds[0],state->profile_seconds[1],state->profile_seconds[2],state->profile_seconds[3],0.0);
        fflush(stdout);
    }
}

static void ClusterCol_GpuSolver_SolveHamiltonian(ClusterColState *state, int n, int maxn, const double *H, double *ko_spin, double *C)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t dense_count = ClusterCol_CheckedMulCount((size_t)n,(size_t)n,"Hamiltonian");
    size_t matrix_bytes = ClusterCol_CheckedMulCount(dense_count,sizeof(double),"Hamiltonian bytes");

    ClusterCol_GpuSolver_EnsureMatrixCapacity(state, n);
    wait_hipfunc(hipMemcpyAsync(ctx->d_H,H,matrix_bytes,hipMemcpyHostToDevice,ctx->stream));
    ClusterCol_GpuSolver_SolveHamiltonianDevice(state, n,maxn,ko_spin,C,-1,0);
}

static void ClusterCol_GEMMul8Dgemm_OpenMP(ClusterColState *state, hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,
                                            double const * A, double const * B, double * C)
{
    const int lda = transa == HIPBLAS_OP_N ? m : k;
    const int ldb = transb == HIPBLAS_OP_N ? k : n;
    ClusterCol_GpuSolver_Init(state);
#pragma omp target data map(present, alloc: A[0 : (size_t)m * k], B[0 : (size_t)k * n], C[0 : (size_t)m * n])
#pragma omp target data use_device_ptr(A, B, C)
    {
        double const alpha = 1.0;
        double const beta  = 0.0;
        OpenMXBlasWait(openmx_gemmul8Dgemm(state->gpusolver_ctx.hipblas, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m));
    }
}

static void ClusterCol_GpuSolver_CheckInfo(const char *where, int info)
{
    if (info != 0) {
        char msg[256];
        snprintf(msg, sizeof(msg), "%s failed in Cluster_DFT_Col.c: info=%d", where, info);
        ClusterCol_AbortWithMessage(msg);
    }
}

/* every rank, at the first SCF step of the root dense path: the states it
   solves.  The FP64 solve takes all n, as it always has; a refined one,
   whose FP32 solve yields all n eigenvalues anyway, refines the lowest
   (TZ - system_charge)/2 + max(400, 0.1 n) only -- the margin of the later
   steps -- which keeps its product blocks within the scratch d_tmp of the
   later steps instead of two n x n blocks of their own, and its products a
   fraction of n^3 (as the non-collinear solver does).
   OPENMX_EIGEN_REFINE_FIRST_ALL=1 (the global root's) refines all n.  The
   conditions are those of ClusterCol_RefineBeginSolve; serialized: the
   serialized spin mode, which keeps the FP64 eigensolver.  Collective on
   mpi_comm_level1: OPENMX_EIGEN_REFINE_MIN_N is read on each rank, so the
   ranks agree on the largest count, which sets MaxN and the partitions. */
static int ClusterCol_RefineFirstStepStates(ClusterColState *state, const char *mode, int n, double TZ, int SpinP_switch, int numprocs0,
                                            int serialized)
{
    double lumos = 0.1 * (double)n;
    int states = n, all_states = n;

    ClusterCol_RefineConfigure(state);
    if (!(strcasecmp(mode, "scf") != 0 || Solver != 2 || ClusterCol_RefineIterations(state) <= 0 ||
          state->refine.force_fp64 || Cnt_switch != 0 || state->scf_control->max_iterations <= 1 || cal_partial_charge ||
          xanes_calc != 0 || empty_occupation_flag != 0 || empty_states_flag != 0 || serialized || state->exact_exchange != NULL ||
          (SpinP_switch == 1 && numprocs0 == 1) || !openmx_eigen_refine_size_ok(n) ||
          state->refine.first_all)) {
        if (lumos < 400.0) lumos = 400.0;
        states = (int)((TZ - system_charge) / 2.0) + (int)lumos;
        if (n < states) states = n;
    }
    MPI_Allreduce(&states, &all_states, 1, MPI_INT, MPI_MAX, mpi_comm_level1);
    return all_states;
}

/* the states of a solve of the root dense path: first_states at the first
   SCF step (ClusterCol_RefineFirstStepStates), the occupied ones and a
   margin afterwards */
static int ClusterCol_GpuPathMaxN(int SCF_iter, const char *mode, double TZ, int n, int first_states)
{
    double lumos;
    int maxn;

    if (SCF_iter==1) return first_states;

    if      (strcasecmp(mode,"scf")==0)     lumos = (double)n*0.100;
    else if (strcasecmp(mode,"dos")==0)     lumos = (double)n*0.200;
    else if (strcasecmp(mode,"lcaoout")==0) lumos = (double)n*0.200;
    else if (strcasecmp(mode,"xanes")==0)   lumos = (double)n*0.200;
    else if (strcasecmp(mode,"diag")==0)    lumos = (double)n*0.200;
    else                                    lumos = (double)n*0.200;

    if (lumos<400.0) lumos = 400.0;
    maxn = (int)((TZ-system_charge)/2.0) + (int)lumos;
    if (n<maxn) maxn = n;
    if (cal_partial_charge) maxn = n;
    return maxn;
}

static void ClusterCol_SetMaxNAndPartitions(int SCF_iter, const char *mode, double TZ, int n, int numprocs1,
                                            int first_states, int *MaxN, int *is2, int *ie2)
{
    int ID;
    double av_num;

    *MaxN = ClusterCol_GpuPathMaxN(SCF_iter,mode,TZ,n,first_states);

    if (numprocs1<=*MaxN){
        av_num = (double)(*MaxN)/(double)numprocs1;
        for (ID=0; ID<numprocs1; ID++){
            is2[ID] = (int)(av_num*(double)ID) + 1;
            ie2[ID] = (int)(av_num*(double)(ID+1));
        }
        is2[0] = 1;
        ie2[numprocs1-1] = *MaxN;
    }
    else{
        for (ID=0; ID<*MaxN; ID++){
            is2[ID] = ID + 1;
            ie2[ID] = ID + 1;
        }
        for (ID=*MaxN; ID<numprocs1; ID++){
            is2[ID] = 1;
            ie2[ID] = 0;
        }
    }
}

static void ClusterCol_DistributeDenseEvec(ClusterColState *state, int n, int maxn, int myid1, int numprocs1, int *is2, int *ie2,
                                           MPI_Comm comm, const double *dense_evec, double *EVec1)
{
    const int root = 0;
    const int tag = 996;
    int max_count = 0;

    if (myid1==root){
        double *send_buf = NULL;

        for (int id=0; id<numprocs1; id++){
            int states = ie2[id] - is2[id] + 1;
            int count;
            if (states<0) states = 0;
            if (states && n > INT_MAX / states)
                ClusterCol_AbortWithMessage("Dense eigenvector MPI count exceeds INT_MAX.");
            count = n * states;
            if (max_count<count) max_count = count;
        }

        if (0<max_count){
            send_buf = (double*)ClusterCol_MallocArray(state, (size_t)max_count,sizeof(double),
                                                       "dense eigenvector send buffer");
        }

        for (int id=0; id<numprocs1; id++){
            int states = ie2[id] - is2[id] + 1;
            int count;
            double *dst;

            if (states<0) states = 0;
            if (states && n > INT_MAX / states)
                ClusterCol_AbortWithMessage("Dense eigenvector MPI count exceeds INT_MAX.");
            count = n * states;
            if (count==0) continue;

            dst = (id==root) ? EVec1 : send_buf;
            for (int basis=0; basis<n; basis++){
                const double *src_col = dense_evec + (size_t)basis*(size_t)maxn + (size_t)(is2[id]-1);
                double *dst_col = dst + (size_t)basis*(size_t)states;
                memcpy(dst_col,src_col,sizeof(double)*(size_t)states);
            }

            if (id!=root){
                MPI_Send(send_buf,count,MPI_DOUBLE,id,tag,comm);
            }
        }

        openmx_core_native_free(state->resources,send_buf);
    }
    else{
        int states = ie2[myid1] - is2[myid1] + 1;
        int count;
        MPI_Status stat;

        if (states<0) states = 0;
        if (states && n > INT_MAX / states)
            ClusterCol_AbortWithMessage("Dense eigenvector MPI count exceeds INT_MAX.");
        count = n * states;
        if (0<count){
            MPI_Recv(EVec1,count,MPI_DOUBLE,root,tag,comm,&stat);
        }
    }
}

static double ClusterCol_ScatterGpuSolverCachedEVec(ClusterColState *state, int SpinP_switch, int numprocs0, int myworld1,
                                                   int myid1, int numprocs1, MPI_Comm *MPI_CommWD1,
                                                   int n, int maxn, int *is2, int *ie2, double **EVec1)
{
    int spin_start = 0;
    int spin_end = SpinP_switch;
    double stime, etime;

    dtime(&stime);

    if (SpinP_switch == 1 && numprocs0 != 1) {
        spin_start = myworld1;
        spin_end = myworld1;
    }

    for (int spin = spin_start; spin <= spin_end; spin++) {
        int valid = 0;

        if (myid1 == 0) {
            valid = (state->CachedGpuSolverDenseValid[spin] &&
                     state->CachedGpuSolverDenseEVec[spin] != NULL &&
                     state->CachedGpuSolverDenseN == n &&
                     state->CachedGpuSolverDenseMaxN == maxn);
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_CommWD1[myworld1]);

        if (valid) {
            ClusterCol_DistributeDenseEvec(state, n, maxn, myid1, numprocs1, is2, ie2,
                                           MPI_CommWD1[myworld1],
                                           (myid1 == 0) ? state->CachedGpuSolverDenseEVec[spin] : NULL,
                                           EVec1[spin]);
        }
    }

    dtime(&etime);
    return etime - stime;
}

static void ClusterCol_CalcOneSpinDMRootDense(ClusterColState *state, int myid0, int myid1, int spin, int size_H1,
                                              int *MP, int n, int MaxN, MPI_Comm comm,
                                              double *****CDM, double *****EDM, double **ko,
                                              double *DM1, double *EDM1, double *PDM1, const OpenMXElectronicViews *electronic)
{
    ClusterColRootDMWorkspace *ws = &state->root_dm_workspace;
    const int calc_pdm = cal_partial_charge;
    const int dm_components = calc_pdm ? 3 : 2;
    size_t dm_elems = (size_t)size_H1 * (size_t)dm_components;

    if ((size_t)INT_MAX < dm_elems) {
        ClusterCol_AbortWithMessage("Root collinear DM buffer exceeds MPI count limit in Cluster_DFT_Col.c.");
    }

    ClusterCol_RootDMWorkspace_Ensure(state, MaxN, dm_elems);
    memset(ws->dm_buffer, 0, sizeof(double) * dm_elems);

    if (myid1 == 0) {
        ClusterColDMEntryCache *cache;
        const double *dense_evec = state->CachedGpuSolverDenseEVec[spin];
        int nk_occ;

        if (!(state->CachedGpuSolverDenseValid[spin] &&
              dense_evec != NULL &&
              state->CachedGpuSolverDenseN == n &&
              state->CachedGpuSolverDenseMaxN == MaxN)) {
            ClusterCol_AbortWithMessage("hipSOLVER dense eigenvectors are not available for collinear HIP DM.");
        }

        ClusterCol_DMEntryCache_Ensure(state, MP, n);
        cache = &state->dm_entry_cache;
        if (cache->entry_count != size_H1) {
            ClusterCol_AbortWithMessage("DM entry cache size mismatch in Cluster_DFT_Col.c.");
        }

        nk_occ = ClusterCol_PrecomputeOccupations(state->chemical, spin, 1, MaxN, ko[spin], ws->occ, ws->occ_e, ws->pocc, calc_pdm);

        Exact_Exchange_Collect_Gamma(state->exact_exchange, spin, n, MaxN, ws->occ, dense_evec);

        if (0 < nk_occ) {

            if (ClusterCol_GpuVerbose() && !state->logged_dm_gpu) {
                fprintf(stderr,
                        "<Cluster> rank %d: collinear density matrix generation uses a HIP GPU kernel on the selected rank only "
                        "(entries=%d, occupied states=%d%s).\n",
                        myid0, cache->entry_count, nk_occ, calc_pdm ? ", with partial DM" : "");
                fflush(stderr);
                state->logged_dm_gpu = 1;
            }

            if (ClusterCol_CalcDMRootDense_HIP(cache->entry_count, size_H1, n, MaxN, nk_occ, calc_pdm,
                                               cache->basis0, cache->basis1,
                                               ws->occ, ws->occ_e, ws->pocc,
                                               dense_evec,
                                               state->DeviceEvecSpin == spin ? state->gpusolver_ctx.d_tmp : NULL,
                                               ws->dm_buffer) != 0) {
                ClusterCol_AbortWithMessage("Cluster_DFT_Col HIP density-matrix generation failed.");
            }
        }
    }

    MPI_Bcast(ws->dm_buffer, (int)dm_elems, MPI_DOUBLE, 0, comm);

    memcpy(DM1, ws->dm_buffer, sizeof(double) * (size_t)size_H1);
    memcpy(EDM1, ws->dm_buffer + (size_t)size_H1, sizeof(double) * (size_t)size_H1);
    if (calc_pdm) {
        memcpy(PDM1, ws->dm_buffer + (size_t)size_H1 * 2u, sizeof(double) * (size_t)size_H1);
    }

    ClusterCol_StoreDMComponents(myid0, spin, MP, CDM, EDM, DM1, EDM1, PDM1, electronic);
}

static void ClusterCol_ExchangeAndStoreOtherSpinDM(int myid0, int myworld1, int size_H1, int *MP,
                                                   MPI_Comm *MPI_CommWD1, int *Comm_World_StartID1,
                                                   double *****CDM, double *****EDM,
                                                   double *DM1, double *EDM1, double *PDM1, double *Work1, const OpenMXElectronicViews *electronic)
{
    int other_spin = (myworld1 == 0) ? 1 : 0;
    int root_this = Comm_World_StartID1[myworld1];
    int root_other = Comm_World_StartID1[other_spin];
    MPI_Status stat;

    if (myid0 == root_this) {
        MPI_Sendrecv(DM1, size_H1, MPI_DOUBLE, root_other, 10,
                     Work1, size_H1, MPI_DOUBLE, root_other, 10,
                     mpi_comm_level1, &stat);
    }
    MPI_Bcast(Work1, size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);
    memcpy(DM1, Work1, sizeof(double) * (size_t)size_H1);

    if (myid0 == root_this) {
        MPI_Sendrecv(EDM1, size_H1, MPI_DOUBLE, root_other, 20,
                     Work1, size_H1, MPI_DOUBLE, root_other, 20,
                     mpi_comm_level1, &stat);
    }
    MPI_Bcast(Work1, size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);
    memcpy(EDM1, Work1, sizeof(double) * (size_t)size_H1);

    if (cal_partial_charge) {
        if (myid0 == root_this) {
            MPI_Sendrecv(PDM1, size_H1, MPI_DOUBLE, root_other, 30,
                         Work1, size_H1, MPI_DOUBLE, root_other, 30,
                         mpi_comm_level1, &stat);
        }
        MPI_Bcast(Work1, size_H1, MPI_DOUBLE, 0, MPI_CommWD1[myworld1]);
        memcpy(PDM1, Work1, sizeof(double) * (size_t)size_H1);
    }

    ClusterCol_StoreDMComponents(myid0, other_spin, MP, CDM, EDM, DM1, EDM1, PDM1, electronic);
}

static double ClusterCol_CalcDMRootDense_HIP_Path(ClusterColState *state, int myid0, int numprocs0, int myid1, int numprocs1,
                                                  int myworld1, int SpinP_switch, int size_H1,
                                                  int *MP, int n, int MaxN, MPI_Comm *MPI_CommWD1,
                                                  int *Comm_World_StartID1,
                                                  double *****CDM, double *****EDM, double **ko,
                                                  double *DM1, double *EDM1, double *PDM1, double *Work1, const OpenMXElectronicViews *electronic)
{
    double stime, etime;

    (void)numprocs1;
    dtime(&stime);

    if (SpinP_switch == 0) {
        ClusterCol_CalcOneSpinDMRootDense(state, myid0, myid1, 0, size_H1, MP, n, MaxN,
                                          MPI_CommWD1[myworld1], CDM, EDM, ko, DM1, EDM1, PDM1, electronic);
    }
    else if (numprocs0 == 1) {
        ClusterCol_CalcOneSpinDMRootDense(state, myid0, myid1, 0, size_H1, MP, n, MaxN,
                                          MPI_CommWD1[myworld1], CDM, EDM, ko, DM1, EDM1, PDM1, electronic);
        ClusterCol_CalcOneSpinDMRootDense(state, myid0, myid1, 1, size_H1, MP, n, MaxN,
                                          MPI_CommWD1[myworld1], CDM, EDM, ko, DM1, EDM1, PDM1, electronic);
    }
    else {
        ClusterCol_CalcOneSpinDMRootDense(state, myid0, myid1, myworld1, size_H1, MP, n, MaxN,
                                          MPI_CommWD1[myworld1], CDM, EDM, ko, DM1, EDM1, PDM1, electronic);
        ClusterCol_ExchangeAndStoreOtherSpinDM(myid0, myworld1, size_H1, MP, MPI_CommWD1,
                                               Comm_World_StartID1, CDM, EDM, DM1, EDM1, PDM1, Work1, electronic);
    }

    dtime(&etime);
    if (myid1 == 0 && state->detail_timers.active) {
        state->detail_timers.dm_total += etime - stime;
        ClusterCol_DetailTimer_Report(state, myid0, myid1);
    }
    return etime - stime;
}

/* OPENMX_GEMM_SAMPLE_DIR=<existing directory> writes the inputs of the two
   forward GEMMs, B = H X and X^T B, as raw column-major doubles: the
   transformed overlap X whenever the root dense path rebuilds it
   (X_g<geometry>.bin, spin world 0's owner) and the Hamiltonian, as built
   before the transform, of the SCF steps listed in OPENMX_GEMM_SAMPLE_ITERS
   (comma separated, default "1"; H_g<geometry>_scf<step>_s<spin>.bin).  The
   files feed offline precision studies of the forward transform (the
   NVIDIA version's tests/gemmul8_reuse_probe.cu reads them).  The
   serialized spin mode samples nothing.  Ported from the NVIDIA version. */

static void ClusterCol_SampleDeviceMatrix(ClusterColState *state, const double *d_A, int n, const char *name)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t count = ClusterCol_CheckedMulCount((size_t)n,(size_t)n,"sampled matrix");
    double *A = (double*)ClusterCol_MallocArray(state, count,sizeof(double),"sampled matrix");
    char path[4096];
    FILE *fp;

    snprintf(path,sizeof(path),"%s/%s",openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_DIR),name);
    wait_hipfunc(hipMemcpyAsync(A,d_A,count*sizeof(double),hipMemcpyDeviceToHost,ctx->stream));
    wait_hipfunc(hipStreamSynchronize(ctx->stream));

    fp = fopen(path,"wb");
    if (fp==NULL || fwrite(A,sizeof(double),count,fp)!=count || fclose(fp)!=0){
        char msg[4200];
        snprintf(msg,sizeof(msg),"Cluster_DFT_Col.c: could not write the sampled matrix %s",path);
        ClusterCol_AbortWithMessage(msg);
    }
    printf("<Cluster_DFT_Col> sampled %s (n=%d)\n",path,n);
    fflush(stdout);
    openmx_core_native_free(state->resources,A);
}

static void ClusterCol_SampleTransformedS(ClusterColState *state, int n, int myworld1)
{
    const char *dir = openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_DIR);
    char name[64];

    state->sample_geometry++;
    /* both spin worlds hold the same X; one copy is enough */
    if (dir==NULL || dir[0]=='\0' || myworld1!=0) return;

    snprintf(name,sizeof(name),"X_g%d.bin",state->sample_geometry);
    ClusterCol_SampleDeviceMatrix(state, state->gpusolver_ctx.d_S,n,name);
}

static void ClusterCol_SampleHamiltonian(ClusterColState *state, int SCF_iter, int spin, int n)
{
    const char *dir = openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_DIR);
    const char *list = openmx_env_at(OPENMX_ENV_GEMM_SAMPLE_ITERS);
    char name[64];
    int wanted = 0;

    if (dir==NULL || dir[0]=='\0') return;
    if (list==NULL || list[0]=='\0') list = "1";

    while (*list!='\0' && !wanted){
        char *end;
        long step = strtol(list,&end,10);
        if (end==list) break;
        wanted = (step==SCF_iter);
        list = (*end==',') ? end+1 : end;
    }
    if (!wanted) return;

    snprintf(name,sizeof(name),"H_g%d_scf%03d_s%d.bin",state->sample_geometry,SCF_iter,spin);
    ClusterCol_SampleDeviceMatrix(state, state->gpusolver_ctx.d_H,n,name);
}
