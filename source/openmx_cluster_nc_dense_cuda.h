/* Private to Cluster_DFT_NonCol.c. Included after the shared declarations. */

static size_t ClusterNonCol_GpuDiagReserveBytes(void)
{
    return openmx_env_mib_bytes_at(OPENMX_ENV_CLUSTER_GPU_DIAG_RESERVE_MB, 1024);
}

/* Lay out and reserve the dense arena for an (n, n2) solve whose gathered
   sparse matrices hold at most tnum elements.  Keeps an already-sufficient
   arena.  Returns 0 when the device cannot hold the reservation. */
static int ClusterNonCol_DenseArena_TryEnsure(ClusterNonColState *state, int n, int n2, size_t tnum)
{
    ClusterNonColDenseArena *arena = &state->dense_arena;
    size_t nn8 = ClusterNonCol_CheckedMulCount(ClusterNonCol_CheckedMulCount((size_t)n, (size_t)n, "dense arena S"),
                                               sizeof(double), "dense arena S bytes");
    size_t n2n2z = ClusterNonCol_CheckedMulCount(ClusterNonCol_CheckedMulCount((size_t)n2, (size_t)n2,
                                                                               "dense arena NC matrix"),
                                                 sizeof(dcomplex), "dense arena NC matrix bytes");
    size_t ko8 = (size_t)(n2 + 2) * sizeof(double);
    size_t pos = 0;

    if (arena->valid && arena->n == n && arena->n2 == n2 && tnum <= arena->tnum_capacity) return 1;

    ClusterNonCol_DenseArena_Release(state);

    arena->o_S   = ClusterNonCol_ArenaOff(&pos, nn8);
    arena->o_ko  = ClusterNonCol_ArenaOff(&pos, ko8);
    for (int i = 0; i < 7; i++) {
        arena->o_r[i] = ClusterNonCol_ArenaOff(&pos, nn8);
    }
    arena->o_Hs2    = ClusterNonCol_ArenaOff(&pos, n2n2z);
    arena->o_vt     = ClusterNonCol_ArenaOff(&pos, n2n2z);
    arena->o_dindex = ClusterNonCol_ArenaOff(&pos, ClusterNonCol_CheckedMulCount(tnum, sizeof(int),
                                                                                 "dense arena index"));
    arena->o_stage  = ClusterNonCol_ArenaOff(&pos, ClusterNonCol_CheckedMulCount(tnum, sizeof(double),
                                                                                 "dense arena stage"));

    if (ClusterNonCol_TryDeviceMalloc(state, (void **)&arena->base, pos) != cudaSuccess) {
        memset(arena, 0, sizeof(*arena));
        return 0;
    }
    arena->valid = 1;
    arena->n = n;
    arena->n2 = n2;
    arena->tnum_capacity = tnum;
    arena->total_bytes = pos;
    return 1;
}

static void ClusterNonCol_DenseArena_Release(ClusterNonColState *state)
{
    ClusterNonColDenseArena *arena = &state->dense_arena;
    ClusterNonColDenseSCache *scache = &state->dense_scache;

    if (!arena->valid) return;

    /* the stashed eigenvectors may still be mapped into the arena; preserve
       their host copy for the post-SCF scatter before the memory goes away */
    Cluster_DFT_NonCol_DemoteGpuSolverCachedEVec(state);

    if (scache->s_on_device) {
        ClusterNonCol_ArenaUnmap(scache->S);
        scache->s_on_device = 0;
    }
    scache->transformed_s_valid = 0;

    state->dense_index_cache.device_valid = 0;
    state->refine_state.basis_valid = 0;

    wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,arena->base));
    memset(arena, 0, sizeof(*arena));
}

/* GPU/CPU crossover of the noncollinear cluster dense eigensolver path,
   compared against n2 = 2n.  As in the collinear path the root-dense GPU
   solve beats the multi-rank ELPA fallback at every measured size (on one
   RTX 5080 shared by 8 ranks: total 1.49x at n2=960 down to 1.13x at
   n2=480, the complex n2 x n2 problem favors the GPU even more than Col),
   so the default sits far below the global GPU_CPU_SWITCH_NUM.
   OPENMX_CLUSTER_NONCOL_GPU_SWITCH_NUM=<dim> overrides it.  Also consulted
   by DFT.c so the startup fallback notice reports the effective value. */
#define CLUSTER_NONCOL_GPU_CPU_SWITCH_NUM 400

int Cluster_DFT_NonCol_GpuSwitchNum(void)
{
    long parsed = openmx_env_long_at(OPENMX_ENV_CLUSTER_NONCOL_GPU_SWITCH_NUM, CLUSTER_NONCOL_GPU_CPU_SWITCH_NUM);

    return 0 < parsed && parsed <= INT_MAX ? (int)parsed : CLUSTER_NONCOL_GPU_CPU_SWITCH_NUM;
}

/* Collectively decide whether the root dense GPU diagonalization fits on the
   device (mirrors ClusterCol_CudaDiagFits).  The dense owner RESERVES the
   whole device footprint of the solve up front — one arena every device
   buffer of the dense path is mapped into, plus the zheevdx workspace at the
   size cusolverDnXsyevdx_bufferSize() actually reports — so a positive
   verdict cannot be invalidated later in the SCF cycle.  On top of the
   reservation the transient workspace of the SCF_iter 1 overlap
   diagonalization and a configurable margin must still be free.  The verdict
   is agreed on over mpi_comm_level1 before selecting native or host-backed
   MAGMA storage; it is cached until the next SCF restart or a size change.
   A capacity failure in both paths terminates collectively.
   OPENMX_CLUSTER_GPU_DIAG=0 explicitly selects the legacy CPU branch;
   neither =1 nor forced MAGMA bypasses memory admission. */
static int ClusterNonCol_CudaDiagFits(ClusterNonColState *state, int SCF_iter, int n, int n2, int myid)
{

    ClusterNonColDenseArena *arena = &state->dense_arena;
    long long my_nzeros = 0;
    long long total_nzeros = 0;
    int my_fit = 1;
    int fit = 0;

    if (SCF_iter==1 || state->GpuDiagFits_verdict_n2!=n2) {
        state->mgpu_host_dense=0;
        ClusterNonCol_ResetGs2Fallback(state);
    }
    if (openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_DIAG, -1)==0 && !openmx_mgpu_host_required()) {
        state->cpu_fallback_n2=n2;
        return 0;
    }
    if (openmx_mgpu_host_required()) goto host_capacity;

    if (state->GpuDiagFits_verdict != -1 && state->GpuDiagFits_verdict_n2 == n2 && 1 < SCF_iter) return state->GpuDiagFits_verdict;

    /* capacity of the sparse-to-dense staging segments: the gathered matrix
       and its index table scale with the total nonzero count */
    my_nzeros = (long long)ClusterNonCol_ComputeLocalNZeroCount();
    MPI_Allreduce(&my_nzeros, &total_nzeros, 1, MPI_LONG_LONG, MPI_SUM, mpi_comm_level1);

    if (myid == Host_ID) {
        my_fit = ClusterNonCol_DenseArena_TryEnsure(state, n, n2, (size_t)total_nzeros);

        if (my_fit) {
            my_fit = ClusterNonCol_EigenWorkspace_TryEnsure(state, ClusterNonCol_ArenaPtr(state, arena->o_Hs2),
                                                            (double *)ClusterNonCol_ArenaPtr(state, arena->o_ko),
                                                            n2, n2, NULL);
        }

        if (my_fit) {
            /* the SCF_iter 1 overlap diagonalization allocates its own
               cusolver workspace transiently; require room for it plus the
               configured margin on top of the reservation */
            ClusterNonColGpuEigenCtx *ctx = ClusterNonCol_GpuEigenCtx_Get(state);
            cusolverEigMode_t const jobz = CUSOLVER_EIG_MODE_VECTOR;
            cublasFillMode_t const uplo = CUBLAS_FILL_MODE_LOWER;
            double vl = 0.0, vu = 0.0;
            int64_t h_meig = 0;
            size_t overlap_d_bytes = 0;
            size_t overlap_h_bytes = 0;
            size_t free_bytes = 0;
            size_t total_bytes = 0;

            OpenMXSolverWait(cusolverDnXsyevdx_bufferSize(ctx->handle, NULL, jobz, CUSOLVER_EIG_RANGE_I, uplo, n,
                                                       CUDA_R_64F, ClusterNonCol_ArenaPtr(state, arena->o_S), n,
                                                       &vl, &vu, 1L, (int64_t)n, &h_meig, CUDA_R_64F,
                                                       ClusterNonCol_ArenaPtr(state, arena->o_ko), CUDA_R_64F,
                                                       &overlap_d_bytes, &overlap_h_bytes));

            if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                openmx_gpu_consume_oom();
                my_fit = 0;
            }
            else {
                my_fit = (ClusterNonCol_CheckedAddCount(overlap_d_bytes, ClusterNonCol_GpuDiagReserveBytes(),
                                                        "GPU diag margin") <= free_bytes);
            }
        }

    }

    MPI_Allreduce(&my_fit, &fit, 1, MPI_INT, MPI_MIN, mpi_comm_level1);

    if (fit == 0) {
host_capacity:
        ClusterNonCol_DenseArena_Release(state);
        ClusterNonCol_GpuEigenCtx_Release(state);
        ClusterNonCol_ReleaseGpuSolverCachedEVec(state, myid);
        openmx_gemmul8ReleaseWorkspaces();
        acc_wait_all();
        acc_clear_freelists();
        /* the automatic decision (once per cycle) starts from the baseline
           its host estimate was calibrated on: the root host matrices of an
           earlier step go now (MAGMA re-creates them; the distributed path
           does not need them).  Forced MAGMA comes here every step and keeps
           them. */
        if (!openmx_mgpu_host_required()) ClusterNonCol_RootHostBuffers_Release(state);
        MPI_Barrier(mpi_comm_level1);
        /* Host_ID plans node-local MAGMA and, in a multi-node run, falls
           back to the distributed gpusolver2 path; the choice is broadcast
           before any rank commits to a path */
        const int capacity = openmx_cluster_capacity_select(mpi_comm_level1,n2,1,"Cluster NC");
        state->gs2_fallback_n2=0;
        state->mgpu_host_dense=0;
        fit=0;
        if (capacity==OPENMX_CLUSTER_CAPACITY_GS2) {
            /* verdict 0 takes every rank to the distributed family, whose
               gpusolver2 branches then run (ClusterNonCol_UseGs2).  The
               decision is made at SCF_iter 1 only (cached below), where that
               family also diagonalizes the overlap. */
            if (openmx_cluster_gs2_admit(state->hamiltonian_state,mpi_comm_level1,ictxt1_2,n2,nblk2,1,"Cluster NC"))
                state->gs2_fallback_n2 = n2;
        }
        else if (capacity==OPENMX_CLUSTER_CAPACITY_MAGMA) {
            if (myid==Host_ID) {
                printf("<OpenMX_MGPU> Cluster NC n=%d: %s MAGMA, host-backed dense matrices; scf.gpu.num upper bound respected.\n",
                       n2,openmx_mgpu_host_required()?"forced":"cuSOLVER memory limit ->");
                fflush(stdout);
            }
            state->mgpu_host_dense=1;
            fit=1;
        }
    }

    state->GpuDiagFits_verdict = fit;
    state->GpuDiagFits_verdict_n2 = n2;
    state->cpu_fallback_n2 = !fit && !ClusterNonCol_UseGs2(state, n2) ? n2 : 0;
    return state->GpuDiagFits_verdict;
}

/* Host-side scratch matrices of the root dense solve.  They are refilled
   from scratch every SCF iteration, so keep the ~1.6 GiB of allocations
   alive across iterations instead of paying malloc/free plus first-touch
   faults each time. */

/* the persistent host matrices of the root dense paths (native and MAGMA)
   on Host_ID: the dense overlap cache and the root solve workspace */
static void ClusterNonCol_RootHostBuffers_Release(ClusterNonColState *state)
{
    ClusterNonColRootSolveWorkspace *ws = &state->root_solve_workspace;

    openmx_core_native_free(state->resources,state->dense_scache.S);
    memset(&state->dense_scache, 0, sizeof(state->dense_scache));
    openmx_core_native_free(state->resources,ws->Cs);
    openmx_core_native_free(state->resources,ws->rHs11);
    openmx_core_native_free(state->resources,ws->rHs12);
    openmx_core_native_free(state->resources,ws->rHs22);
    openmx_core_native_free(state->resources,ws->iHs11);
    openmx_core_native_free(state->resources,ws->iHs12);
    openmx_core_native_free(state->resources,ws->iHs22);
    openmx_core_native_free(state->resources,ws->Hs2);
    memset(ws, 0, sizeof(*ws));
}

static void ClusterNonCol_RootSolveWorkspace_Ensure(ClusterNonColState *state, int n, int n2)
{
    ClusterNonColRootSolveWorkspace *ws = &state->root_solve_workspace;
    size_t nn;
    size_t n2n2;

    if (ws->n == n && ws->n2 == n2) return;

    openmx_core_native_free(state->resources,ws->Cs);
    openmx_core_native_free(state->resources,ws->rHs11);
    openmx_core_native_free(state->resources,ws->rHs12);
    openmx_core_native_free(state->resources,ws->rHs22);
    openmx_core_native_free(state->resources,ws->iHs11);
    openmx_core_native_free(state->resources,ws->iHs12);
    openmx_core_native_free(state->resources,ws->iHs22);
    openmx_core_native_free(state->resources,ws->Hs2);
    memset(ws, 0, sizeof(*ws));

    nn   = ClusterNonCol_CheckedMulCount((size_t)n, (size_t)n, "root dense real matrix");
    n2n2 = ClusterNonCol_CheckedMulCount((size_t)n2, (size_t)n2, "root dense complex matrix");

    ws->Cs    = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense work Cs");
    ws->rHs11 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense rHs11");
    ws->rHs12 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense rHs12");
    ws->rHs22 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense rHs22");
    ws->iHs11 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense iHs11");
    ws->iHs12 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense iHs12");
    ws->iHs22 = (double *)ClusterNonCol_MallocArray(state, nn, sizeof(double), "root dense iHs22");
    ws->Hs2   = (dcomplex *)ClusterNonCol_MallocArray(state, n2n2, sizeof(dcomplex), "root dense Hs2");

    ws->n  = n;
    ws->n2 = n2;
}
