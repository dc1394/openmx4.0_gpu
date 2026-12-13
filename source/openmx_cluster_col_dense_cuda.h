/* Private to Cluster_DFT_Col.c. Included after the shared declarations. */

static void ClusterCol_GpuSolver_SolveHamiltonianDevice_Cuda(ClusterColState *state, int n, int maxn, double *ko_spin, double *C, int spin)
{

    const int profile = ClusterCol_ProfileEnabled();
    const int trim_scratch = ClusterCol_GemmWorkspaceTurnRelease();
    double t0 = 0.0;
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t evec_count = ClusterCol_CheckedMulCount((size_t)n,(size_t)maxn,"eigenvectors");
    size_t evec_bytes = ClusterCol_CheckedMulCount(evec_count,sizeof(double),"eigenvector bytes");

    if (!(ctx->transformed_s_valid && ctx->transformed_s_dim==n)){
        ClusterCol_AbortWithMessage("Transformed overlap is not ready in Cluster_DFT_Col.c.");
    }

    if (profile) (void)ClusterCol_ProfileLap(state, &t0);

    /* forward transform X^T (H X): X = d_S stays fixed during the SCF.  The
       two products take a full GEMMul8 workspace when the device has room,
       several times the capped one of the other products.  It is returned
       before the eigensolver and the eigenvector stash allocate, so they
       find the memory they found before; when the GEMMul8 workspaces are
       kept across the SCF step (OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE=0) the
       eigensolver workspace is secured first instead. */
    if (!trim_scratch) ClusterCol_GpuSolver_EnsureWorkspace(state, n,maxn,ctx->d_H);
    OpenMXBlasWait(openmx_gemmul8DgemmFixedOwned(state, ctx->cublas,0,CUBLAS_OP_N,n,n,n,
                                           ctx->d_S,n,ctx->d_H,n,ctx->d_tmp,n,
                                           0,ctx->transformed_s_version));
    OpenMXBlasWait(openmx_gemmul8DgemmFixedOwned(state, ctx->cublas,1,CUBLAS_OP_T,n,n,n,
                                           ctx->d_S,n,ctx->d_tmp,n,ctx->d_H,n,
                                           0,ctx->transformed_s_version));
    if (trim_scratch){
        wait_cudafunc(cudaStreamSynchronize(ctx->stream));
        openmx_gemmul8TrimWorkspaces();
    }
    if (profile) state->profile_seconds[0] += ClusterCol_ProfileLap(state, &t0);

    if (!(0 <= spin && state->refine.last_refined && ClusterCol_RefinedEigenDevice(state, spin,n,maxn,ko_spin))){
        ClusterCol_GpuSolver_EigenDevice_Cuda(state, ctx->d_H,n,maxn,ko_spin+1);
    }
    if (profile) state->profile_seconds[1] += ClusterCol_ProfileLap(state, &t0);

    ClusterCol_GEMMul8Dgemm_Device(state, CUBLAS_OP_T,CUBLAS_OP_T,maxn,n,n,
                                   ctx->d_H,n,ctx->d_S,n,ctx->d_tmp,maxn);
    if (profile) state->profile_seconds[2] += ClusterCol_ProfileLap(state, &t0);
    wait_cudafunc(cudaMemcpyAsync(C,ctx->d_tmp,evec_bytes,cudaMemcpyDeviceToHost,ctx->stream));
    wait_cudafunc(cudaStreamSynchronize(ctx->stream));

    if (profile){
        int rank;

        state->profile_seconds[3] += ClusterCol_ProfileLap(state, &t0);
        state->profile_solves++;
        MPI_Comm_rank(mpi_comm_level1,&rank);
        printf("CLUSTERPROF rank=%d solves=%ld n=%d forward=%.6f eigen=%.6f back=%.6f evec_d2h=%.6f "
               "(s, cumulative)\n",
               rank,state->profile_solves,n,state->profile_seconds[0],state->profile_seconds[1],state->profile_seconds[2],state->profile_seconds[3]);
        fflush(stdout);
    }
}

static void ClusterCol_GpuSolver_SolveHamiltonian(ClusterColState *state, int n, int maxn, const double *H, double *ko_spin, double *C)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t dense_count = ClusterCol_CheckedMulCount((size_t)n,(size_t)n,"Hamiltonian");
    size_t matrix_bytes = ClusterCol_CheckedMulCount(dense_count,sizeof(double),"Hamiltonian bytes");

    ClusterCol_GpuSolver_EnsureMatrixCapacity(state, n);
    wait_cudafunc(cudaMemcpyAsync(ctx->d_H,H,matrix_bytes,cudaMemcpyHostToDevice,ctx->stream));
    ClusterCol_GpuSolver_SolveHamiltonianDevice_Cuda(state, n,maxn,ko_spin,C,-1);
}

static void ClusterCol_InvalidateDeviceEvecStash(ClusterColState *state)
{
    state->gpusolver_ctx.evec_stash_valid[0] = 0;
    state->gpusolver_ctx.evec_stash_valid[1] = 0;
}

/* Large dense scratch can displace the following density-grid/Hamiltonian
   phases from the GPU. Once the density matrix and output are complete,
   retain S (which is reused across SCF steps) but return disposable storage
   when less than half of the device remains free. Small contexts stay hot. */
static void ClusterCol_TrimScratch(ClusterColState *state)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    const int retain = openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_RETAIN_SCRATCH, -1);
    const int release_always = retain==0;
    size_t free_bytes, total_bytes, bytes;
    int device;

    if (!ctx->initialized || ctx->matrix_dim<=0 || ctx->scratch_released ||
        retain==1) return;
    if (cudaGetDevice(&device)!=cudaSuccess || device!=ctx->device_id) return;
    bytes = sizeof(double)*(size_t)ctx->matrix_dim*(size_t)ctx->matrix_dim;
    bytes = (ctx->d_H!=NULL ? bytes : 0) + (ctx->d_tmp!=NULL ? bytes : 0)
          + ctx->d_work_bytes;
    for (int spin=0; spin<2; ++spin)
        bytes += sizeof(double)*ctx->evec_stash_count[spin];
    for (int spin=0; spin<2; ++spin)
        if (state->refine_x[spin]!=NULL)
            bytes += sizeof(double)*(size_t)state->refine_x_n*(size_t)state->refine_x_n;
    if (!release_always && bytes<512ULL*1024ULL*1024ULL) return;
    if (OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess ||
        (!release_always && free_bytes>=total_bytes/2)) return;

    wait_cudafunc(cudaStreamSynchronize(ctx->stream));
    if (ctx->d_H!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_H));
    if (ctx->d_tmp!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_tmp));
    if (ctx->d_work!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_work));
    ctx->d_H = ctx->d_tmp = NULL;
    ctx->d_work = NULL;
    ctx->d_work_bytes = 0;
    /* the bases of the refined eigensolver go with the scratch; the next
       refined solve starts from an FP32 solve */
    for (int spin=0; spin<2; ++spin){
        if (state->refine_x[spin]!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,state->refine_x[spin]));
        state->refine_x[spin] = NULL;
        state->refine_state[spin].basis_valid = 0;
    }
    state->refine_x_n = 0;
    for (int spin=0; spin<2; ++spin){
        if (ctx->d_evec_stash[spin]!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_evec_stash[spin]));
        ctx->d_evec_stash[spin] = NULL;
        ctx->evec_stash_count[spin] = 0;
        ctx->evec_stash_valid[spin] = 0;
    }
    ctx->scratch_released = 1;
    {
        if (openmx_env_flag_at(OPENMX_ENV_CUSOLVER_VERBOSE, 0))
            fprintf(stderr,"<Cluster_DFT_Col> Released %.3f GiB of SCF scratch; retained transformed overlap (n=%d).\n",
                    (double)bytes/1073741824.0,ctx->matrix_dim);
    }
}

/* Keep the freshly solved eigenvector panel (still in ctx->d_tmp) on the
   device so the DM accumulation of the same SCF step can consume it without
   the D2H/repack/H2D round trip through EVec1. */
static void ClusterCol_StashDeviceEvec(ClusterColState *state, int spin, int n, int maxn)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;
    size_t count = ClusterCol_CheckedMulCount((size_t)n,(size_t)maxn,"device eigenvector stash");
    size_t bytes = ClusterCol_CheckedMulCount(count,sizeof(double),"device eigenvector stash bytes");

    if (spin<0 || 2<=spin){
        ClusterCol_AbortWithMessage("Invalid spin for the device eigenvector stash in Cluster_DFT_Col.c.");
    }

    if (ctx->d_evec_stash[spin]==NULL || ctx->evec_stash_count[spin]<count){
        if (ctx->d_evec_stash[spin]!=NULL) wait_cudafunc(OpenMX_Resource_GpuFree(state->resources,ctx->d_evec_stash[spin]));
        ctx->d_evec_stash[spin] = NULL;
        ctx->evec_stash_count[spin] = 0;
        /* the stash only short-circuits the host round trip of the DM
           accumulation; when the shared device has no room left the solve
           is already complete, so skip stashing instead of waiting */
        if (ClusterCol_TryDeviceMalloc(state, (void**)&ctx->d_evec_stash[spin],bytes) != cudaSuccess){
            ctx->d_evec_stash[spin] = NULL;
            ctx->evec_stash_valid[spin] = 0;
            return;
        }
        ctx->evec_stash_count[spin] = count;
    }

    wait_cudafunc(cudaMemcpyAsync(ctx->d_evec_stash[spin],ctx->d_tmp,bytes,
                                  cudaMemcpyDeviceToDevice,ctx->stream));
    wait_cudafunc(cudaStreamSynchronize(ctx->stream));

    ctx->evec_stash_n = n;
    ctx->evec_stash_maxn = maxn;
    ctx->evec_stash_valid[spin] = 1;
}

/* Returns the stashed device panel when it covers this rank's state slice
   (only the dense-owning rank, whose slice starts at state 1), else NULL. */
static const double *ClusterCol_DeviceEvecStash(ClusterColState *state, int spin, int n, int kmin, int kmax, int *lds)
{
    ClusterColGpuSolverCtx *ctx = &state->gpusolver_ctx;

    if (spin<0 || 2<=spin) return NULL;
    if (!ctx->evec_stash_valid[spin]) return NULL;
    if (ctx->evec_stash_n!=n) return NULL;
    if (kmin!=1 || kmax<kmin || ctx->evec_stash_maxn<kmax) return NULL;

    *lds = ctx->evec_stash_maxn;
    return ctx->d_evec_stash[spin];
}

static void ClusterCol_GEMMul8Dgemm_OpenACC(ClusterColState *state, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
                                            double const * A, double const * B, double * C)
{
    const int lda = (transa==CUBLAS_OP_N) ? m : k;
    const int ldb = (transb==CUBLAS_OP_N) ? k : n;

    ClusterCol_GpuSolver_Init(state);
#pragma acc data      present(A[0 : (size_t)lda * ((transa==CUBLAS_OP_N) ? k : m)], \
                              B[0 : (size_t)ldb * ((transb==CUBLAS_OP_N) ? n : k)], C[0 : (size_t)m * n])
#pragma acc host_data use_device(A, B, C)
    {
        ClusterCol_GEMMul8Dgemm_Device(state, transa,transb,m,n,k,A,lda,B,ldb,C,m);
    }
}

static int ClusterCol_GemmWorkspaceTurnRelease(void)
{
    /* Releasing the GEMMul8 workspace once the cluster diagonalization is done
       keeps it from occupying the shared device through the grid/force phases
       of the SCF step; opt out with OPENMX_CLUSTER_GEMMUL8_TURN_RELEASE=0
       (falls back to the band-path knob for a single switch). */
    return openmx_env_flag_at(OPENMX_ENV_CLUSTER_GEMMUL8_TURN_RELEASE, openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1));
}

/* GPU/CPU crossover of the collinear cluster dense eigensolver path.  The
   cluster diagonalization runs once per SCF step and the root-dense GPU
   solve of one rank beats the multi-rank ELPA fallback at every measured
   size (on one RTX 5080 shared by 8 ranks: total 1.27x at n=780 down to
   1.06x at n=240), so the default sits far below the global
   GPU_CPU_SWITCH_NUM; below it the remaining gain is within noise of the
   grid-dominated runtime.  OPENMX_CLUSTER_GPU_SWITCH_NUM=<dim> overrides
   it.  Also consulted by DFT.c so the startup fallback notice reports the
   effective value. */
#define CLUSTER_GPU_CPU_SWITCH_NUM 400

int Cluster_DFT_Col_GpuSwitchNum(void)
{
    long parsed = openmx_env_long_at(OPENMX_ENV_CLUSTER_GPU_SWITCH_NUM, CLUSTER_GPU_CPU_SWITCH_NUM);

    return 0 < parsed && parsed <= INT_MAX ? (int)parsed : CLUSTER_GPU_CPU_SWITCH_NUM;
}

static int ClusterCol_UseGpuAccel(int n)
{
    return (scf_eigen_lib_flag==GPUSOLVER && Cluster_DFT_Col_GpuSwitchNum()<=n &&
            Set_Hamiltonian_OpenACC_Rank_Is_Selected());
}

/* Device-or-host decision of the cluster DM accumulation
   (OpenMX_HostSimdStageOnHost, collective over mpi_comm_level1; called by
   every rank behind the Allreduce'd request). need = the working set of the
   direct device attempt (the capacity_cost of openmx_gpu_dm_try_entries):
   two indices and twelve doubles per entry, three weights per state and,
   for host eigenvectors, the rows of all n orbitals over the states; budget
   = free device memory minus the 256 MiB reserve of the worker capacity
   check. 1 = every rank accumulates with ClusterCol_AccumulateDM_CPU. */
static int ClusterCol_DMOnHost(int entries, int states, size_t panel_bytes)
{
  size_t need = 0;
  if (0<entries && 0<states)
    need = (size_t)entries*(2*sizeof(int)+12*sizeof(double)) + 3*(size_t)states*sizeof(double) + panel_bytes;
  return OpenMX_HostSimdStageOnHost("Cluster_DFT_Col density matrix", need,
                                    OpenMX_HostSimdDeviceBudget((size_t)256<<20));
}

static int ClusterCol_UseGpuDM(int n)
{
    /* OpenACC accumulation of the cluster density matrix; opt out with
       OPENMX_CLUSTER_GPU_DM=0 (falls back to the original CPU loop).
       The rank that owns the dense solve reads the eigenvector panel still
       on the device; every other rank stages its own slice of states (a
       bounded-retry allocation that halves the block, the CPU loop when
       even the smallest block does not fit), so the accumulation no longer
       leaves those ranks on one core each: C1000 at 6 ranks spent 37 s of
       3 SCF steps there on one thread (RTX 5080).  OPENMX_CLUSTER_GPU_DM_ALL=0
       keeps the device accumulation to the owner rank. */
    if (!openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_DM, 1)){
        return 0;
    }
    if (ClusterCol_UseGpuAccel(n)) return 1;
    if (!openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_DM_ALL, 1)) return 0;
    return (scf_eigen_lib_flag==GPUSOLVER && Cluster_DFT_Col_GpuSwitchNum()<=n);
}

static unsigned long long ClusterCol_LayoutFingerprint(const int *order_GA, int *MP, int n)
{
    unsigned long long h = 1469598103934665603ULL;

#define CLUSTERCOL_HASH_INT(v)                                                                                         \
    do {                                                                                                               \
        h ^= (unsigned long long)(unsigned int)(v);                                                                    \
        h *= 1099511628211ULL;                                                                                        \
    } while (0)

    CLUSTERCOL_HASH_INT(n);
    CLUSTERCOL_HASH_INT(atomnum);
    for (int AN=1; AN<=atomnum; AN++){
        int GA_AN = (order_GA!=NULL) ? order_GA[AN] : AN;
        CLUSTERCOL_HASH_INT(GA_AN);
        CLUSTERCOL_HASH_INT(MP[GA_AN]);
        CLUSTERCOL_HASH_INT(WhatSpecies[GA_AN]);
        CLUSTERCOL_HASH_INT(Spe_Total_CNO[WhatSpecies[GA_AN]]);
        CLUSTERCOL_HASH_INT(FNAN[GA_AN]);
        for (int LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){
            CLUSTERCOL_HASH_INT(natn[GA_AN][LB_AN]);
        }
    }

#undef CLUSTERCOL_HASH_INT

    return h;
}

static const int *ClusterCol_DenseIndexCache_Get(ClusterColState *state, const int *order_GA, int *MP, int n, int tnum)
{
    ClusterColDenseIndexCache *cache = &state->dense_index_cache;
    unsigned long long fingerprint = ClusterCol_LayoutFingerprint(order_GA,MP,n);

    if (cache->valid && cache->n==n && cache->tnum==tnum && cache->fingerprint==fingerprint){
        return cache->dense_index;
    }

    if (cache->dense_index!=NULL){
        int *old_index = cache->dense_index;
        int old_tnum = cache->tnum;
#pragma acc exit data delete(old_index[0 : old_tnum])
        openmx_core_native_free(state->resources,old_index);
    }
    memset(cache,0,sizeof(*cache));

    cache->dense_index = (int*)ClusterCol_MallocArray(state, (size_t)tnum,sizeof(int),"dense index cache");
    ClusterCol_BuildDenseIndex(order_GA,MP,n,tnum,cache->dense_index);

    /* the scatter pattern is geometry-fixed, so keep it resident on the
       device instead of re-uploading it with every dense build */
    {
        int *new_index = cache->dense_index;
#pragma acc enter data copyin(new_index[0 : tnum])
    }

    cache->valid = 1;
    cache->n = n;
    cache->tnum = tnum;
    cache->fingerprint = fingerprint;
    return cache->dense_index;
}

/* Pre-Force release: the dense solver context (matrices, eigensolver
   workspace, eigenvector stash) and the device-resident scatter index keep
   several GiB of the shared device between SCF cycles.  The force batches
   size themselves from the free device memory, so return everything before
   Force() runs; the next SCF cycle rebuilds on demand. */
void Cluster_DFT_Col_Release_GPU_Solver(ClusterColState *state)
{
    ClusterColDenseIndexCache *cache = &state->dense_index_cache;

    if (cache->dense_index != NULL) {
        int *old_index = cache->dense_index;
        int old_tnum = cache->tnum;
#pragma acc exit data delete(old_index[0 : old_tnum])
        openmx_core_native_free(state->resources,old_index);
    }
    memset(cache, 0, sizeof(*cache));

    ClusterCol_GpuSolver_Destroy(state);
}

static void ClusterCol_DMEntryCache_Ensure(ClusterColState *state, int *MP, int n)
{
    ClusterColDMEntryCache *cache = &state->dm_entry_cache;
    unsigned long long fingerprint = ClusterCol_LayoutFingerprint(NULL,MP,n);
    int entry_count = 0;

    if (cache->valid && cache->n==n && cache->fingerprint==fingerprint) return;

    openmx_core_native_free(state->resources,cache->basis0);
    openmx_core_native_free(state->resources,cache->basis1);
    memset(cache,0,sizeof(*cache));

    for (int GA_AN=1; GA_AN<=atomnum; GA_AN++){
        int tnoA = Spe_Total_CNO[WhatSpecies[GA_AN]];

        for (int LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){
            int GB_AN = natn[GA_AN][LB_AN];
            entry_count += tnoA*Spe_Total_CNO[WhatSpecies[GB_AN]];
        }
    }

    cache->basis0 = (int*)ClusterCol_MallocArray(state, (size_t)(entry_count+1),sizeof(int),"DM entry basis0");
    cache->basis1 = (int*)ClusterCol_MallocArray(state, (size_t)(entry_count+1),sizeof(int),"DM entry basis1");

    entry_count = 0;
    for (int GA_AN=1; GA_AN<=atomnum; GA_AN++){
        int wanA = WhatSpecies[GA_AN];
        int tnoA = Spe_Total_CNO[wanA];
        int Anum = MP[GA_AN];

        for (int LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){
            int GB_AN = natn[GA_AN][LB_AN];
            int wanB = WhatSpecies[GB_AN];
            int tnoB = Spe_Total_CNO[wanB];
            int Bnum = MP[GB_AN];

            for (int i=0; i<tnoA; i++){
                int ibasis = Anum + i - 1;

                for (int j=0; j<tnoB; j++){
                    cache->basis0[entry_count] = ibasis;
                    cache->basis1[entry_count] = Bnum + j - 1;
                    entry_count++;
                }
            }
        }
    }

    cache->valid = 1;
    cache->n = n;
    cache->fingerprint = fingerprint;
    cache->entry_count = entry_count;
}

static void ClusterCol_GpuSolver_CheckInfo(const char *where, int info)
{
    if (info != 0) {
        char msg[256];
        snprintf(msg, sizeof(msg), "%s failed in Cluster_DFT_Col.c: info=%d", where, info);
        ClusterCol_AbortWithMessage(msg);
    }
}

static size_t ClusterCol_GpuDiagReserveBytes(void)
{
    return openmx_env_mib_bytes_at(OPENMX_ENV_CLUSTER_GPU_DIAG_RESERVE_MB, 1024);
}

/* Collectively decide whether the root-dense GPU diagonalization fits on
   the device.  When many ranks share one small GPU the dense matrices may
   never fit, and committing to the GPU path used to spin forever inside
   wait_cudafunc(cudaMalloc(...)) while every other rank sat in MPI_Bcast.
   The dense-owning rank of each spin world RESERVES what the dense path
   will allocate — the three n x n matrices plus the eigensolver workspace
   at the size cusolver actually asks for — instead of estimating it: with
   spin polarization two dense owners share one device, and per-owner
   free-memory estimates let both commit when only one fits.  The verdict
   is agreed on over mpi_comm_level1 because the ScaLAPACK/ELPA fallback
   below uses level1 collectives, so both spin worlds must take the same
   branch; when any owner falls short every owner releases its reservation
   again.  It is cached until the next SCF restart or a change of the
   matrix size.

   Returns 0 for the ELPA/ScaLAPACK fallback, 1 for the concurrent GPU
   path (each spin world's owner reserves and solves its own spin), and 2
   for the serialized GPU path: when the device cannot hold two owner
   reservations but can hold one, spin world 0's owner keeps the only
   reservation and solves both spins back to back from the packed
   Set_Hamiltonian cache (every selected rank owns all spins of it),
   shipping the second spin's eigenpairs to spin world 1's owner.
   OPENMX_CLUSTER_GPU_DIAG=1 forces the concurrent GPU path, =0 forces the
   fallback.  OPENMX_CLUSTER_GPU_DIAG_SERIAL=0 disables the serialized
   tier, =2 skips the concurrent probe and forces the serialized tier. */
static int ClusterCol_OwnerReserveProbe(ClusterColState *state, int n, int myworld1, const char *when)
{
    int my_fit = (ClusterCol_TryEnsureMatrixCapacity(state, n) &&
                  ClusterCol_TryEnsureEigenWorkspace(state, n));

    if (my_fit){
        size_t free_bytes = 0;
        size_t total_bytes = 0;

        /* the solve still makes smaller incidental allocations (the
           cusolver internals, the optional GEMMul8 workspace and
           eigenvector stash degrade gracefully) — keep a margin free */
        if (OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess){
            openmx_gpu_consume_oom();
            my_fit = 0;
        }
        else{
            const size_t reserve = ClusterCol_GpuDiagReserveBytes();
            const size_t basis = ClusterCol_RefineBasisBytes(state, n);

            if (reserve+basis<=free_bytes){
                state->refine.basis_blocked = 0;
            }
            else if (reserve<=free_bytes){
                /* The dense solve fits, the basis of the refined eigensolver
                   on top of it does not (many ranks sharing a small device):
                   keep the GPU path and solve in FP64 for this cycle rather
                   than fall back to ELPA.  Allocating the basis anyway would
                   eat the margin the other ranks' transients rely on. */
                state->refine.basis_blocked = 1;
                printf("<Cluster_DFT_Col> The dense owner of spin world %d holds its GPU diagonalization"
                       " buffers%s but not the %.1f MiB basis of the refined eigensolver"
                       " (%.1f MiB of %.1f MiB free): FP64 eigensolver for this SCF cycle.\n",
                       myworld1, when,
                       (double)basis/(1024.0*1024.0),
                       (double)free_bytes/(1024.0*1024.0),
                       (double)total_bytes/(1024.0*1024.0));
                fflush(stdout);
            }
            else{
                my_fit = 0;
            }
        }
    }

    if (!my_fit){
        size_t free_bytes = 0;
        size_t total_bytes = 0;

        if (OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess){
            openmx_gpu_consume_oom();
        }
        printf("<Cluster_DFT_Col> The dense owner of spin world %d could not reserve its GPU"
               " diagonalization buffers%s (%.1f MiB of %.1f MiB free).\n",
               myworld1, when,
               (double)free_bytes/(1024.0*1024.0),
               (double)total_bytes/(1024.0*1024.0));
        fflush(stdout);
    }

    return my_fit;
}

static int ClusterCol_CudaDiagFits(ClusterColState *state, int SCF_iter, int n, int myworld1, int myid1, int numprocs0)
{

    int serial_knob = (int)openmx_env_long_at(OPENMX_ENV_CLUSTER_GPU_DIAG_SERIAL, 1);
    int announce = (myworld1==0 && myid1==0);
    int owner = (myid1==0);
    int solver_owner = (myworld1==0 && myid1==0);
    int serial_allowed;
    int my_fit = 1;
    int fit = 0;

    /* the reservation probe counts the refined eigensolver's basis */
    ClusterCol_RefineConfigure(state);

    if (SCF_iter==1 || state->diag_verdict_n!=n){
      state->mgpu_host_dense=0;
      ClusterCol_ResetGs2Fallback(state);
    }
    if (openmx_env_flag_at(OPENMX_ENV_CLUSTER_GPU_DIAG, -1)==0 && !openmx_mgpu_host_required()) return 0;
    if (openmx_mgpu_host_required()) goto host_capacity;

    if (state->diag_verdict!=-1 && state->diag_verdict_n==n && 1<SCF_iter){
        int any_released = 0;
        if (state->diag_verdict==0) return state->diag_verdict;
        MPI_Allreduce(&state->gpusolver_ctx.scratch_released,&any_released,
                      1,MPI_INT,MPI_MAX,mpi_comm_level1);
        if (!any_released) return state->diag_verdict;
        /* Memory admission must be repeated after a trim. Preserve the
           previous serialized spin layout rather than allocating both
           owners merely to discover again that only one can fit. */
        if (state->diag_verdict==2) serial_knob = 2;
    }

    /* the serialized tier only helps when two spin worlds share the device,
       and it rebuilds the second spin's dense Hamiltonian from the packed
       Set_Hamiltonian cache on spin world 0's owner */
    serial_allowed = (serial_knob!=0 && SpinP_switch==1 && numprocs0!=1 &&
                      Set_Hamiltonian_GpuSolver_Packed_CacheReady(state->hamiltonian_cache) &&
                      Set_Hamiltonian_GpuSolver_Packed_OrderMode(state->hamiltonian_cache)==0);

    if (serial_knob==2 && serial_allowed){
        /* testing aid: skip the concurrent probe and go straight to the
           serialized tier */
    }
    else{
        if (owner){
            my_fit = ClusterCol_OwnerReserveProbe(state, n,myworld1,
                                                  serial_allowed ? " concurrently" : "");
        }
        MPI_Allreduce(&my_fit,&fit,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    }

    if (fit==1){
        state->diag_verdict = 1;
    }
    else if (serial_allowed){
        int my_serial = 1;
        int serial_fit = 0;

        /* only spin world 0's owner keeps a reservation in the serialized
           mode: release the other owner's buffers first so the probe below
           sees that memory, and order the release before the probe */
        if (owner && !solver_owner) ClusterCol_GpuSolver_Destroy(state);
        MPI_Barrier(mpi_comm_level1);

        if (solver_owner){
            my_serial = ClusterCol_OwnerReserveProbe(state, n,myworld1," for the serialized mode");
        }
        MPI_Allreduce(&my_serial,&serial_fit,1,MPI_INT,MPI_MIN,mpi_comm_level1);

        if (serial_fit==1){
            state->diag_verdict = 2;
            if (announce && 2<=level_stdout){
                printf("<Cluster_DFT_Col> The device cannot hold both spin owners' GPU buffers at once;"
                       " spin world 0's owner solves both spins serially on the GPU"
                       " (disable with OPENMX_CLUSTER_GPU_DIAG_SERIAL=0).\n");
                fflush(stdout);
            }
        }
        else{
            state->diag_verdict = 0;
        }
    }
    else{
        state->diag_verdict = 0;
    }

    if (state->diag_verdict==0){
host_capacity:
        ClusterCol_GpuSolver_Destroy(state);
        openmx_gemmul8ReleaseWorkspaces();
        acc_wait_all(); acc_clear_freelists();
        MPI_Barrier(mpi_comm_level1);
        /* rank 0 (the announce rank) plans node-local MAGMA and, in a
           multi-node run, falls back to the distributed gpusolver2 path;
           the choice is broadcast before any rank commits to a path */
        int capacity;
        if (state->exact_exchange!=NULL){
            /* a hybrid functional: the exchange matrix is added on the dense
               path of one device above and on the host path of the CPU
               eigensolver, not on the MAGMA and gpusolver2 tiers. Every rank
               takes this branch alike. */
            capacity = OPENMX_CLUSTER_CAPACITY_CPU;
            if (announce && (SCF_iter==1 || state->diag_verdict_n!=n || !openmx_mgpu_host_required())){
                Exact_Exchange_Log(state->exact_exchange,2,
                                   "<EXX>  Cluster collinear n=%d: %s; the hybrid functional uses the CPU eigensolver"
                                   " within the existing MPI layout.\n",n,
                                   openmx_mgpu_host_required() ? "MAGMA does not take the exchange matrix"
                                                               : "the device cannot hold the dense matrices");
            }
        }
        else{
            capacity = openmx_cluster_capacity_select(mpi_comm_level1,n,0,"Cluster collinear");
        }
        state->mgpu_host_dense=0;
        state->gs2_fallback_n=0;
        state->diag_verdict=0;
        if (capacity==OPENMX_CLUSTER_CAPACITY_GS2){
            int admitted;
            /* verdict 0 sends all ranks into the ScaLAPACK layout below,
               whose gpusolver2 branches then run (ClusterCol_UseGs2).  A
               spin-polarized run solves both spins in turn on a grid over
               all ranks instead of each spin on its own world's grid (the
               worlds are contiguous halves of the ranks, one node each). */
            if (SpinP_switch==1 && numprocs0>1){
                ClusterCol_UnionGrid_Ensure(state, n);
                state->ugrid.overlap_n = 0;
                admitted = openmx_cluster_gs2_admit(state->hamiltonian_state,mpi_comm_level1,state->ugrid.ictxt,n,state->ugrid.nblk,0,
                                         "Cluster collinear");
            }
            else{
                admitted = openmx_cluster_gs2_admit(state->hamiltonian_state,mpi_comm_level1,ictxt1,n,nblk,0,"Cluster collinear");
            }
            if (admitted) state->gs2_fallback_n = n;
        }
        else if (capacity==OPENMX_CLUSTER_CAPACITY_MAGMA){
            if (announce) {
                printf("<OpenMX_MGPU> Cluster collinear n=%d: %s MAGMA, host-backed dense matrices; scf.gpu.num upper bound respected.\n",
                       n,openmx_mgpu_host_required()?"forced":"cuSOLVER memory limit ->");
                fflush(stdout);
            }
            state->mgpu_host_dense=1; state->diag_verdict=1;
        }
    }

    /* the union grid lives only while the fallback of a spin-polarized run
       needs it (every rank reaches this point with the same verdict) */
    if (!(state->diag_verdict==0 && state->gs2_fallback_n==n)) ClusterCol_UnionGrid_Free(state);

    state->diag_verdict_n = n;
    return state->diag_verdict;
}

static void ClusterCol_SetMaxNAndPartitions_Cuda(int SCF_iter, const char *mode, double TZ, int n, int numprocs1,
                                            int *MaxN, int *is2, int *ie2)
{
    int ID;
    double av_num;
    double lumos;

    if (SCF_iter==1){
        *MaxN = n;
    }
    else{
        if      (strcasecmp(mode,"scf")==0)     lumos = (double)n*0.100;
        else if (strcasecmp(mode,"dos")==0)     lumos = (double)n*0.200;
        else if (strcasecmp(mode,"lcaoout")==0) lumos = (double)n*0.200;
        else if (strcasecmp(mode,"xanes")==0)   lumos = (double)n*0.200;
        else if (strcasecmp(mode,"diag")==0)    lumos = (double)n*0.200;
        else                                    lumos = (double)n*0.200;

        if (lumos<400.0) lumos = 400.0;
        *MaxN = (int)((TZ-system_charge)/2.0) + (int)lumos;
        if (n<*MaxN) *MaxN = n;
        if (cal_partial_charge) *MaxN = n;
    }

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
