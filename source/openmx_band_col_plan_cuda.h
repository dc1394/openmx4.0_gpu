/* Private to Band_DFT_Col.c. Included after the shared declarations. */

static int BandCol_GemmWorkspaceTurnRelease(void)
{
    /* Releasing the ~1 GiB GEMMul8 workspace once a rank finishes its GPU
       turns in a concurrency group keeps the shared device from filling up
       (8 owner ranks x 1 GiB standing otherwise starves later ranks into the
       FP64 cuBLAS fallback); opt out with OPENMX_BAND_GEMMUL8_TURN_RELEASE=0. */
    return openmx_env_flag_at(OPENMX_ENV_BAND_GEMMUL8_TURN_RELEASE, 1);
}

static int BandCol_EigenvaluesOnlyNoVectors(void)
{
    /* The first (all_knum!=1) diagonalization pass only needs eigenvalues for
       the chemical potential; jobz=CUSOLVER_EIG_MODE_NOVECTOR skips the
       eigenvector build inside cusolverDnXsyevdx and returns identical
       eigenvalues.  Opt out with OPENMX_BAND_SYEVDX_NOVECTOR=0. */
    return openmx_env_flag_at(OPENMX_ENV_BAND_SYEVDX_NOVECTOR, 1);
}

static size_t BandCol_SaturatingMul(size_t a, size_t b)
{
    if (a != 0U && SIZE_MAX / a < b) {
        return SIZE_MAX;
    }
    return a * b;
}

static size_t BandCol_SaturatingAdd(size_t a, size_t b)
{
    if (SIZE_MAX - a < b) {
        return SIZE_MAX;
    }
    return a + b;
}

static size_t BandCol_MaxSize(size_t a, size_t b)
{
    return (a < b) ? b : a;
}

static size_t BandCol_GpuSolverWorkFallbackBytes(int n)
{
    size_t matrix_count = BandCol_SaturatingMul((size_t)n, (size_t)n);
    size_t matrix_bytes = BandCol_SaturatingMul(matrix_count, sizeof(dcomplex));

    return BandCol_SaturatingMul(matrix_bytes, 4U);
}

static size_t BandCol_QueryGpuSolverWorkBytes(BandColState *state, int n, int maxn)
{
    /* The query costs a cusolver handle + stream create/destroy each time and
       runs once per SCF iteration; memoize the two (n, n)/(n, maxn) shapes. */

    cusolverDnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudaError_t cuda_status;
    cusolverStatus_t solver_status;
    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    cusolverEigRange_t range = CUSOLVER_EIG_RANGE_I;
    double vl = 0.0;
    double vu = 0.0;
    int64_t h_meig = 0;
    size_t d_bytes = 0;
    size_t h_bytes = 0;
    size_t fallback = BandCol_GpuSolverWorkFallbackBytes(n);

    if (n <= 0 || maxn <= 0 || n < maxn) {
        return fallback;
    }

    for (int i = 0; i < 2; i++) {
        if (state->QueryGpuSolverWorkBytes_cached_n[i] == n && state->QueryGpuSolverWorkBytes_cached_maxn[i] == maxn && state->QueryGpuSolverWorkBytes_cached_bytes[i] != 0U) {
            return state->QueryGpuSolverWorkBytes_cached_bytes[i];
        }
    }

    cuda_status = OpenMX_Resource_StreamCreate(state->resources,&stream,cudaStreamNonBlocking);
    if (cuda_status != cudaSuccess) {
        return fallback;
    }

    solver_status = OpenMX_Resource_SolverCreate(state->resources,&handle);
    if (solver_status == CUSOLVER_STATUS_SUCCESS) {
        solver_status = cusolverDnSetStream(handle, stream);
    }
    if (solver_status == CUSOLVER_STATUS_SUCCESS) {
        solver_status = cusolverDnXsyevdx_bufferSize(
            handle, NULL, jobz, range, uplo, n, CUDA_C_64F, NULL, n,
            &vl, &vu, 1L, maxn, &h_meig, CUDA_R_64F, NULL,
            CUDA_C_64F, &d_bytes, &h_bytes);
    }

    if (handle != NULL) {
        OpenMX_Resource_SolverDestroy(state->resources,handle);
    }
    OpenMX_Resource_StreamDestroy(state->resources,stream);

    if (solver_status != CUSOLVER_STATUS_SUCCESS || d_bytes == 0U) {
        return fallback;
    }

    state->QueryGpuSolverWorkBytes_cached_n[state->QueryGpuSolverWorkBytes_cached_next]     = n;
    state->QueryGpuSolverWorkBytes_cached_maxn[state->QueryGpuSolverWorkBytes_cached_next]  = maxn;
    state->QueryGpuSolverWorkBytes_cached_bytes[state->QueryGpuSolverWorkBytes_cached_next] = d_bytes;
    state->QueryGpuSolverWorkBytes_cached_next               = (state->QueryGpuSolverWorkBytes_cached_next + 1) % 2;
    return d_bytes;
}

static size_t BandCol_GpuRankOverheadBytes(void)
{
    return openmx_env_mib_bytes_at(OPENMX_ENV_BAND_GPU_RANK_OVERHEAD_MB, 256);
}

static size_t BandCol_GpuTurnRequiredBytes(BandColState *state, int n, int maxn, int size_H1)
{
    size_t matrix_count = BandCol_SaturatingMul((size_t)n, (size_t)n);
    size_t matrix_bytes = BandCol_SaturatingMul(matrix_count, sizeof(dcomplex));
    size_t dense_bytes = BandCol_SaturatingMul(matrix_bytes, 3U);
    size_t vector_bytes = 0U;
    size_t work_bytes;
    size_t gemmul8_bytes;
    size_t packed_count = (0 < size_H1) ? (size_t)size_H1 : 0U;
    size_t construct_bytes;
    size_t dm_bytes;
    size_t transient_bytes;
    size_t required;

    vector_bytes = BandCol_SaturatingAdd(
        BandCol_SaturatingMul((size_t)n, sizeof(dcomplex)),
        BandCol_SaturatingMul((size_t)n, sizeof(double)));
    vector_bytes = BandCol_SaturatingAdd(vector_bytes, sizeof(int32_t));

    work_bytes = BandCol_MaxSize(BandCol_QueryGpuSolverWorkBytes(state, n, n),
                                 BandCol_QueryGpuSolverWorkBytes(state, n, maxn));
    gemmul8_bytes = openmx_gemmul8ZWorkspaceSize(n, n, n);

    /* The dense construction data region contains the sparse-to-dense entry
       map, phases, and the packed H/S copies.  size_H1 bounds both the entry
       and phase counts, so this estimate is conservative for every topology. */
    construct_bytes = BandCol_SaturatingMul(
        packed_count, sizeof(BandColConstructEntry) + 4U * sizeof(double));

    /* The GPU DM path copies three integer maps, phase pairs, eigen/occupation
       vectors, and the packed CDM/EDM outputs. */
    dm_bytes = BandCol_SaturatingMul(
        packed_count, 3U * sizeof(int) + 4U * sizeof(double));
    dm_bytes = BandCol_SaturatingAdd(
        dm_bytes, BandCol_SaturatingMul((size_t)maxn, 2U * sizeof(double)));
    transient_bytes = BandCol_MaxSize(construct_bytes, dm_bytes);

    required = BandCol_SaturatingAdd(dense_bytes, vector_bytes);
    required = BandCol_SaturatingAdd(required, work_bytes);
    required = BandCol_SaturatingAdd(required, gemmul8_bytes);
    required = BandCol_SaturatingAdd(required, BandCol_RefineBasisBytes(state, n));
    required = BandCol_SaturatingAdd(required, transient_bytes);
    required = BandCol_SaturatingAdd(required, BandCol_GpuRankOverheadBytes());
    return required;
}

/* What a refined solve needs beyond BandCol_GpuTurnRequiredBytes, which
   holds the FP64 eigensolver's workspace and the capped GEMMul8 workspace
   beside the dense matrices (d_tmp is the FP32 scratch) and the basis.  The
   FP32 solve's workspace is somewhat larger than the FP64 one, and the
   products take the full GEMMul8 workspace unless blocked, with a buffer of
   their own when their blocks do not fit the scratch.  The two are never
   held together (EigenRefineDevice.shared). */
static size_t BandCol_RefineExtraBytes(BandColState *state, int n, int maxn, int blocked)
{
    size_t const scratch = sizeof(dcomplex) * (size_t)n * (size_t)n;
    size_t const capped = openmx_gemmul8ZWorkspaceSize(n, n, n);
    size_t const planned = BandCol_SaturatingAdd(BandCol_MaxSize(BandCol_QueryGpuSolverWorkBytes(state, n, n),
                                                                 BandCol_QueryGpuSolverWorkBytes(state, n, maxn)),
                                                 capped);
    size_t blocks = openmx_eigen_refine_product_bytes(1, n, maxn);
    size_t solve, products, need;

    if (state->RefineWorkBytes_n != n) {
        state->RefineWorkBytes_bytes = openmx_eigen_refine_fp32_work_bytes(state->resources, 1, n);
        state->RefineWorkBytes_n = (0 < state->RefineWorkBytes_bytes) ? n : 0;
    }
    if (blocks <= scratch) blocks = 0U;
    solve = BandCol_SaturatingAdd(state->RefineWorkBytes_bytes, capped);
    products = BandCol_SaturatingAdd(blocks, openmx_eigen_refine_gemm_bytes(1, n, maxn, blocked));
    need = BandCol_MaxSize(solve, products);
    return (planned < need) ? need - planned : 0U;
}

static size_t BandCol_GpuReserveBytes(size_t total_bytes)
{
    size_t reserve = total_bytes / 10U;
    const size_t minimum = 1536ULL * 1024ULL * 1024ULL;
    const size_t requested = openmx_env_mib_bytes_at(OPENMX_ENV_BAND_GPU_RESERVE_MB, 0);

    if (reserve < minimum) {
        reserve = minimum;
    }
    if (reserve < requested) {
        reserve = requested;
    }
    return reserve;
}

static int BandCol_GpuRequestedMaxTurns(void)
{
    /* By default every k-owner rank that shares the device may solve its
       k-point in the first wave (the plan clamps to the device-group size
       and to the total turn count); the variables only impose an explicit
       upper cap on the concurrency. */
    long requested = openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_CONCURRENT_K,
                     openmx_env_long_at(OPENMX_ENV_BAND_GPU_TURN_GROUP,
                     openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_RANKS_PER_DEVICE, (long)INT_MAX)));

    if (requested < 1L) {
        requested = 1L;
    }
    if ((long)INT_MAX < requested) {
        requested = (long)INT_MAX;
    }
    return (int)requested;
}

static int BandCol_CompareUllDesc(const void *a, const void *b)
{
    const unsigned long long va = *(const unsigned long long *)a;
    const unsigned long long vb = *(const unsigned long long *)b;

    return (va < vb) ? 1 : ((vb < va) ? -1 : 0);
}

/* GPU/CPU crossover of the collinear band dense eigensolver path.  The CPU
   fallback of this path solves every k point twice with a serial ELPA per
   k-point world, so the GPU-dense path pays off well below the global
   GPU_CPU_SWITCH_NUM: measured on one RTX 5080 shared by 8 ranks (14
   irreducible k points), the GPU path is 2.0x at n=832 and 1.4x at n=416,
   with the crossover near n=300-400.  800 matches the DC-LNO threshold
   GPU_CPU_SWITCH_NUM2.  OPENMX_BAND_GPU_SWITCH_NUM=<dim> overrides the
   default for this path only.  Also consulted by DFT.c so the startup
   fallback notice reports the effective value. */
#define BAND_GPU_CPU_SWITCH_NUM 800

int Band_DFT_Col_GpuSwitchNum(void)
{
    long parsed = openmx_env_long_at(OPENMX_ENV_BAND_GPU_SWITCH_NUM, BAND_GPU_CPU_SWITCH_NUM);

    return 0 < parsed && parsed <= INT_MAX ? (int)parsed : BAND_GPU_CPU_SWITCH_NUM;
}

/* Collectively decide whether even ONE k-point's dense GPU solve fits on the
   device.  The adaptive turn ladder can only reduce the concurrency to one
   k-owner rank; when a single rank's requirement (the dense matrices plus the
   cusolver workspace at the size cusolverDnXsyevdx_bufferSize reports, the
   GEMMul8 workspace and the staging transients) does not fit, committing to
   the GPU path would exhaust device memory. Ordinary gpusolver instead
   selects host-backed MAGMA within the configured pool, or exits. The verdict is
   collective over mpi_comm_level1 (the branch controls barrier and
   communicator structure) and sticky until the next SCF restart or a change
   of the matrix size.
   OPENMX_BAND_GPU_DIAG=0 explicitly selects the legacy CPU branch;
   neither =1 nor forced MAGMA bypasses memory admission. */
static int BandCol_CudaDenseFits(BandColState *state, int SCF_iter, int n, int maxn, int size_H1, int myid0)
{

    unsigned long long my_required = 0ULL, req_max = 0ULL;
    unsigned long long my_free = ULLONG_MAX, free_min = 0ULL;
    int my_fit = 1;
    int fit = 0;

    if (openmx_env_flag_at(OPENMX_ENV_BAND_GPU_DIAG, -1)==0 && !openmx_mgpu_host_required()) {
        return 0;
    }
    if (SCF_iter==1 || state->GpuDenseFits_verdict_n!=n) state->mgpu_host_dense=0;
    if (state->exact_exchange != NULL && openmx_mgpu_host_required()) {
        /* a hybrid functional: the exchange matrix is added on the dense path
           of one device and on the block-cyclic path of the CPU eigensolver,
           not on the host-backed MAGMA tier */
        if (myid0==Host_ID && (SCF_iter==1 || state->GpuDenseFits_verdict_n!=n)) {
            Exact_Exchange_Log(state->exact_exchange,2,
                               "<EXX>  Band collinear n=%d: MAGMA does not take the exchange matrix; the hybrid functional uses"
                               " the CPU eigensolver.\n",n);
        }
        state->mgpu_host_dense=0;
        state->GpuDenseFits_verdict=0; state->GpuDenseFits_verdict_n=n;
        return 0;
    }
    if (openmx_mgpu_host_required()) goto host_capacity;

    if (state->GpuDenseFits_verdict != -1 && state->GpuDenseFits_verdict_n == n && 1 < SCF_iter) {
        return state->GpuDenseFits_verdict;
    }

    if (Set_Hamiltonian_OpenACC_Rank_Is_Selected()) {
        int cuda_device = -1;

        if (cudaGetDevice(&cuda_device) == cudaSuccess) {
            acc_wait_all();
            if (cudaDeviceSynchronize() == cudaSuccess) {
                acc_clear_freelists();
            }
        }
    }
    MPI_Barrier(mpi_comm_level1);

    if (Set_Hamiltonian_OpenACC_Rank_Is_Selected()) {
        int cuda_device = -1;

        if (cudaGetDevice(&cuda_device) == cudaSuccess) {
            size_t required = BandCol_GpuTurnRequiredBytes(state, n, maxn, size_H1);
            size_t free_bytes = 0U, total_bytes = 0U;

            if (required == 0U || required == SIZE_MAX ||
                OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                openmx_gpu_consume_oom();
                my_fit = 0;
            }
            else {
                size_t reserve = BandCol_GpuReserveBytes(total_bytes);

                my_required = (unsigned long long)required;
                my_free = (unsigned long long)free_bytes;
                my_fit = (required <= free_bytes && reserve <= free_bytes - required);
            }
        }
        else {
            openmx_gpu_consume_oom();
            my_fit = 0;
        }
    }

    MPI_Allreduce(&my_fit, &fit, 1, MPI_INT, MPI_MIN, mpi_comm_level1);
    MPI_Allreduce(&my_required, &req_max, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, mpi_comm_level1);
    MPI_Allreduce(&my_free, &free_min, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, mpi_comm_level1);

    /* gpusolver2, and a hybrid functional (the MAGMA tier below does not add
       its exchange matrix) */
    if (!fit && (gpusolver2_flag || state->exact_exchange != NULL)) {
        if (myid0==Host_ID) printf("<BandCol> GPU dense memory admission declined; falling back to ELPA/ScaLAPACK.\n");
        state->GpuDenseFits_verdict=0; state->GpuDenseFits_verdict_n=n;
        return 0;
    }
    if (!fit) {
host_capacity:
        BandCol_GpuSolver_Destroy(state);
        openmx_gemmul8ReleaseWorkspaces();
        acc_wait_all(); acc_clear_freelists();
        MPI_Barrier(mpi_comm_level1);
        if (myid0==Host_ID) {
            int total=openmx_mgpu_band_kpoint_count(SpinP_switch,way_of_kpoint,
                Kspace_grid1,Kspace_grid2,Kspace_grid3,num_non_eq_kpt);
            fit = openmx_mgpu_host_plan(total,n,1)!=0;
            if (fit) printf("<OpenMX_MGPU> Band collinear n=%d: %s MAGMA, host-backed dense matrices; scf.gpu.num upper bound respected.\n",
                            n,openmx_mgpu_host_required()?"forced":"cuSOLVER memory limit ->");
            else printf("<OpenMX_MGPU> Band collinear n=%d: %s; using the CPU eigensolver and matrix products.\n",
                        n,openmx_mgpu_host_error());
            fflush(stdout);
        }
        MPI_Bcast(&fit,1,MPI_INT,Host_ID,mpi_comm_level1);
        state->mgpu_host_dense=fit;
    }

    state->GpuDenseFits_verdict = fit;
    state->GpuDenseFits_verdict_n = n;
    return state->GpuDenseFits_verdict;
}

/* The largest c whose c largest requirements and the reserve fit into
   free_bytes (requirements in descending order: their sum grows with c),
   0 when not even one does; *peak is that sum. */
static int BandCol_LargestFittingWave(const unsigned long long *requirements, int cmax, unsigned long long free_bytes,
                                      unsigned long long reserve, unsigned long long *peak)
{
    unsigned long long sum = 0ULL;
    int                fits = 0;

    *peak = 0ULL;
    for (int c = 1; c <= cmax; c++) {
        if (ULLONG_MAX - sum < requirements[c - 1]) break;
        sum += requirements[c - 1];
        if (free_bytes < sum || free_bytes - sum < reserve) break;
        fits = c;
        *peak = sum;
    }
    return fits;
}

/* refined: the call may use the refined eigensolver; fp64: this rank solves in
   FP64, the Hamiltonian or an overlap matrix */
/* The transform borrows scratch from the solver, never its matrices,
   basis or hidden allocations. Return the *additional* bytes per owner,
   or SIZE_MAX if the full product would reduce the wave or the reserve. */
static size_t BandCol_TransformAllowance(size_t full, size_t covered,
                                         size_t room, size_t peak, size_t reserve, int owners)
{
    if (owners <= 0 || !full || full == SIZE_MAX) return SIZE_MAX;
    if (peak > room || reserve > room - peak || covered > peak / (size_t)owners) return SIZE_MAX;
    if (full <= covered) return 0;
    return (full - covered <= (room - peak - reserve) / (size_t)owners) ? full - covered : SIZE_MAX;
}

/* Use the planner's node communicator. No collective is issued from a
   per-owner allocation or from inside a serialized turn. This policy has
   one host slot per owner on the single-k-point, two-pass path. */
static void BandCol_BasisPlan(BandColState *state, MPI_Comm node, int owner, int n)
{
    if (!state->basis_mode) return;
    const double mb = openmx_env_double_at(OPENMX_ENV_BAND_REFINE_BASIS_MB, 1024.0);
    const size_t cap = 0.0 < mb && mb < (double)SIZE_MAX/1048576.0 ? (size_t)(mb*1048576.0) : 0;
    const size_t bytes = BandCol_SaturatingAdd(BandCol_SaturatingMul(sizeof(dcomplex),
                       BandCol_SaturatingMul((size_t)n, (size_t)n)), BandCol_SaturatingMul(sizeof(double),(size_t)n));
    unsigned long long available = 0, lowest = 0;
    int needed = owner && bytes <= cap, owners = 0;
    FILE *file = fopen("/proc/meminfo", "r");
    if (file) {
        char line[256];
        while (fgets(line, sizeof(line), file)) {
            if (sscanf(line, "MemAvailable: %llu kB", &available) == 1) break;
        }
        fclose(file);
    }
    MPI_Allreduce(&available, &lowest, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, node);
    MPI_Allreduce(&needed, &owners, 1, MPI_INT, MPI_SUM, node);
    state->basis_quota = openmx_band_basis_share(lowest, (unsigned)owners, cap, bytes, (unsigned)needed);
}


static int BandCol_AutoGpuTurnLimit(BandColState *state, int requested, int n, int maxn,
                                    int size_H1, int owns_dense_rank, int myid0,
                                    int total_turns, int refined, int fp64)
{
    state->plan_forward_full = 0;
    state->plan_back_rows = 0;
    if (state->mgpu_host_dense) return 1;
    state->plan_verbose = (2 <= level_stdout);
    BandColGpuUuidRecord local_uuid;
    BandColGpuUuidRecord *node_uuids = NULL;
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm device_comm = MPI_COMM_NULL;
    int node_rank = 0, node_ranks = 0;
    int cuda_ok = 0, color = MPI_UNDEFINED;
    int local_limit = requested;
    int global_limit = requested;
    int cuda_device = -1;
    /* [0]: the refinement's products with the full GEMMul8 workspace,
       [1]: with the capped one; alike when no solve is refined.  An FP64
       solve includes what the eigensolver takes without declaring it. */
    size_t required[2] = {0U, 0U};
    size_t declared = 0U;
    int local_blocked = 0;
    const int transform_requested = openmx_env_flag_at(OPENMX_ENV_BAND_GEMM_UNBLOCKED, 0);
    int local_forward = owns_dense_rank ? 0 : 1;
    int local_back_rows = owns_dense_rank ? 0 : n;
    int plan[6], common[6];
    unsigned long long local_min[3] = {0U, 0U, 0U}, group_min[3] = {0U, 0U, 0U};

    memset(&local_uuid, 0, sizeof(local_uuid));
    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_ranks);

    if (owns_dense_rank) {
        int cuda_devices = 0;
        struct cudaDeviceProp prop;
        cudaError_t status = cudaGetDeviceCount(&cuda_devices);

        if (status == cudaSuccess && 0 < cuda_devices) {
            status = cudaGetDevice(&cuda_device);
        }
        if (status == cudaSuccess && 0 <= cuda_device && cuda_device < cuda_devices) {
            status = cudaGetDeviceProperties(&prop, cuda_device);
        }
        if (status == cudaSuccess && 0 <= cuda_device && cuda_device < cuda_devices) {
            local_uuid.valid = 1;
            memcpy(local_uuid.uuid, prop.uuid.bytes, sizeof(local_uuid.uuid));
            const size_t base = BandCol_GpuTurnRequiredBytes(state, n, maxn, size_H1);
            const size_t undeclared = fp64 ? openmx_cusolver_zheev_hidden_bytes(n) : 0U;

            for (int blocked = 1; 0 <= blocked; blocked--) {
                const size_t extra = refined ? BandCol_RefineExtraBytes(state, n, maxn, blocked) : 0U;

                if (transform_requested) {
                    const size_t work = BandCol_MaxSize(BandCol_QueryGpuSolverWorkBytes(state, n, n),
                                                         BandCol_QueryGpuSolverWorkBytes(state, n, maxn));
                    const size_t capped = openmx_gemmul8ZWorkspaceSize(n, n, n);
                    /* The shared solver scratch is released before a full transform.
                       Keep the FP64 solver's hidden bytes charged even here. */
                    local_min[1 + blocked] = BandCol_SaturatingAdd(BandCol_SaturatingAdd(work, capped),
                                                                  extra > undeclared ? extra - undeclared : 0U);
                }
                declared = BandCol_SaturatingAdd(base, extra);
                required[blocked] = BandCol_SaturatingAdd(base, BandCol_MaxSize(extra, undeclared));
            }
            cuda_ok = (base != 0U && required[0] != SIZE_MAX && required[1] != SIZE_MAX);
        }
        if (!cuda_ok) {
            local_limit = 1;
            local_blocked = 1;
        }
    }

    node_uuids = (BandColGpuUuidRecord *)openmx_core_native_malloc(state->resources,1,sizeof(BandColGpuUuidRecord) * (size_t)node_ranks,0);
    if (node_uuids == NULL) {
        BandCol_AbortWithMessage("Failed to allocate Band GPU UUID table.");
    }
    MPI_Allgather(&local_uuid, (int)sizeof(local_uuid), MPI_BYTE,
                  node_uuids, (int)sizeof(local_uuid), MPI_BYTE, node_comm);

    if (cuda_ok) {
        for (int rank = 0; rank < node_ranks; rank++) {
            if (node_uuids[rank].valid &&
                memcmp(node_uuids[rank].uuid, local_uuid.uuid,
                       sizeof(local_uuid.uuid)) == 0) {
                color = rank + 1;
                break;
            }
        }
    }
    openmx_core_native_free(state->resources,node_uuids);

    MPI_Comm_split(node_comm, color, node_rank, &device_comm);
    BandCol_BasisPlan(state, node_comm, owns_dense_rank, n);
    MPI_Comm_free(&node_comm);

    if (cuda_ok && device_comm != MPI_COMM_NULL) {
        int device_rank = 0, device_ranks = 0;
        int memory_ok = 0, group_memory_ok = 0;
        unsigned long long local_free = 0ULL, group_free = 0ULL;
        unsigned long long local_total = 0ULL, group_total = 0ULL;
        unsigned long long local_held = 0ULL, group_held = 0ULL;
        unsigned long long *requirements[2];
        cudaError_t status;

        MPI_Comm_rank(device_comm, &device_rank);
        MPI_Comm_size(device_comm, &device_ranks);

        /* A basis that stayed on the device for the warm start is part of
           the owner's requirement: it does not take the room of its solve. */
        if (refined && state->refine_x != NULL) {
            local_held = (unsigned long long)(sizeof(dcomplex) * (size_t)state->refine_x_n * (size_t)state->refine_x_n);
        }

        acc_wait_all();
        status = cudaDeviceSynchronize();
        if (status == cudaSuccess) {
            acc_clear_freelists();
        }
        MPI_Barrier(device_comm);

        if (status == cudaSuccess) {
            size_t free_bytes = 0U, total_bytes = 0U;
            status = OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes);
            if (status == cudaSuccess) {
                memory_ok = 1;
                local_free = (unsigned long long)free_bytes;
                local_total = (unsigned long long)total_bytes;
            }
        }

        MPI_Allreduce(&memory_ok, &group_memory_ok, 1, MPI_INT, MPI_MIN,
                      device_comm);
        MPI_Allreduce(&local_free, &group_free, 1, MPI_UNSIGNED_LONG_LONG,
                      MPI_MIN, device_comm);
        /* A wave can mix owners at different phases. Only reclaim the
           smallest reusable amount, independently for each active owner.
           Reuse the total-memory collective, even on heterogeneous nodes. */
        local_min[0] = local_total;
        MPI_Allreduce(local_min, group_min, 3, MPI_UNSIGNED_LONG_LONG, MPI_MIN, device_comm);
        group_total = group_min[0];
        MPI_Allreduce(&local_held, &group_held, 1, MPI_UNSIGNED_LONG_LONG,
                      MPI_SUM, device_comm);

        for (int blocked = 0; blocked < 2; blocked++) {
            unsigned long long local_required = (unsigned long long)required[blocked];

            requirements[blocked] = (unsigned long long *)openmx_core_native_malloc(state->resources,1,sizeof(unsigned long long) * (size_t)device_ranks,0);
            if (requirements[blocked] == NULL) {
                BandCol_AbortWithMessage("Failed to allocate Band GPU requirement table.");
            }
            MPI_Allgather(&local_required, 1, MPI_UNSIGNED_LONG_LONG,
                          requirements[blocked], 1, MPI_UNSIGNED_LONG_LONG, device_comm);
            qsort(requirements[blocked], (size_t)device_ranks, sizeof(unsigned long long),
                  BandCol_CompareUllDesc);
        }

        if (group_memory_ok) {
            size_t reserve = BandCol_GpuReserveBytes((size_t)group_total);
            /* As many as possible of the k-owner ranks that share this GPU
               (up to the explicit cap).  The refinement's products take the
               capped GEMMul8 workspace only when the full one leaves no room
               even for a single rank: more ranks at a time gain less than
               the full workspace (see BandNonCol_AutoGpuTurnLimit). */
            const int cmax = (device_ranks < requested) ? device_ranks : requested;
            const unsigned long long room = group_free + group_held;
            int selected_limit = 0;
            unsigned long long selected_peak = 0ULL;

            {
                /* Publish the memory this device needs to run the full
                   k-owner concurrency, so long-lived GPU caches
                   (Set_Hamiltonian's resident tables) leave room for it.
                   Not for the undeclared part: emulated FP64 solves gained
                   nothing from more ranks at a time (see
                   BandNonCol_AutoGpuTurnLimit). */
                const size_t full_need = BandCol_SaturatingAdd(reserve, BandCol_SaturatingMul((size_t)cmax, declared));

                if (full_need != SIZE_MAX) {
                    OpenMX_GpuPhaseNeed_Register(state->phase_needs, "band_col", full_need);
                }
            }

            for (int blocked = 0; blocked < 2 && selected_limit == 0; blocked++) {
                selected_limit = BandCol_LargestFittingWave(requirements[blocked], cmax, room,
                                                            (unsigned long long)reserve, &selected_peak);
                local_blocked = blocked;
            }

            if (transform_requested && selected_limit > 0 && room <= SIZE_MAX && selected_peak <= SIZE_MAX) {
                const size_t capped = openmx_gemmul8ZWorkspaceSize(n, n, n);
                const size_t square = openmx_gemmul8UnblockedWorkspaceSize(1, n, n, n);
                const int panel = openmx_env_flag_at(OPENMX_ENV_BAND_RECT_BACK, 0) && maxn > 0 && maxn < n;
                const int rows = panel ? maxn : n;
                const size_t back = panel ? openmx_gemmul8UnblockedWorkspaceSize(1, rows, n, n) : square;
                const size_t covered = (size_t)group_min[1 + local_blocked];
                size_t forward_bytes = square;
                size_t forward_cap = capped;
#if OPENMX_GPU_CUDA
                if (state->forward_L) {
                    forward_bytes = openmx_band_fast_workspace(n, state->forward_L, 1);
                    forward_cap = openmx_band_fast_workspace(n, state->forward_L, 0);
                }
#endif
                const size_t f = BandCol_TransformAllowance(forward_bytes, covered, (size_t)room,
                                                            (size_t)selected_peak, reserve, selected_limit);
                const size_t b = BandCol_TransformAllowance(back, covered, (size_t)room,
                                                            (size_t)selected_peak, reserve, selected_limit);
                local_forward = forward_bytes > forward_cap && f != SIZE_MAX;
                local_back_rows = back > capped && b != SIZE_MAX ? rows : 0;
                selected_peak += (unsigned long long)selected_limit *
                                 BandCol_MaxSize(local_forward ? f : 0U, local_back_rows ? b : 0U);
            }
            if (selected_limit == 0) {
                selected_limit = 1;
                selected_peak = requirements[1][0];
                if (device_rank == 0 && 2 <= level_stdout) {
                    fprintf(stderr,
                            "Band_DFT_Col: GPU device %d cannot retain the full reserve; "
                            "forcing one GPU k-owner rank.\n", cuda_device);
                    fflush(stderr);
                }
            }

            /* what the selected wave takes, for caches that stay on the
               device beside it (Mixing_H's residual history) */
            if (selected_peak <= (unsigned long long)(SIZE_MAX - reserve) &&
                OpenMX_GpuPhaseNeed_MaxPrefixed(state->phase_needs, "plan_band_col") < (size_t)selected_peak + reserve) {
                OpenMX_GpuPhaseNeed_Register(state->phase_needs, "plan_band_col", (size_t)selected_peak + reserve);
            }

            /* When every rank sharing the device fits at once, the turn
               groups no longer bound the memory: run all (spin, k) turns as
               one group so no barrier interrupts the concurrent solves. */
            if (selected_limit == device_ranks && device_ranks <= requested &&
                selected_limit < total_turns) {
                local_limit = total_turns;
            }
            else {
                local_limit = selected_limit;
            }

            if (device_rank == 0 && 2 <= level_stdout) {
                const int choice = 2 * selected_limit + local_blocked;

                if (state->AutoGpuTurnLimit_last_limit != choice || state->AutoGpuTurnLimit_last_device_ranks != device_ranks) {
                    printf("<Band_DFT_Col> GPU device %d: %d k-owner rank(s), "
                           "GPU concurrency=%d, turn group=%d, per-rank=%.3f GiB, "
                           "peak=%.3f GiB, free=%.3f GiB, reserve=%.3f GiB%s\n",
                           cuda_device, device_ranks, selected_limit, local_limit,
                           (double)required[local_blocked] / (1024.0 * 1024.0 * 1024.0),
                           (double)selected_peak / (1024.0 * 1024.0 * 1024.0),
                           (double)room / (1024.0 * 1024.0 * 1024.0),
                           (double)reserve / (1024.0 * 1024.0 * 1024.0),
                           (local_blocked && required[0] != required[1]) ? ", blocked refinement products" : "");
                    fflush(stdout);
                    state->AutoGpuTurnLimit_last_limit = choice;
                    state->AutoGpuTurnLimit_last_device_ranks = device_ranks;
                }
            }
        } else {
            local_limit = 1;
            local_blocked = 1;
            if (device_rank == 0 && 2 <= level_stdout) {
                fprintf(stderr,
                        "Band_DFT_Col: failed to query common GPU memory; "
                        "using one GPU k-owner rank at a time.\n");
                fflush(stderr);
            }
        }

        openmx_core_native_free(state->resources,requirements[0]);
        openmx_core_native_free(state->resources,requirements[1]);
        MPI_Comm_free(&device_comm);
    }

    plan[0] = local_limit;
    plan[1] = -local_blocked;
    plan[2] = transform_requested ? local_forward : 0;
    plan[3] = transform_requested ? local_back_rows : 0;
#if OPENMX_GPU_CUDA
    /* Agree on the exact policy in the existing reduction. If any
       participant is ineligible, never use work sized for fewer moduli. */
    plan[4] = state->forward_L;
    plan[5] = -state->forward_L;
    MPI_Allreduce(plan, common, 6, MPI_INT, MPI_MIN, mpi_comm_level1);
    if (common[4] != -common[5]) {
        state->forward_L = 0;
        common[2] = 0;
    }
#else
    MPI_Allreduce(plan, common, 4, MPI_INT, MPI_MIN, mpi_comm_level1);
#endif
    if (transform_requested) {
        state->plan_forward_full = common[2];
        state->plan_back_rows = common[3];
    }
    global_limit = common[0];
    state->plan_blocked_products = -common[1];
    return global_limit;
}
