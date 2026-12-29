/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

static int Set_Hamiltonian_OpenACC_Enabled(void)
{
    return (scf_eigen_lib_flag == GPUSOLVER && gpu_rank_device_usable());
}

static int Set_Hamiltonian_MatrixElements_OpenACC_Enabled(void)
{
    /* This is the expensive part of Set_Hamiltonian.  It is enabled for
       GPUSOLVER by default and can be disabled for comparison/debugging. */
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_MATRIX_GPU, 1);
}

static int Set_Hamiltonian_MatrixElements_CudaKernel_Enabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_CUDA_KERNEL, 1);
}

typedef struct {
    MPI_Comm device_comm;
    int selected;
    int use_gpu;
    int cuda_device;
    int device_rank;
    int device_ranks;
    int concurrent_ranks;
    int turn;
    int turns;
    int resident_admit_mask;
    int release_resident;
    size_t resident_group_bytes;
    size_t registered_need_bytes;
    size_t required_bytes;
    size_t peak_bytes;
    size_t free_bytes;
    size_t total_bytes;
    size_t reserve_bytes;
} SetHamiltonianGpuTurnPlan;

static int Set_Hamiltonian_Stream_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const SetHamiltonianGpuTurnPlan *plan,
                                                  int Cnt_kind, int myid, const OpenMXElectronicViews *electronic);
static int Set_Hamiltonian_OnTheFly_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic,
                                                    const SetHamiltonianGpuTurnPlan *plan,
                                                    int Cnt_kind, int myid, const OpenMXElectronicViews *electronic);

typedef struct {
    int valid;
    unsigned char uuid[16];
} SetHamiltonianGpuUuidRecord;

static int Set_Hamiltonian_compare_ull_desc(const void *a, const void *b)
{
    const unsigned long long va = *(const unsigned long long *)a;
    const unsigned long long vb = *(const unsigned long long *)b;
    return (va < vb) ? 1 : ((vb < va) ? -1 : 0);
}

static size_t Set_Hamiltonian_GpuReserveBytes(size_t total_bytes)
{
    size_t reserve = total_bytes / 10U;
    const size_t gemmul8_reserve = 1536ULL * 1024ULL * 1024ULL;
    const size_t requested = openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_GPU_RESERVE_MB, 0);

    if (reserve < gemmul8_reserve) reserve = gemmul8_reserve;
    if (reserve < requested) reserve = requested;
    return reserve;
}

static int Set_Hamiltonian_GpuRequestedMaxRanks(void)
{
    /* By default every MPI rank that shares the device may join the first
       wave (the plan clamps to the actual device-group size); the variable
       only imposes an explicit upper cap. */
    long requested = openmx_env_long_at(OPENMX_ENV_SETHAM_GPU_MAX_RANKS_PER_DEVICE, (long)INT_MAX);

    if (requested < 1L) requested = 1L;
    if ((long)INT_MAX < requested) requested = (long)INT_MAX;
    return (int)requested;
}

static int Set_Hamiltonian_GpuSerialWaves(void)
{
    /* Prefer the hybrid policy on smaller GPUs: the first fitting wave uses
       the GPU while the remaining ranks compute on the CPU concurrently.  A
       large-memory GPU naturally admits every rank into that first wave.
       Set the variable to one to force every later wave through the GPU. */
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_GPU_SERIAL_WAVES, 0);
}

static int Set_Hamiltonian_GpuResidentEnabled(void)
{
    /* Keep the SCF-invariant tables (orbitals, grid indices, pair metadata)
       resident on the device across SCF iterations.  Residency is attempted
       only when every rank sharing the GPU runs in the single wave and the
       resident total leaves the configured floor free for the eigensolver
       and the grid routines.  Set to zero to force per-iteration staging. */
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_GPU_RESIDENT, 1);
}

static size_t Set_Hamiltonian_GpuResidentFloorBytes(int have_registered_need)
{
    /* Device memory that must remain free after the resident tables are
       uploaded.  When a GPU phase has published its full-concurrency need
       that need is charged separately, so only a small base margin is
       kept; without any registration the legacy conservative default
       protects the (non-publishing) cluster solvers.  The environment
       variable overrides both defaults. */
    return openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_GPU_RESIDENT_FLOOR_MB,
                                   have_registered_need ? 4096ULL : 16384ULL);
}


static size_t Set_Hamiltonian_GpuTestNeedBytes(int call_index)
{
    /* Testing hook: pretend a GPU phase registered this need (MiB) from the
       given matrix-elements call on (1-based, default 1), so the defer,
       partial-residency and backoff paths can be exercised on any GPU. */
    const unsigned long long mib = openmx_env_ulong_at(OPENMX_ENV_SETHAM_GPU_TEST_NEED_MB, 0ULL);
    const long from_call = openmx_env_long_at(OPENMX_ENV_SETHAM_GPU_TEST_NEED_FROM_CALL, 1L);

    if (mib == 0ULL || call_index < from_call) return 0;
    return openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_GPU_TEST_NEED_MB, 0ULL);
}

/* the on-the-fly share (bytes per non-resident rank) the matrix-elements
   plan keeps free beside the staged wave; defined with the on-the-fly code */
static size_t Set_Hamiltonian_OTF_ShareTarget(int Cnt_kind, int myid);
static void Set_Hamiltonian_OTF_Release(OpenMXHamiltonianGpuState *hamiltonian_state);
static int SETH_OTF_ReleaseCentral(OpenMXHamiltonianGpuState *hamiltonian_state);
static size_t Set_Hamiltonian_OTF_MarginBytes(void);

static SetHamiltonianGpuTurnPlan Set_Hamiltonian_CreateGpuTurnPlan(OpenMXHamiltonianGpuState *hamiltonian_state, size_t required_bytes,
                                                                   const size_t *resident_request_class,
                                                                   int resident_active,
                                                                   size_t otf_share_bytes,
                                                                   const char *where, int myid)
{
    SetHamiltonianGpuTurnPlan plan;
    unsigned long long phase_need = 0ULL;
    unsigned long long diag_need = 0ULL;
    unsigned long long group_cls[SETH_RES_NCLASS] = {0ULL, 0ULL, 0ULL, 0ULL};
    SetHamiltonianGpuUuidRecord local_uuid;
    SetHamiltonianGpuUuidRecord *node_uuids = NULL;
    MPI_Comm node_comm = MPI_COMM_NULL;
    int node_rank = 0, node_ranks = 0;
    int cuda_ok = 0, color = MPI_UNDEFINED;
    int local_memory_ok = 0, group_memory_ok = 0;
    unsigned long long local_free = 0, group_free = 0;
    unsigned long long local_total = 0, group_total = 0;
    unsigned long long local_required = 0;
    unsigned long long *requirements = NULL;
    cudaError_t cuda_status = cudaSuccess;

    memset(&plan, 0, sizeof(plan));
    memset(&local_uuid, 0, sizeof(local_uuid));
    plan.device_comm = MPI_COMM_NULL;
    plan.cuda_device = -1;
    plan.required_bytes = required_bytes;
    plan.selected = (Set_Hamiltonian_OpenACC_Work_Rank_Selected && 0 < required_bytes);

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_ranks);

    if (plan.selected) {
        int cuda_devices = 0;
        int acc_devices = acc_get_num_devices(acc_device_nvidia);
        struct cudaDeviceProp prop;

        cuda_status = cudaGetDeviceCount(&cuda_devices);
        if (cuda_status == cudaSuccess && 0 < cuda_devices && 0 < acc_devices) {
            cuda_status = cudaGetDevice(&plan.cuda_device);
        }
        if (cuda_status == cudaSuccess && 0 <= plan.cuda_device &&
            plan.cuda_device < cuda_devices && plan.cuda_device < acc_devices) {
            cuda_status = cudaGetDeviceProperties(&prop, plan.cuda_device);
        }
        if (cuda_status == cudaSuccess && 0 <= plan.cuda_device &&
            plan.cuda_device < cuda_devices && plan.cuda_device < acc_devices) {
            acc_set_device_num(plan.cuda_device, acc_device_nvidia);
            local_uuid.valid = 1;
            memcpy(local_uuid.uuid, prop.uuid.bytes, sizeof(local_uuid.uuid));
            cuda_ok = 1;
        }
    }

    node_uuids = (SetHamiltonianGpuUuidRecord *)Set_Hamiltonian_malloc(
        sizeof(SetHamiltonianGpuUuidRecord) * (size_t)node_ranks, "GPU UUID table", myid);
    MPI_Allgather(&local_uuid, (int)sizeof(local_uuid), MPI_BYTE,
                  node_uuids, (int)sizeof(local_uuid), MPI_BYTE, node_comm);

    if (cuda_ok) {
        for (int rank = 0; rank < node_ranks; rank++) {
            if (node_uuids[rank].valid &&
                memcmp(node_uuids[rank].uuid, local_uuid.uuid, sizeof(local_uuid.uuid)) == 0) {
                color = rank + 1;
                break;
            }
        }
    }
    free(node_uuids);

    MPI_Comm_split(node_comm, color, node_rank, &plan.device_comm);
    MPI_Comm_free(&node_comm);

    if (!plan.selected) return plan;
    if (!cuda_ok || plan.device_comm == MPI_COMM_NULL) {
        fprintf(stderr, "Set_Hamiltonian: rank %d %s cannot initialize CUDA/OpenACC; using CPU.\n", myid, where);
        fflush(stderr);
        return plan;
    }

    MPI_Comm_rank(plan.device_comm, &plan.device_rank);
    MPI_Comm_size(plan.device_comm, &plan.device_ranks);

    /* Deleted OpenACC allocations are private to each MPI process.  Return
       all of them before the physical-GPU group measures its common free
       memory, otherwise the cap can be reduced by stale freelist storage. */
    acc_wait_all();
    cuda_status = cudaDeviceSynchronize();
    if (cuda_status == cudaSuccess) acc_clear_freelists();
    MPI_Barrier(plan.device_comm);

    if (cuda_status == cudaSuccess) {
        size_t free_bytes = 0, total_bytes = 0;
        cuda_status = OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes);
        if (cuda_status == cudaSuccess && required_bytes <= (size_t)ULLONG_MAX &&
            free_bytes <= (size_t)ULLONG_MAX && total_bytes <= (size_t)ULLONG_MAX) {
            local_memory_ok = 1;
            local_free = (unsigned long long)free_bytes;
            local_total = (unsigned long long)total_bytes;
            local_required = (unsigned long long)required_bytes;
        }
    }

    MPI_Allreduce(&local_memory_ok, &group_memory_ok, 1, MPI_INT, MPI_MIN, plan.device_comm);
    if (!group_memory_ok) {
        if (plan.device_rank == 0) {
            fprintf(stderr, "Set_Hamiltonian: %s failed to query common GPU memory; using CPU.\n", where);
            fflush(stderr);
        }
        return plan;
    }

    MPI_Allreduce(&local_free, &group_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, plan.device_comm);
    MPI_Allreduce(&local_total, &group_total, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, plan.device_comm);
    requirements = (unsigned long long *)Set_Hamiltonian_malloc(
        sizeof(unsigned long long) * (size_t)plan.device_ranks, "GPU turn requirements", myid);
    MPI_Allgather(&local_required, 1, MPI_UNSIGNED_LONG_LONG,
                  requirements, 1, MPI_UNSIGNED_LONG_LONG, plan.device_comm);
    qsort(requirements, (size_t)plan.device_ranks, sizeof(unsigned long long), Set_Hamiltonian_compare_ull_desc);

    plan.free_bytes = (size_t)group_free;
    plan.total_bytes = (size_t)group_total;
    plan.reserve_bytes = Set_Hamiltonian_GpuReserveBytes(plan.total_bytes);

    {
        /* Collect the group-wide resident-class requests and the largest
           need any GPU phase has published for this device.  Both are
           gathered before the admission scan so a resident cache under
           pressure can release even when no rank is admitted this call. */
        unsigned long long local_cls[SETH_RES_NCLASS];
        unsigned long long local_needs[2], group_needs[2] = {0ULL, 0ULL};
        unsigned long long test_need = (unsigned long long)hamiltonian_state->test_need_now;

        for (int c = 0; c < SETH_RES_NCLASS; c++) {
            local_cls[c] = (resident_request_class != NULL) ?
                (unsigned long long)resident_request_class[c] : 0ULL;
        }

        /* [0]: the largest need of any registered GPU phase; [1]: the same
           restricted to the diagonalization planners.  The test hook counts
           as a diagonalization need so it exercises the same branches. */
        local_needs[0] = (unsigned long long)OpenMX_GpuPhaseNeed_Max(hamiltonian_state->phase_needs);
        local_needs[1] = (unsigned long long)OpenMX_GpuPhaseNeed_MaxPrefixed(hamiltonian_state->phase_needs, "band_");
        if (local_needs[0] < test_need) local_needs[0] = test_need;
        if (local_needs[1] < test_need) local_needs[1] = test_need;

        MPI_Allreduce(local_cls, group_cls, SETH_RES_NCLASS,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, plan.device_comm);
        MPI_Allreduce(local_needs, group_needs, 2,
                      MPI_UNSIGNED_LONG_LONG, MPI_MAX, plan.device_comm);
        phase_need = group_needs[0];
        diag_need = group_needs[1];
        plan.registered_need_bytes = (size_t)phase_need;

        if (resident_active && 0ULL < phase_need) {
            unsigned long long floor_bytes =
                (unsigned long long)Set_Hamiltonian_GpuResidentFloorBytes(1);

            if (group_free < phase_need || floor_bytes > group_free - phase_need) {
                plan.release_resident = 1;
            }
        }
    }

    {
        /* Start from every MPI rank that shares this GPU and step down until
           the wave fits.  The requirements are sorted in descending order,
           so the peak of the top-c ranks grows monotonically with c and one
           prefix scan yields the largest fitting concurrency. */
        const int requested_max = Set_Hamiltonian_GpuRequestedMaxRanks();
        const int cmax = (plan.device_ranks < requested_max) ? plan.device_ranks : requested_max;
        unsigned long long peak = 0;

        for (int c = 1; c <= cmax; c++) {
            if (ULLONG_MAX - peak < requirements[c - 1]) break;
            peak += requirements[c - 1];

            if (peak <= group_free && (unsigned long long)plan.reserve_bytes <= group_free - peak) {
                plan.concurrent_ranks = c;
                plan.peak_bytes = (size_t)peak;
            }
            else {
                break;
            }
        }

        /* The hybrid wave: the ranks left out of it evaluate their orbitals
           on the fly, and they, not the staged ranks, set the time of the
           phase (RTX 5080, 2026-10-08: staged ranks 0.65 s per step and
           0.8 s waiting at the barrier, on-the-fly ranks 1.4 s with their
           full workspace, 2.1 s with half of it).  Extra staged ranks
           therefore buy nothing, while each one takes a table's worth of
           memory from the on-the-fly budget.  Shrink the wave until every
           rank outside it gets its target workspace; a wave of one is
           always kept. */
        if (0 < otf_share_bytes && 0 < plan.concurrent_ranks && plan.concurrent_ranks < plan.device_ranks) {
            const unsigned long long margin = (unsigned long long)Set_Hamiltonian_OTF_MarginBytes();
            int c = plan.concurrent_ranks;

            peak = (unsigned long long)plan.peak_bytes;
            while (1 < c) {
                const unsigned long long outside = (unsigned long long)(plan.device_ranks - c);
                unsigned long long left = (peak + margin <= group_free) ? group_free - peak - margin : 0ULL;

                if ((unsigned long long)otf_share_bytes <= left / outside) break;
                peak -= requirements[c - 1];
                c--;
            }
            if (c < plan.concurrent_ranks) {
                plan.concurrent_ranks = c;
                plan.peak_bytes = (size_t)peak;
            }
        }
    }
    free(requirements);

    if (plan.concurrent_ranks == 0) {
        if (plan.device_rank == 0 && 2 <= level_stdout) {
            fprintf(stderr,
                    "Set_Hamiltonian: %s does not fit even one whole GPU rank: free %.3f GiB, reserve %.3f GiB.\n",
                    where, (double)plan.free_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)plan.reserve_bytes / (1024.0 * 1024.0 * 1024.0));
            fflush(stderr);
        }
        return plan;
    }

    plan.use_gpu = 1;
    plan.turn = plan.device_rank / plan.concurrent_ranks;
    plan.turns = (plan.device_ranks + plan.concurrent_ranks - 1) / plan.concurrent_ranks;

    if (!plan.release_resident && plan.concurrent_ranks == plan.device_ranks) {
        /* Residency is a group affair: it is attempted only when every rank
           sharing this GPU runs in the single wave.  The budget respects the
           largest published GPU-phase need (band diagonalization) plus a
           small base margin; without any publication the band solvers defer
           until their first diagonalization has published, while the
           non-publishing solvers keep the legacy conservative floor.  The
           classes are admitted greedily in descending size order, so a
           partial set is kept when the whole set does not fit. */
        unsigned long long budget = 0ULL;
        unsigned long long total_request = 0ULL;
        int have_budget = 0;

        for (int c = 0; c < SETH_RES_NCLASS; c++) total_request += group_cls[c];

        if (0ULL < total_request) {
            if (0ULL < diag_need) {
                unsigned long long floor_bytes =
                    (unsigned long long)Set_Hamiltonian_GpuResidentFloorBytes(1);

                if (phase_need <= group_free && floor_bytes <= group_free - phase_need) {
                    budget = group_free - phase_need - floor_bytes;
                    have_budget = 1;
                }
            }
            else if (Solver == 3) {
                /* Band solvers publish their full k-concurrency need only
                   from the first diagonalization on.  Deferring admission
                   until then used to force the SCF-1 build through the
                   full host pack -- the multi-GiB transient that OOMs
                   reduced-node runs -- so admit provisionally against half
                   of what is left above the legacy floor.  When the real
                   need arrives next iteration, the release_resident path
                   claws the memory back if it does not fit. */
                unsigned long long floor_bytes =
                    (unsigned long long)Set_Hamiltonian_GpuResidentFloorBytes(0);

                if (floor_bytes <= group_free) {
                    budget = (group_free - floor_bytes) / 2ULL;
                    have_budget = 1;
                }
            }
            else {
                /* The cluster diagonalization does not publish its need, so
                   keep the conservative legacy floor even when other phases
                   (density-grid staging) have registered theirs. */
                unsigned long long floor_bytes =
                    (unsigned long long)Set_Hamiltonian_GpuResidentFloorBytes(0);

                if (floor_bytes <= group_free) {
                    budget = group_free - floor_bytes;
                    have_budget = 1;
                }
            }
        }

        if (have_budget) {
            for (int c = 0; c < SETH_RES_NCLASS; c++) {
                if (0ULL < group_cls[c] && group_cls[c] <= budget) {
                    plan.resident_admit_mask |= (1 << c);
                    plan.resident_group_bytes += (size_t)group_cls[c];
                    budget -= group_cls[c];
                }
            }
        }
    }

    if (plan.device_rank == 0 && 2 <= level_stdout) {


        if (hamiltonian_state->last_device_ranks != plan.device_ranks || hamiltonian_state->last_concurrent != plan.concurrent_ranks) {
            printf("<Set_Hamiltonian> GPU device %d: %d Hamiltonian rank(s), GPU concurrency=%d, %s=%d, "
                   "peak=%.3f GiB, free=%.3f GiB, reserve=%.3f GiB\n",
                   plan.cuda_device, plan.device_ranks, plan.concurrent_ranks,
                   Set_Hamiltonian_GpuSerialWaves() ? "serialized waves" : "CPU fallback ranks",
                   Set_Hamiltonian_GpuSerialWaves() ? plan.turns : plan.device_ranks - plan.concurrent_ranks,
                   (double)plan.peak_bytes / (1024.0 * 1024.0 * 1024.0),
                   (double)plan.free_bytes / (1024.0 * 1024.0 * 1024.0),
                   (double)plan.reserve_bytes / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
            hamiltonian_state->last_device_ranks = plan.device_ranks;
            hamiltonian_state->last_concurrent = plan.concurrent_ranks;
        }
    }

    return plan;
}

static void Set_Hamiltonian_DestroyGpuTurnPlan(SetHamiltonianGpuTurnPlan *plan)
{
    if (plan->device_comm != MPI_COMM_NULL) MPI_Comm_free(&plan->device_comm);
}

static int Set_Hamiltonian_Base_OpenACC_Enabled(void)
{
    /* The packed base add costs more in packing and transfers than the
       trivial CPU loop (measured 10 ms vs 2 ms per iteration), so the GPU
       path remains opt-in.  The quadrature below is the performance-critical
       GPU path and is enabled independently. */
    if (Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1 || xmcd_calc == 1) return 0;
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_BASE_GPU, 0);
}

static void *Set_Hamiltonian_malloc(size_t bytes, const char *name, int myid)
{
    void *p;

    if (bytes == 0) {
        bytes = 1;
    }

    p = malloc(bytes);
    if (p == NULL) {
        char message[256];
        snprintf(message, sizeof(message), "failed to allocate %s", name);
        Set_Hamiltonian_abort("OpenACC", message, myid);
    }

    return p;
}

static void Set_Hamiltonian_ResidentMaskLabel(int mask, char *buf, size_t buf_len)
{
    static const char *names[SETH_RES_NCLASS] = {"orbs1", "orbs0", "nolg", "meta"};
    size_t off = 0;
    int c;

    buf[0] = '\0';
    for (c = 0; c < SETH_RES_NCLASS; c++) {
        if ((mask & (1 << c)) && off + 8 < buf_len) {
            off += (size_t)snprintf(buf + off, buf_len - off, "%s%s", (0 < off) ? "+" : "", names[c]);
        }
    }
    if (buf[0] == '\0') snprintf(buf, buf_len, "none");
}

/* Streaming writer used by the pack-direct path of the Ensure cache build:
   values are staged through a small slab and flushed with
   acc_memcpy_to_device into the enter-data-created device buffer, so the
   multi-GiB host array is never written (its pages stay uncommitted).  This
   is what keeps the SCF-1 table build off the host: the packed tables are
   the node's whole-system orbital data, ~16 GiB/node for the 650-atom case
   and ~47 GiB on a 512-atom single node, which is exactly what used to OOM
   the reduced-node runs. */
typedef struct {
    char  *slab;
    size_t cap;
    size_t fill;
    char  *dev_base;
    size_t dev_off;
} SetHamiltonianDirectWriter;

static void Set_Hamiltonian_DW_Flush(SetHamiltonianDirectWriter *w)
{
    if (w->fill != 0) {
        acc_memcpy_to_device(w->dev_base + w->dev_off, w->slab, w->fill);
        w->dev_off += w->fill;
        w->fill = 0;
    }
}

static void Set_Hamiltonian_DW_Push(SetHamiltonianDirectWriter *w, const void *src, size_t bytes)
{
    const char *s = (const char *)src;

    while (bytes != 0) {
        size_t room = w->cap - w->fill;
        size_t take = (bytes < room) ? bytes : room;

        memcpy(w->slab + w->fill, s, take);
        w->fill += take;
        s += take;
        bytes -= take;
        if (w->fill == w->cap) Set_Hamiltonian_DW_Flush(w);
    }
}

/* Return the physical pages of a staging buffer to the kernel while keeping
   its virtual range (the OpenACC present table stays keyed on it).  Used for
   buffers whose only reader is the device once their copy is resident: the
   host mirror would otherwise hold the same hundreds of MB per rank for the
   whole SCF loop purely as re-upload insurance. */
static void Set_Hamiltonian_ME_DiscardHostPages(void *ptr, size_t bytes)
{
    const size_t page = 4096;
    uintptr_t lo = ((uintptr_t)ptr + page - 1) & ~(uintptr_t)(page - 1);
    uintptr_t hi = ((uintptr_t)ptr + bytes) & ~(uintptr_t)(page - 1);

    if (ptr == NULL || hi <= lo) return;
    /* failure just means the pages stay resident, which is the status quo */
    (void)madvise((void *)lo, (size_t)(hi - lo), MADV_DONTNEED);
}

/* Refill the orbital/grid-index tables whose host pages were discarded after
   device residency.  Only orbs0buf/orbs1buf/nolg_MN are ever discarded;
   nolg_Nc is rewritten too because it shares this loop, which is harmless. */
static void Set_Hamiltonian_ME_RepackOrbTables(SetHamiltonianMatrixElementsCache *cache, int myid)
{
    if (cache->host_discarded == 0 || !cache->ready) {
        cache->host_discarded = 0;
        return;
    }

    for (int pair = 0; pair < cache->pair_count; pair++) {
        int Mc_AN = cache->pair_Mc_AN[pair];
        int h_AN = cache->pair_h_AN[pair];
        int NO0 = cache->pair_NO0[pair];
        int NO1 = cache->pair_NO1[pair];
        int NOLG = cache->pair_NOLG[pair];
        int Gc_AN = M2G[Mc_AN];
        int Gh_AN = natn[Gc_AN][h_AN];
        int Mh_AN = F_G2M[Gh_AN];
        size_t nolg_off = cache->pair_nolg_offset[pair];
        size_t orbs1_off = cache->pair_orbs1_offset[pair];

        if (h_AN == 0) {
            size_t orbs0_off = cache->pair_orbs0_offset[pair];

            for (int Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
                for (int i = 0; i < NO0; i++) {
                    cache->orbs0buf[orbs0_off + (size_t)Nc * (size_t)NO0 + (size_t)i] = Orbs_Grid[Mc_AN][Nc][i];
                }
            }
        }

        for (int Nog = 0; Nog < NOLG; Nog++) {
            int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
            int MN = MGridListAtom[Mc_AN][Nc];
            int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];
            Type_Orbs_Grid *orbs1 = (G2ID[Gh_AN] == myid) ? Orbs_Grid[Mh_AN][Nh] : Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];

            cache->nolg_MN[nolg_off + (size_t)Nog] = MN;
            cache->nolg_Nc[nolg_off + (size_t)Nog] = Nc;
            for (int j = 0; j < NO1; j++) {
                cache->orbs1buf[orbs1_off + (size_t)Nog * (size_t)NO1 + (size_t)j] = orbs1[j];
            }
        }
    }

    cache->host_discarded = 0;
}

/* Explicit CUDA allocations make a late capacity failure recoverable.  The
   OpenACC present table only borrows these private buffers; it never owns or
   implicitly allocates them.  Roll back new mappings without touching an
   existing resident class. */
typedef struct { void *host; size_t bytes; int created; } SetHGpuMapping;

static void SetH_Unmap(void *host)
{
    void *device = host ? acc_deviceptr(host) : NULL;
    if (!device) return;
    acc_unmap_data(host);
    if (cudaFree(device) != cudaSuccess)
        Set_Hamiltonian_abort("SetH_Unmap", "CUDA buffer release failed", Host_ID);
}

static void SetH_UnmapBatch(SetHGpuMapping *maps, int count)
{
    for (int i = count - 1; i >= 0; i--) {
        if (maps[i].created) SetH_Unmap(maps[i].host);
        maps[i].created = 0;
    }
}

static int SetH_MapBatch(SetHGpuMapping *maps, int count, int copy)
{
    for (int i = 0; i < count; i++) {
        void *device = NULL;
        maps[i].created = 0;
        if (!maps[i].bytes || acc_deviceptr(maps[i].host)) continue;
        if (OpenMXGpuMalloc(&device, maps[i].bytes) != cudaSuccess) {
            openmx_gpu_consume_oom();
            SetH_UnmapBatch(maps, i);
            return 0;
        }
        acc_map_data(maps[i].host, device, maps[i].bytes);
        maps[i].created = 1;
        if (copy && cudaMemcpy(device, maps[i].host, maps[i].bytes,
                               cudaMemcpyHostToDevice) != cudaSuccess)
            Set_Hamiltonian_abort("SetH_MapBatch", "CUDA upload failed", Host_ID);
    }
    return 1;
}

static void Set_Hamiltonian_ME_EnterDeviceCache(OpenMXHamiltonianGpuState *hamiltonian_state, const SetHamiltonianGpuTurnPlan *plan)
{
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);

    SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
    int *pair_NO0 = cache->pair_NO0;
    int *pair_NO1 = cache->pair_NO1;
    int *pair_NOLG = cache->pair_NOLG;
    int *nolg_MN = cache->nolg_MN;
    int *nolg_Nc = cache->nolg_Nc;
    size_t *pair_h_offset = cache->pair_h_offset;
    size_t *pair_nolg_offset = cache->pair_nolg_offset;
    size_t *pair_orbs0_offset = cache->pair_orbs0_offset;
    size_t *pair_orbs1_offset = cache->pair_orbs1_offset;
    Type_Orbs_Grid *orbs0buf = cache->orbs0buf;
    Type_Orbs_Grid *orbs1buf = cache->orbs1buf;
    const int pair_count = cache->pair_count;
    const size_t total_nolg = cache->total_nolg;
    const size_t total_orbs0 = cache->total_orbs0;
    const size_t total_orbs1 = cache->total_orbs1;
    const int add_mask = plan->resident_admit_mask & ~cache->resident_mask;

    if (add_mask == 0 || pair_count <= 0) return;

    SetHGpuMapping maps[] = {
        {orbs1buf, sizeof(*orbs1buf) * total_orbs1, 0},
        {orbs0buf, sizeof(*orbs0buf) * total_orbs0, 0},
        {nolg_MN, sizeof(*nolg_MN) * total_nolg, 0},
        {nolg_Nc, sizeof(*nolg_Nc) * total_nolg, 0},
        {pair_NO0, sizeof(*pair_NO0) * pair_count, 0},
        {pair_NO1, sizeof(*pair_NO1) * pair_count, 0},
        {pair_NOLG, sizeof(*pair_NOLG) * pair_count, 0},
        {pair_h_offset, sizeof(*pair_h_offset) * pair_count, 0},
        {pair_nolg_offset, sizeof(*pair_nolg_offset) * pair_count, 0},
        {pair_orbs0_offset, sizeof(*pair_orbs0_offset) * pair_count, 0},
        {pair_orbs1_offset, sizeof(*pair_orbs1_offset) * pair_count, 0}
    };
    const int first[] = {0, 1, 2, 4}, count[] = {1, 1, 2, 7};
    for (int c = 0; c < SETH_RES_NCLASS; c++) {
        if (!(add_mask & (1 << c))) continue;
        if (!SetH_MapBatch(maps + first[c], count[c], 1)) continue;
        cache->resident_mask |= 1 << c;
        if (c != SETH_RES_META && !(cache->device_filled & (1 << c))) {
            /* nolg_Nc remains available to host density-grid consumers. */
            Set_Hamiltonian_ME_DiscardHostPages(maps[first[c]].host, maps[first[c]].bytes);
            cache->host_discarded |= 1 << c;
        }
    }

    if (plan->device_rank == 0 && 2 <= level_stdout) {
        char label[64];

        Set_Hamiltonian_ResidentMaskLabel(cache->resident_mask, label, sizeof(label));
        printf("<Set_Hamiltonian> GPU resident cache: %d rank(s) hold %.3f GiB (%s) on device %d across SCF iterations\n",
               plan->device_ranks,
               (double)plan->resident_group_bytes / (1024.0 * 1024.0 * 1024.0),
               label, plan->cuda_device);
        fflush(stdout);
    }
}

/* repack_host = 1 when the host tables will be uploaded again within this MD
   step (mid-step eviction): the discarded pages must be refilled right away.
   0 when no further upload can happen before a rebuild or free; the
   host_discarded flag then keeps Set_Hamiltonian_ME_CacheMatches false so
   any unexpected consumer triggers a full rebuild instead of reading the
   zero-filled pages. */
static void Set_Hamiltonian_ME_ReleaseDeviceCache(OpenMXHamiltonianGpuState *hamiltonian_state, int repack_host)
{
    SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
    const int mask = cache->resident_mask | cache->device_filled;
    if (mask == 0) return;
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);
    acc_wait_all();
    if (mask & (1 << SETH_RES_ORBS1)) SetH_Unmap(cache->orbs1buf);
    if (mask & (1 << SETH_RES_ORBS0)) SetH_Unmap(cache->orbs0buf);
    if (mask & (1 << SETH_RES_NOLG)) {
        SetH_Unmap(cache->nolg_MN);
        SetH_Unmap(cache->nolg_Nc);
    }
    if (mask & (1 << SETH_RES_META)) {
        SetH_Unmap(cache->pair_NO0);
        SetH_Unmap(cache->pair_NO1);
        SetH_Unmap(cache->pair_NOLG);
        SetH_Unmap(cache->pair_h_offset);
        SetH_Unmap(cache->pair_nolg_offset);
        SetH_Unmap(cache->pair_orbs0_offset);
        SetH_Unmap(cache->pair_orbs1_offset);
    }

    /* return the pooled storage to CUDA so the next consumer (eigensolver,
       force batches) measures the true free device memory */
    acc_wait_all();
    if (cudaDeviceSynchronize() == cudaSuccess) {
        acc_clear_freelists();
    }
    cache->resident_mask = 0;
    /* the device copies are gone; whether they were filled by copyin or by
       the direct pack no longer matters (the repack below rebuilds any
       missing host content from the jagged sources) */
    cache->device_filled = 0;

    OpenMX_GridDeviceLeave(previous);
    if (repack_host && cache->host_discarded != 0) {
        int myid;

        MPI_Comm_rank(mpi_comm_level1, &myid);
        Set_Hamiltonian_ME_RepackOrbTables(cache, myid);
    }
}

void Set_Hamiltonian_Release_OpenACC_DeviceCache(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    Set_Hamiltonian_ME_ReleaseDeviceCache(hamiltonian_state, 0);
}

/* A GPU phase that cannot start beside the resident tables (the capacity
   fallback of the cluster solvers admitting its distributed solve) takes
   their memory back, as the release_resident path does for a registered
   phase: release them and stay transient for the rest of this MD step.
   Local to this rank; returns 1 when tables were resident. */
int Set_Hamiltonian_Yield_Resident_DeviceCache(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
    const int resident = (cache->resident_mask != 0);
    const int central = SETH_OTF_ReleaseCentral(hamiltonian_state);

    if (resident) Set_Hamiltonian_ME_ReleaseDeviceCache(hamiltonian_state, 1);
    cache->resident_blocked = 1;
    if (hamiltonian_state->otf.ready) hamiltonian_state->otf.central_blocked = 1;
    return resident || central;
}

/* Non-building probe: report whether the shared matrix-elements tables for
   this Cnt_kind already exist.  Set_Hamiltonian_GetMatrixElementsTables
   builds the multi-GiB host tables on first use, which consumers that only
   want to ride on existing tables (Set_Density_Grid's distributed mode)
   must not trigger — on a crowded device most ranks run Set_Hamiltonian on
   the CPU and never build them, and forcing the build on every such rank
   at once can exhaust the host memory. */
int Set_Hamiltonian_MatrixElementsTables_Ready(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind)
{
    return Set_Hamiltonian_ME_CacheMatches(&hamiltonian_state->cache, Cnt_kind);
}

int Set_Hamiltonian_GetMatrixElementsTables(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, SetHamiltonianMETables *tables)
{
    SetHamiltonianMatrixElementsCache *cache;
    int myid;

    memset(tables, 0, sizeof(*tables));
    if (Cnt_kind != 0 && Cnt_kind != 1) return 0;
    if (SpinP_switch != 0 && SpinP_switch != 1 && SpinP_switch != 3) return 0;
    if (Matomnum <= 0) return 0;

    MPI_Comm_rank(mpi_comm_level1, &myid);
    cache = Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(hamiltonian_state, Cnt_kind, myid, 0);
    if (!cache->ready || cache->pair_count <= 0) return 0;

    tables->pair_count = cache->pair_count;
    tables->total_h = cache->total_h;
    tables->total_nolg = cache->total_nolg;
    tables->total_orbs0 = cache->total_orbs0;
    tables->total_orbs1 = cache->total_orbs1;
    tables->pair_Mc_AN = cache->pair_Mc_AN;
    tables->pair_h_AN = cache->pair_h_AN;
    tables->pair_NO0 = cache->pair_NO0;
    tables->pair_NO1 = cache->pair_NO1;
    tables->pair_NOLG = cache->pair_NOLG;
    tables->nolg_MN = cache->nolg_MN;
    tables->nolg_Nc = cache->nolg_Nc;
    tables->pair_h_offset = cache->pair_h_offset;
    tables->pair_nolg_offset = cache->pair_nolg_offset;
    tables->pair_orbs0_offset = cache->pair_orbs0_offset;
    tables->pair_orbs1_offset = cache->pair_orbs1_offset;
    tables->orbs0buf = cache->orbs0buf;
    tables->orbs1buf = cache->orbs1buf;
    tables->orbs0_resident = (cache->resident_mask >> SETH_RES_ORBS0) & 1;
    tables->orbs1_resident = (cache->resident_mask >> SETH_RES_ORBS1) & 1;
    tables->nolg_resident = (cache->resident_mask >> SETH_RES_NOLG) & 1;
    tables->meta_resident = (cache->resident_mask >> SETH_RES_META) & 1;
    return 1;
}

static void Set_Hamiltonian_Free_OpenACC_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;

    Set_Hamiltonian_ME_ReleaseDeviceCache(hamiltonian_state, 0);
    free(cache->pair_Mc_AN);
    free(cache->pair_h_AN);
    free(cache->pair_NO0);
    free(cache->pair_NO1);
    free(cache->pair_NOLG);
    free(cache->nolg_MN);
    free(cache->nolg_Nc);
    free(cache->pair_h_offset);
    free(cache->pair_nolg_offset);
    free(cache->pair_orbs0_offset);
    free(cache->pair_orbs1_offset);
    free(cache->orbs0buf);
    free(cache->orbs1buf);
    memset(cache, 0, sizeof(*cache));
}

void Set_Hamiltonian_Invalidate_OpenACC_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    Set_Hamiltonian_Free_OpenACC_MatrixElements_Cache(hamiltonian_state);
    /* The OTF indices and cached pair descriptors use the same geometry.
       SOG tables may already have been recreated before the next ensure. */
    Set_Hamiltonian_OTF_Release(hamiltonian_state);
}
