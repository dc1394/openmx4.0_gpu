/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

static int Set_Hamiltonian_OpenMP_Enabled(void)
{
    if (Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1 || xmcd_calc == 1) return 0;
    return scf_eigen_lib_flag == GPUSOLVER && openmx_env_flag_at(OPENMX_ENV_GPU, 1) && gpu_rank_device_usable() &&
           openmx_env_flag_at(OPENMX_ENV_SETHAM_BASE_GPU, !openmx_gpu_is_apu());
}

static int Set_Hamiltonian_MatrixElements_OpenMP_Enabled(void)
{
    return scf_eigen_lib_flag == GPUSOLVER &&
           openmx_env_flag_at(OPENMX_ENV_SETHAM_GPU, !openmx_band_gpu_dense_oversubscribed()) &&
           gpu_rank_device_usable();
}

static int Set_Hamiltonian_DeviceMemoryOK(size_t required_bytes, const char *where, int myid, int use_device,
                                          size_t *group_need, size_t *group_free_bytes)
{
    MPI_Comm node_comm, device_comm;
    int local_rank, local_size, hip_device_count, device_rank, device_ranks;
    int hip_device;
    size_t free_bytes, total_bytes;
    hipError_t hip_err;
    unsigned long long local_required, group_required, local_free, group_free;
    int hip_ok;

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_size(node_comm, &local_size);

    hip_device = -1;
    free_bytes = 0;
    total_bytes = 0;
    hip_ok = 0;

    if (use_device) {
        hip_err = hipGetDeviceCount(&hip_device_count);
        if (hip_err != hipSuccess || hip_device_count <= 0) {
            if (myid == Host_ID || hip_err != hipSuccess) {
                fprintf(stderr,
                        "Set_Hamiltonian: rank %d %s: failed to get HIP device count (%s); switching to CPU path.\n",
                        myid, where, hip_err == hipSuccess ? "no HIP device" : hipGetErrorString(hip_err));
                fflush(stderr);
            }
        }
        else {
            int omp_device_count = omp_get_num_devices();
            if (0 < omp_device_count && omp_device_count < hip_device_count) {
                hip_device_count = omp_device_count;
            }
            if (0 < SCF_Gpu_Num && SCF_Gpu_Num < hip_device_count) {
                hip_device_count = SCF_Gpu_Num;
            }
            hip_device = openmx_gpu_map_rank_to_device(local_rank, local_size,
                                                       hip_device_count);

            hip_err = hipSetDevice(hip_device);
            if (hip_err != hipSuccess) {
                fprintf(stderr,
                        "Set_Hamiltonian: rank %d %s: failed to set HIP device %d (%s); switching to CPU path.\n",
                        myid, where, hip_device, hipGetErrorString(hip_err));
                fflush(stderr);
            }
            else {
                hip_err = OpenMXGpuMemGetInfo(&free_bytes, &total_bytes);
                if (hip_err != hipSuccess) {
                    fprintf(stderr,
                            "Set_Hamiltonian: rank %d %s: failed to query HIP memory on device %d (%s); "
                            "switching to CPU path.\n",
                            myid, where, hip_device, hipGetErrorString(hip_err));
                    fflush(stderr);
                }
                else {
                    hip_ok = 1;
                }
            }
        }
    }

    device_comm=openmx_gpu_device_group(node_comm,hip_ok ? hip_device : MPI_UNDEFINED,0);
    MPI_Comm_free(&node_comm);

    if (!use_device) {
        return 1;
    }

    if (!hip_ok) {
        return 0;
    }

    if (required_bytes > (size_t)ULLONG_MAX || free_bytes > (size_t)ULLONG_MAX) {
        Set_Hamiltonian_abort("OpenMP memory check", "memory size does not fit unsigned long long", myid);
    }

    local_required = (unsigned long long)required_bytes;
    local_free = (unsigned long long)free_bytes;
    MPI_Allreduce(&local_required, &group_required, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, device_comm);
    MPI_Allreduce(&local_free, &group_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, device_comm);
    MPI_Comm_rank(device_comm, &device_rank);
    MPI_Comm_size(device_comm, &device_ranks);
    MPI_Comm_free(&device_comm);
    /* the admission figures of the device group, for the stage vote */
    if (group_need != NULL) *group_need = (size_t)group_required;
    if (group_free_bytes != NULL) *group_free_bytes = (size_t)group_free;

    if (group_free < group_required) {
        if (device_rank == 0) {
            if (2 <= level_stdout) {
                fprintf(stderr,
                        "Set_Hamiltonian: %s: GPU device %d is shared by %d rank(s), has %.3f MiB free "
                        "(%.3f MiB total on rank %d), but %.3f MiB is required in total; switching to CPU path.\n",
                        where, hip_device, device_ranks, (double)group_free / (1024.0 * 1024.0),
                        (double)total_bytes / (1024.0 * 1024.0), myid,
                        (double)group_required / (1024.0 * 1024.0));
                fflush(stderr);
            }
        }
        return 0;
    }

    return 1;
}

/* Device bytes held by the resident copies of the matrix-elements tables. */
static size_t Set_Hamiltonian_ME_ResidentBytes(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    const SetHamiltonianMETables *t = &hamiltonian_state->cache.t;
    size_t bytes = 0;

    if (!hamiltonian_state->cache.ready) return 0;
    if (t->meta_resident) bytes += (size_t)t->pair_count * (3 * sizeof(int) + 4 * sizeof(size_t));
    if (t->nolg_resident) bytes += 2 * sizeof(int) * t->total_nolg;
    if (t->orbs0_resident) bytes += sizeof(Type_Orbs_Grid) * t->total_orbs0;
    if (t->orbs1_resident) bytes += sizeof(Type_Orbs_Grid) * t->total_orbs1;
    return bytes;
}

/* The tables of the previous OpenMP call serve the next one unchanged when
   nothing invalidated them since -- every change of the geometry, of
   Orbs_Grid or of Cnt_kind goes through
   Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache -- and all of them
   still have their device copies; only the potential and the output then
   need to travel. */
static int Set_Hamiltonian_ME_CacheReusable(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind)
{
    const SetHamiltonianMETableCache *c = &hamiltonian_state->cache;
    const void *host[9];
    int ompdev, k;

    if (!c->ready || c->cnt_kind != Cnt_kind || c->t.pair_count <= 0) return 0;
    if (!c->t.meta_resident || (c->t.total_nolg && !c->t.nolg_resident) ||
        (c->t.total_orbs0 && !c->t.orbs0_resident) || (c->t.total_orbs1 && !c->t.orbs1_resident)) return 0;

    ompdev = omp_get_default_device();
    if (c->t.total_nolg && (!c->nolg_Nc || !omp_get_mapped_ptr(c->nolg_Nc,ompdev))) return 0;
    host[0] = c->pair_NO0;         host[1] = c->pair_NO1;          host[2] = c->pair_NOLG;
    host[3] = c->pair_h_offset;    host[4] = c->pair_nolg_offset;
    host[5] = c->pair_orbs0_offset; host[6] = c->pair_orbs1_offset;
    host[7] = c->orbs0buf;         host[8] = c->orbs1buf;
    for (k = 0; k < 9; k++) {
        if ((k==7 && !c->t.total_orbs0) || (k==8 && !c->t.total_orbs1)) continue;
        if (host[k] == NULL || omp_get_mapped_ptr((void *)host[k], ompdev) == NULL) return 0;
    }
    return 1;
}

static int Set_Hamiltonian_Base_Use_OpenMP(int SCF_iter, int myid)
{
    size_t required_bytes;
    int memory_ok;

    if (!Set_Hamiltonian_OpenMP_Enabled()) {
        return 0;
    }

    required_bytes = Set_Hamiltonian_OpenMP_Rank_Selected ?
        Set_Hamiltonian_Base_OpenMP_DeviceBytes(SCF_iter, myid) : 0;
    memory_ok = Set_Hamiltonian_DeviceMemoryOK(required_bytes, "base OpenMP path", myid,
                                               Set_Hamiltonian_OpenMP_Rank_Selected, NULL, NULL);

    return Set_Hamiltonian_OpenMP_Rank_Selected && memory_ok;
}

/* *any_device: some rank may take the device (the same on every rank);
   *table_need / *table_budget (zero on entry): the device group's
   admission figures when this rank asked for the tables */
static int Set_Hamiltonian_MatrixElements_Use_OpenMP(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, int myid, int *any_device,
                                                     size_t *table_need, size_t *table_budget)
{
    size_t required_bytes;
    int local_enabled, any_enabled, local_use, memory_ok;

    local_enabled = Set_Hamiltonian_MatrixElements_OpenMP_Enabled();
    MPI_Allreduce(&local_enabled, &any_enabled, 1, MPI_INT, MPI_MAX,
                  mpi_comm_level1);
    *any_device = any_enabled;
    if (!any_enabled) {
        return 0;
    }

    /* Every rank must enter Set_Hamiltonian_DeviceMemoryOK because it creates
       node/device communicators.  A failed local probe or a rank-specific
       override may still select the host implementation for that rank. */
    local_use = local_enabled && Set_Hamiltonian_OpenMP_Rank_Selected;
    required_bytes = local_use ?
        Set_Hamiltonian_MatrixElements_OpenMP_DeviceBytes(hamiltonian_state, Cnt_kind, myid) : 0;
    memory_ok = Set_Hamiltonian_DeviceMemoryOK(required_bytes, "matrix-elements OpenMP path", myid,
                                               local_use, table_need, table_budget);

    /* Tables left resident by an earlier call cannot serve the CPU path and
       would only pin memory the other stages need; the next call that fits
       rebuilds them. */
    if (local_use && !memory_ok) {
        size_t resident = Set_Hamiltonian_ME_ResidentBytes(hamiltonian_state);

        if (0 < resident) {
            Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
            if (myid == Host_ID) {
                fprintf(stderr,
                        "Set_Hamiltonian: matrix-elements OpenMP path: released the resident orbital tables "
                        "(%.3f MiB on rank %d) that the CPU path cannot use.\n",
                        (double)resident / (1024.0 * 1024.0), myid);
                fflush(stderr);
            }
        }
    }

    return local_use && memory_ok;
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
        Set_Hamiltonian_abort("OpenMP", message, myid);
    }

    return p;
}
