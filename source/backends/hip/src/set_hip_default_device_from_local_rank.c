#include "openmx_gpu_runtime.h"
#include <limits.h>
#include "openmx_common.h"
#include "openmx_env.h"
#include "openmx_gpu_probe_lock.h"
#include "openmx_mgpu_runtime.h"
#include "set_hip_default_device_from_local_rank.h"
#include "openmx_gpu_workers.h"
#include "hip_runtime_compat.h"
#include <mpi.h>
#include <omp.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

static int get_nonnegative_env_int(const int env_ids[])
{
    for (int i = 0; env_ids[i] >= 0; ++i) {
        long value = openmx_env_long_at(env_ids[i], -1);
        if (value >= 0 && value <= INT_MAX) return (int)value;
    }
    return -1;
}

int openmx_gpu_local_rank_noncollective(void)
{
    const int env_ids[] = {
        OPENMX_ENV_EXT_OMPI_COMM_WORLD_LOCAL_RANK,
        OPENMX_ENV_EXT_MV2_COMM_WORLD_LOCAL_RANK,
        OPENMX_ENV_EXT_SLURM_LOCALID,
        OPENMX_ENV_EXT_PMI_LOCAL_RANK,
        -1
    };
    int local_rank = get_nonnegative_env_int(env_ids);

    if (0 <= local_rank) return local_rank;

    {
        int rank = 0;
        MPI_Comm_rank(mpi_comm_level1, &rank);
        return rank;
    }
}

int openmx_gpu_local_size_noncollective(void)
{
    const int env_ids[] = {
        OPENMX_ENV_EXT_OMPI_COMM_WORLD_LOCAL_SIZE,
        OPENMX_ENV_EXT_MV2_COMM_WORLD_LOCAL_SIZE,
        OPENMX_ENV_EXT_SLURM_NTASKS_PER_NODE,
        OPENMX_ENV_EXT_PMI_LOCAL_SIZE,
        -1
    };
    int local_size = get_nonnegative_env_int(env_ids);

    if (0 < local_size) return local_size;

    {
        int size = 0;
        MPI_Comm_size(mpi_comm_level1, &size);
        return size;
    }
}

int openmx_gpu_map_rank_to_device(int local_rank, int local_size, int device_count)
{
    const char *mode = openmx_env_at(OPENMX_ENV_GPU_RANK_MAP);
    int ranks_per_device, dev;

    if (device_count <= 0) return -1;
    if (local_rank < 0) local_rank = 0;

    if (mode != NULL && (mode[0] == 'm' || mode[0] == 'M')) {
        return local_rank % device_count;
    }

    if (local_size < local_rank + 1) local_size = local_rank + 1;
    ranks_per_device = (local_size + device_count - 1) / device_count;
    dev = local_rank / ranks_per_device;
    if (device_count <= dev) dev = device_count - 1;
    return dev;
}

/* DFT publishes the physical placement after every successful binding. */
int openmx_gpu_ranks_per_device_noncollective(void)
{
    return openmx_gpu_run_enabled() ? openmx_gpu_device_sharing() : 1;
}

/* True when one GPU is shared by more ranks than the dense-GPU band
   eigensolver can use well.  Default limit 16 keeps the validated 8-rank GPU
   configuration on the GPU and demotes the 24-ranks-per-APU case to the CPU
   path; override with OPENMX_BAND_GPU_MAX_DEVICE_RANKS (0 disables the
   demotion entirely). */
#define BAND_GPU_DEFAULT_MAX_DEVICE_RANKS 16

int openmx_band_gpu_dense_oversubscribed(void)
{
    if (!openmx_gpu_run_enabled()) return 0;
    long limit = openmx_env_long_at(OPENMX_ENV_BAND_GPU_MAX_DEVICE_RANKS, BAND_GPU_DEFAULT_MAX_DEVICE_RANKS);
    if (limit < 0) limit = BAND_GPU_DEFAULT_MAX_DEVICE_RANKS;
    return limit > 0 && limit < openmx_gpu_max_device_sharing();
}

#define GPU_PROBE_DEFAULT_RESERVE_MB 256

static size_t gpu_probe_reserve_bytes(void)
{
    return openmx_env_mib_bytes_at(OPENMX_ENV_GPU_PROBE_RESERVE_MB, GPU_PROBE_DEFAULT_RESERVE_MB);
}

/* Many ranks sharing one device can exhaust it with their HIP contexts
   alone.  The probe is serialized across ranks on a node so the free-memory
   margin checked by one rank still exists while its OpenMP target module is
   initialized. The run policy takes precedence over cached probe results
   and worker bindings, including when a test suite changes inputs. */
int gpu_rank_device_usable(void)
{
    if (!openmx_gpu_run_enabled()) return 0;
    if (openmx_gpu_worker_device()>=0) return 1;
    static int checked = 0, usable = 0;
    int hip_devices = 0, omp_devices = 0, device_count, dev;
    int lock_fd = -1, devices_seen = 0;
    size_t free_bytes = 0, total_bytes = 0;


    if (checked) return usable;
    checked = 1;

    if (hipGetDeviceCount(&hip_devices) != hipSuccess || hip_devices <= 0) {
        omp_set_default_device(omp_get_initial_device());
        return usable;
    }

    omp_devices = omp_get_num_devices();
    if (omp_devices <= 0) {
        omp_set_default_device(omp_get_initial_device());
        return usable;
    }
    devices_seen = 1;

    device_count = (hip_devices < omp_devices) ? hip_devices : omp_devices;
    if (0 < SCF_Gpu_Num && SCF_Gpu_Num < device_count) device_count = SCF_Gpu_Num;
    dev = openmx_gpu_map_rank_to_device(openmx_gpu_local_rank_noncollective(),
                                        openmx_gpu_local_size_noncollective(),
                                        device_count);

    if (hipSetDevice(dev) != hipSuccess) {
        omp_set_default_device(omp_get_initial_device());
        fprintf(stderr,
                "gpu_rank_device_usable: hipSetDevice(%d) failed on this rank; using host paths.\n",
                dev);
        fflush(stderr);
        return usable;
    }

    unsigned char uuid[16];
    lock_fd = openmx_gpu_probe_lock_for(openmx_gpu_physical_uuid(dev,uuid) ? uuid : NULL);
    if (lock_fd < 0) perror("GPU probe lock unavailable, using host paths");

    if (lock_fd >= 0 && hipFree(0) == hipSuccess &&
        OpenMXGpuMemGetInfo(&free_bytes, &total_bytes) == hipSuccess &&
        gpu_probe_reserve_bytes() <= free_bytes) {
        void *touch;
        int offloaded = 0;

        omp_set_default_device(dev);
        touch = omp_target_alloc((size_t)1024 * 1024, dev);
        if (touch != NULL) {
            /* Force the program's OpenMP device image to load while the
               checked memory margin is protected by the node lock. */
#pragma omp target map(from:offloaded) device(dev)
            {
                offloaded = omp_is_initial_device() ? 0 : 1;
            }
            omp_target_free(touch, dev);
            if (offloaded) usable = 1;
        }
    }

    if (0 <= lock_fd) {
        (void)flock(lock_fd, LOCK_UN);
        (void)close(lock_fd);
    }

    if (!usable) {
        (void)hipDeviceReset();
        omp_set_default_device(omp_get_initial_device());
        if (devices_seen) {
            fprintf(stderr,
                    "gpu_rank_device_usable: GPU %d cannot be initialized on this rank"
                    " (%.1f MiB free of %.1f MiB, %.1f MiB reserve); using host paths.\n",
                    dev,
                    (double)free_bytes / (1024.0 * 1024.0),
                    (double)total_bytes / (1024.0 * 1024.0),
                    (double)gpu_probe_reserve_bytes() / (1024.0 * 1024.0));
            fflush(stderr);
        }
    }
    return usable;
}

int set_hip_default_device_from_local_rank()
{
    if (!openmx_gpu_run_enabled()) return -1;
    // mpi_comm_level1 内でノード共有 communicator を作り、ノード内 local rank を得る。
    // この関数は mpi_comm_level1 上の全 rank が collective に呼ぶ前提。
    MPI_Comm shmcomm;
    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);

    int deviceCount;
    wait_hipfunc(hipGetDeviceCount(&deviceCount));

    if (0 < SCF_Gpu_Num && SCF_Gpu_Num < deviceCount) deviceCount = SCF_Gpu_Num;

    int local_rank, local_size;
    MPI_Comm_rank(shmcomm, &local_rank);
    MPI_Comm_size(shmcomm, &local_size);

    int dev = -1;
    if (deviceCount > 0) {
        dev = openmx_gpu_map_rank_to_device(local_rank, local_size, deviceCount);
        wait_hipfunc(hipSetDevice(dev));
        omp_set_default_device(dev);
    }

    MPI_Comm_free(&shmcomm);

    return dev;
}

int set_hip_default_device_from_local_rank_noncollective(void)
{
    if (!openmx_gpu_run_enabled()) return -1;
    const int worker=openmx_gpu_worker_device();
    if (worker>=0) {
        wait_hipfunc(hipSetDevice(worker));
        omp_set_default_device(worker);
        return worker;
    }
    int deviceCount;
    int local_rank;
    int dev = -1;

    wait_hipfunc(hipGetDeviceCount(&deviceCount));

    if (0 < SCF_Gpu_Num && SCF_Gpu_Num < deviceCount) deviceCount = SCF_Gpu_Num;

    if (deviceCount > 0) {
        local_rank = openmx_gpu_local_rank_noncollective();
        dev = openmx_gpu_map_rank_to_device(local_rank,
                                            openmx_gpu_local_size_noncollective(),
                                            deviceCount);
        wait_hipfunc(hipSetDevice(dev));
        omp_set_default_device(dev);
    }

    return dev;
}

int OpenMX_GpuMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
    return (int)OpenMXGpuMemGetInfo(free_bytes, total_bytes);
}
