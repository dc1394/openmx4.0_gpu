/* OpenMX symmetric and Hermitian eigensolver adapter.
 *
 * CUDA API reference: NVIDIA/CUDALibrarySamples, cuSOLVER/Xsyevd and Xsyevdx
 * https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuSOLVER
 * Samples copyright (c) 2020 NVIDIA CORPORATION & AFFILIATES.
 * Licensed under the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt).
 * OpenMX uses its own rank selection, buffer ownership and backend policies.
 */
#include "openmx_common.h"
#include "openmx_gpu_device.h"

int gpusolver_Syevd(double *matrix, double *values, int n)
{
    int devices, saved=-1, target=-1;
    OpenMXGpuError error;
    if (n == 0) return 0;
    if (n < 0 || !matrix || !values) return -1;

    error = OpenMXGpuGetDevice(&saved);
    if (error == OPENMX_GPU_SUCCESS) error = OpenMXGpuGetDeviceCount(&devices);
    if (error == OPENMX_GPU_SUCCESS && devices < 1) error = OPENMX_GPU_NO_DEVICE;
    if (error == OPENMX_GPU_SUCCESS) {
        const int limit = SCF_Gpu_Num > 0 && SCF_Gpu_Num < devices ? SCF_Gpu_Num : devices;
        const int rank = openmx_gpu_local_rank_noncollective();
        const int size = openmx_gpu_local_size_noncollective();
        target = openmx_gpu_map_rank_to_device(rank, size, limit);
        if (target != saved) error = OpenMXGpuSetDevice(target);
    }
    if (error != OPENMX_GPU_SUCCESS) return -1000 - (int)error;

    /* The selected solver takes the full spectrum when both sizes agree. */
    int status = gpusolver_Syevdx(matrix, values, n, n);
    if (target != saved) {
        error = OpenMXGpuSetDevice(saved);
        if (!status && error != OPENMX_GPU_SUCCESS) status = -1000 - (int)error;
    }
    return status;
}
