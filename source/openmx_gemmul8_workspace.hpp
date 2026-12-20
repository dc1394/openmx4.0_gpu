#ifndef OPENMX_GEMMUL8_WORKSPACE_HPP
#define OPENMX_GEMMUL8_WORKSPACE_HPP

#include "openmx_gpu_memory.hpp"

namespace openmx::gpu {

/* GEMMul8 rounds the row count of its INT8 products up to a tile. A narrow
   complement (including a single column) can make BLAS read the unused
   rows of the packed input. Initialize new scratch once, on the stream
   that owns the cache entry. Reused storage is already initialized. */
inline OpenMXGpuError allocate_gemmul8_workspace(DeviceBuffer<unsigned char>& storage,
                                                std::size_t bytes, OpenMXGpuStream stream) noexcept
{
    if (storage) return OPENMX_GPU_INVALID_VALUE;
    DeviceBuffer<unsigned char> pending;
    auto status = pending.allocate_status(bytes);
    if (status != OPENMX_GPU_SUCCESS || !bytes) return status;
    status = OpenMXGpuMemsetAsync(pending.get(), 0, bytes, stream);
    if (status == OPENMX_GPU_SUCCESS) storage = std::move(pending);
    return status;
}

} // namespace openmx::gpu
#endif
