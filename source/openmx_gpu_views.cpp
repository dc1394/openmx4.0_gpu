#include "openmx_gpu_backend.h"
#include "openmx_env.h"
#include "openmx_gpu_runtime.h"
#include "openmx_gpu_views.h"
#include "openmx_gpu_memory.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace {
using openmx::gpu::DeviceBinding;
using openmx::gpu::DeviceFree;
using openmx::gpu::DeviceOwner;
void clear_view(OpenMXGpuReadView *view) noexcept
{ view->pointer=nullptr;view->allocated=0;view->device=-1; }

// The application keeps SDK primary contexts alive for the calculation.
// The cache owns host memory only. Each worker can reuse a bounded transfer
// buffer without holding the peer-setup lock while copying.
struct Transfers {
    std::uint64_t enabled[64]{};
    std::unique_ptr<unsigned char[]> staging;
    size_t capacity=0;
};
Transfers& transfers() noexcept
{
    static thread_local Transfers state;
    return state;
}

static void consume_known(OpenMXGpuError status)
{
    if (status==OpenMXGpuPeekAtLastError()) (void)OpenMXGpuGetLastError();
}

// 1: accessible, 0: use staging, -1: unexpected SDK error.
static int gpu_peer_access(int target,int source)
{
    if (target==source) return 1;
    if (openmx_env_flag_at(OPENMX_ENV_GPU_WORKER_COPY, 0)) return 0;
    const bool cacheable=unsigned(target)<64 && unsigned(source)<64;
    const auto bit=cacheable ? std::uint64_t{1}<<source : 0;
    if (cacheable && (transfers().enabled[target]&bit)) return 1;
    int ok=0;
#pragma omp critical(openmx_worker_peer_enable)
    {
        int possible=0;
        auto status=OpenMXGpuDeviceCanAccessPeer(&possible,target,source);
        if (status==OPENMX_GPU_SUCCESS && possible) {
            status=OpenMXGpuDeviceEnablePeerAccess(source,0);
            ok=status==OPENMX_GPU_SUCCESS || status==OPENMX_GPU_PEER_ALREADY_ENABLED;
        }
        if (status==OPENMX_GPU_PEER_ALREADY_ENABLED || status==OPENMX_GPU_PEER_UNSUPPORTED ||
            status==OPENMX_GPU_OUT_OF_MEMORY) consume_known(status);
        else if (status!=OPENMX_GPU_SUCCESS) ok=-1;
    }
    if (ok>0 && cacheable) transfers().enabled[target]|=bit;
    return ok;
}

static int device_pointer(const void *pointer,int *device)
{
    OpenMXGpuPointerAttributes attributes;
    const auto status=OpenMXGpuPointerGetAttributes(&attributes,pointer);
    if (status!=OPENMX_GPU_SUCCESS) {
        if (status==OPENMX_GPU_INVALID_VALUE) consume_known(status);
        return 0;
    }
    if (attributes.type!=OPENMX_GPU_DEVICE_MEMORY) return 0;
    *device=attributes.device;
    return 1;
}
} // namespace

extern "C" void openmx_gpu_views_release_thread(void) noexcept
{
    transfers()=Transfers{};
}

extern "C" int openmx_gpu_copy_device(void *destination,const void *source,size_t bytes) noexcept
{
    if (!bytes) return 1;
    if(bytes>std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))return 0;
    int target=-1,origin=-1,ok=0;
    if (!destination || !source || !device_pointer(destination,&target) ||
        !device_pointer(source,&origin)) return 0;
    try {
    DeviceBinding binding(target);
    if(!binding)return 0;
    const int peer=gpu_peer_access(target,origin);
    if (peer<0) return 0;
    if(target==origin) {
        ok=OpenMXGpuMemcpy(destination,source,bytes,OPENMX_GPU_COPY_DEVICE_TO_DEVICE)==OPENMX_GPU_SUCCESS;
    } else if (peer) {
        ok=OpenMXGpuMemcpyPeer(destination,target,source,origin,bytes)==OPENMX_GPU_SUCCESS;
    } else {
        constexpr size_t limit=16U*1024*1024;
        const size_t capacity=bytes<limit?bytes:limit;
        /* Every byte is overwritten by download before upload. Keep staging
           bounded and avoid value-initializing an extra 16 MiB per copy. */
        auto& cache=transfers();
        if (cache.capacity<capacity) {
            cache.staging.reset(new unsigned char[capacity]);
            cache.capacity=capacity;
        }
        auto& staging=cache.staging;
        ok=1;
        for (size_t offset=0;ok && offset<bytes;) {
            const size_t chunk=bytes-offset<capacity ? bytes-offset : capacity;
            ok=binding.select(origin) &&
               OpenMXGpuMemcpy(staging.get(),(const char*)source+offset,chunk,OPENMX_GPU_COPY_DEVICE_TO_HOST)==OPENMX_GPU_SUCCESS &&
               binding.select(target) &&
               OpenMXGpuMemcpy((char*)destination+offset,staging.get(),chunk,OPENMX_GPU_COPY_HOST_TO_DEVICE)==OPENMX_GPU_SUCCESS;
            offset+=chunk;
        }
    }
    if(!binding.restore())ok=0;
    return ok;
    }catch(...) {
        return 0;
    }
}

extern "C" int openmx_gpu_read_view(OpenMXGpuReadView *view,const void *source,size_t bytes) noexcept
{
    if(!view)return 0;
    int current=-1,origin=-1;
    clear_view(view);
    if (!bytes) return 1;
    if(bytes>std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))return 0;
    if (!source || !device_pointer(source,&origin) || OpenMXGpuGetDevice(&current)!=OPENMX_GPU_SUCCESS) return 0;
    const int peer=gpu_peer_access(current,origin);
    if (peer<0) return 0;
    if (peer) { view->pointer=(void*)source;view->device=origin;return 1; }
    void *pointer=nullptr;
    const auto status=OpenMXGpuMalloc(&pointer,bytes);
    DeviceOwner owner(pointer,DeviceFree{current});
    if(status!=OPENMX_GPU_SUCCESS || !pointer) {
        return 0;
    }
    if(!openmx_gpu_copy_device(pointer,source,bytes))return 0;
    view->pointer=owner.release();view->allocated=1;view->device=current;
    return 1;
}

extern "C" void openmx_gpu_read_view_release(OpenMXGpuReadView *view) noexcept
{
    if(!view)return;
    DeviceOwner owner(view->allocated?view->pointer:nullptr,DeviceFree{view->device});
    clear_view(view);
}
