#ifndef OPENMX_NONLOCAL_DEVICE_H
#define OPENMX_NONLOCAL_DEVICE_H

#include "openmx_gpu_runtime.h"

#if OPENMX_GPU_HIP
#include "hip_runtime_compat.h"
#include "set_hip_default_device_from_local_rank.h"

static void *SetNonlocal_ArenaTry(size_t bytes)
{
  void *arena = NULL;

  if (OpenMXGpuMalloc(&arena,bytes) != hipSuccess){
    arena = NULL;
    /* Complete pending users before retrying after a transient OOM. */
    if (hipDeviceSynchronize() == hipSuccess &&
        OpenMXGpuMalloc(&arena,bytes) != hipSuccess) arena = NULL;
  }
  return arena;
}

static void SetNonlocal_ArenaRelease(void *arena)
{
  hipFree(arena);
  (void)hipDeviceSynchronize();
}

#else
#include <openacc.h>
#include "set_cuda_default_device_from_local_rank.h"

static void *SetNonlocal_ArenaTry(size_t bytes)
{
  void *arena = acc_malloc(bytes);

  if (arena == NULL) {
    /* our own freelist may hoard mismatched freed blocks */
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
    arena = acc_malloc(bytes);
  }
  return arena;
}

static void SetNonlocal_ArenaRelease(void *arena)
{
  acc_free(arena);
  /* Other ranks sharing this device need the memory back. */
  if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
}
#endif

#endif
