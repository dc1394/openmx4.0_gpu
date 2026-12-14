#ifndef OPENMX_MGPU_BAND_PLAN_H
#define OPENMX_MGPU_BAND_PLAN_H

#include "openmx_gpu_backend.h"

#include <limits.h>
#include <stdint.h>

static inline int openmx_band_grid_size(int nx, int ny, int nz)
{
    if (nx <= 0 || ny <= 0 || nz <= 0) return 0;
    const int64_t plane = (int64_t)nx * ny;
    return plane > INT_MAX / nz ? 0 : (int)(plane * nz);
}

/* The ordinary spinor density and optical tensors cannot be reconstructed
   from scalar star weights. Evaluate the full Monkhorst-Pack grid for
   "none". Spin spirals have their own mesh and weight handling. */
static inline int openmx_noncollinear_mesh_mode(int generation)
{
    return generation == 2 ? 1 : generation;
}

static inline int openmx_mgpu_band_kpoint_count(int spin, int generation,
                                               int nx, int ny, int nz,
                                               int special_count)
{
    const int64_t count = openmx_band_grid_size(nx,ny,nz);
    int64_t fixed;
    if (!count || (spin != 0 && spin != 1 && spin != 3)) return 0;
    if (generation < 1 || generation > 3) return 0;
    if (spin == 3) return (int)count;
    if (generation == 2) return special_count > 0 && special_count <= count ? special_count : 0;
    if (generation == 1) {
        fixed = (nx % 2) * (ny % 2) * (nz % 2);
    } else {
        fixed = (1 + (nx % 2 == 0)) * (1 + (ny % 2 == 0)) *
                (1 + (nz % 2 == 0));
    }
    return (int)((count + fixed) / 2);
}

#endif
