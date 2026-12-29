#ifndef OPENMX_GRID_STUDY_H
#define OPENMX_GRID_STUDY_H
#include "openmx_hamiltonian_gpu_state.h"
#include "grid_precision.h"
#include "../modules/scf/include/openmx/scf/scf_policy.h"
#include <math.h>
#include <stddef.h>

/* Inline diagnostics in the CUDA host driver. No basis, density or
   potential survives a call. A held orbital table is identical in both
   replays; do not promote the orbital evaluator along with the integrals. */
typedef struct {
    double h2d, kernel, d2h;
    size_t input, output;
    int mode, succeeded;
} OpenMXGridCost;

typedef struct {
    int enabled, mask, replay, observed;
    OpenMXGridCost h[2], d[2]; /* production then FP64 replay */
    /* Both on-the-fly density launches consume the very same tiles.
       Account for their common setup once, outside either kernel. */
    size_t tile_bytes;
    double tile_upload, orbital_seconds;
    int density_tiles, resident_centers;
    /* Component-local sums permit MPI aggregation without averaging norms. */
    double peak[2], err2[2], ref2[2], count[2];
} OpenMXGridStudy;

OpenMXGridStudy *Set_Hamiltonian_GridStudy(OpenMXHamiltonianGpuState*);

static inline int OpenMX_GridKernelMode(const OpenMXGridStudy *s, int component)
{
    return s && (s->mask & component) ? 0 : Grid_Precision_Kernel();
}

static inline void OpenMX_GridNote(OpenMXGridStudy *s, int component, int mode)
{
    Grid_Precision_NoteKernel(mode);
    if (s && s->enabled) s->observed |= 1 << (mode + (component==OPENMX_SCF_GRID_H ? 0 : 3));
}

static inline void OpenMX_GridCompare(OpenMXGridStudy *s, int k, const double *actual,
                                      const double *reference, size_t n)
{
    double peak=0, norm=0, sum=0;
    for (size_t i=0;i<n;i++) {
        double delta=actual[i]-reference[i];
        if (!isfinite(delta)) return;
        peak=fmax(fabs(delta),peak);
        sum+=delta*delta;
        norm+=reference[i]*reference[i];
    }
    s->peak[k]=fmax(s->peak[k],peak);
    s->err2[k]+=sum;
    s->ref2[k]+=norm;
    s->count[k]+=(double)n;
}
#endif
