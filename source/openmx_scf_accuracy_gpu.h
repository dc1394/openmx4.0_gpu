#ifndef OPENMX_SCF_ACCURACY_GPU_H
#define OPENMX_SCF_ACCURACY_GPU_H

#include "../modules/scf/include/openmx/scf/accuracy.h"

#ifdef __cplusplus
extern "C" {
#endif
/* g,b are n by m, column major, width=2 for interleaved complex data.
   Scratch borrows the m device eigenvalue slots before publication.
   Returns a native runtime status (zero success), synchronizes stream. */
int openmx_gpu_scf_moments(const double *g, const double *b, const double *lam,
    int width, int n, int m, double *scratch, double *levels, const OpenMXScfTrial *trial,
    double moments[OPENMX_OA_MOMENTS], void *stream);
#ifdef __cplusplus
}
#endif
#endif
