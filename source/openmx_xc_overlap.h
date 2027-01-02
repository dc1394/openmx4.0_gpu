#ifndef OPENMX_XC_OVERLAP_H
#define OPENMX_XC_OVERLAP_H

#include <string.h>
#include <stdint.h>

/* A slab of zero size still participates in the collective, but cannot
   be a local worker request. Test dimensions before multiplying them. */
static inline int openmx_xc_slab_fits(int n, int n1, int n2, int n3)
{
    return n > 0 && n1 > 0 && n2 > 0 && n3 > 0 && n1 <= n/n2 && n1*n2 <= n/n3 &&
           n1*n2*n3 == n && (size_t)n <= SIZE_MAX/(2*sizeof(double));
}

/* Inputs may alias the caller's outputs but never the temporary. The
   corresponding synchronous collinear stores write channel one last. */
static inline void openmx_xc_publish(int resolved, int n, const double *temporary,
                                     double *v0, double *v1)
{
    if (resolved && n > 0) {
        memcpy(v0, temporary, (size_t)n*sizeof(double));
        memcpy(v1, temporary + n, (size_t)n*sizeof(double));
    }
}


/* Private continuation for one ordinary PBE potential. The SCF owner
   joins the local computation before constructing the Hamiltonian.
   Remote retry and publication remain in the original Set_Vpot call. */
struct OpenMXXcPending;
#if OPENMX_GPU_CUDA
struct OpenMXXcPending *openmx_xc_begin(int scf_iter, double exx_alpha, double exx_omega);
void openmx_xc_local(struct OpenMXXcPending *pending);
#endif

void openmx_xc_evaluate(struct OpenMXXcPending *pending, int scf_iter, int potential, int functional,
                        double alpha, double omega,
                        double *den0, double *den1, double *den2, double *den3,
                        double *v0, double *v1, double *v2, double *v3,
                        double ***dexc, double ***dden);
#endif
