#ifndef OPENMX_SCF_ACCURACY_H
#define OPENMX_SCF_ACCURACY_H

#include <math.h>
#include <stddef.h>

/* The same scalar operations run in the native GPU reductions and in the
   host oracle. The first six moments determine the error at any common
   chemical-potential shift. The last component monitors omitted states. */
enum { OPENMX_OA_P2, OPENMX_OA_PL, OPENMX_OA_L2, OPENMX_OA_LE, OPENMX_OA_L,
       OPENMX_OA_TRACE, OPENMX_OA_TAIL, OPENMX_OA_MOMENTS };

typedef struct OpenMXScfTrial {
  int requested, completed, enforce, checked, retry, rejected, warm, two_pass;
  double beta, mu, weight, tolerance, scale, seconds;
  double first[OPENMX_OA_MOMENTS], final[OPENMX_OA_MOMENTS];
  /* Borrowed, zero-based pass-1 levels used in the actual density matrix.
     Only valid during a k-dense pass-2 finish. */
  const double *density_levels;
} OpenMXScfTrial;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define OPENMX_SCF_SCALAR __host__ __device__ static inline
#elif defined(_OPENACC)
#define OPENMX_SCF_SCALAR _Pragma("acc routine seq") static inline
#else
#define OPENMX_SCF_SCALAR static inline
#endif

OPENMX_SCF_SCALAR double openmx_scf_fermi(double e, double mu, double beta)
{
  double x=(e-mu)*beta;
  if (x > 60) x=60;
  if (x < -60) x=-60;
  return 1.0/(1.0+exp(x));
}

OPENMX_SCF_SCALAR double openmx_scf_divided_difference(double gap, double fi, double fj, double beta)
{
  /* Symmetric derivative limit, also for exactly degenerate subspaces. */
  if (fabs(gap)*beta < 1.e-5) return -0.5*beta*(fi*(1-fi)+fj*(1-fj));
  return (fi-fj)/gap;
}

/* B = X^H A X, G = X^H X. E_ij = B_ij - (di+dj) G_ij/2.
   Return one component of L o E - (C F + F C)/2, before subtracting
   delta_mu f' on the diagonal. The missing conjugate block (i >= maxn)
   contributes twice to the squared norm. */
OPENMX_SCF_SCALAR double openmx_scf_density_component(double b, double g, double mean,
    double divided_difference, double occupation, int diagonal)
{
  return divided_difference*(b-mean*g)-occupation*(g-diagonal);
}

OPENMX_SCF_SCALAR double openmx_scf_error_term(const double *g, const double *b, double di, double dj,
    int width, int n, int m, int i, int j, double fi, double fj, double beta)
{
  const size_t offset=((size_t)i+(size_t)n*j)*width;
  const double l=openmx_scf_divided_difference(di-dj,fi,fj,beta);
  const double mean=0.5*(di+dj), f=0.5*(fi+fj);
  const double re=openmx_scf_density_component(b[offset],g[offset],mean,l,f,i==j);
  const double im=width==2 ? openmx_scf_density_component(b[offset+1],g[offset+1],mean,l,f,0) : 0.0;
  return (i<m ? 1.0 : 2.0)*(re*re+im*im);
}
#undef OPENMX_SCF_SCALAR

/* No local adjustment of mu. Use the unshifted error for the opportunity
   to retry here, then the number-conserving error across all owners. */
static inline int openmx_scf_local_accept(const OpenMXScfTrial *t)
{
  const double *v=t->final;
  for (int i=0; i<OPENMX_OA_MOMENTS; ++i) if (!isfinite(v[i])) return 0;
  return v[OPENMX_OA_P2]>=0 && v[OPENMX_OA_TAIL]<=1.e-9 &&
         2*t->scale*sqrt(v[OPENMX_OA_P2])<=t->tolerance;
}
#endif
