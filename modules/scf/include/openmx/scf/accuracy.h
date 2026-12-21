#ifndef OPENMX_SCF_ACCURACY_H
#define OPENMX_SCF_ACCURACY_H

#include <math.h>
#include <stddef.h>

/* The same scalar operations run in the native GPU reductions and in the
   host oracle. The first six moments determine the error at any common
   chemical-potential shift. The last component monitors omitted states. */
enum { OPENMX_OA_P2, OPENMX_OA_PL, OPENMX_OA_L2, OPENMX_OA_LE, OPENMX_OA_L,
       OPENMX_OA_TRACE, OPENMX_OA_TAIL, OPENMX_OA_MOMENTS };

/* A calibrated upper quantile of d1 given d0, d=b/scale. Settings
   supplied by the test driver are specific to one temperature, dispatch
   and matrix shape. Zero training count disables selection. */
enum { OPENMX_OA_LEGACY, OPENMX_OA_CHECKED_TWO, OPENMX_OA_PROJECTED, OPENMX_OA_SAMPLE };
enum {
  OPENMX_MODEL_N, OPENMX_MODEL_M, OPENMX_MODEL_PRODUCTS, OPENMX_MODEL_PATH,
  OPENMX_MODEL_BETA, OPENMX_MODEL_COUNT, OPENMX_MODEL_SHIFTED,
  OPENMX_MODEL_LOW, OPENMX_MODEL_HIGH, OPENMX_MODEL_FACTOR, OPENMX_MODEL_POWER,
  OPENMX_MODEL_SIZE
};

typedef struct OpenMXScfTrial {
  int requested, completed, enforce, checked, retry, rejected, warm, two_pass;
  double beta, mu, weight, tolerance, scale, seconds;
  int selection, path, products, attempted, projected;
  double model[OPENMX_MODEL_SIZE], forecast, projection_seconds;
  double initial[OPENMX_OA_MOMENTS];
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

/* Removing a local rigid shift is a feature of the *predictor only*.
   Never use this shift in the local acceptance or the whole-system test. */
static inline double openmx_scf_projection_norm(const double *v, int shifted)
{
  for (int k=0;k<OPENMX_OA_MOMENTS;++k) if (!isfinite(v[k])) return INFINITY;
  if (!(v[OPENMX_OA_P2]>=0 && v[OPENMX_OA_L2]>=0)) return INFINITY;
  const double mu=shifted && v[OPENMX_OA_L]<-1.e-10 ? v[OPENMX_OA_LE]/v[OPENMX_OA_L] : 0;
  const double q=v[OPENMX_OA_P2]+mu*(mu*v[OPENMX_OA_L2]-2*v[OPENMX_OA_PL]);
  return isfinite(q) ? sqrt(fmax(0.,q)) : INFINITY;
}

static inline int openmx_scf_projected_count(OpenMXScfTrial *t, int n, int m, int products)
{
  const double *v=t->model;
  t->forecast=-1;
  if (t->selection!=OPENMX_OA_PROJECTED || !t->enforce ||
      !(v[OPENMX_MODEL_COUNT]>=100 && v[OPENMX_MODEL_N]==n && v[OPENMX_MODEL_M]==m &&
        v[OPENMX_MODEL_PATH]==t->path && v[OPENMX_MODEL_PRODUCTS]==products &&
        fabs(v[OPENMX_MODEL_BETA]-t->beta)<=1.e-10*t->beta &&
        (v[OPENMX_MODEL_SHIFTED]==0 || v[OPENMX_MODEL_SHIFTED]==1) &&
        v[OPENMX_MODEL_FACTOR]>0 && v[OPENMX_MODEL_POWER]>=0 && v[OPENMX_MODEL_POWER]<=4 &&
        t->initial[OPENMX_OA_TAIL]<=1.e-9)) return 2;
  const double x=openmx_scf_projection_norm(t->initial,v[OPENMX_MODEL_SHIFTED]!=0);
  if (!(isfinite(x) && x>0 && x>=v[OPENMX_MODEL_LOW] && x<=v[OPENMX_MODEL_HIGH])) return 2;
  const double estimate=t->scale*v[OPENMX_MODEL_FACTOR]*pow(x,v[OPENMX_MODEL_POWER]);
  if (!(estimate>0 && isfinite(estimate))) return 2;
  t->forecast=estimate;
  return estimate<=0.25*t->tolerance ? 1 : 2;
}

/* No local adjustment of mu. Use the unshifted error for the opportunity
   to retry here, then the number-conserving error across all owners. */
static inline int openmx_scf_local_accept(const OpenMXScfTrial *t)
{
  const double *v=t->final;
  for (int i=0; i<OPENMX_OA_MOMENTS; ++i) if (!isfinite(v[i])) return 0;
  const double guard=t->selection==OPENMX_OA_PROJECTED && t->completed==1 ? 4 : 2;
  return v[OPENMX_OA_P2]>=0 && v[OPENMX_OA_TAIL]<=1.e-9 &&
         guard*t->scale*sqrt(v[OPENMX_OA_P2])<=t->tolerance;
}
#endif
