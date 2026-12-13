/**********************************************************************
  Set_Orbitals_Grid.c:

   Set_Orbitals_Grid.c is a subroutine to calculate the value of basis
   functions on each grid point.

  Log of Set_Orbitals_Grid.c:

     22/Nov/2001  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include "openmx_common.h"
#include "openmx_env.h"
#include "openmx_orbitals.h"
#include "openmx_gpu_workers.h"
#include "openmx_gpu_task.h"
#include "openmx_host_memory.h"
#include "openmx_host_simd.h"
#include "openmx_core_orbitals_simd.h"
#include <stdint.h>
#include "mpi.h"
#include <omp.h>
#include "openmx_precision.h"
#if OPENMX_GPU_HIP
#include "set_hip_default_device_from_local_rank.h"
#include "orbs_otf_hip.h"
#include "orbs_otf_state_hip.h"

/***********************************************************************
   GPU evaluation of the primitive (Cnt_kind==0) basis orbitals.

   The per-point math is the FP64 evaluation of the on-the-fly tiles
   (orbs_otf_hip.cu, a transcription of the inlined Get_Orbitals of the
   host loops below without trigonometry or bisection), so the tables
   equal the FP64 tiles bit for bit; it covers uncontracted bases with
   L0 <= SOG_L0MAX (the explicit real-harmonic formulas).  Anything else
   (orbital optimization, L0 >= 4 via ComplexSH) keeps the untouched host
   path.  The species' tables are those of the tiles; the per-atom
   staging is one hipMalloc arena, and any device failure falls back to
   the host loops instead of aborting the run.
   Disable with OPENMX_ORBS_GRID_GPU=0.
***********************************************************************/

#define SOG_L0MAX  OTF_L0MAX
#define SOG_MULMAX OTF_MULMAX

int Set_Orbitals_Grid_OTF_Prepare(OpenMXOrbitalGpuState *orbital_state, const OpenMXAtomicViews *atomic);

/* The primitive orbital rows this file evaluates outside the host loops
   (on the device or with the Core's host SIMD kernel): uncontracted bases
   with L0 <= SOG_L0MAX, float tables; the same on every rank. */
#else
#include "openmx_gpu_views.h"
#include <openacc.h>
#include "set_cuda_default_device_from_local_rank.h"
#include "orbs_grid_gpu.h"
#include "openmx_native_resources.h"

/***********************************************************************
   GPU evaluation of the primitive (Cnt_kind==0) basis orbitals.

   The per-point math is a verbatim transcription of the inlined
   Get_Orbitals in the host loops below; the device covers uncontracted
   bases with L0 <= SOG_L0MAX (the explicit real-harmonic formulas).
   Anything else (orbital optimization, L0 >= 4 via ComplexSH) keeps the
   untouched host path.  All transient device memory is claimed through
   one acc_malloc arena so that an out-of-memory device never aborts the
   run: acc_malloc reports NULL and the caller falls back to the host.
   Disable with OPENMX_ORBS_GRID_GPU=0.
***********************************************************************/

#define SOG_L0MAX  3
#define SOG_MULMAX 8

/* SOG_GpuPair: orbs_grid_gpu.h */
#endif /* OPENMX_GPU_HIP */
static int SOG_rows_requested(int Cnt_kind)
{
  int w, L0;

  if (Cnt_kind != 0) return 0;
  if (!openmx_env_flag_at(OPENMX_ENV_ORBS_GRID_GPU, 1)) return 0;

  /* the staging buffers and the device stores are float */
  if (sizeof(Type_Orbs_Grid) != sizeof(float)) return 0;

  for (w = 0; w < SpeciesNum; w++) {
    if (SOG_L0MAX < Spe_MaxL_Basis[w]) return 0;
    for (L0 = 0; L0 <= Spe_MaxL_Basis[w]; L0++) {
      if (SOG_MULMAX < Spe_Num_Basis[w][L0]) return 0;
    }
    if (Spe_Num_Mesh_PAO[w] < 6) return 0;
  }

  return 1;
}

#if OPENMX_GPU_HIP
static int SOG_gpu_requested(int Cnt_kind)
{
  if (scf_eigen_lib_flag!=GPUSOLVER || (!openmx_env_flag_at(OPENMX_ENV_GPU, 1))) return 0;
  return SOG_rows_requested(Cnt_kind);
}
#endif
static int SOG_gpu_eligible(int Cnt_kind)
{
#if OPENMX_GPU_HIP
    return SOG_gpu_requested(Cnt_kind) && gpu_rank_device_usable();
#else
  return SOG_rows_requested(Cnt_kind) && gpu_rank_device_usable();
#endif
}

static size_t SOG_arena_off(size_t *pos, size_t bytes)
{
  size_t off = *pos;

  *pos = (off + bytes + 511U) & ~(size_t)511U;
  return off;
}

/* one shot; the caller has a host fallback */
static void *SOG_arena_try(size_t bytes)
{
#if OPENMX_GPU_HIP
  void *arena = NULL;

  if (hipMalloc(&arena, bytes) != hipSuccess) arena = NULL;
  if (arena == NULL) {
    /* once more after the frees still in flight */
    (void)hipGetLastError();
    if (hipDeviceSynchronize() == hipSuccess) (void)0;
    if (hipMalloc(&arena, bytes) != hipSuccess) arena = NULL;
    /* the failure is this caller's: a later launch check must not see it */
    if (arena == NULL) (void)hipGetLastError();
  }
  return arena;
}

#include "openmx_orbital_tables_hip.h"

#pragma omp declare target
#else
  void *arena = acc_malloc(bytes);

  if (arena == NULL) {
    /* our own freelist may hoard mismatched freed blocks */
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
    arena = acc_malloc(bytes);
  }
  return arena;
}

/* The orbitals of species wan at the grid point (GNc, cell GRc) about the
   atom at (gx, gy, gz) shifted by (ax, ay, az): a verbatim transcription
   of the inlined Get_Orbitals of the host loops below (keep the two in
   sync).  Shared by the table construction and the on-the-fly tiles of
   the grid integrals (SOG_Device_* below). */
#pragma acc routine seq
#endif /* OPENMX_GPU_HIP */
static void SOG_point_eval(int wan, int no, double gx, double gy, double gz,
                           double ax, double ay, double az, int GNc, int GRc,
                           const double *atvf, const double *rv_all, const double *rwf_all,
                           const size_t *rv_off, const size_t *rwf_base,
                           const int *sp_mesh, const int *sp_maxl, const int *sp_nb,
                           int ng23, int ng3,
                           double g11, double g12, double g13,
                           double g21, double g22, double g23,
                           double g31, double g32, double g33,
                           double org1, double org2, double org3,
                           float *out)
{
    /* Get_Grid_XYZ */
    const int n1 = GNc / ng23;
    const int n2 = (GNc - n1 * ng23) / ng3;
    const int n3 = GNc - n1 * ng23 - n2 * ng3;

    const double x = ((double)n1 * g11 + (double)n2 * g21 + (double)n3 * g31 + org1)
                     + atvf[3 * (size_t)GRc + 0] - gx - ax;
    const double y = ((double)n1 * g12 + (double)n2 * g22 + (double)n3 * g32 + org2)
                     + atvf[3 * (size_t)GRc + 1] - gy - ay;
    const double z = ((double)n1 * g13 + (double)n2 * g23 + (double)n3 * g33 + org3)
                     + atvf[3 * (size_t)GRc + 2] - gz - az;

    const int mesh = sp_mesh[wan];
    const int maxl = sp_maxl[wan];
    const double *rv = rv_all + rv_off[wan];

    double RF[SOG_L0MAX + 1][SOG_MULMAX];
    double AF[SOG_L0MAX + 1][2 * SOG_L0MAX + 1];
    double R, Q, P;
    int po = 0;
    int L0, Mul0, M0, i1;

    /* xyz2spherical, without the angles: the real harmonics below need
       only cos/sin of theta and phi, which are z/r, r1/r, x/r1, y/r1 (the
       host path goes through acos/asin and sin/cos, which agrees with this
       to the last bits of the double value) */
    double siQ, coQ, siP, coP;
    {
      const double Min_r = 10e-15;
      double dum = x * x + y * y;
      double r = sqrt(dum + z * z);
      double r1 = sqrt(dum);

      if (Min_r <= r) {
        if (r < fabs(z)) { coQ = (z < 0.0 ? -1.0 : 1.0); siQ = 0.0; }
        else { coQ = z / r; siQ = r1 / r; }
        if (Min_r <= r1) {
          if (r1 < fabs(y)) { siP = (y < 0.0 ? -1.0 : 1.0); coP = 0.0; }
          else { siP = y / r1; coP = x / r1; }
        }
        else {
          siP = 0.0;
          coP = 1.0;
        }
      }
      else {
        coQ = 0.0;
        siQ = 1.0;
        siP = 0.0;
        coP = 1.0;
      }
      R = r;
      Q = 0.0;
      P = 0.0;
    }

    /* radial spline of every (L0, Mul0) */
    if (rv[mesh - 1] < R) {
      /* outside the PAO mesh: every RF is zero, so every orbital is zero */
      po = 1;
    }
    else {

      const int below = (R < rv[0]);
      double h1, h2, h3, x1, x2, y1, y2, y12, y22;
      double dum, dum1, dum2, dum3, dum4;
      double rm = 0.0;
      size_t rrow = rwf_base[wan];
      int m;

      if (below) {
        m = 4;
        rm = rv[m];

        h1 = (m == 1) ? rv[m - 1] - rv[m + 1] : rv[m - 1] - rv[m - 2];
        h2 = rv[m] - rv[m - 1];
        h3 = (m == mesh - 1) ? rv[m - 2] - rv[m] : rv[m + 1] - rv[m];

        x1 = rm - rv[m - 1];
        x2 = rm - rv[m];
      }
      else {
        /* the first mesh index with rv[m] >= R (what the bisection of the
           host path finds): an estimate from the logarithmic mesh, then
           the exact neighbours */
        const double x0 = log(rv[0]);
        const double dx = (log(rv[mesh - 1]) - x0) / (double)(mesh - 1);
        m = (int)((log(R) - x0) / dx) + 1;
        if (m < 1) m = 1;
        if (mesh - 1 < m) m = mesh - 1;
        while (1 < m && R <= rv[m - 1]) m--;
        while (m < mesh - 1 && rv[m] < R) m++;

        h1 = (m == 1) ? rv[m - 1] - rv[m + 1] : rv[m - 1] - rv[m - 2];
        h2 = rv[m] - rv[m - 1];
        h3 = (m == mesh - 1) ? rv[m - 2] - rv[m] : rv[m + 1] - rv[m];

        x1 = R - rv[m - 1];
        x2 = R - rv[m];
      }

      y1 = x1 / h2;
      y2 = x2 / h2;
      y12 = y1 * y1;
      y22 = y2 * y2;

      dum = h1 + h2;
      dum1 = h1 / h2 / dum;
      dum2 = h2 / h1 / dum;
      dum = h2 + h3;
      dum3 = h2 / h3 / dum;
      dum4 = h3 / h2 / dum;

      for (L0 = 0; L0 <= maxl; L0++) {
        const int nb = sp_nb[wan * (SOG_L0MAX + 1) + L0];

        for (Mul0 = 0; Mul0 < nb; Mul0++) {

          const double *rw = rwf_all + rrow;
          double f1 = rw[m == 1 ? m + 1 : m - 2];
          double f2 = rw[m - 1];
          double f3 = rw[m];
          double f4 = rw[m == mesh - 1 ? m - 2 : m + 1];
          double g1, g2, f;

          rrow += (size_t)mesh;

          dum = f3 - f2;
          g1 = dum * dum1 + (f2 - f1) * dum2;
          g2 = (f4 - f3) * dum3 + dum * dum4;

          f = y22 * (3.0 * f2 + h2 * g1 + (2.0 * f2 + h2 * g1) * y2)
            + y12 * (3.0 * f3 - h2 * g2 - (2.0 * f3 - h2 * g2) * y1);

          if (below) {

            double df = 2.0 * y2 / h2 * (3.0 * f2 + h2 * g1 + (2.0 * f2 + h2 * g1) * y2)
              + y22 * (2.0 * f2 + h2 * g1) / h2
              + 2.0 * y1 / h2 * (3.0 * f3 - h2 * g2 - (2.0 * f3 - h2 * g2) * y1)
              - y12 * (2.0 * f3 - h2 * g2) / h2;
            double a, b, c, d;

            if (L0 == 0) {
              a = 0.0;
              b = 0.5 * df / rm;
              c = 0.0;
              d = f - b * rm * rm;
            }
            else if (L0 == 1) {
              a = (rm * df - f) / (2.0 * rm * rm * rm);
              b = 0.0;
              c = df - 3.0 * a * rm * rm;
              d = 0.0;
            }
            else {
              b = (3.0 * f - rm * df) / (rm * rm);
              a = (f - b * rm * rm) / (rm * rm * rm);
              c = 0.0;
              d = 0.0;
            }

            RF[L0][Mul0] = a * R * R * R + b * R * R + c * R + d;
          }
          else {
            RF[L0][Mul0] = f;
          }
        }
      }
    }

    if (po == 0) {

      /* Angular */
      /* siQ, coQ, siP, coP: from the coordinates above */
      double dum, dum1, dum2;

      for (L0 = 0; L0 <= maxl; L0++) {

        if (L0 == 0) {
          AF[0][0] = 0.282094791773878;
        }
        else if (L0 == 1) {
          dum = 0.48860251190292 * siQ;
          AF[1][0] = dum * coP;
          AF[1][1] = dum * siP;
          AF[1][2] = 0.48860251190292 * coQ;
        }
        else if (L0 == 2) {
          dum1 = siQ * siQ;
          dum2 = 1.09254843059208 * siQ * coQ;
          AF[2][0] = 0.94617469575756 * coQ * coQ - 0.31539156525252;
          AF[2][1] = 0.54627421529604 * dum1 * (1.0 - 2.0 * siP * siP);
          AF[2][2] = 1.09254843059208 * dum1 * siP * coP;
          AF[2][3] = dum2 * coP;
          AF[2][4] = dum2 * siP;
        }
        else if (L0 == 3) {
          AF[3][0] = 0.373176332590116 * (5.0 * coQ * coQ * coQ - 3.0 * coQ);
          AF[3][1] = 0.457045799464466 * coP * siQ * (5.0 * coQ * coQ - 1.0);
          AF[3][2] = 0.457045799464466 * siP * siQ * (5.0 * coQ * coQ - 1.0);
          AF[3][3] = 1.44530572132028 * siQ * siQ * coQ * (coP * coP - siP * siP);
          AF[3][4] = 2.89061144264055 * siQ * siQ * coQ * siP * coP;
          AF[3][5] = 0.590043589926644 * siQ * siQ * siQ * (4.0 * coP * coP * coP - 3.0 * coP);
          AF[3][6] = 0.590043589926644 * siQ * siQ * siQ * (3.0 * siP - 4.0 * siP * siP * siP);
        }
      }

      /* Chi */
      i1 = -1;
      for (L0 = 0; L0 <= maxl; L0++) {
        const int nb = sp_nb[wan * (SOG_L0MAX + 1) + L0];

        for (Mul0 = 0; Mul0 < nb; Mul0++) {
          for (M0 = 0; M0 <= 2 * L0; M0++) {
            i1++;
            out[i1] = (float)(RF[L0][Mul0] * AF[L0][M0]);
          }
        }
      }
    }
    else {
      for (i1 = 0; i1 < no; i1++) out[i1] = 0.0f;
    }
}
#if OPENMX_GPU_HIP
#pragma omp end declare target

typedef struct {int wan,no,grid,cell;double xyz[3],shift[3];} SOG_CapacityPoint;
typedef struct {int ng23,ng3,max_no;double frame[9],origin[3];} SOG_CapacityParameters;
#else
/* ---------------------------------------------------------------------
   Double-float evaluation of the on-the-fly tiles (the default; the
   FP64 transcription above stays for the tables and for
   OPENMX_ORBS_EVAL_PRECISION=fp64).  A GeForce runs FP64 at 1/64 of its
   FP32 rate and the FP64 routine is bound by that pipe (RTX 5080, 18
   ranks: 0.75 s per SCF step for the Hamiltonian tiles alone).  Here
   everything after the FP64 grid coordinates is a pair of floats
   (hi + lo, |lo| <= ulp(hi)/2, about 2^-48 relative): the PAO radial
   tables and the per-mesh spline constants are held as such pairs, the
   mesh index comes from an FP32 logarithm (the index search makes it
   exact), and the float written for an orbital is the hi part of its
   double-float product, i.e. the float nearest the FP64 value unless
   that value lies within ~1e-14 of a rounding boundary (about one
   value in 10^6 differs by one ulp from the FP64 routine).  Points
   inside the first mesh point (the cubic extrapolation) take the FP64
   routine.  The algebra follows SOG_point_eval; keep the two in sync.
   --------------------------------------------------------------------- */
typedef struct { float hi, lo; } SOG_df;

/* per mesh point of a species: rv, h2 = rv[m] - rv[m-1] and the four
   derivative weights of the spline (dum1..dum4), each as (hi, lo) */
#define SOG_MCD_STRIDE 12

#pragma acc routine seq
static inline SOG_df SOG_df_mk(float hi, float lo)
{
  SOG_df r; r.hi = hi; r.lo = lo; return r;
}

/* |a| >= |b| (or a == 0) */
#pragma acc routine seq
static inline SOG_df SOG_df_qts(float a, float b)
{
  SOG_df r; r.hi = a + b; r.lo = b - (r.hi - a); return r;
}

#pragma acc routine seq
static inline SOG_df SOG_df_dbl(double x)
{
  const float hi = (float)x;
  return SOG_df_mk(hi, (float)(x - (double)hi));
}

#pragma acc routine seq
static inline SOG_df SOG_df_add(SOG_df a, SOG_df b)
{
  const float s = a.hi + b.hi;
  const float v = s - a.hi;
  const float e = ((a.hi - (s - v)) + (b.hi - v)) + (a.lo + b.lo);
  return SOG_df_qts(s, e);
}

#pragma acc routine seq
static inline SOG_df SOG_df_sub(SOG_df a, SOG_df b)
{
  return SOG_df_add(a, SOG_df_mk(-b.hi, -b.lo));
}

#pragma acc routine seq
static inline SOG_df SOG_df_mul(SOG_df a, SOG_df b)
{
  const float p = a.hi * b.hi;
  const float e = fmaf(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
  return SOG_df_qts(p, e);
}

/* b an exact float (a small integer) */
#pragma acc routine seq
static inline SOG_df SOG_df_mulf(SOG_df a, float b)
{
  const float p = a.hi * b;
  const float e = fmaf(a.hi, b, -p) + a.lo * b;
  return SOG_df_qts(p, e);
}

#pragma acc routine seq
static inline SOG_df SOG_df_div(SOG_df a, SOG_df b)
{
  const float q1 = a.hi / b.hi;
  const float p = q1 * b.hi;
  const SOG_df r = SOG_df_sub(a, SOG_df_qts(p, fmaf(q1, b.hi, -p) + q1 * b.lo));
  return SOG_df_qts(q1, r.hi / b.hi);
}

#pragma acc routine seq
static inline SOG_df SOG_df_sqrt(SOG_df a)
{
  float s1, p;
  SOG_df r;

  if (a.hi <= 0.0f) return SOG_df_mk(0.0f, 0.0f);
  s1 = sqrtf(a.hi);
  p = s1 * s1;
  r = SOG_df_sub(a, SOG_df_mk(p, fmaf(s1, s1, -p)));
  return SOG_df_qts(s1, r.hi / (2.0f * s1));
}

/* the cubic spline of SOG_point_eval for one radial function (rw2: its
   (hi, lo) table) at the mesh interval m with the interval's constants */
#pragma acc routine seq
static inline SOG_df SOG_radial_df(const float *rw2, int m, int mesh, SOG_df h2,
                                   SOG_df dum1, SOG_df dum2, SOG_df dum3, SOG_df dum4,
                                   SOG_df y1, SOG_df y2, SOG_df y12, SOG_df y22)
{
  /* Correct the boundary indices before loading: replacing f1/f4 after
     the load still reads outside the radial table at the end intervals. */
  const int i1 = m == 1 ? m + 1 : m - 2;
  const int i4 = m == mesh - 1 ? m - 2 : m + 1;
  const SOG_df f1 = SOG_df_mk(rw2[2 * i1], rw2[2 * i1 + 1]);
  const SOG_df f2 = SOG_df_mk(rw2[2 * (m - 1)], rw2[2 * (m - 1) + 1]);
  const SOG_df f3 = SOG_df_mk(rw2[2 * m], rw2[2 * m + 1]);
  const SOG_df f4 = SOG_df_mk(rw2[2 * i4], rw2[2 * i4 + 1]);
  SOG_df d32, g1, g2, P, Q, t, u;
  d32 = SOG_df_sub(f3, f2);
  g1 = SOG_df_add(SOG_df_mul(d32, dum1), SOG_df_mul(SOG_df_sub(f2, f1), dum2));
  g2 = SOG_df_add(SOG_df_mul(SOG_df_sub(f4, f3), dum3), SOG_df_mul(d32, dum4));
  P = SOG_df_mul(h2, g1);
  Q = SOG_df_mul(h2, g2);
  /* y2^2 (3 f2 + P + (2 f2 + P) y2) + y1^2 (3 f3 - Q - (2 f3 - Q) y1) */
  t = SOG_df_add(SOG_df_mulf(f2, 2.0f), P);
  t = SOG_df_add(SOG_df_add(t, f2), SOG_df_mul(t, y2));
  u = SOG_df_sub(SOG_df_mulf(f3, 2.0f), Q);
  u = SOG_df_sub(SOG_df_add(u, f3), SOG_df_mul(u, y1));
  return SOG_df_add(SOG_df_mul(y22, t), SOG_df_mul(y12, u));
}

#include "openmx_orbital_tables_cuda.h"

/* the Core's host kernel reads the same point and frame records */
typedef OpenMXOrbitalsPoint SOG_CapacityPoint;
typedef OpenMXOrbitalsFrame SOG_CapacityParameters;
/* Host evaluation of a point range through the Core's Kokkos::simd kernel
   (OPENMX_HOST_SIMD selects the ISA; legacy keeps the loop of the kernel
   below, which also serves any range the kernel refuses). Threads take
   contiguous ranges of points. */
static int SOG_host_points(const SOG_CapacityParameters *p,const SOG_CapacityPoint *points,size_t n,
    const double *rv,const double *rwf,const double *translations,const size_t *rvo,const size_t *rwbo,
    const int *mesh,const int *maxl,const int *nb,float *out)
{
  const int mode=OpenMX_HostSimdMode();
  if(mode==OPENMX_HOST_SIMD_LEGACY)return 0;
  const OpenMXOrbitalsTables tables={rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,SpeciesNum,SOG_L0MAX,SOG_MULMAX,TCpyCell+1};
  if(n<4096 || omp_in_parallel() || omp_get_max_threads()<=1)
    return openmx_core_orbitals_points(&tables,p,points,n,out,mode);
  int ok=1;
#pragma omp parallel reduction(&&:ok)
  {
    const int thread=omp_get_thread_num(),threads=omp_get_num_threads();
    const size_t begin=n*(size_t)thread/threads,end=n*(size_t)(thread+1)/threads;
    ok=ok && openmx_core_orbitals_points(&tables,p,points+begin,end-begin,out+begin*(size_t)p->max_no,mode);
  }
  return ok;
}
#endif /* OPENMX_GPU_HIP */
static void SOG_capacity_kernel(size_t first,size_t n,const void *parameters,void *const v[],int gpu)
{
  (void)first;const SOG_CapacityParameters *p=parameters;
  const int ng23=p->ng23,ng3=p->ng3,max_no=p->max_no;
  const double g11=p->frame[0],g12=p->frame[1],g13=p->frame[2];
  const double g21=p->frame[3],g22=p->frame[4],g23=p->frame[5];
  const double g31=p->frame[6],g32=p->frame[7],g33=p->frame[8];
  const double org1=p->origin[0],org2=p->origin[1],org3=p->origin[2];
  const SOG_CapacityPoint *points=v[0];
  const double *rv=v[1],*rwf=v[2],*translations=v[3];
  const size_t *rvo=v[4],*rwbo=v[5];const int *mesh=v[6],*maxl=v[7],*nb=v[8];
  float *out=v[9];
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(points,rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,out) if(gpu)
#else
  if(!gpu && SOG_host_points(p,points,n,rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,out))return;
#pragma acc parallel loop gang vector vector_length(128) deviceptr(points,rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,out) if(gpu)
#endif
  for (size_t i=0;i<n;i++) {
    SOG_CapacityPoint q=points[i];
    for (int j=q.no;j<max_no;j++) out[i*max_no+j]=0;
    SOG_point_eval(q.wan,q.no,q.xyz[0],q.xyz[1],q.xyz[2],q.shift[0],q.shift[1],q.shift[2],q.grid,q.cell,
      translations,rv,rwf,rvo,rwbo,mesh,maxl,nb,ng23,ng3,
      g11,g12,g13,g21,g22,g23,g31,g32,g33,org1,org2,org3,out+i*max_no);
  }
}

#if OPENMX_GPU_HIP
/* Every orbital row of this rank straight from the Core's segment kernel
   (Kokkos::simd, bitwise SOG_point_eval), for a rank whose rows are pending
   (the preflight voted for the host, the device is unusable, or the device
   part failed): one segment per atom grid and per overlap with an atom of
   another rank, cut into pieces for the threads, written into Orbs_Grid and
   Orbs_Grid_FNAN without point records, an output tile or collectives. 0
   (the legacy loops selected or the kernel refused) leaves every row to the
   tiled capacity path, which overwrites them all. */
#else
/* Failed owner staging is retried as independent point tiles. The radial
   tables are small, immutable lookups; no complete rank orbital table is
   replicated on a helper GPU or sent to another node. */
/* Every orbital row of this rank straight from the Core's segment kernel,
   for a rank whose rows are pending (the device part was voted out by the
   preflight, the device is unusable, or the device part failed): one
   segment per atom grid and per overlap with an atom of another rank, cut
   into pieces for the threads, written into Orbs_Grid and Orbs_Grid_FNAN
   without point records, an output tile or collectives. 0 (the legacy
   loops selected or the kernel refused) leaves every row to the tiled
   capacity path, which overwrites them all. */
#endif
#define SOG_HOST_PIECE 16384
static int SOG_host_rows(const OpenMXAtomicViews *atomic,const SOG_CapacityParameters *p,const double *rv,const double *rwf,
    const double *translations,const size_t *rvo,const size_t *rwbo,const int *mesh,const int *maxl,const int *nb,int rank)
{
  const int mode=OpenMX_HostSimdMode();
  if(mode==OPENMX_HOST_SIMD_LEGACY)return 0;
  const OpenMXOrbitalsTables tables={rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,SpeciesNum,SOG_L0MAX,SOG_MULMAX,TCpyCell+1};
#if OPENMX_GPU_HIP
  OpenMXOrbitalsFrame frame;
  frame.ng23=p->ng23;frame.ng3=p->ng3;frame.max_no=p->max_no;
  for(int i=0;i<9;i++)frame.frame[i]=p->frame[i];
  for(int i=0;i<3;i++)frame.origin[i]=p->origin[i];
#endif
  size_t pieces=0,total=0;
  for(int mc=1;mc<=Matomnum;mc++) {
    const int gc=M2G[mc];
    for(int h=-1;h<=FNAN[gc];h++) {
      if(h>=0 && G2ID[natn[gc][h]]==rank)continue;
      const size_t n=h<0?(size_t)GridN_Atom[gc]:(size_t)NumOLG[mc][h];
      pieces+=(n+SOG_HOST_PIECE-1)/SOG_HOST_PIECE;total+=n;
    }
  }
  if(!pieces)return 1;
  OpenMXOrbitalsSegment *seg=malloc(pieces*sizeof(*seg));
  if(!seg)return 0;
  size_t at=0;
  for(int mc=1;mc<=Matomnum;mc++) {
    const int gc=M2G[mc];
    for(int h=-1;h<=FNAN[gc];h++) {
      const int gh=h<0?gc:natn[gc][h];
      if(h>=0 && G2ID[gh]==rank)continue;
      const size_t n=h<0?(size_t)GridN_Atom[gc]:(size_t)NumOLG[mc][h];
      for(size_t first=0;first<n;first+=SOG_HOST_PIECE) {
        OpenMXOrbitalsSegment *e=seg+at++;
        e->wan=WhatSpecies[gh];e->no=atomic->species.orbitals[e->wan];
        for(int d=0;d<3;d++){e->xyz[d]=Gxyz[gh][d+1];e->shift[d]=h<0?0.0:atv[ncn[gc][h]][d+1];}
        e->count=n-first<SOG_HOST_PIECE?n-first:SOG_HOST_PIECE;
        if(h<0){e->index=NULL;e->grid=GridListAtom[mc]+first;e->cell=CellListAtom[mc]+first;e->rows=(float *const *)Orbs_Grid[mc]+first;}
        else{e->index=GListTAtoms1[mc][h]+first;e->grid=GridListAtom[mc];e->cell=CellListAtom[mc];e->rows=(float *const *)Orbs_Grid_FNAN[mc][h]+first;}
      }
    }
  }
  double begin,end;
  dtime(&begin);
  int ok=1;
#if OPENMX_GPU_HIP
  if(omp_in_parallel() || omp_get_max_threads()<=1 || pieces<2) ok=openmx_core_orbitals_segments(&tables,&frame,seg,pieces,mode);
#else
  if(omp_in_parallel() || omp_get_max_threads()<=1 || pieces<2) ok=openmx_core_orbitals_segments(&tables,p,seg,pieces,mode);
#endif
  else {
    long i;
#pragma omp parallel for schedule(dynamic) reduction(&&:ok)
#if OPENMX_GPU_HIP
    for(i=0;i<(long)pieces;i++) if(ok) ok=openmx_core_orbitals_segments(&tables,&frame,seg+i,1,mode);
#else
    for(i=0;i<(long)pieces;i++) if(ok) ok=openmx_core_orbitals_segments(&tables,p,seg+i,1,mode);
#endif
  }
  dtime(&end);
  free(seg);
  if(3<=level_stdout){
    printf("<Set_Orbitals_Grid> rank %d host rows: %zu points in %zu pieces, %.3f s%s\n",rank,total,pieces,end-begin,ok?"":" (refused)");
    fflush(stdout);
  }
  return ok;
}

#if OPENMX_GPU_HIP
/* Failed owner staging is retried as independent point tiles. The radial
   tables are small, immutable lookups; no complete rank orbital table is
   replicated on a helper GPU or sent to another node. A pending rank first
   writes its rows on the host SIMD path (SOG_host_rows, no collectives);
   the tiles remain for the legacy policy, a kernel refusal, the capacity
   fault injection and the requested GPU-worker distribution, unless the
   preflight voted for the host (host). */
static int SOG_capacity_recover(const OpenMXAtomicViews *atomic, int done,int rank,int requested,int host)
{
  int pending=requested && !done,any=0;MPI_Allreduce(&pending,&any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
  if (!any) return done;
#else
static int SOG_capacity_recover(const OpenMXAtomicViews *atomic, int done,int rank)
{
  int pending=!done,any=0;MPI_Allreduce(&pending,&any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
  if (!any) return done;
  if (pending && !gpu_rank_device_usable()) OpenMX_HostSimdReport("<Set_Orbitals_Grid> capacity points:");
#endif
  SOG_CapacityParameters p={0};p.ng23=Ngrid2*Ngrid3;p.ng3=Ngrid3;
  for (int i=0;i<3;i++) {p.origin[i]=Grid_Origin[i+1];for(int j=0;j<3;j++)p.frame[3*i+j]=gtv[i+1][j+1];}
  size_t rows=0,rvn=0,rwfn=0,tile=262144;
  int ready=1;
  for (int w=0;w<SpeciesNum;w++) if (p.max_no<atomic->species.orbitals[w]) p.max_no=atomic->species.orbitals[w];
  size_t *rvo=NULL,*rwbo=NULL;int *mesh=NULL,*maxl=NULL,*nb=NULL;
  double *rv=NULL,*rwf=NULL,*translations=NULL;
  SOG_CapacityPoint *points=NULL;Type_Orbs_Grid **destination=NULL;float *out=NULL;
  if (pending) {
    rvo=malloc((size_t)SpeciesNum*sizeof(size_t));rwbo=malloc((size_t)SpeciesNum*sizeof(size_t));
    mesh=malloc((size_t)SpeciesNum*sizeof(int));maxl=malloc((size_t)SpeciesNum*sizeof(int));
    nb=calloc((size_t)SpeciesNum*(SOG_L0MAX+1),sizeof(int));
    ready=rvo && rwbo && mesh && maxl && nb;
    for (int w=0;ready && w<SpeciesNum;w++) {
      rvo[w]=rvn;rwbo[w]=rwfn;mesh[w]=atomic->species.pao_mesh[w];maxl[w]=atomic->species.basis_lmax[w];rvn+=mesh[w];
      for(int l=0;l<=maxl[w];l++){nb[w*(SOG_L0MAX+1)+l]=atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(l)];rwfn+=(size_t)mesh[w]*atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(l)];}
    }
    if (ready) {
      rv=malloc(rvn*sizeof(double));rwf=malloc(rwfn*sizeof(double));
      translations=malloc(((size_t)TCpyCell+1)*3*sizeof(double));ready=rv && rwf && translations;
    }
    for(int w=0;ready && w<SpeciesNum;w++) {
      memcpy(rv+rvo[w],openmx_radial_row2(&atomic->pao_radii,w),(size_t)mesh[w]*sizeof(double));size_t at=rwbo[w];
      for(int l=0;l<=maxl[w];l++)for(int m=0;m<atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(l)];m++) {
        memcpy(rwf+at,openmx_radial_row4(&atomic->orbitals,w,l,m),(size_t)mesh[w]*sizeof(double));at+=mesh[w];
      }
    }
    if(ready)for(int r=0;r<=TCpyCell;r++)for(int i=0;i<3;i++)translations[3*(size_t)r+i]=atv[r][i+1];
#if OPENMX_GPU_HIP
    const int direct=ready && (host || !(openmx_gpu_capacity_test_recovery() || openmx_gpu_workers_requested())) &&
#else
    /* a pending rank evaluates its rows on the host SIMD path; this has no
       collectives, so the other ranks only meet it in the step count below.
       The capacity fault injection keeps exercising the tiled device path. */
    const int direct=ready && !openmx_gpu_capacity_test_recovery() &&
#endif
        SOG_host_rows(atomic,&p,rv,rwf,translations,rvo,rwbo,mesh,maxl,nb,rank);
    for(int mc=1;ready && !direct && mc<=Matomnum;mc++) {
      int gc=M2G[mc];rows+=(size_t)GridN_Atom[gc];
      for(int h=0;h<=FNAN[gc];h++)if(G2ID[natn[gc][h]]!=rank)rows+=(size_t)NumOLG[mc][h];
    }
    if (tile>rows) tile=rows;
    size_t per=sizeof(*points)+sizeof(*destination)+(size_t)p.max_no*sizeof(float);
    unsigned long long room=openmx_host_mem_available();int sharing=openmx_gpu_local_size_noncollective();if(sharing<1)sharing=1;
    if(room && tile>room/(4ULL*sharing)/per)tile=(size_t)(room/(4ULL*sharing)/per);
    if(rows && !tile)ready=0;
    if(ready && tile){points=malloc(tile*sizeof(*points));destination=malloc(tile*sizeof(*destination));out=malloc(tile*(size_t)p.max_no*sizeof(float));ready=points && destination && out;}
  }
  if(!ready)rows=0;
  uint64_t steps=tile?(rows/tile+(rows%tile!=0)):0,max_steps=0;
  MPI_Allreduce(&steps,&max_steps,1,MPI_UINT64_T,MPI_MAX,mpi_comm_level1);
  for(uint64_t step=0;step<max_steps;step++) {
    size_t begin=step<steps?(size_t)step*tile:rows,end=begin;
    if(step<steps){end=rows-begin<tile?rows:begin+tile;}
    size_t cursor=0;
    for(int mc=1;begin<end && mc<=Matomnum;mc++) {
      int gc=M2G[mc];
      for(int h=-1;h<=FNAN[gc];h++) {
        int gh=h<0?gc:natn[gc][h];if(h>=0 && G2ID[gh]==rank)continue;
        size_t length=h<0?(size_t)GridN_Atom[gc]:(size_t)NumOLG[mc][h],lo=cursor,hi=cursor+length;
        cursor=hi;if(lo<begin)lo=begin;if(hi>end)hi=end;
        for(size_t row=lo;row<hi;row++) {
          size_t k=row-(cursor-length),i=row-begin;int nc=h<0?(int)k:GListTAtoms1[mc][h][k];
          SOG_CapacityPoint *q=points+i;q->wan=WhatSpecies[gh];q->no=atomic->species.orbitals[q->wan];
          q->grid=GridListAtom[mc][nc];q->cell=CellListAtom[mc][nc];
          for(int d=0;d<3;d++){q->xyz[d]=Gxyz[gh][d+1];q->shift[d]=h<0?0:atv[ncn[gc][h]][d+1];}
          destination[i]=h<0?Orbs_Grid[mc][k]:Orbs_Grid_FNAN[mc][h][k];
        }
      }
    }
    OpenMXGpuTask t={0};t.count=end-begin;t.inputs=9;t.outputs=1;t.parameters=&p;t.parameter_bytes=sizeof(p);t.kernel=SOG_capacity_kernel;
    t.view[0]=(OpenMXGpuTaskView){points,0,sizeof(*points)};
    t.view[1]=(OpenMXGpuTaskView){rv,rvn*sizeof(double),0};t.view[2]=(OpenMXGpuTaskView){rwf,rwfn*sizeof(double),0};
    t.view[3]=(OpenMXGpuTaskView){translations,translations?((size_t)TCpyCell+1)*3*sizeof(double):0,0};
    t.view[4]=(OpenMXGpuTaskView){rvo,rvo?(size_t)SpeciesNum*sizeof(size_t):0,0};
    t.view[5]=(OpenMXGpuTaskView){rwbo,rwbo?(size_t)SpeciesNum*sizeof(size_t):0,0};
    t.view[6]=(OpenMXGpuTaskView){mesh,mesh?(size_t)SpeciesNum*sizeof(int):0,0};
    t.view[7]=(OpenMXGpuTaskView){maxl,maxl?(size_t)SpeciesNum*sizeof(int):0,0};
    t.view[8]=(OpenMXGpuTaskView){nb,nb?(size_t)SpeciesNum*(SOG_L0MAX+1)*sizeof(int):0,0};
    t.view[9]=(OpenMXGpuTaskView){out,0,(size_t)p.max_no*sizeof(float)};
#if OPENMX_GPU_HIP
    openmx_gpu_task_execute(mpi_comm_level1,&t,1,"orbital-capacity");
    for(size_t i=0;i<t.count;i++)for(int j=0;j<points[i].no;j++)destination[i][j]=out[i*(size_t)p.max_no+j];
  }
  free(rvo);free(rwbo);free(mesh);free(maxl);free(nb);free(rv);free(rwf);free(translations);free(points);free(destination);free(out);
  return done || (pending && ready);
}
#else
    openmx_gpu_task_execute(mpi_comm_level1,&t,openmx_gpu_run_enabled(),"orbital-capacity");
    for(size_t i=0;i<t.count;i++)for(int j=0;j<points[i].no;j++)destination[i][j]=out[i*(size_t)p.max_no+j];
  }
  free(rvo);free(rwbo);free(mesh);free(maxl);free(nb);free(rv);free(rwf);free(translations);free(points);free(destination);free(out);
  return done || ready;
}

/* The device working set of Set_Orbitals_Grid_GPU_Part on atoms [first,last)
   of this rank: its single arena claim (the per-atom staging maxima and the
   PAO tables; keep in sync with the layout there). */
static size_t SOG_device_need(const OpenMXAtomicViews *atomic,int first,int last,int myid)
{
  size_t max_pts=0,max_chi=0,max_fpts=0,max_fchi=0,rv_cnt=0,rwf_cnt=0,pos=0,cnt;
  int npair_cap=0;
  for (int Mc_AN=first;Mc_AN<last;Mc_AN++) {
    size_t fpts=0,fchi=0;
    int npair=0;
    const int Gc_AN=M2G[Mc_AN];
    const int NO0=atomic->species.orbitals[WhatSpecies[Gc_AN]];
    if (max_pts<(size_t)GridN_Atom[Gc_AN]) max_pts=(size_t)GridN_Atom[Gc_AN];
    cnt=(size_t)GridN_Atom[Gc_AN]*(size_t)NO0;
    if (max_chi<cnt) max_chi=cnt;
    for (int h_AN=0;h_AN<=FNAN[Gc_AN];h_AN++) {
      const int Gh_AN=natn[Gc_AN][h_AN];
      if (G2ID[Gh_AN]!=myid && 0<NumOLG[Mc_AN][h_AN]) {
        fpts+=(size_t)NumOLG[Mc_AN][h_AN];
        fchi+=(size_t)NumOLG[Mc_AN][h_AN]*(size_t)atomic->species.orbitals[WhatSpecies[Gh_AN]];
        npair++;
      }
    }
    if (max_fpts<fpts) max_fpts=fpts;
    if (max_fchi<fchi) max_fchi=fchi;
    if (npair_cap<npair) npair_cap=npair;
  }
  if (npair_cap<1) npair_cap=1;
  for (int w=0;w<SpeciesNum;w++) {
    for (int L0=0;L0<=SOG_L0MAX;L0++) {
      const int nb=L0<=atomic->species.basis_lmax[w] ? atomic->species.basis[(size_t)w*atomic->species.angular_channels+(size_t)L0] : 0;
      rwf_cnt+=(size_t)nb*(size_t)atomic->species.pao_mesh[w];
    }
    rv_cnt+=(size_t)atomic->species.pao_mesh[w];
  }
  (void)SOG_arena_off(&pos,sizeof(double)*(rv_cnt==0 ? 1 : rv_cnt));
  (void)SOG_arena_off(&pos,sizeof(double)*(rwf_cnt==0 ? 1 : rwf_cnt));
  (void)SOG_arena_off(&pos,sizeof(size_t)*(size_t)(SpeciesNum+1));
  (void)SOG_arena_off(&pos,sizeof(size_t)*(size_t)(SpeciesNum+1));
  (void)SOG_arena_off(&pos,sizeof(int)*(size_t)SpeciesNum);
  (void)SOG_arena_off(&pos,sizeof(int)*(size_t)SpeciesNum);
  (void)SOG_arena_off(&pos,sizeof(int)*(size_t)SpeciesNum*(SOG_L0MAX+1));
  (void)SOG_arena_off(&pos,sizeof(double)*((size_t)TCpyCell+1)*3);
  (void)SOG_arena_off(&pos,sizeof(int)*(max_pts==0 ? 1 : max_pts));
  (void)SOG_arena_off(&pos,sizeof(int)*(max_pts==0 ? 1 : max_pts));
  (void)SOG_arena_off(&pos,sizeof(int)*(max_fpts==0 ? 1 : max_fpts));
  (void)SOG_arena_off(&pos,sizeof(int)*(max_fpts==0 ? 1 : max_fpts));
  (void)SOG_arena_off(&pos,sizeof(SOG_GpuPair)*(size_t)npair_cap);
  cnt=max_chi<max_fchi ? max_fchi : max_chi;
  (void)SOG_arena_off(&pos,sizeof(float)*(cnt==0 ? 1 : cnt));
  return pos;
}

static int Set_Orbitals_Grid_GPU(const OpenMXAtomicViews *atomic)
{
  SOG_TableWork work;
  work.atomic=atomic;
  MPI_Comm_rank(mpi_comm_level1,&work.myid);
  openmx_gpu_workers_local(&work.workers,(size_t)Matomnum);
  int done=0;
  /* Device preflight vote, collective over mpi_comm_level1 (every rank gets
     here once per call): when some rank's device cannot hold the stage, all
     ranks skip the device part and SOG_capacity_recover writes their rows on
     the host SIMD path. A device that holds it keeps the device part, and
     under the legacy policy a usable device always does (old routes). */
  const int host=OpenMX_HostSimdStageOnHost("Set_Orbitals_Grid",
      SOG_device_need(atomic,1,Matomnum+1,work.myid),OpenMX_HostSimdDeviceBudget(0));
  if ((!host || OpenMX_HostSimdMode()==OPENMX_HOST_SIMD_LEGACY) && !openmx_gpu_capacity_test_recovery() && gpu_rank_device_usable()) {
    if (work.workers.count<=1) done=Set_Orbitals_Grid_GPU_Part(atomic, 1,Matomnum+1,work.myid);
    else done=openmx_gpu_workers_run(&work.workers,SOG_table_worker,&work,"orbital-tables");
  }
  return SOG_capacity_recover(atomic, done,work.myid);
}

#include "openmx_orbital_tiles_cuda.h"
#endif /* OPENMX_GPU_HIP */

double Set_Orbitals_Grid(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXOrbitalGpuState *orbital_state, OpenMXDensityGpuState *density_state, const OpenMXAtomicViews *atomic, int Cnt_kind, const OpenMXLocalBasisViews *local_basis)
{
#if !OPENMX_GPU_HIP
  SOG_Device_ReleaseAll(orbital_state);   /* the grid frame may have changed */
#endif
  int i,j,n,Mc_AN,Gc_AN,Cwan,NO0,GNc,GRc;
  int Gh_AN,Mh_AN,Rnh,Hwan,NO1,Nog,h_AN;
  long int k,Nc;
  double time0;
  double x,y,z,dx,dy,dz;
  double TStime,TEtime;
  double Cxyz[4];
  int numprocs,myid,tag=999,ID,IDS,IDR;
  double Stime_atom,Etime_atom;

  MPI_Status stat;
  MPI_Request request;

  /* for OpenMP */
  int OMPID,Nthrds,Nprocs;

  /* Orbital values and their grid topology back the density GPU service
     cache.  Drop the previous epoch before any values are regenerated. */
  Set_Density_Grid_GPU_Invalidate(density_state);
#if OPENMX_GPU_HIP
  Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
  Set_Orbitals_Grid_OTF_Release(orbital_state);
  {
    extern void Set_Hamiltonian_OTF_Release(OpenMXHamiltonianGpuState *hamiltonian_state);
    Set_Hamiltonian_OTF_Release(hamiltonian_state);
  }
#else
  Set_Hamiltonian_Invalidate_OpenACC_MatrixElements_Cache(hamiltonian_state);
#endif

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  dtime(&TStime);

#if OPENMX_GPU_HIP
  /* Device preflight vote, collective over mpi_comm_level1 (the rows gate is
     the same on every rank): when some rank's device is unusable or cannot
     hold the stage, every rank skips the device part and SOG_capacity_recover
     writes its rows on the host SIMD path; a device failure ends there too.
     A device that holds the stage keeps the device fast path. Under the
     legacy policy the old routes stay: a usable device runs its fast path,
     and without a requested device part the host loops below. Anything
     else: the untouched host loops. */
  const int rows_requested=SOG_rows_requested(Cnt_kind);
  const int legacy=OpenMX_HostSimdMode()==OPENMX_HOST_SIMD_LEGACY;
  int orbital_done=0,host=0;
  if (rows_requested) {
    host=OpenMX_HostSimdStageOnHost("Set_Orbitals_Grid",SOG_device_need(atomic,myid),OpenMX_HostSimdDeviceBudget(0));
    if (!host || legacy) orbital_done=!(openmx_gpu_capacity_test_recovery() || openmx_gpu_workers_requested()) && SOG_gpu_eligible(Cnt_kind) && Set_Orbitals_Grid_GPU(orbital_state, atomic);
  }
  if (orbital_done && OTF_Orbitals_DoubleFloat(orbital_state))
    openmx_fp32_note_use(OPENMX_FP32_CACHED_ORBITALS);
  if (SOG_capacity_recover(atomic, orbital_done,myid,legacy?SOG_gpu_requested(Cnt_kind):rows_requested,host)) {
#else
  /* device fast path; on any ineligibility or allocation failure the
     untouched host loops below produce the same values */
  int rows_requested=SOG_rows_requested(Cnt_kind);
  MPI_Allreduce(MPI_IN_PLACE,&rows_requested,1,MPI_INT,MPI_MIN,mpi_comm_level1);
  if (rows_requested && (openmx_gpu_run_enabled() ? Set_Orbitals_Grid_GPU(atomic)
                                                  : SOG_capacity_recover(atomic,0,myid))) {
#endif /* OPENMX_GPU_HIP */
    dtime(&TEtime);
    return TEtime - TStime;
  }

  /*****************************************************
                Calculate orbitals on grids
  *****************************************************/

  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

    dtime(&Stime_atom);

    Gc_AN = M2G[Mc_AN];
    Cwan = WhatSpecies[Gc_AN];

    if (Cnt_kind==0)  NO0 = atomic->species.orbitals[Cwan];
    else              NO0 = atomic->species.contracted_orbitals[Cwan];

#pragma omp parallel shared(List_YOUSO,Orbs_Grid,Cnt_kind,Gxyz,atv,CellListAtom,GridListAtom,GridN_Atom,Gc_AN,Cwan,Mc_AN,NO0,atomic) private(OMPID,Nthrds,Nprocs,Nc,GNc,GRc,Cxyz,x,y,z,dx,dy,dz,i,j)
    {
      double *Chi0;
      double Cxyz0[4];
      double *RF;
      double *AF;
      int i,L0,Mul0,M0,i1;
      double S_coordinate[3];
      double dum,dum1,dum2,dum3,dum4,a,b,c,d;
      double siQ,coQ,siP,coP,Q,P,R;
      double rm,df,sum0,sum1;
      double SH[Supported_MaxL*2+1][2];
      double dSHt[Supported_MaxL*2+1][2];
      double dSHp[Supported_MaxL*2+1][2];

      /* Radial */
      int mp_min,mp_max,m,po,wan;
      double h1,h2,h3,f1,f2,f3,f4;
      double g1,g2,x1,x2,y1,y2,y12,y22,f;
      double r,r1,theta,phi,Min_r;

      /* allocation of array */

      Chi0 = (double*)malloc(sizeof(double)*List_YOUSO[7]);

      OpenMXOrbitalBuffers orbital_buffers;
      OpenMXOrbitalWorkspace *orbital_workspace=OpenMX_OrbitalWorkspace(
          (int)atomic->orbitals.extent[1]-1,(int)atomic->orbitals.extent[2],0,&orbital_buffers);
      RF=orbital_buffers.RF;
      AF=orbital_buffers.AF;

      /* get info. on OpenMP */

      OMPID = omp_get_thread_num();
      Nthrds = omp_get_num_threads();
      Nprocs = omp_get_num_procs();

      for (Nc=OMPID*GridN_Atom[Gc_AN]/Nthrds; Nc<(OMPID+1)*GridN_Atom[Gc_AN]/Nthrds; Nc++){

	GNc = GridListAtom[Mc_AN][Nc];
	GRc = CellListAtom[Mc_AN][Nc];

	Get_Grid_XYZ(GNc,Cxyz);
	x = Cxyz[1] + atv[GRc][1] - Gxyz[Gc_AN][1];
	y = Cxyz[2] + atv[GRc][2] - Gxyz[Gc_AN][2];
	z = Cxyz[3] + atv[GRc][3] - Gxyz[Gc_AN][3];

	if (Cnt_kind==0){

          /* Get_Orbitals(Cwan,x,y,z,Chi0); */
          /* start of inlining of Get_Orbitals */

          wan = Cwan;

          /* xyz2spherical(x,y,z,0.0,0.0,0.0,S_coordinate); */
          /* start of inlining of xyz2spherical */

	  Min_r = 10e-15;
	  dum = x*x + y*y;
	  r = sqrt(dum + z*z);
	  r1 = sqrt(dum);

	  if (Min_r<=r){

	    if (r<fabs(z))
	      dum1 = sgn(z)*1.0;
	    else
	      dum1 = z/r;

	    theta = acos(dum1);

	    if (Min_r<=r1){
	      if (0.0<=x){

		if (r1<fabs(y))
		  dum1 = sgn(y)*1.0;
		else
		  dum1 = y/r1;

		phi = asin(dum1);
	      }
	      else{

		if (r1<fabs(y))
		  dum1 = sgn(y)*1.0;
		else
		  dum1 = y/r1;

		phi = PI - asin(dum1);
	      }
	    }
	    else{
	      phi = 0.0;
	    }
	  }
	  else{
	    theta = 0.5*PI;
	    phi = 0.0;
	  }

	  R = r;
	  Q = theta;
	  P = phi;

	  /* end of inlining of xyz2spherical */

	  po = OpenMX_OrbitalRadial(atomic,wan,R,0,&orbital_buffers);

	  if (po==0){

	    /* Angular */
	    siQ = sin(Q);
	    coQ = cos(Q);
	    siP = sin(P);
	    coP = cos(P);
	    if (atomic->species.basis_lmax[wan] >= 4)
	      openmx_orbital_polar(x, y, z, R, &siQ, &coQ, &siP, &coP, &P);

	    for (L0=0; L0<=atomic->species.basis_lmax[wan]; L0++){

	      if (L0==0){
		AF[(size_t)(0)*orbital_buffers.magnetic_capacity+(0)] = 0.282094791773878;
	      }
	      else if (L0==1){
		dum = 0.48860251190292*siQ;
		AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(0)] = dum*coP;
		AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(1)] = dum*siP;
		AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(2)] = 0.48860251190292*coQ;
	      }
	      else if (L0==2){
		dum1 = siQ*siQ;
		dum2 = 1.09254843059208*siQ*coQ;
		AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(0)] = 0.94617469575756*coQ*coQ - 0.31539156525252;
		AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(1)] = 0.54627421529604*dum1*(1.0 - 2.0*siP*siP);
		AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(2)] = 1.09254843059208*dum1*siP*coP;
		AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(3)] = dum2*coP;
		AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(4)] = dum2*siP;
	      }

	      else if (L0==3){
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(0)] = 0.373176332590116*(5.0*coQ*coQ*coQ - 3.0*coQ);
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(1)] = 0.457045799464466*coP*siQ*(5.0*coQ*coQ - 1.0);
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(2)] = 0.457045799464466*siP*siQ*(5.0*coQ*coQ - 1.0);
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(3)] = 1.44530572132028*siQ*siQ*coQ*(coP*coP-siP*siP);
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(4)] = 2.89061144264055*siQ*siQ*coQ*siP*coP;
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(5)] = 0.590043589926644*siQ*siQ*siQ*(4.0*coP*coP*coP - 3.0*coP);
		AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(6)] = 0.590043589926644*siQ*siQ*siQ*(3.0*siP - 4.0*siP*siP*siP);
	      }

	      else if (4<=L0){

		/* calculation of complex spherical harmonics functions */
		for(m=-L0; m<=L0; m++){
		  openmx_orbital_complex_sh(L0, m, siQ, coQ, P,SH[L0+m],dSHt[L0+m],dSHp[L0+m]);
		}

		/* transformation of complex to real */
		for (i=0; i<(L0*2+1); i++){

		  sum0 = 0.0;
		  sum1 = 0.0;
		  for (j=0; j<(L0*2+1); j++){
		    sum0 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r*SH[j][0] - openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i*SH[j][1];
		    sum1 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r*SH[j][1] + openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i*SH[j][0];
		  }
		  AF[(size_t)(L0)*orbital_buffers.magnetic_capacity+(i)] = sum0 + sum1;
		}

	      }
	    }
	  }

	  /* Chi0 */
	  i1 = -1;
	  for (L0=0; L0<=atomic->species.basis_lmax[wan]; L0++){
	    for (Mul0=0; Mul0<atomic->species.basis[(size_t)(wan)*atomic->species.angular_channels+(L0)]; Mul0++){
	      for (M0=0; M0<=2*L0; M0++){
		i1++;
		Chi0[i1] = (po==0) ? RF[(size_t)(L0)*orbital_buffers.multiplicity+(Mul0)]*AF[(size_t)(L0)*orbital_buffers.magnetic_capacity+(M0)] : 0.0;
	      }
	    }
	  }
	  /* end of inlining of Get_Orbitals */

	}
	else{
          Get_Cnt_Orbitals(atomic, Mc_AN,x,y,z,Chi0, local_basis);
	}

	for (i=0; i<NO0; i++){
	  Orbs_Grid[Mc_AN][Nc][i] = (Type_Orbs_Grid)Chi0[i];/* AITUNE */
	}

      } /* Nc */

      /* freeing of array */

      free(Chi0);

      openmx_core_orbital_destroy(orbital_workspace);

    } /* #pragma omp parallel */

    dtime(&Etime_atom);
    time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
  }

  /****************************************************
     Calculate Orbs_Grid_FNAN
  ****************************************************/

  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

    Gc_AN = M2G[Mc_AN];

    for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

      Gh_AN = natn[Gc_AN][h_AN];

      if (G2ID[Gh_AN]!=myid){

        Mh_AN = F_G2M[Gh_AN];
        Rnh = ncn[Gc_AN][h_AN];
        Hwan = WhatSpecies[Gh_AN];

        if (Cnt_kind==0)  NO1 = atomic->species.orbitals[Hwan];
        else              NO1 = atomic->species.contracted_orbitals[Hwan];

#pragma omp parallel shared(List_YOUSO,Orbs_Grid_FNAN,NO1,Mh_AN,Hwan,Cnt_kind,Rnh,Gh_AN,Gxyz,atv,NumOLG,Mc_AN,h_AN,GListTAtoms1,GridListAtom,CellListAtom) private(OMPID,Nthrds,Nprocs,Nog,Nc,GNc,GRc,x,y,z,j)
        {

          double *Chi0;
	  double Cxyz0[4];
          double *RF;
          double *AF;
	  int i,L0,Mul0,M0,i1;
	  double S_coordinate[3];
	  double dum,dum1,dum2,dum3,dum4,a,b,c,d;
	  double siQ,coQ,siP,coP,Q,P,R;
	  double rm,df,sum0,sum1;
	  double SH[Supported_MaxL*2+1][2];
	  double dSHt[Supported_MaxL*2+1][2];
	  double dSHp[Supported_MaxL*2+1][2];

	  /* Radial */
	  int mp_min,mp_max,m,po,wan;
	  double h1,h2,h3,f1,f2,f3,f4;
	  double g1,g2,x1,x2,y1,y2,y12,y22,f;
          double r,r1,theta,phi,Min_r;

          /* allocation of arrays */

	  Chi0 = (double*)malloc(sizeof(double)*List_YOUSO[7]);

	  OpenMXOrbitalBuffers orbital_buffers;
      OpenMXOrbitalWorkspace *orbital_workspace=OpenMX_OrbitalWorkspace(
          (int)atomic->orbitals.extent[1]-1,(int)atomic->orbitals.extent[2],0,&orbital_buffers);
      RF=orbital_buffers.RF;
      AF=orbital_buffers.AF;

	  /* get info. on OpenMP */

	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();
	  Nprocs = omp_get_num_procs();

	  for (Nog=OMPID*NumOLG[Mc_AN][h_AN]/Nthrds; Nog<(OMPID+1)*NumOLG[Mc_AN][h_AN]/Nthrds; Nog++){

	    Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
	    GNc = GridListAtom[Mc_AN][Nc];
	    GRc = CellListAtom[Mc_AN][Nc];

	    Get_Grid_XYZ(GNc,Cxyz0);

	    x = Cxyz0[1] + atv[GRc][1] - Gxyz[Gh_AN][1] - atv[Rnh][1];
	    y = Cxyz0[2] + atv[GRc][2] - Gxyz[Gh_AN][2] - atv[Rnh][2];
	    z = Cxyz0[3] + atv[GRc][3] - Gxyz[Gh_AN][3] - atv[Rnh][3];

	    if (Cnt_kind==0){

              /* Get_Orbitals(Hwan,x,y,z,Chi0); */
              /* start of inlining of Get_Orbitals */

              wan = Hwan;

	      /* xyz2spherical(x,y,z,0.0,0.0,0.0,S_coordinate); */
              /* start of inlining of xyz2spherical */

	      Min_r = 10e-15;
	      dum = x*x + y*y;
	      r = sqrt(dum + z*z);
	      r1 = sqrt(dum);

	      if (Min_r<=r){

		if (r<fabs(z))
		  dum1 = sgn(z)*1.0;
		else
		  dum1 = z/r;

		theta = acos(dum1);

		if (Min_r<=r1){
		  if (0.0<=x){

		    if (r1<fabs(y))
		      dum1 = sgn(y)*1.0;
		    else
		      dum1 = y/r1;

		    phi = asin(dum1);
		  }
		  else{

		    if (r1<fabs(y))
		      dum1 = sgn(y)*1.0;
		    else
		      dum1 = y/r1;

		    phi = PI - asin(dum1);
		  }
		}
		else{
		  phi = 0.0;
		}
	      }
	      else{
		theta = 0.5*PI;
		phi = 0.0;
	      }

	      R = r;
	      Q = theta;
	      P = phi;

              /* end of inlining of xyz2spherical */

	      po = OpenMX_OrbitalRadial(atomic,wan,R,0,&orbital_buffers);

	      if (po==0){

		/* Angular */
		siQ = sin(Q);
		coQ = cos(Q);
		siP = sin(P);
		coP = cos(P);
		if (atomic->species.basis_lmax[wan] >= 4)
		  openmx_orbital_polar(x, y, z, R, &siQ, &coQ, &siP, &coP, &P);

		for (L0=0; L0<=atomic->species.basis_lmax[wan]; L0++){

		  if (L0==0){
		    AF[(size_t)(0)*orbital_buffers.magnetic_capacity+(0)] = 0.282094791773878;
		  }
		  else if (L0==1){
		    dum = 0.48860251190292*siQ;
		    AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(0)] = dum*coP;
		    AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(1)] = dum*siP;
		    AF[(size_t)(1)*orbital_buffers.magnetic_capacity+(2)] = 0.48860251190292*coQ;
		  }
		  else if (L0==2){
		    dum1 = siQ*siQ;
		    dum2 = 1.09254843059208*siQ*coQ;
		    AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(0)] = 0.94617469575756*coQ*coQ - 0.31539156525252;
		    AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(1)] = 0.54627421529604*dum1*(1.0 - 2.0*siP*siP);
		    AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(2)] = 1.09254843059208*dum1*siP*coP;
		    AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(3)] = dum2*coP;
		    AF[(size_t)(2)*orbital_buffers.magnetic_capacity+(4)] = dum2*siP;
		  }

		  else if (L0==3){
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(0)] = 0.373176332590116*(5.0*coQ*coQ*coQ - 3.0*coQ);
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(1)] = 0.457045799464466*coP*siQ*(5.0*coQ*coQ - 1.0);
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(2)] = 0.457045799464466*siP*siQ*(5.0*coQ*coQ - 1.0);
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(3)] = 1.44530572132028*siQ*siQ*coQ*(coP*coP-siP*siP);
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(4)] = 2.89061144264055*siQ*siQ*coQ*siP*coP;
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(5)] = 0.590043589926644*siQ*siQ*siQ*(4.0*coP*coP*coP - 3.0*coP);
		    AF[(size_t)(3)*orbital_buffers.magnetic_capacity+(6)] = 0.590043589926644*siQ*siQ*siQ*(3.0*siP - 4.0*siP*siP*siP);
		  }

		  else if (4<=L0){

		    /* calculation of complex spherical harmonics functions */
		    for(m=-L0; m<=L0; m++){
		      openmx_orbital_complex_sh(L0, m, siQ, coQ, P,SH[L0+m],dSHt[L0+m],dSHp[L0+m]);
		    }

		    /* transformation of complex to real */
		    for (i=0; i<(L0*2+1); i++){

		      sum0 = 0.0;
		      sum1 = 0.0;
		      for (j=0; j<(L0*2+1); j++){
			sum0 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r*SH[j][0] - openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i*SH[j][1];
			sum1 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r*SH[j][1] + openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i*SH[j][0];
		      }
		      AF[(size_t)(L0)*orbital_buffers.magnetic_capacity+(i)] = sum0 + sum1;
		    }

		  }
		}
	      }

	      /* Chi0 */
	      i1 = -1;
	      for (L0=0; L0<=atomic->species.basis_lmax[wan]; L0++){
		for (Mul0=0; Mul0<atomic->species.basis[(size_t)(wan)*atomic->species.angular_channels+(L0)]; Mul0++){
		  for (M0=0; M0<=2*L0; M0++){
		    i1++;
		    Chi0[i1] = (po==0) ? RF[(size_t)(L0)*orbital_buffers.multiplicity+(Mul0)]*AF[(size_t)(L0)*orbital_buffers.magnetic_capacity+(M0)] : 0.0;
		  }
		}
	      }

              /* end of inlining of Get_Orbitals */

	    } /* if (Cnt_kind==0) */

	    else{
              Get_Cnt_Orbitals(atomic, Mh_AN,x,y,z,Chi0, local_basis);
	    }

	    for (j=0; j<NO1; j++){
	      Orbs_Grid_FNAN[Mc_AN][h_AN][Nog][j] = (Type_Orbs_Grid)Chi0[j];/* AITUNE */
	    }

	  } /* Nog */

          /* freeing of arrays */

	  free(Chi0);

	  openmx_core_orbital_destroy(orbital_workspace);

        }
      }
    }
  }

  /* time */
  dtime(&TEtime);
  time0 = TEtime - TStime;

  return time0;
}

void Set_Orbitals_Grid_GPU_Release(OpenMXOrbitalGpuState *orbital_state)
{
#if OPENMX_GPU_HIP
  Set_Orbitals_Grid_OTF_Release(orbital_state);
#else
  SOG_Device_ReleaseAll(orbital_state);
#endif
}

static void SOG_Reset(OpenMXNativeResources *owner, void *metadata)
{
  (void)owner;
  Set_Orbitals_Grid_GPU_Release((OpenMXOrbitalGpuState *)metadata);
}

OpenMXOrbitalGpuState *Set_Orbitals_Grid_GPU_Bind_Resources(OpenMXCoreContext *core)
{
  OpenMXNativeResources *owner=NULL;
  void *metadata=NULL;
  char error[256];
  if (!openmx_core_native_resources_state(core, "Set_Orbitals_Grid_GPU",
      sizeof(OpenMXOrbitalGpuState), SOG_Reset, &owner, &metadata, error, sizeof(error))) {
    fprintf(stderr, "OpenMX orbital GPU state: %s\n", error);
    abort();
  }
  OpenMXOrbitalGpuState *orbital_state=(OpenMXOrbitalGpuState *)metadata;
  if (!orbital_state->initialized) {
    orbital_state->resources=owner;
#if OPENMX_GPU_HIP
    orbital_state->fp32_enabled=-1;
#else
    for (int d=0;d<OPENMX_GPU_WORKERS_MAX;d++) orbital_state->fp32_modes[d]=-1;
#endif
    orbital_state->initialized=1;
  }
  return orbital_state;
}
