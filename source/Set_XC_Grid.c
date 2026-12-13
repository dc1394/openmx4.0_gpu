#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "openmx_common.h"
#include "openmx_xc.h"
#include "openmx_env.h"
#include "openmx_gpu_workers.h"
#include "openmx_gpu_collective.h"
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include "mpi.h"
#include "lapack_prototypes.h"
#include <omp.h>
#if OPENMX_GPU_HIP
#include "openmx_target.h"

#define SXG_DEN_MIN 1.0e-14
#endif

void Inverse(int n, double **a, double **ia);

#if OPENMX_GPU_HIP
/* ---------------------------------------------------------------------
   GPU evaluation of the GGA-PBE branch (XC_switch 4, XC_P_switch 0 to 3,
   without the LDA+U cFLL rotation; set_xc_grid_hip.cu, a port of the
   NVIDIA version): the gradient stencil, the PBE functional, the
   divergence stencil and the non-collinear rotation on the rank's D grid.
   The functional includes the semilocal part of HSE06 and PBE0,
   in FP64 and in the host's summation order.  A failure or an
   unsupported case keeps the host loops; OPENMX_XC_GRID_GPU=0 turns it
   off.
   --------------------------------------------------------------------- */
#include "set_hip_default_device_from_local_rank.h"

int Set_XC_Grid_HIP(int n, int Ng1, int Ng2, int Ng3, int XC_P_switch, int pcc, int rotate,
                    double exx_alpha, double exx_omega, const double *inv27, const double *Den0, const double *Den1, const double *Den2,
                    const double *Den3, const double *Pcc0, const double *Pcc1, double *Vxc0,
                    double *Vxc1, double *Vxc2, double *Vxc3, double *const *dden_out,
                    double *const *dexc_out);

static int SXG_gpu_enabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_XC_GRID_GPU, 1) && gpu_rank_device_usable();
}

/* 1 when the whole evaluation ran on the device (the outputs are in
   Vxc0..3 and, where the caller passed them, dDen_Grid / dEXC_dGD) */
static int Set_XC_Grid_GPU_Native(int XC_P_switch, double exx_alpha, double exx_omega,
                           double *Den0, double *Den1, double *Den2, double *Den3,
                           double *Vxc0, double *Vxc1, double *Vxc2, double *Vxc3,
                           double ***dDen_Grid, double ***dEXC_dGD)
{
  const int n = My_NumGridD;
  const int Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
  const int Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
  const int Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;
  const int pcc = (PCC_switch == 1);
  const int rotate = (SpinP_switch == 3 && (XC_P_switch == 1 || XC_P_switch == 2));
  double mat_storage[30][30], inv_storage[30][30];
  double *Mat[30], *InvMat[30], inv[27 * 27];
  double *dden_out[6], *dexc_out[6];
  int i, i1, j1, k1, i2, j2, k2, p, q;
  double x, y, z, x1, y1, z1;

  if (XC_P_switch<0 || XC_P_switch>3) return 0;
  if (dc_Type == 3 || dc_Type == 4) return 0;
  if (!SXG_gpu_enabled()) return 0;
  if (n <= 0) return 1;

  /* the 27-point interpolation matrix of the host path */
  for (i = 0; i < 30; i++) {
    Mat[i] = mat_storage[i];
    InvMat[i] = inv_storage[i];
  }
  p = 0;
  for (i1 = -1; i1 <= 1; i1++) {
    for (j1 = -1; j1 <= 1; j1++) {
      for (k1 = -1; k1 <= 1; k1++) {
        x = (double)i1 * gtv[1][1] + (double)j1 * gtv[2][1] + (double)k1 * gtv[3][1];
        y = (double)i1 * gtv[1][2] + (double)j1 * gtv[2][2] + (double)k1 * gtv[3][2];
        z = (double)i1 * gtv[1][3] + (double)j1 * gtv[2][3] + (double)k1 * gtv[3][3];
        q = 0;
        for (i2 = 0; i2 <= 2; i2++) {
          x1 = pow(x, (double)i2);
          for (j2 = 0; j2 <= 2; j2++) {
            y1 = pow(y, (double)j2);
            for (k2 = 0; k2 <= 2; k2++) {
              z1 = pow(z, (double)k2);
              Mat[p][q] = x1 * y1 * z1;
              q++;
            }
          }
        }
        p++;
      }
    }
  }
  Inverse(26, Mat, InvMat);
  for (p = 0; p < 27; p++)
    for (q = 0; q < 27; q++) inv[p * 27 + q] = InvMat[p][q];

  if (dDen_Grid != NULL)
    for (i = 0; i < 6; i++) dden_out[i] = dDen_Grid[i / 3][i % 3];
  if (dEXC_dGD != NULL)
    for (i = 0; i < 6; i++) dexc_out[i] = dEXC_dGD[i / 3][i % 3];

  return Set_XC_Grid_HIP(n, Ng1, Ng2, Ng3, XC_P_switch, pcc, rotate, exx_alpha, exx_omega, inv, Den0, Den1, Den2, Den3,
                         pcc ? PCCDensity_Grid_D[0] : NULL, pcc ? PCCDensity_Grid_D[1] : NULL,
                         Vxc0, Vxc1, Vxc2, Vxc3,
                         (dDen_Grid != NULL) ? dden_out : NULL, (dEXC_dGD != NULL) ? dexc_out : NULL);
}

#define OPENMX_XC_KERNELS_OMP_TARGET 1
#else
/* ---------------------------------------------------------------------
   GPU evaluation of the GGA-PBE branch (XC_switch == 4, XC_P_switch 0,
   1 or 2, without the LDA+U cFLL rotation), with the semilocal part of
   PBE0 or HSE06 when exx_alpha is not 0: the 27-point gradient stencil,
   the per-point functional (the kernels of the xc package in kernels.h
   and hybrid_kernels.h, which the host loop calls through the library),
   the divergence stencil and the non-collinear rotation run as four
   OpenACC kernels on the rank's D grid, in FP64 as on the host.  On a
   GeForce the whole D grid of a rank is a few milliseconds of FP64 work,
   against 0.36 s per SCF step for the single-threaded host loops of
   GGA-PBE (18 ranks, sidia333).  All device memory is one transient
   acc_malloc arena; a failed allocation or an unsupported case keeps the
   host path.  OPENMX_XC_GRID_GPU=0 turns it off; the results agree with
   the host to the last bits except for the transcendental functions of
   the device library.
   --------------------------------------------------------------------- */
#include <openacc.h>
#include <cuda_runtime.h>
#include "set_cuda_default_device_from_local_rank.h"

#define SXG_DEN_MIN 1.0e-14

#include "openmx_xc_kernels.h"
#endif /* OPENMX_GPU_HIP */
#include "openmx_xc_hybrid_kernels.h"

/* The XC kernels run without cFLL symmetrization. The GPU path
   excludes calculations that need this LDA+U correction. */
#if OPENMX_GPU_HIP
#pragma omp declare target
#else
#pragma acc routine seq
#endif
static void SXG_XC_PW92C(double *dens, double *Ec, double *Vc)
{
  openmx_xc_kernel_pw92(dens, 0, Ec, Vc);
}
#if OPENMX_GPU_HIP
#pragma omp end declare target

#pragma omp declare target
static void SXG_XC_PBE(double *dens, double GDENS[3][2], double alpha, double omega,
                       double *Exc, double *DEXDD, double *DECDD,
                       double DEXDGD[3][2], double DECDGD[3][2])
{
  if (alpha == 0.0)
    openmx_xc_kernel_pbe(dens, GDENS, 0, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
  else if (omega == 0.0)
    openmx_xc_kernel_pbe_global_hybrid(dens, GDENS, 0, alpha, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
  else
    openmx_xc_kernel_pbe_screened_hybrid(dens, GDENS, 0, alpha, omega, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
}
#pragma omp end declare target
#else
#pragma acc routine seq
static void SXG_XC_PBE(double *dens, double GDENS[3][2], double *Exc, double *DEXDD, double *DECDD,
                       double DEXDGD[3][2], double DECDGD[3][2])
{
  openmx_xc_kernel_pbe(dens, GDENS, 0, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
}

/* The semilocal part of the hybrid functionals with the dispatch of the
   host loop: exx_omega 0 is PBE0, otherwise HSE06 with exx_omega in 1/bohr.
   The GGA-PBE loop keeps SXG_XC_PBE and does not carry the code of the
   short-range exchange. */
#pragma acc routine seq
static void SXG_XC_PBE_HYBRID(double *dens, double GDENS[3][2], double exx_alpha, double exx_omega,
                              double *Exc, double *DEXDD, double *DECDD,
                              double DEXDGD[3][2], double DECDGD[3][2])
{
  if (exx_omega == 0.0)
    openmx_xc_kernel_pbe_global_hybrid(dens, GDENS, 0, exx_alpha, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
  else
    openmx_xc_kernel_pbe_screened_hybrid(dens, GDENS, 0, exx_alpha, exx_omega, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
}

static int SXG_gpu_enabled(void)
{
  return openmx_env_flag_at(OPENMX_ENV_XC_GRID_GPU, 1);
}
#endif /* OPENMX_GPU_HIP */

static size_t SXG_arena_off(size_t *pos, size_t bytes)
{
  size_t off = *pos;

  *pos = (off + bytes + 511U) & ~(size_t)511U;
  return off;
}

/* returns 1 when the whole evaluation ran on the device (the outputs are
   in Vxc0..3 and, when the caller passed them, dDen_Grid / dEXC_dGD) */
typedef struct {
  int n, Ng1, Ng2, Ng3, base, begin, end, eval_begin, eval_end;
  unsigned char *arena;
  double *d_den0;
  double *d_den1;
  double *d_den2;
  double *d_den3;
  double *d_pcc0;
  double *d_pcc1;
  double *d_dden;
  double *d_dexc;
  double *d_vxc0;
  double *d_vxc1;
  double *d_vxc2;
  double *d_vxc3;
  double *d_inv;
} SXG_Slab;

typedef struct {
  int XC_P_switch, pcc, rotate;
#if OPENMX_GPU_HIP
  double exx_alpha, exx_omega;
  int Ng1,Ng2,Ng3,first,last,input_base,output_base;
#else
  int Ng1,Ng2,Ng3,first,last,input_base,output_base;
  double exx_alpha, exx_omega;
#endif
  double *den[4], *vxc[4], *pcc_den[2];
  double ***dden, ***dexc;
  const double *inv;
  SXG_Slab *slabs;
} SXG_Work;

/* Two input halo planes cover the composed gradient/PBE/divergence stencil.
   Only the first halo is evaluated, and only owned planes are published.
   All input slabs are prepared before any aliased output is downloaded. */
static int SXG_slab_worker(void *opaque, int worker, int phase)
{
  SXG_Work *work = (SXG_Work*)opaque;
  SXG_Slab *slab = work->slabs + worker;
  const int n=slab->n, Ng1=slab->Ng1, Ng2=slab->Ng2, Ng3=slab->Ng3;
  const int base=slab->base, begin=slab->begin, end=slab->end;
  const int eval_begin=slab->eval_begin, eval_end=slab->eval_end;
  const int XC_P_switch=work->XC_P_switch, pcc=work->pcc, rotate=work->rotate;
#if OPENMX_GPU_HIP
  const double exx_alpha=work->exx_alpha, exx_omega=work->exx_omega;
  const int second=(XC_P_switch==1 || XC_P_switch==2);
  const int potential=XC_P_switch!=3;
#else
  const int second=(XC_P_switch==1 || XC_P_switch==2);
  const double exx_alpha=work->exx_alpha, exx_omega=work->exx_omega;
#endif
  const double den_min=SXG_DEN_MIN;
  int MN, i;
  double *d_den0=slab->d_den0;
  double *d_den1=slab->d_den1;
  double *d_den2=slab->d_den2;
  double *d_den3=slab->d_den3;
  double *d_pcc0=slab->d_pcc0;
  double *d_pcc1=slab->d_pcc1;
  double *d_dden=slab->d_dden;
  double *d_dexc=slab->d_dexc;
  double *d_vxc0=slab->d_vxc0;
  double *d_vxc1=slab->d_vxc1;
  double *d_vxc2=slab->d_vxc2;
  double *d_vxc3=slab->d_vxc3;
  double *d_inv=slab->d_inv;
  if (phase == OPENMX_GPU_WORKER_PREPARE) {
    unsigned char *arena;
    size_t pos=0, nb=sizeof(double)*(size_t)n;
    size_t o_den0,o_den1,o_den2,o_den3,o_pcc0,o_pcc1,o_dden,o_dexc,o_vxc0,o_vxc1,o_vxc2,o_vxc3,o_inv;
  o_den0 = SXG_arena_off(&pos, nb);
  o_den1 = SXG_arena_off(&pos, nb);
  o_den2 = rotate ? SXG_arena_off(&pos, nb) : 0;
  o_den3 = rotate ? SXG_arena_off(&pos, nb) : 0;
  o_pcc0 = pcc ? SXG_arena_off(&pos, nb) : 0;
  o_pcc1 = pcc ? SXG_arena_off(&pos, nb) : 0;
  o_dden = SXG_arena_off(&pos, 6 * nb);
  o_dexc = SXG_arena_off(&pos, 6 * nb);
#if OPENMX_GPU_HIP
  o_vxc0 = potential ? SXG_arena_off(&pos, nb) : 0;
  o_vxc1 = potential ? SXG_arena_off(&pos, nb) : 0;
#else
  o_vxc0 = SXG_arena_off(&pos, nb);
  o_vxc1 = SXG_arena_off(&pos, nb);
#endif
  o_vxc2 = rotate ? SXG_arena_off(&pos, nb) : 0;
  o_vxc3 = rotate ? SXG_arena_off(&pos, nb) : 0;
  o_inv = SXG_arena_off(&pos, sizeof(double) * 27 * 27);
  arena = NULL;
  if (OpenMXGpuMalloc((void**)&arena,pos)!=OPENMX_GPU_SUCCESS) (void)OpenMXGpuGetLastError();
  if (arena == NULL) {
#if OPENMX_GPU_HIP
    if (hipDeviceSynchronize() == hipSuccess) openmx_target_clear_freelists();
    if (hipMalloc((void**)&arena,pos)!=hipSuccess) { arena=NULL; (void)hipGetLastError(); }
  }
  if (arena == NULL) return 0;
  slab->arena=arena; /* release also handles a failed upload */
#else
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
    if (cudaMalloc((void**)&arena,pos)!=cudaSuccess) { arena=NULL; (void)cudaGetLastError(); }
  }
  if (arena == NULL) return 0;
#endif
  d_den0 = (double*)(void*)(arena + o_den0);
  d_den1 = (double*)(void*)(arena + o_den1);
  d_den2 = rotate ? (double*)(void*)(arena + o_den2) : NULL;
  d_den3 = rotate ? (double*)(void*)(arena + o_den3) : NULL;
  d_pcc0 = pcc ? (double*)(void*)(arena + o_pcc0) : NULL;
  d_pcc1 = pcc ? (double*)(void*)(arena + o_pcc1) : NULL;
  d_dden = (double*)(void*)(arena + o_dden);
  d_dexc = (double*)(void*)(arena + o_dexc);
#if OPENMX_GPU_HIP
  d_vxc0 = potential ? (double*)(void*)(arena + o_vxc0) : NULL;
  d_vxc1 = potential ? (double*)(void*)(arena + o_vxc1) : NULL;
#else
  d_vxc0 = (double*)(void*)(arena + o_vxc0);
  d_vxc1 = (double*)(void*)(arena + o_vxc1);
#endif
  d_vxc2 = rotate ? (double*)(void*)(arena + o_vxc2) : NULL;
  d_vxc3 = rotate ? (double*)(void*)(arena + o_vxc3) : NULL;
  d_inv = (double*)(void*)(arena + o_inv);
#if OPENMX_GPU_HIP
  if (hipMemcpy(d_den0, work->den[0] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
  if (hipMemcpy(d_den1, work->den[1] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
  if (rotate) {
    if (hipMemcpy(d_den2, work->den[2] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
    if (hipMemcpy(d_den3, work->den[3] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
  }
  if (pcc) {
    if (hipMemcpy(d_pcc0, work->pcc_den[0] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
    if (hipMemcpy(d_pcc1, work->pcc_den[1] + base-work->input_base, nb,hipMemcpyHostToDevice)!=hipSuccess) return 0;
  }
  if (hipMemcpy(d_inv, (void*)work->inv, sizeof(double) * 27 * 27,hipMemcpyHostToDevice)!=hipSuccess) return 0;
#else
  acc_memcpy_to_device(d_den0, work->den[0] + base-work->input_base, nb);
  acc_memcpy_to_device(d_den1, work->den[1] + base-work->input_base, nb);
  if (rotate) {
    acc_memcpy_to_device(d_den2, work->den[2] + base-work->input_base, nb);
    acc_memcpy_to_device(d_den3, work->den[3] + base-work->input_base, nb);
  }
  if (pcc) {
    acc_memcpy_to_device(d_pcc0, work->pcc_den[0] + base-work->input_base, nb);
    acc_memcpy_to_device(d_pcc1, work->pcc_den[1] + base-work->input_base, nb);
  }
  acc_memcpy_to_device(d_inv, (void*)work->inv, sizeof(double) * 27 * 27);
#endif

  slab->arena=arena;
  slab->d_den0=d_den0;
  slab->d_den1=d_den1;
  slab->d_den2=d_den2;
  slab->d_den3=d_den3;
  slab->d_pcc0=d_pcc0;
  slab->d_pcc1=d_pcc1;
  slab->d_dden=d_dden;
  slab->d_dexc=d_dexc;
  slab->d_vxc0=d_vxc0;
  slab->d_vxc1=d_vxc1;
  slab->d_vxc2=d_vxc2;
  slab->d_vxc3=d_vxc3;
  slab->d_inv=d_inv;
  return 1;
  }
  if (phase == OPENMX_GPU_WORKER_EXECUTE) {
  /* 1. dDen_Grid: the 27-point interpolation (dDen_Grid_calc_method 2) */
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(d_den0, d_den1, d_pcc0, d_pcc1, d_dden, d_inv)
#else
#pragma acc parallel loop gang vector vector_length(128) deviceptr(d_den0, d_den1, d_pcc0, d_pcc1, d_dden, d_inv)
#endif
  for (MN = eval_begin; MN < eval_end; MN++) {
    double f0[27], f1[27];
    int ii, jj, kk, pp, qq, dd;
    double s0, s1;

    if (den_min < (d_den0[MN] + d_den1[MN])) {
      ii = (MN + base) / (Ng2 * Ng3);
      jj = (MN + base - ii * Ng2 * Ng3) / Ng3;
      kk = MN + base - ii * Ng2 * Ng3 - jj * Ng3;
      if (ii == 0 || ii == (Ng1 - 1) || jj == 0 || jj == (Ng2 - 1) || kk == 0 || kk == (Ng3 - 1)) {
        for (dd = 0; dd < 6; dd++) d_dden[(size_t)dd * n + MN] = 0.0;
      }
      else {
        /* the 27 neighbours in the host's order (a, b, c = -1..1, c fastest);
           nvc rejects the nested loops from -1 to 1 inside the region */
#if !OPENMX_GPU_HIP
#pragma acc loop seq
#endif
        for (pp = 0; pp < 27; pp++) {
          const int a = pp / 9 - 1, b = (pp / 3) % 3 - 1, c = pp % 3 - 1;
          const int MN2 = (ii + a) * Ng2 * Ng3 + (jj + b) * Ng3 + (kk + c) - base;
          if (pcc) {
            f0[pp] = d_den0[MN2] + d_pcc0[MN2];
            f1[pp] = d_den1[MN2] + d_pcc1[MN2];
          }
          else {
            f0[pp] = d_den0[MN2];
            f1[pp] = d_den1[MN2];
          }
        }
        /* x: row 9, y: row 3, z: row 1 */
        s0 = 0.0; s1 = 0.0;
#if !OPENMX_GPU_HIP
#pragma acc loop seq
#endif
        for (qq = 0; qq < 27; qq++) { s0 += d_inv[9 * 27 + qq] * f0[qq]; s1 += d_inv[9 * 27 + qq] * f1[qq]; }
        d_dden[(size_t)0 * n + MN] = s0;
        d_dden[(size_t)3 * n + MN] = s1;
        s0 = 0.0; s1 = 0.0;
#if !OPENMX_GPU_HIP
#pragma acc loop seq
#endif
        for (qq = 0; qq < 27; qq++) { s0 += d_inv[3 * 27 + qq] * f0[qq]; s1 += d_inv[3 * 27 + qq] * f1[qq]; }
        d_dden[(size_t)1 * n + MN] = s0;
        d_dden[(size_t)4 * n + MN] = s1;
        s0 = 0.0; s1 = 0.0;
#if !OPENMX_GPU_HIP
#pragma acc loop seq
#endif
        for (qq = 0; qq < 27; qq++) { s0 += d_inv[1 * 27 + qq] * f0[qq]; s1 += d_inv[1 * 27 + qq] * f1[qq]; }
        d_dden[(size_t)2 * n + MN] = s0;
        d_dden[(size_t)5 * n + MN] = s1;
      }
    }
    else {
      for (dd = 0; dd < 6; dd++) d_dden[(size_t)dd * n + MN] = 0.0;
    }
  }

#if OPENMX_GPU_HIP
  /* 2. the PBE functional at every point */
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(d_den0, d_den1, d_pcc0, d_pcc1, d_dden, d_dexc, d_vxc0, d_vxc1)
  for (MN = eval_begin; MN < eval_end; MN++) {
    double ED[2], GDENS[3][2], Exc[2], DEXDD[2], DECDD[2], DEXDGD[3][2], DECDGD[3][2];
    int dd;

    ED[0] = d_den0[MN];
    ED[1] = d_den1[MN];
    if ((ED[0] + ED[1]) < den_min) {
      if (potential) {
        d_vxc0[MN] = 0.0;
        d_vxc1[MN] = 0.0;
      }
      if (XC_P_switch != 0) for (dd = 0; dd < 6; dd++) d_dexc[(size_t)dd * n + MN] = 0.0;
    }
    else {
      GDENS[0][0] = d_dden[(size_t)0 * n + MN];
      GDENS[1][0] = d_dden[(size_t)1 * n + MN];
      GDENS[2][0] = d_dden[(size_t)2 * n + MN];
      GDENS[0][1] = d_dden[(size_t)3 * n + MN];
      GDENS[1][1] = d_dden[(size_t)4 * n + MN];
      GDENS[2][1] = d_dden[(size_t)5 * n + MN];
      if (pcc) {
        ED[0] += d_pcc0[MN];
        ED[1] += d_pcc1[MN];
      }
      SXG_XC_PBE(ED, GDENS, exx_alpha, exx_omega, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
      if (XC_P_switch == 0) {
        d_vxc0[MN] = Exc[0] + Exc[1];
        d_vxc1[MN] = Exc[0] + Exc[1];
      }
      else if (XC_P_switch == 1) {
        d_vxc0[MN] = DEXDD[0] + DECDD[0];
        d_vxc1[MN] = DEXDD[1] + DECDD[1];
      }
      else if (XC_P_switch == 2) {
        d_vxc0[MN] = Exc[0] + Exc[1] - DEXDD[0] - DECDD[0];
        d_vxc1[MN] = Exc[0] + Exc[1] - DEXDD[1] - DECDD[1];
      }
      if (XC_P_switch != 0) {
        d_dexc[(size_t)0 * n + MN] = DEXDGD[0][0] + DECDGD[0][0];
        d_dexc[(size_t)1 * n + MN] = DEXDGD[1][0] + DECDGD[1][0];
        d_dexc[(size_t)2 * n + MN] = DEXDGD[2][0] + DECDGD[2][0];
        d_dexc[(size_t)3 * n + MN] = DEXDGD[0][1] + DECDGD[0][1];
        d_dexc[(size_t)4 * n + MN] = DEXDGD[1][1] + DECDGD[1][1];
        d_dexc[(size_t)5 * n + MN] = DEXDGD[2][1] + DECDGD[2][1];
      }
    }
  }

  /* 3. the divergence of dEXC_dGD (second part of the GGA potential) */
  if (second) {
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(d_den0, d_den1, d_dden, d_dexc, d_vxc0, d_vxc1, d_inv)
#else
  /* 2. the PBE functional at every point; with exx_alpha != 0 the
     semilocal part of PBE0 or HSE06 in a loop of its own, the same but
     for the call of the functional */
  if (exx_alpha == 0.0) {
#pragma acc parallel loop gang vector vector_length(128) deviceptr(d_den0, d_den1, d_pcc0, d_pcc1, d_dden, d_dexc, d_vxc0, d_vxc1)
    for (MN = eval_begin; MN < eval_end; MN++) {
      double ED[2], GDENS[3][2], Exc[2], DEXDD[2], DECDD[2], DEXDGD[3][2], DECDGD[3][2];
      int dd;

      ED[0] = d_den0[MN];
      ED[1] = d_den1[MN];
      if ((ED[0] + ED[1]) < den_min) {
        d_vxc0[MN] = 0.0;
        d_vxc1[MN] = 0.0;
        if (XC_P_switch != 0) for (dd = 0; dd < 6; dd++) d_dexc[(size_t)dd * n + MN] = 0.0;
      }
      else {
        GDENS[0][0] = d_dden[(size_t)0 * n + MN];
        GDENS[1][0] = d_dden[(size_t)1 * n + MN];
        GDENS[2][0] = d_dden[(size_t)2 * n + MN];
        GDENS[0][1] = d_dden[(size_t)3 * n + MN];
        GDENS[1][1] = d_dden[(size_t)4 * n + MN];
        GDENS[2][1] = d_dden[(size_t)5 * n + MN];
        if (pcc) {
          ED[0] += d_pcc0[MN];
          ED[1] += d_pcc1[MN];
        }
        SXG_XC_PBE(ED, GDENS, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
        if (XC_P_switch == 0) {
          d_vxc0[MN] = Exc[0] + Exc[1];
          d_vxc1[MN] = Exc[0] + Exc[1];
        }
        else if (XC_P_switch == 1) {
          d_vxc0[MN] = DEXDD[0] + DECDD[0];
          d_vxc1[MN] = DEXDD[1] + DECDD[1];
        }
        else {
          d_vxc0[MN] = Exc[0] + Exc[1] - DEXDD[0] - DECDD[0];
          d_vxc1[MN] = Exc[0] + Exc[1] - DEXDD[1] - DECDD[1];
        }
        if (XC_P_switch != 0) {
          d_dexc[(size_t)0 * n + MN] = DEXDGD[0][0] + DECDGD[0][0];
          d_dexc[(size_t)1 * n + MN] = DEXDGD[1][0] + DECDGD[1][0];
          d_dexc[(size_t)2 * n + MN] = DEXDGD[2][0] + DECDGD[2][0];
          d_dexc[(size_t)3 * n + MN] = DEXDGD[0][1] + DECDGD[0][1];
          d_dexc[(size_t)4 * n + MN] = DEXDGD[1][1] + DECDGD[1][1];
          d_dexc[(size_t)5 * n + MN] = DEXDGD[2][1] + DECDGD[2][1];
        }
      }
    }
  }
  else {
#pragma acc parallel loop gang vector vector_length(128) deviceptr(d_den0, d_den1, d_pcc0, d_pcc1, d_dden, d_dexc, d_vxc0, d_vxc1)
    for (MN = eval_begin; MN < eval_end; MN++) {
      double ED[2], GDENS[3][2], Exc[2], DEXDD[2], DECDD[2], DEXDGD[3][2], DECDGD[3][2];
      int dd;

      ED[0] = d_den0[MN];
      ED[1] = d_den1[MN];
      if ((ED[0] + ED[1]) < den_min) {
        d_vxc0[MN] = 0.0;
        d_vxc1[MN] = 0.0;
        if (XC_P_switch != 0) for (dd = 0; dd < 6; dd++) d_dexc[(size_t)dd * n + MN] = 0.0;
      }
      else {
        GDENS[0][0] = d_dden[(size_t)0 * n + MN];
        GDENS[1][0] = d_dden[(size_t)1 * n + MN];
        GDENS[2][0] = d_dden[(size_t)2 * n + MN];
        GDENS[0][1] = d_dden[(size_t)3 * n + MN];
        GDENS[1][1] = d_dden[(size_t)4 * n + MN];
        GDENS[2][1] = d_dden[(size_t)5 * n + MN];
        if (pcc) {
          ED[0] += d_pcc0[MN];
          ED[1] += d_pcc1[MN];
        }
        SXG_XC_PBE_HYBRID(ED, GDENS, exx_alpha, exx_omega, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
        if (XC_P_switch == 0) {
          d_vxc0[MN] = Exc[0] + Exc[1];
          d_vxc1[MN] = Exc[0] + Exc[1];
        }
        else if (XC_P_switch == 1) {
          d_vxc0[MN] = DEXDD[0] + DECDD[0];
          d_vxc1[MN] = DEXDD[1] + DECDD[1];
        }
        else {
          d_vxc0[MN] = Exc[0] + Exc[1] - DEXDD[0] - DECDD[0];
          d_vxc1[MN] = Exc[0] + Exc[1] - DEXDD[1] - DECDD[1];
        }
        if (XC_P_switch != 0) {
          d_dexc[(size_t)0 * n + MN] = DEXDGD[0][0] + DECDGD[0][0];
          d_dexc[(size_t)1 * n + MN] = DEXDGD[1][0] + DECDGD[1][0];
          d_dexc[(size_t)2 * n + MN] = DEXDGD[2][0] + DECDGD[2][0];
          d_dexc[(size_t)3 * n + MN] = DEXDGD[0][1] + DECDGD[0][1];
          d_dexc[(size_t)4 * n + MN] = DEXDGD[1][1] + DECDGD[1][1];
          d_dexc[(size_t)5 * n + MN] = DEXDGD[2][1] + DECDGD[2][1];
        }
      }
    }
  }

  /* 3. the divergence of dEXC_dGD (second part of the GGA potential) */
  if (second) {
#pragma acc parallel loop gang vector vector_length(128) deviceptr(d_den0, d_den1, d_dden, d_dexc, d_vxc0, d_vxc1, d_inv)
#endif /* OPENMX_GPU_HIP */
    for (MN = begin; MN < end; MN++) {
      int ii, jj, kk, pp, dd;
      double s0, s1;

      if (den_min < (d_den0[MN] + d_den1[MN])) {
        ii = (MN + base) / (Ng2 * Ng3);
        jj = (MN + base - ii * Ng2 * Ng3) / Ng3;
        kk = MN + base - ii * Ng2 * Ng3 - jj * Ng3;
        if (ii <= 1 || (Ng1 - 2) <= ii || jj <= 1 || (Ng2 - 2) <= jj || kk <= 1 || (Ng3 - 2) <= kk) {
          d_vxc0[MN] = 0.0;
          d_vxc1[MN] = 0.0;
        }
        else {
          /* d/dx of up_x, dn_x (row 9), then d/dy of up_y, dn_y (row 3),
             then d/dz of up_z, dn_z (row 1), one running sum as on the host */
          s0 = 0.0; s1 = 0.0;
#if OPENMX_GPU_HIP
          for (dd = 0; dd < 3; dd++) {
            const int row = (dd == 0) ? 9 : (dd == 1) ? 3 : 1;
#else
#pragma acc loop seq
          for (dd = 0; dd < 3; dd++) {
            const int row = (dd == 0) ? 9 : (dd == 1) ? 3 : 1;
#pragma acc loop seq
#endif
            for (pp = 0; pp < 27; pp++) {
              const int a = pp / 9 - 1, b = (pp / 3) % 3 - 1, c = pp % 3 - 1;
              const int MN2 = (ii + a) * Ng2 * Ng3 + (jj + b) * Ng3 + (kk + c) - base;
              s0 += d_inv[row * 27 + pp] * d_dexc[(size_t)dd * n + MN2];
              s1 += d_inv[row * 27 + pp] * d_dexc[(size_t)(dd + 3) * n + MN2];
            }
          }
          if (XC_P_switch == 1) {
            d_vxc0[MN] -= s0;
            d_vxc1[MN] -= s1;
          }
          else {
            d_vxc0[MN] += s0;
            d_vxc1[MN] += s1;
          }
        }
      }
      else {
        for (dd = 0; dd < 6; dd++) d_dden[(size_t)dd * n + MN] = 0.0;
      }
    }
  }

  /* 4. non-collinear: rotate (Vxc0, Vxc1) by (theta, phi) into the 2x2 form */
  if (rotate) {
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(d_den2, d_den3, d_vxc0, d_vxc1, d_vxc2, d_vxc3)
#else
#pragma acc parallel loop gang vector vector_length(128) deviceptr(d_den2, d_den3, d_vxc0, d_vxc1, d_vxc2, d_vxc3)
#endif
    for (MN = begin; MN < end; MN++) {
      const double tmp0 = 0.5 * (d_vxc0[MN] + d_vxc1[MN]);
      const double tmp1 = 0.5 * (d_vxc0[MN] - d_vxc1[MN]);
      const double theta = d_den2[MN];
      const double phi = d_den3[MN];
      const double sit = sin(theta), cot = cos(theta), sip = sin(phi), cop = cos(phi);

      d_vxc3[MN] = -tmp1 * sit * sip;
      d_vxc2[MN] = tmp1 * sit * cop;
      d_vxc1[MN] = tmp0 - cot * tmp1;
      d_vxc0[MN] = tmp0 + cot * tmp1;
    }
  }

  return 1;
  }
  if (phase == OPENMX_GPU_WORKER_COMMIT) {
  const size_t nb=sizeof(double)*(size_t)(end-begin);
  const int output=base+begin-work->output_base;
  /* Match the host rotation's store order: callers may alias the output
     arrays, and in that case the diagonal Vxc0 must be written last. */
  if (rotate) {
#if OPENMX_GPU_HIP
    if (hipMemcpy(work->vxc[3] + output, d_vxc3 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
    if (hipMemcpy(work->vxc[2] + output, d_vxc2 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
    if (hipMemcpy(work->vxc[1] + output, d_vxc1 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
    if (hipMemcpy(work->vxc[0] + output, d_vxc0 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
  }
  else if (potential) {
    if (hipMemcpy(work->vxc[0] + output, d_vxc0 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
    if (hipMemcpy(work->vxc[1] + output, d_vxc1 + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
  }
  if (work->dden != NULL) {
    for (i = 0; i < 6; i++) if (hipMemcpy(work->dden[i / 3][i % 3] + output, d_dden + (size_t)i * n + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
  }
  if (work->dexc != NULL && XC_P_switch != 0) {
    for (i = 0; i < 6; i++) if (hipMemcpy(work->dexc[i / 3][i % 3] + output, d_dexc + (size_t)i * n + begin, nb,hipMemcpyDeviceToHost)!=hipSuccess) return 0;
#else
    acc_memcpy_from_device(work->vxc[3] + output, d_vxc3 + begin, nb);
    acc_memcpy_from_device(work->vxc[2] + output, d_vxc2 + begin, nb);
    acc_memcpy_from_device(work->vxc[1] + output, d_vxc1 + begin, nb);
    acc_memcpy_from_device(work->vxc[0] + output, d_vxc0 + begin, nb);
  }
  else {
    acc_memcpy_from_device(work->vxc[0] + output, d_vxc0 + begin, nb);
    acc_memcpy_from_device(work->vxc[1] + output, d_vxc1 + begin, nb);
  }
  if (work->dden != NULL) {
    for (i = 0; i < 6; i++) acc_memcpy_from_device(work->dden[i / 3][i % 3] + output, d_dden + (size_t)i * n + begin, nb);
  }
  if (work->dexc != NULL && XC_P_switch != 0) {
    for (i = 0; i < 6; i++) acc_memcpy_from_device(work->dexc[i / 3][i % 3] + output, d_dexc + (size_t)i * n + begin, nb);
#endif /* OPENMX_GPU_HIP */
  }
  return 1;
  }
  if (phase == OPENMX_GPU_WORKER_RELEASE && slab->arena != NULL) {
    if (OpenMXGpuFree(slab->arena)!=OPENMX_GPU_SUCCESS) return 0;
    slab->arena = NULL;
#if OPENMX_GPU_HIP
    if (hipDeviceSynchronize() == hipSuccess) openmx_target_clear_freelists();
#else
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
#endif
  }
  return 1;
}

static void SXG_layout(const SXG_Work *w,int worker,int count,SXG_Slab *slab)
{
  const size_t items=(size_t)(w->last-w->first);
  const int first=w->first+(int)openmx_gpu_worker_cut(items,worker,count);
  const int last=w->first+(int)openmx_gpu_worker_cut(items,worker+1,count);
  const int lo=first<2?0:first-2,hi=last+2<w->Ng1?last+2:w->Ng1;
  const int elo=first<1?0:first-1,ehi=last+1<w->Ng1?last+1:w->Ng1;
  const int plane=w->Ng2*w->Ng3;
  memset(slab,0,sizeof(*slab));
  slab->Ng1=w->Ng1; slab->Ng2=w->Ng2; slab->Ng3=w->Ng3;
  slab->base=lo*plane; slab->n=(hi-lo)*plane;
  slab->begin=(first-lo)*plane; slab->end=(last-lo)*plane;
  slab->eval_begin=(elo-lo)*plane; slab->eval_end=(ehi-lo)*plane;
}

static size_t SXG_cost(void *opaque,int worker,int count)
{
  SXG_Work *w=opaque; SXG_Slab slab;
  SXG_layout(w,worker,count,&slab);
#if OPENMX_GPU_HIP
  /* Density and gradient fields, optional potentials and core densities. */
  const int potentials=w->XC_P_switch==3 ? 0 : 2+4*w->rotate;
  return (size_t)slab.n*(size_t)(14+potentials+2*w->pcc)*sizeof(double)+
#else
  /* At most 13 independently aligned arena segments plus interpolation. */
  return (size_t)slab.n*(size_t)(16+4*w->rotate+2*w->pcc)*sizeof(double)+
#endif
         13*512+27*27*sizeof(double);
}

static int SXG_execute(SXG_Work *work)
{
  OpenMXGpuWorkers workers;
  SXG_Slab slabs[OPENMX_GPU_WORKERS_MAX]={{0}};
  OpenMXGpuWorkerRetry retry={SXG_cost,work,{0}};
  work->slabs=slabs;
  while (openmx_gpu_workers_capacity(&workers,(size_t)(work->last-work->first),1,openmx_gpu_worker_retry_cost,&retry)) {
    for (int i=0;i<workers.count;i++) SXG_layout(work,i,workers.count,slabs+i);
#if OPENMX_GPU_HIP
    if (openmx_gpu_workers_run(&workers,SXG_slab_worker,work,"XC-grid")) return 1;
#else
    if (openmx_gpu_workers_run_prepared(&workers,SXG_slab_worker,work,"XC-grid")) return 1;
#endif
    retry.rejected[workers.count]=1;
  }
  return 0;
}

/* MPI packets contain just this slab's two-plane input halo and immutable
   scalar geometry. No global rank-local grid pointers cross a process. */
typedef struct {
  int mode,pcc,rotate,dden,dexc,Ng1,Ng2,Ng3,first,last;
#if OPENMX_GPU_HIP
  double exx_alpha, exx_omega;
#else
  double exx_alpha,exx_omega;
#endif
  double inv[27*27];
} SXG_Packet;

static int SXG_pack(void *opaque,size_t first,size_t last,void **packet,size_t *bytes)
{
  SXG_Work *w=opaque;
  const size_t lo=first<2?0:first-2,hi=last+2<(size_t)w->Ng1?last+2:(size_t)w->Ng1;
  const size_t plane=(size_t)w->Ng2*w->Ng3,n=(hi-lo)*plane;
  const int fields=(w->rotate?4:2)+2*w->pcc;
  if (n>(SIZE_MAX-sizeof(SXG_Packet))/sizeof(double)/(size_t)fields) return 0;
  *bytes=sizeof(SXG_Packet)+n*(size_t)fields*sizeof(double);
  SXG_Packet *p=malloc(*bytes);
  if (!p) return 0;
  *packet=p;
  p->mode=w->XC_P_switch;p->pcc=w->pcc;p->rotate=w->rotate;
#if OPENMX_GPU_HIP
  p->exx_alpha=w->exx_alpha; p->exx_omega=w->exx_omega;
  p->dden=w->dden!=NULL;p->dexc=w->dexc!=NULL && w->XC_P_switch!=0;
  p->Ng1=w->Ng1;p->Ng2=w->Ng2;p->Ng3=w->Ng3;p->first=(int)first;p->last=(int)last;
#else
  p->dden=w->dden!=NULL;p->dexc=w->dexc!=NULL && w->XC_P_switch!=0;
  p->Ng1=w->Ng1;p->Ng2=w->Ng2;p->Ng3=w->Ng3;p->first=(int)first;p->last=(int)last;
  p->exx_alpha=w->exx_alpha;p->exx_omega=w->exx_omega;
#endif
  memcpy(p->inv,w->inv,sizeof(p->inv));
  double *data=(double*)(p+1);
  for (int i=0;i<(w->rotate?4:2);i++,data+=n) memcpy(data,w->den[i]+lo*plane,n*sizeof(double));
  if (w->pcc) for (int i=0;i<2;i++,data+=n) memcpy(data,w->pcc_den[i]+lo*plane,n*sizeof(double));
  return 1;
}

static int SXG_remote(void *context,const void *packet,size_t bytes,void **result,size_t *result_bytes)
{
    (void)context;
  if (bytes<sizeof(SXG_Packet)) return 0;
  const SXG_Packet *p=packet;
  if (p->Ng1<=0 || p->Ng2<=0 || p->Ng3<=0 || p->first<0 || p->last<=p->first || p->last>p->Ng1 ||
      (size_t)p->Ng1*p->Ng2>INT_MAX/(size_t)p->Ng3) return 0;
  const int lo=p->first<2?0:p->first-2,hi=p->last+2<p->Ng1?p->last+2:p->Ng1;
  const size_t plane=(size_t)p->Ng2*p->Ng3,n=(size_t)(hi-lo)*plane,owned=(p->last-p->first)*plane;
#if OPENMX_GPU_HIP
  const int inputs=(p->rotate?4:2)+2*p->pcc;
  const int potentials=p->mode==3 ? 0 : (p->rotate ? 4 : 2);
  const int outputs=potentials+6*p->dden+6*p->dexc;
#else
  const int inputs=(p->rotate?4:2)+2*p->pcc,outputs=(p->rotate?4:2)+6*p->dden+6*p->dexc;
#endif
  if (bytes!=sizeof(*p)+n*(size_t)inputs*sizeof(double)) return 0;
  *result_bytes=owned*(size_t)outputs*sizeof(double);
  double *out=malloc(*result_bytes);
  if (!out) return 0;
  *result=out;
  SXG_Work w={0};
  w.XC_P_switch=p->mode;w.pcc=p->pcc;w.rotate=p->rotate;w.inv=p->inv;
#if OPENMX_GPU_HIP
  w.exx_alpha=p->exx_alpha; w.exx_omega=p->exx_omega;
#else
  w.exx_alpha=p->exx_alpha;w.exx_omega=p->exx_omega;
#endif
  w.Ng1=p->Ng1;w.Ng2=p->Ng2;w.Ng3=p->Ng3;w.first=p->first;w.last=p->last;
  w.input_base=lo*(int)plane;w.output_base=p->first*(int)plane;
  const double *in=(const double*)(p+1);
  for (int i=0;i<(p->rotate?4:2);i++,in+=n) w.den[i]=(double*)in;
  if (p->pcc) for (int i=0;i<2;i++,in+=n) w.pcc_den[i]=(double*)in;
#if OPENMX_GPU_HIP
  for (int i=0;i<potentials;i++,out+=owned) w.vxc[i]=out;
#else
  for (int i=0;i<(p->rotate?4:2);i++,out+=owned) w.vxc[i]=out;
#endif
  double *dd[6],*dx[6],**ddp[2]={dd,dd+3},**dxp[2]={dx,dx+3};
  if (p->dden) {
    for (int i=0;i<6;i++,out+=owned) dd[i]=out;
    w.dden=ddp;
  }
  if (p->dexc) {
    for (int i=0;i<6;i++,out+=owned) dx[i]=out;
    w.dexc=dxp;
  }
  return SXG_execute(&w);
}

static void SXG_commit(void *opaque,size_t first,size_t last,const void *result,size_t bytes)
{
  SXG_Work *w=opaque;
  const size_t plane=(size_t)w->Ng2*w->Ng3,base=first*plane,n=(last-first)*plane;
#if OPENMX_GPU_HIP
  const int nv=w->XC_P_switch==3 ? 0 : (w->rotate ? 4 : 2);
#else
  const int nv=w->rotate?4:2;
#endif
  const double *r=result;
  (void)bytes;
  /* Match the device/host store order when Vxc outputs alias. */
  if (w->rotate) for (int i=3;i>=0;i--) memcpy(w->vxc[i]+base,r+(size_t)i*n,n*sizeof(double));
#if OPENMX_GPU_HIP
  else for (int i=0;i<nv;i++) memcpy(w->vxc[i]+base,r+(size_t)i*n,n*sizeof(double));
#else
  else for (int i=0;i<2;i++) memcpy(w->vxc[i]+base,r+(size_t)i*n,n*sizeof(double));
#endif
  r+=(size_t)nv*n;
  if (w->dden) for (int i=0;i<6;i++,r+=n) memcpy(w->dden[i/3][i%3]+base,r,n*sizeof(double));
  if (w->dexc && w->XC_P_switch!=0)
    for (int i=0;i<6;i++,r+=n) memcpy(w->dexc[i/3][i%3]+base,r,n*sizeof(double));
}

static int Set_XC_Grid_GPU(int XC_P_switch, double exx_alpha, double exx_omega,
                           double *Den0, double *Den1, double *Den2, double *Den3,
                           double *Vxc0, double *Vxc1, double *Vxc2, double *Vxc3,
                           double ***dDen_Grid, double ***dEXC_dGD)
{
  const int n = My_NumGridD;
  const int Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
  const int Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
  const int Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;
  const int pcc = (PCC_switch == 1);
  const int rotate = (SpinP_switch == 3 && (XC_P_switch == 1 || XC_P_switch == 2));
  double mat_storage[30][30], inv_storage[30][30];
  double *Mat[30], *InvMat[30], inv[27 * 27];
  SXG_Work work={0};
  int i, i1, j1, k1, i2, j2, k2, p, q;
  double x, y, z, x1, y1, z1;

#if OPENMX_GPU_HIP
  if (XC_P_switch<0 || XC_P_switch>3) return 0;
  if (dc_Type == 3 || dc_Type == 4) return 0;

  const int enabled=scf_eigen_lib_flag==GPUSOLVER && openmx_env_flag_at(OPENMX_ENV_GPU, 1) && openmx_env_flag_at(OPENMX_ENV_XC_GRID_GPU, 1);
  int native_done=enabled && !(openmx_gpu_capacity_test_recovery() || openmx_gpu_workers_requested()) &&
    Set_XC_Grid_GPU_Native(XC_P_switch,exx_alpha,exx_omega,Den0,Den1,Den2,Den3,
                           Vxc0,Vxc1,Vxc2,Vxc3,dDen_Grid,dEXC_dGD);
  int pending=enabled && n>0 && !native_done,any_pending;
  MPI_Allreduce(&pending,&any_pending,1,MPI_INT,MPI_MAX,mpi_comm_level1);
  if (!any_pending) return native_done || (enabled && n<=0);
#else
  if (!(XC_P_switch == 0 || XC_P_switch == 1 || XC_P_switch == 2)) return 0;
  if (dc_Type == 3 || dc_Type == 4) return 0;
  const int enabled=SXG_gpu_enabled();
#endif
  /* the 27-point interpolation matrix of the host path */
  /* Fixed-size host scratch avoids 62 unchecked allocations per call. */
  for (i = 0; i < 30; i++) {
    Mat[i] = mat_storage[i];
    InvMat[i] = inv_storage[i];
  }
  p = 0;
  for (i1 = -1; i1 <= 1; i1++) {
    for (j1 = -1; j1 <= 1; j1++) {
      for (k1 = -1; k1 <= 1; k1++) {
        x = (double)i1 * gtv[1][1] + (double)j1 * gtv[2][1] + (double)k1 * gtv[3][1];
        y = (double)i1 * gtv[1][2] + (double)j1 * gtv[2][2] + (double)k1 * gtv[3][2];
        z = (double)i1 * gtv[1][3] + (double)j1 * gtv[2][3] + (double)k1 * gtv[3][3];
        q = 0;
        for (i2 = 0; i2 <= 2; i2++) {
          x1 = pow(x, (double)i2);
          for (j2 = 0; j2 <= 2; j2++) {
            y1 = pow(y, (double)j2);
            for (k2 = 0; k2 <= 2; k2++) {
              z1 = pow(z, (double)k2);
              Mat[p][q] = x1 * y1 * z1;
              q++;
            }
          }
        }
        p++;
      }
    }
  }
  Inverse(26, Mat, InvMat);
  for (p = 0; p < 27; p++)
    for (q = 0; q < 27; q++) inv[p * 27 + q] = InvMat[p][q];

  work.XC_P_switch=XC_P_switch; work.pcc=pcc; work.rotate=rotate;
  work.exx_alpha=exx_alpha; work.exx_omega=exx_omega;
  work.den[0]=Den0; work.den[1]=Den1; work.den[2]=Den2; work.den[3]=Den3;
  work.vxc[0]=Vxc0; work.vxc[1]=Vxc1; work.vxc[2]=Vxc2; work.vxc[3]=Vxc3;
  work.pcc_den[0]=PCCDensity_Grid_D[0]; work.pcc_den[1]=PCCDensity_Grid_D[1];
  work.dden=dDen_Grid; work.dexc=dEXC_dGD; work.inv=inv;
  work.Ng1=Ng1;work.Ng2=Ng2;work.Ng3=Ng3;work.first=0;work.last=Ng1;
  const int borrow=enabled && openmx_gpu_workers_capacity_enabled();
  const int usable=enabled && (gpu_rank_device_usable() || borrow);
#if OPENMX_GPU_HIP
  int done=native_done || n<=0 ? 1 : usable && SXG_execute(&work);
#else
  int done=n<=0 ? 1 : usable && SXG_execute(&work);
#endif
  static const OpenMXGpuCollectiveOps ops={SXG_pack,SXG_remote,SXG_commit};
  /* Every rank participates, including disabled/empty/completed ranks. */
  return openmx_gpu_collective_retry(mpi_comm_level1,&ops,&work,n>0?(size_t)Ng1:0,
                                    done?1:borrow?0:-1,borrow && usable,"XC-grid");
}

/* input argument "SCF_iter" was added by S.Ryee for LDA+U.
 * This was added so that spin-density XC energy is ignored
 * for SCF_iter>=2 when cFLL or cAMF LDA+U scheme is used. */
void Set_XC_Grid(int SCF_iter, int XC_P_switch, int XC_switch,
                 double exx_alpha, double exx_omega,
                 double *Den0, double *Den1,
                 double *Den2, double *Den3,
                 double *Vxc0, double *Vxc1,
                 double *Vxc2, double *Vxc3,
                 double ***dEXC_dGD,
                 double ***dDen_Grid)
{
#if OPENMX_GPU_HIP
  /***********************************************************************************************
   XC_P_switch:
      0  \epsilon_XC (XC energy density)
      1  \mu_XC      (XC potential)
      2  \epsilon_XC - \mu_XC
      3  dfxc/d|\nabra n| *|d|\nabra n|/d\nabra n and nabla n

   Switch 3 is implemetend by yshiihara to calculate the
   terms for GGA stress. In this case, the input and output parameters are:

   INPUT     Den0 : density of up spin     n_up
   INPUT     Den1 : density of down spin   n_down
   INPUT     Den2 : theta
   INPUT     Den3 : phi
   OUTPUT    Vxc0 : NULL
   OUTPUT    Vxc1 : NULL
   OUTPUT    Vxc2 : NULL
   OUTPUT    Vxc3 : NULL
   OUTPUT    Axc[2(spin)][3(x,y,z)][My_NumGridD] : dfxc/d|\nabra n| *|d|\nabra n|/d\nabra n
   OUTPUT    dDen_Grid[2(spin)][3(x,y,z)][My_NumGridD] : dn/dx, dn/dy, dn/dz
  ***********************************************************************************************/
#else
  /***********************************************************************************************
   exx_alpha, exx_omega:
      semilocal part of a hybrid functional for XC_switch 4: exx_alpha
      times the short-range omega-PBE exchange with the screening parameter
      exx_omega (1/bohr) is removed from the PBE exchange (HSE06), or
      exx_alpha times the whole PBE exchange when exx_omega is 0 (PBE0).
      exx_alpha = 0 is GGA-PBE.  The device path evaluates all three with
      the kernels that the library's functions call on the host.

   XC_P_switch:
      0  \epsilon_XC (XC energy density)
      1  \mu_XC      (XC potential)
      2  \epsilon_XC - \mu_XC
      3  dfxc/d|\nabra n| *|d|\nabra n|/d\nabra n and nabla n

   Switch 3 is implemetend by yshiihara to calculate the
   terms for GGA stress. In this case, the input and output parameters are:

   INPUT     Den0 : density of up spin     n_up
   INPUT     Den1 : density of down spin   n_down
   INPUT     Den2 : theta
   INPUT     Den3 : phi
   OUTPUT    Vxc0 : NULL
   OUTPUT    Vxc1 : NULL
   OUTPUT    Vxc2 : NULL
   OUTPUT    Vxc3 : NULL
   OUTPUT    Axc[2(spin)][3(x,y,z)][My_NumGridD] : dfxc/d|\nabra n| *|d|\nabra n|/d\nabra n
   OUTPUT    dDen_Grid[2(spin)][3(x,y,z)][My_NumGridD] : dn/dx, dn/dy, dn/dz
  ***********************************************************************************************/
#endif /* OPENMX_GPU_HIP */

  static int firsttime=1;
  int MN,MN1,MN2,i,j,k,ri,ri1,ri2;
  int i1,i2,j1,j2,k1,k2,n,nmax,po;
  int Ng1,Ng2,Ng3;
  int dDen_Grid_NULL_flag;
  int dEXC_dGD_NULL_flag;
  double den_min=1.0e-14;
  double Ec_unif[1],Vc_unif[2],Exc[2],Vxc[2];
  double Ex[2],Ec[2];
  double Ex_unif[1],Vx_unif[2],tot_den;
  /* LDA+U cFLL (dc_Type 3 or 4 after the first SCF step): the functionals
     see the spin-averaged density, as the local exchange branches below do */
  const int symmetrize_spins = (dc_Type==3 || dc_Type==4) && SCF_iter>1;
  double ED[2],GDENS[3][2];
  double DEXDD[2],DECDD[2];
  double DEXDGD[3][2],DECDGD[3][2];
  double up_x_a,up_x_b,up_x_c;
  double up_y_a,up_y_b,up_y_c;
  double up_z_a,up_z_b,up_z_c;
  double dn_x_a,dn_x_b,dn_x_c;
  double dn_y_a,dn_y_b,dn_y_c;
  double dn_z_a,dn_z_b,dn_z_c;
  double up_a,up_b,up_c;
  double dn_a,dn_b,dn_c;

  double tmp0,tmp1;
  double cot,sit,sip,cop,phi,theta;
  double detA,igtv[4][4];
#if OPENMX_GPU_HIP
  double **InvMat,**Mat;
  double x,y,z,x1,y1,z1,sum0,sum1;
  int p,q,dDen_Grid_calc_method;
#else
  double **InvMat,**Mat,fden0[30],fden1[30];
  double up_x[30],up_y[30],up_z[30];
  double dn_x[30],dn_y[30],dn_z[30];
  double x,y,z,x1,y1,z1,sum0,sum1;
  int p,q,inv_calc_flag,dDen_Grid_calc_method;
#endif
  int numprocs,myid;

  /* for OpenMP */
  int OMPID,Nthrds;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

#if OPENMX_GPU_HIP
  if (XC_switch==4 && Set_XC_Grid_GPU(XC_P_switch, exx_alpha, exx_omega, Den0, Den1, Den2, Den3, Vxc0, Vxc1, Vxc2, Vxc3,
                                      dDen_Grid, dEXC_dGD)) return;

  /****************************************************
                 allocation of arrays
  ****************************************************/
#else
  /****************************************************
                 allocation of arrays
  ****************************************************/

  if (XC_switch==4 && Set_XC_Grid_GPU(XC_P_switch, exx_alpha, exx_omega, Den0, Den1, Den2, Den3, Vxc0, Vxc1, Vxc2, Vxc3, dDen_Grid, dEXC_dGD)) return;
#endif

  dDen_Grid_NULL_flag = 0;

  if ( XC_switch==4 ){

    Mat = (double**)malloc(sizeof(double*)*30);
    for (i=0; i<30; i++){
      Mat[i] = (double*)malloc(sizeof(double)*30);
    }

    InvMat = (double**)malloc(sizeof(double*)*30);
    for (i=0; i<30; i++){
      InvMat[i] = (double*)malloc(sizeof(double)*30);
    }
#if OPENMX_GPU_HIP
    /* The 27-point interpolation matrix depends only on the grid cell, not
       on MN.  Build it once per Set_XC_Grid call before the grid loops so the
       loops themselves can be safely distributed across OpenMP threads. */
    p = 0;
    for (i1=-1; i1<=1; i1++){
      for (j1=-1; j1<=1; j1++){
        for (k1=-1; k1<=1; k1++){
          x = (double)i1*gtv[1][1] + (double)j1*gtv[2][1] + (double)k1*gtv[3][1];
          y = (double)i1*gtv[1][2] + (double)j1*gtv[2][2] + (double)k1*gtv[3][2];
          z = (double)i1*gtv[1][3] + (double)j1*gtv[2][3] + (double)k1*gtv[3][3];

          q = 0;
          for (i2=0; i2<=2; i2++){
            x1 = pow(x,(double)i2);
            for (j2=0; j2<=2; j2++){
              y1 = pow(y,(double)j2);
              for (k2=0; k2<=2; k2++){
                z1 = pow(z,(double)k2);
                Mat[p][q] = x1*y1*z1;
                q++;
              }
            }
          }
          p++;
        }
      }
    }
    Inverse(26,Mat,InvMat);
#endif /* OPENMX_GPU_HIP */
  }

  if ( XC_switch==4 && dDen_Grid==NULL){

    dDen_Grid_NULL_flag = 1;

    dDen_Grid = (double***)malloc(sizeof(double**)*2);
    for (k=0; k<=1; k++){
      dDen_Grid[k] = (double**)malloc(sizeof(double*)*3);
      for (i=0; i<3; i++){
        dDen_Grid[k][i] = (double*)malloc(sizeof(double)*My_NumGridD);
        for (j=0; j<My_NumGridD; j++) dDen_Grid[k][i][j] = 0.0;
      }
    }
  }

  dEXC_dGD_NULL_flag = 0;

  if ( XC_switch==4 && dEXC_dGD==NULL){

    dEXC_dGD_NULL_flag = 1;

    dEXC_dGD = (double***)malloc(sizeof(double**)*2);
    for (k=0; k<=1; k++){
      dEXC_dGD[k] = (double**)malloc(sizeof(double*)*3);
      for (i=0; i<3; i++){
	dEXC_dGD[k][i] = (double*)malloc(sizeof(double)*My_NumGridD);
	for (j=0; j<My_NumGridD; j++) dEXC_dGD[k][i][j] = 0.0;
      }
    }
  }

  /****************************************************
     calculate dDen_Grid
  ****************************************************/

  dDen_Grid_calc_method = 2;

  if (XC_switch==4){

    if (dDen_Grid_calc_method==1){

      detA =
          gtv[1][1]*gtv[2][2]*gtv[3][3]
	+ gtv[1][2]*gtv[2][3]*gtv[3][1]
	+ gtv[1][3]*gtv[2][1]*gtv[3][2]
	- gtv[1][3]*gtv[2][2]*gtv[3][1]
	- gtv[1][2]*gtv[2][1]*gtv[3][3]
	- gtv[1][1]*gtv[2][3]*gtv[3][2];

      igtv[1][1] =  (gtv[2][2]*gtv[3][3] - gtv[2][3]*gtv[3][2])/detA;
      igtv[2][1] = -(gtv[2][1]*gtv[3][3] - gtv[2][3]*gtv[3][1])/detA;
      igtv[3][1] =  (gtv[2][1]*gtv[3][2] - gtv[2][2]*gtv[3][1])/detA;

      igtv[1][2] = -(gtv[1][2]*gtv[3][3] - gtv[1][3]*gtv[3][2])/detA;
      igtv[2][2] =  (gtv[1][1]*gtv[3][3] - gtv[1][3]*gtv[3][1])/detA;
      igtv[3][2] = -(gtv[1][1]*gtv[3][2] - gtv[1][2]*gtv[3][1])/detA;

      igtv[1][3] =  (gtv[1][2]*gtv[2][3] - gtv[1][3]*gtv[2][2])/detA;
      igtv[2][3] = -(gtv[1][1]*gtv[2][3] - gtv[1][3]*gtv[2][1])/detA;
      igtv[3][3] =  (gtv[1][1]*gtv[2][2] - gtv[1][2]*gtv[2][1])/detA;

#pragma omp parallel shared(My_NumGridD,Min_Grid_Index_D,Max_Grid_Index_D,igtv,dDen_Grid,PCCDensity_Grid_D,PCC_switch,Den0,Den1,Den2,Den3,den_min) private(OMPID,Nthrds,nmax,n,i,j,k,ri,ri1,ri2,i1,i2,j1,j2,k1,k2,MN,MN1,MN2,up_a,dn_a,up_b,dn_b,up_c,dn_c,Ng1,Ng2,Ng3)
      {

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

	Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
	Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
	Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;

	for (MN=OMPID; MN<My_NumGridD; MN+=Nthrds){

	  i = MN/(Ng2*Ng3);
	  j = (MN-i*Ng2*Ng3)/Ng3;
	  k = MN - i*Ng2*Ng3 - j*Ng3;

	  if ( i==0 || i==(Ng1-1) || j==0 || j==(Ng2-1) || k==0 || k==(Ng3-1) ){

	    dDen_Grid[0][0][MN] = 0.0;
	    dDen_Grid[0][1][MN] = 0.0;
	    dDen_Grid[0][2][MN] = 0.0;
	    dDen_Grid[1][0][MN] = 0.0;
	    dDen_Grid[1][1][MN] = 0.0;
	    dDen_Grid[1][2][MN] = 0.0;
	  }

	  else {

	    /* set i1, i2, j1, j2, k1, and k2 */

	    i1 = i - 1;
	    i2 = i + 1;

	    j1 = j - 1;
	    j2 = j + 1;

	    k1 = k - 1;
	    k2 = k + 1;

	    /* set dDen_Grid */

	    if ( den_min<(Den0[MN]+Den1[MN]) ){

	      /* a-axis */

	      MN1 = i1*Ng2*Ng3 + j*Ng3 + k;
	      MN2 = i2*Ng2*Ng3 + j*Ng3 + k;

	      if (PCC_switch==0) {
		up_a = Den0[MN2] - Den0[MN1];
		dn_a = Den1[MN2] - Den1[MN1];
	      }
	      else if (PCC_switch==1) {
		up_a = Den0[MN2] + PCCDensity_Grid_D[0][MN2]
		     - Den0[MN1] - PCCDensity_Grid_D[0][MN1];
		dn_a = Den1[MN2] + PCCDensity_Grid_D[1][MN2]
		     - Den1[MN1] - PCCDensity_Grid_D[1][MN1];
	      }

	      /* b-axis */

	      MN1 = i*Ng2*Ng3 + j1*Ng3 + k;
	      MN2 = i*Ng2*Ng3 + j2*Ng3 + k;

	      if (PCC_switch==0) {
		up_b = Den0[MN2] - Den0[MN1];
		dn_b = Den1[MN2] - Den1[MN1];
	      }
	      else if (PCC_switch==1) {
		up_b = Den0[MN2] + PCCDensity_Grid_D[0][MN2]
		     - Den0[MN1] - PCCDensity_Grid_D[0][MN1];
		dn_b = Den1[MN2] + PCCDensity_Grid_D[1][MN2]
		     - Den1[MN1] - PCCDensity_Grid_D[1][MN1];
	      }

	      /* c-axis */

	      MN1 = i*Ng2*Ng3 + j*Ng3 + k1;
	      MN2 = i*Ng2*Ng3 + j*Ng3 + k2;

	      if (PCC_switch==0) {
		up_c = Den0[MN2] - Den0[MN1];
		dn_c = Den1[MN2] - Den1[MN1];
	      }
	      else if (PCC_switch==1) {
		up_c = Den0[MN2] + PCCDensity_Grid_D[0][MN2]
		     - Den0[MN1] - PCCDensity_Grid_D[0][MN1];
		dn_c = Den1[MN2] + PCCDensity_Grid_D[1][MN2]
		     - Den1[MN1] - PCCDensity_Grid_D[1][MN1];
	      }

	      /* up */

	      dDen_Grid[0][0][MN] = 0.5*(igtv[1][1]*up_a + igtv[1][2]*up_b + igtv[1][3]*up_c);
	      dDen_Grid[0][1][MN] = 0.5*(igtv[2][1]*up_a + igtv[2][2]*up_b + igtv[2][3]*up_c);
	      dDen_Grid[0][2][MN] = 0.5*(igtv[3][1]*up_a + igtv[3][2]*up_b + igtv[3][3]*up_c);

	      /* down */

	      dDen_Grid[1][0][MN] = 0.5*(igtv[1][1]*dn_a + igtv[1][2]*dn_b + igtv[1][3]*dn_c);
	      dDen_Grid[1][1][MN] = 0.5*(igtv[2][1]*dn_a + igtv[2][2]*dn_b + igtv[2][3]*dn_c);
	      dDen_Grid[1][2][MN] = 0.5*(igtv[3][1]*dn_a + igtv[3][2]*dn_b + igtv[3][3]*dn_c);
	    }

	    else{
	      dDen_Grid[0][0][MN] = 0.0;
	      dDen_Grid[0][1][MN] = 0.0;
	      dDen_Grid[0][2][MN] = 0.0;
	      dDen_Grid[1][0][MN] = 0.0;
	      dDen_Grid[1][1][MN] = 0.0;
	      dDen_Grid[1][2][MN] = 0.0;
	    }

	  } /* else */

	} /* MN */

#pragma omp flush(dDen_Grid)

      } /* #pragma omp parallel */

    } // end of if (dDen_Grid_calc_method==1)

    else if (dDen_Grid_calc_method==2){

      /* calculation of dDen_Grid using an interpolation with 27 points */

      Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
      Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
      Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;

#if OPENMX_GPU_HIP
      /* Each grid point writes a disjoint output element.  The old loop was
         serial only because its 27-point scratch arrays and lazy inverse were
         shared.  Keep the q accumulation order unchanged, but give every
         OpenMP thread private scratch storage. */
#pragma omp parallel
      {
        double fden0_local[27], fden1_local[27];

#pragma omp for schedule(static)
        for (int MN_local=0; MN_local<My_NumGridD; MN_local++){
          if (den_min < (Den0[MN_local] + Den1[MN_local])){
            int i_local = MN_local/(Ng2*Ng3);
            int j_local = (MN_local-i_local*Ng2*Ng3)/Ng3;
            int k_local = MN_local-i_local*Ng2*Ng3-j_local*Ng3;

            if (i_local==0 || i_local==(Ng1-1) ||
                j_local==0 || j_local==(Ng2-1) ||
                k_local==0 || k_local==(Ng3-1)){
              dDen_Grid[0][0][MN_local] = 0.0;
              dDen_Grid[0][1][MN_local] = 0.0;
              dDen_Grid[0][2][MN_local] = 0.0;
              dDen_Grid[1][0][MN_local] = 0.0;
              dDen_Grid[1][1][MN_local] = 0.0;
              dDen_Grid[1][2][MN_local] = 0.0;
            }
            else {
              int p_local = 0;
              for (int di=-1; di<=1; di++){
                for (int dj=-1; dj<=1; dj++){
                  for (int dk=-1; dk<=1; dk++){
                    int ni = i_local + di;
                    int nj = j_local + dj;
                    int nk = k_local + dk;
                    int MN2_local = ni*Ng2*Ng3 + nj*Ng3 + nk;

                    if (PCC_switch==0){
                      fden0_local[p_local] = Den0[MN2_local];
                      fden1_local[p_local] = Den1[MN2_local];
                    }
                    else if (PCC_switch==1) {
                      fden0_local[p_local] = Den0[MN2_local] + PCCDensity_Grid_D[0][MN2_local];
                      fden1_local[p_local] = Den1[MN2_local] + PCCDensity_Grid_D[1][MN2_local];
                    }
                    p_local++;
                  }
                }
              }

              for (int axis=0; axis<3; axis++){
                const int row = (axis==0 ? 9 : (axis==1 ? 3 : 1));
                double sum0_local = 0.0;
                double sum1_local = 0.0;
                for (int q_local=0; q_local<27; q_local++){
                  sum0_local += InvMat[row][q_local]*fden0_local[q_local];
                  sum1_local += InvMat[row][q_local]*fden1_local[q_local];
                }
                dDen_Grid[0][axis][MN_local] = sum0_local;
                dDen_Grid[1][axis][MN_local] = sum1_local;
              }
            }
          }
          else {
            dDen_Grid[0][0][MN_local] = 0.0;
            dDen_Grid[0][1][MN_local] = 0.0;
            dDen_Grid[0][2][MN_local] = 0.0;
            dDen_Grid[1][0][MN_local] = 0.0;
            dDen_Grid[1][1][MN_local] = 0.0;
            dDen_Grid[1][2][MN_local] = 0.0;
          }
        }
      }
#else
      inv_calc_flag = 0;

      for (MN=0; MN<My_NumGridD; MN++){

	if ( den_min<(Den0[MN]+Den1[MN]) ){

	  i = MN/(Ng2*Ng3);
	  j = (MN-i*Ng2*Ng3)/Ng3;
	  k = MN - i*Ng2*Ng3 - j*Ng3;

	  if ( i==0 || i==(Ng1-1) || j==0 || j==(Ng2-1) || k==0 || k==(Ng3-1) ){

	    dDen_Grid[0][0][MN] = 0.0;
	    dDen_Grid[0][1][MN] = 0.0;
	    dDen_Grid[0][2][MN] = 0.0;
	    dDen_Grid[1][0][MN] = 0.0;
	    dDen_Grid[1][1][MN] = 0.0;
	    dDen_Grid[1][2][MN] = 0.0;
	  }

	  else {

	    if (inv_calc_flag==0){

	      p = 0;
	      for ( i1=-1; i1<=1; i1++ ){
		for ( j1=-1; j1<=1; j1++ ){
		  for ( k1=-1; k1<=1; k1++ ){

		    x = (double)i1*gtv[1][1] + (double)j1*gtv[2][1] + (double)k1*gtv[3][1];
		    y = (double)i1*gtv[1][2] + (double)j1*gtv[2][2] + (double)k1*gtv[3][2];
		    z = (double)i1*gtv[1][3] + (double)j1*gtv[2][3] + (double)k1*gtv[3][3];

		    q = 0;
		    for ( i2=0; i2<=2; i2++ ){
		      x1 = pow(x,(double)i2);
		      for ( j2=0; j2<=2; j2++ ){
			y1 = pow(y,(double)j2);
			for ( k2=0; k2<=2; k2++ ){
			  z1 = pow(z,(double)k2);

			  Mat[p][q] = x1*y1*z1;
			  q++;

			} // k2
		      } // j2
		    } // i2

		    p++;

		  } // k1
		} // j1
	      } // i1

	      Inverse( 26, Mat, InvMat );
	      inv_calc_flag = 1;

	    } // end of if (inv_calc_flag==0)

	    p = 0;
	    for ( i1=-1; i1<=1; i1++ ){
	      for ( j1=-1; j1<=1; j1++ ){
		for ( k1=-1; k1<=1; k1++ ){

		  i2 = i + i1;
		  j2 = j + j1;
		  k2 = k + k1;

		  MN2 = i2*Ng2*Ng3 + j2*Ng3 + k2;

		  if (PCC_switch==0) {
		    fden0[p] = Den0[MN2];
		    fden1[p] = Den1[MN2];
		  }
		  else if (PCC_switch==1) {
		    fden0[p] = Den0[MN2] + PCCDensity_Grid_D[0][MN2];
		    fden1[p] = Den1[MN2] + PCCDensity_Grid_D[1][MN2];
		  }

		  p++;

		} // k1
	      } // j1
	    } // i1

	    /* derivative w.r.t. x */

	    p = 9;
	    sum0 = 0.0; sum1 = 0.0;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*fden0[q];
	      sum1 += InvMat[p][q]*fden1[q];
	    }

	    dDen_Grid[0][0][MN] = sum0;
	    dDen_Grid[1][0][MN] = sum1;

	    /* derivative w.r.t. y */

	    p = 3;
	    sum0 = 0.0; sum1 = 0.0;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*fden0[q];
	      sum1 += InvMat[p][q]*fden1[q];
	    }

	    dDen_Grid[0][1][MN] = sum0;
	    dDen_Grid[1][1][MN] = sum1;

	    /* derivative w.r.t. z */

	    p = 1;
	    sum0 = 0.0; sum1 = 0.0;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*fden0[q];
	      sum1 += InvMat[p][q]*fden1[q];
	    }

	    dDen_Grid[0][2][MN] = sum0;
	    dDen_Grid[1][2][MN] = sum1;

	  } // else

	} // if ( den_min<(Den0[MN]+Den1[MN]) )

	else {

	  dDen_Grid[0][0][MN] = 0.0;
	  dDen_Grid[0][1][MN] = 0.0;
	  dDen_Grid[0][2][MN] = 0.0;
	  dDen_Grid[1][0][MN] = 0.0;
	  dDen_Grid[1][1][MN] = 0.0;
	  dDen_Grid[1][2][MN] = 0.0;
	} // else

      } // MN
#endif /* OPENMX_GPU_HIP */
    } // end of else if (dDen_Grid_calc_method==2)

  } /* if (XC_switch==4) */

  /****************************************************
   loop MN
  ****************************************************/

#pragma omp parallel shared(dDen_Grid,dEXC_dGD,den_min,Vxc0,Vxc1,Vxc2,Vxc3,My_NumGridD,XC_P_switch,XC_switch,exx_alpha,exx_omega,Den0,Den1,Den2,Den3,PCC_switch,PCCDensity_Grid_D) private(OMPID,Nthrds,MN,tot_den,tmp0,tmp1,ED,Exc,Ec_unif,Vc_unif,Vxc,Ex_unif,Vx_unif,GDENS,DEXDD,DECDD,DEXDGD,DECDGD)
  {

    OMPID = omp_get_thread_num();
    Nthrds = omp_get_num_threads();

    for (MN=OMPID; MN<My_NumGridD; MN+=Nthrds){

      switch (XC_switch){

	/******************************************************************
         LDA (Ceperly-Alder)

         constructed by Ceperly and Alder,
         ref.
         D. M. Ceperley, Phys. Rev. B18, 3126 (1978)
         D. M. Ceperley and B. J. Alder, Phys. Rev. Lett., 45, 566 (1980)

         and parametrized by Perdew and Zunger.
         ref.
         J. Perdew and A. Zunger, Phys. Rev. B23, 5048 (1981)
	******************************************************************/

      case 1:

	tot_den = Den0[MN] + Den1[MN];

	/* partial core correction */
	if (PCC_switch==1) {
	  tot_den += PCCDensity_Grid_D[0][MN] + PCCDensity_Grid_D[1][MN];
	}

	tmp0 = openmx_xc_ceperley_alder(tot_den,XC_P_switch);

	Vxc0[MN] = tmp0;
	Vxc1[MN] = tmp0;

	break;

	/******************************************************************
         LSDA-CA (Ceperly-Alder)

         constructed by Ceperly and Alder,
         ref.
         D. M. Ceperley, Phys. Rev. B18, 3126 (1978)
         D. M. Ceperley and B. J. Alder, Phys. Rev. Lett., 45, 566 (1980)

         and parametrized by Perdew and Zunger.
         ref.
         J. Perdew and A. Zunger, Phys. Rev. B23, 5048 (1981)
	******************************************************************/

      case 2:

	ED[0] = Den0[MN];
	ED[1] = Den1[MN];

	/* partial core correction */
	if (PCC_switch==1) {
	  ED[0] += PCCDensity_Grid_D[0][MN];
	  ED[1] += PCCDensity_Grid_D[1][MN];
	}

	openmx_xc_ca_lsda(ED[0], ED[1], XC_P_switch, symmetrize_spins, Exc, Ex, Ec);

	Vxc0[MN] = Exc[0];
	Vxc1[MN] = Exc[1];

	break;

	/******************************************************************
         LSDA-PW (PW92)

         ref.
         J.P.Perdew and Yue Wang, Phys. Rev. B45, 13244 (1992)
	******************************************************************/

      case 3:

	ED[0] = Den0[MN];
	ED[1] = Den1[MN];

	/* partial core correction */
	if (PCC_switch==1) {
	  ED[0] += PCCDensity_Grid_D[0][MN];
	  ED[1] += PCCDensity_Grid_D[1][MN];
	}

	if ((ED[0]+ED[1])<den_min){
	  Vxc0[MN] = 0.0;
	  Vxc1[MN] = 0.0;
	}
	else{

	  if (XC_P_switch==0){

	    openmx_xc_pw92_correlation(ED,symmetrize_spins,Ec_unif,Vc_unif);

	    Vxc[0] = Vc_unif[0];
	    Vxc[1] = Vc_unif[1];
	    Exc[0] = Ec_unif[0];

            if((dc_Type==3 || dc_Type==4) && SCF_iter>1){  /* for LDA+U with cFLL by S.Ryee */
              openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc[0] = Vxc[0] + Vx_unif[0];
	      Exc[1] = 2.0*((ED[0]+ED[1])/2.0)*Ex_unif[0];

	      openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc[1] += Vx_unif[0];
	      Exc[1] += 2.0*((ED[0]+ED[1])/2.0)*Ex_unif[0];
            }
            else{
              openmx_xc_lda_exchange(2.0*ED[0],Ex_unif,Vx_unif);
	      Vxc[0] = Vxc[0] + Vx_unif[0];
	      Exc[1] = 2.0*ED[0]*Ex_unif[0];

	      openmx_xc_lda_exchange(2.0*ED[1],Ex_unif,Vx_unif);
	      Vxc[1] += Vx_unif[0];
	      Exc[1] += 2.0*ED[1]*Ex_unif[0];
            }

	    Exc[1] = 0.5*Exc[1]/(ED[0]+ED[1]);

	    Vxc0[MN] = Exc[0] + Exc[1];
	    Vxc1[MN] = Exc[0] + Exc[1];
	  }

	  else if (XC_P_switch==1){
	    openmx_xc_pw92_correlation(ED,symmetrize_spins,Ec_unif,Vc_unif);
	    Vxc0[MN] = Vc_unif[0];
	    Vxc1[MN] = Vc_unif[1];

            if((dc_Type==3 || dc_Type==4) && SCF_iter>1){  /* for LDA+U with cFLL by S.Ryee */
	      openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc0[MN] = Vxc0[MN] + Vx_unif[0];

	      openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc1[MN] = Vxc1[MN] + Vx_unif[0];
            }
            else{
	      openmx_xc_lda_exchange(2.0*ED[0],Ex_unif,Vx_unif);
	      Vxc0[MN] = Vxc0[MN] + Vx_unif[0];

	      openmx_xc_lda_exchange(2.0*ED[1],Ex_unif,Vx_unif);
	      Vxc1[MN] = Vxc1[MN] + Vx_unif[0];
            }

	  }

	  else if (XC_P_switch==2){

	    openmx_xc_pw92_correlation(ED,symmetrize_spins,Ec_unif,Vc_unif);

	    Vxc[0] = Vc_unif[0];
	    Vxc[1] = Vc_unif[1];
	    Exc[0] = Ec_unif[0];

            if((dc_Type==3 || dc_Type==4) && SCF_iter>1){  /* for LDA+U with cFLL by S.Ryee */
	      openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc[0]  = Vxc[0] + Vx_unif[0];
	      Exc[1]  = 2.0*((ED[0]+ED[1])/2.0)*Ex_unif[0];

	      openmx_xc_lda_exchange(ED[0]+ED[1],Ex_unif,Vx_unif);
	      Vxc[1] += Vx_unif[0];
	      Exc[1] += 2.0*((ED[0]+ED[1])/2.0)*Ex_unif[0];
            }
            else{
	      openmx_xc_lda_exchange(2.0*ED[0],Ex_unif,Vx_unif);
	      Vxc[0]  = Vxc[0] + Vx_unif[0];
	      Exc[1]  = 2.0*ED[0]*Ex_unif[0];

	      openmx_xc_lda_exchange(2.0*ED[1],Ex_unif,Vx_unif);
	      Vxc[1] += Vx_unif[0];
	      Exc[1] += 2.0*ED[1]*Ex_unif[0];
            }

	    Exc[1] = 0.5*Exc[1]/(ED[0]+ED[1]);

	    Vxc0[MN] = Exc[0] + Exc[1] - Vxc[0];
	    Vxc1[MN] = Exc[0] + Exc[1] - Vxc[1];
	  }
	}

	break;

	/******************************************************************
         GGA-PBE
         ref.
         J. P. Perdew, K. Burke, and M. Ernzerhof,
         Phys. Rev. Lett. 77, 3865 (1996).
	******************************************************************/

      case 4:

	/****************************************************
         ED[0]       density of up spin:     n_up
         ED[1]       density of down spin:   n_down

         GDENS[0][0] derivative (x) of density of up spin
         GDENS[1][0] derivative (y) of density of up spin
         GDENS[2][0] derivative (z) of density of up spin
         GDENS[0][1] derivative (x) of density of down spin
         GDENS[1][1] derivative (y) of density of down spin
         GDENS[2][1] derivative (z) of density of down spin

         DEXDD[0]    d(fx)/d(n_up)
         DEXDD[1]    d(fx)/d(n_down)
         DECDD[0]    d(fc)/d(n_up)
         DECDD[1]    d(fc)/d(n_down)

         n'_up_x   = d(n_up)/d(x)
         n'_up_y   = d(n_up)/d(y)
         n'_up_z   = d(n_up)/d(z)
         n'_down_x = d(n_down)/d(x)
         n'_down_y = d(n_down)/d(y)
         n'_down_z = d(n_down)/d(z)

         DEXDGD[0][0] d(fx)/d(n'_up_x)
         DEXDGD[1][0] d(fx)/d(n'_up_y)
         DEXDGD[2][0] d(fx)/d(n'_up_z)
         DEXDGD[0][1] d(fx)/d(n'_down_x)
         DEXDGD[1][1] d(fx)/d(n'_down_y)
         DEXDGD[2][1] d(fx)/d(n'_down_z)

         DECDGD[0][0] d(fc)/d(n'_up_x)
         DECDGD[1][0] d(fc)/d(n'_up_y)
         DECDGD[2][0] d(fc)/d(n'_up_z)
         DECDGD[0][1] d(fc)/d(n'_down_x)
         DECDGD[1][1] d(fc)/d(n'_down_y)
         DECDGD[2][1] d(fc)/d(n'_down_z)
	****************************************************/

	ED[0] = Den0[MN];
	ED[1] = Den1[MN];

	if ((ED[0]+ED[1])<den_min){

          if (XC_P_switch!=3){
            Vxc0[MN] = 0.0;
	    Vxc1[MN] = 0.0;
	  }

	  /* later add its derivatives */
	  if (XC_P_switch!=0){
	    dEXC_dGD[0][0][MN] = 0.0;
	    dEXC_dGD[0][1][MN] = 0.0;
	    dEXC_dGD[0][2][MN] = 0.0;

	    dEXC_dGD[1][0][MN] = 0.0;
	    dEXC_dGD[1][1][MN] = 0.0;
	    dEXC_dGD[1][2][MN] = 0.0;
	  }
	}

	else{

	  GDENS[0][0] = dDen_Grid[0][0][MN];
	  GDENS[1][0] = dDen_Grid[0][1][MN];
	  GDENS[2][0] = dDen_Grid[0][2][MN];
	  GDENS[0][1] = dDen_Grid[1][0][MN];
	  GDENS[1][1] = dDen_Grid[1][1][MN];
	  GDENS[2][1] = dDen_Grid[1][2][MN];

	  if (PCC_switch==1) {
	    ED[0] += PCCDensity_Grid_D[0][MN];
	    ED[1] += PCCDensity_Grid_D[1][MN];
	  }

#if !OPENMX_GPU_HIP
	  /* GGA-PBE; with exx_alpha != 0 minus exx_alpha times its short-range
	     exchange (HSE06), or times its exchange when exx_omega is 0 (PBE0) */
#endif
	  if (exx_omega==0.0)
	    openmx_xc_pbe_global_hybrid(ED, GDENS, symmetrize_spins, exx_alpha,
	                                Exc, DEXDD, DECDD, DEXDGD, DECDGD);
	  else
	    openmx_xc_pbe_screened_hybrid(ED, GDENS, symmetrize_spins, exx_alpha, exx_omega,
	                                  Exc, DEXDD, DECDD, DEXDGD, DECDGD);

	  /* XC energy density */
	  if      (XC_P_switch==0){
	    Vxc0[MN] = Exc[0] + Exc[1];
	    Vxc1[MN] = Exc[0] + Exc[1];
	  }

	  /* XC potential */
	  else if (XC_P_switch==1){
	    Vxc0[MN] = DEXDD[0] + DECDD[0];
	    Vxc1[MN] = DEXDD[1] + DECDD[1];
	  }

	  /* XC energy density - XC potential */
	  else if (XC_P_switch==2){
	    Vxc0[MN] = Exc[0] + Exc[1] - DEXDD[0] - DECDD[0];
	    Vxc1[MN] = Exc[0] + Exc[1] - DEXDD[1] - DECDD[1];
	  }

	  /* later add its derivatives */
	  if (XC_P_switch!=0){
	    dEXC_dGD[0][0][MN] = DEXDGD[0][0] + DECDGD[0][0];
	    dEXC_dGD[0][1][MN] = DEXDGD[1][0] + DECDGD[1][0];
	    dEXC_dGD[0][2][MN] = DEXDGD[2][0] + DECDGD[2][0];

	    dEXC_dGD[1][0][MN] = DEXDGD[0][1] + DECDGD[0][1];
	    dEXC_dGD[1][1][MN] = DEXDGD[1][1] + DECDGD[1][1];
	    dEXC_dGD[1][2][MN] = DEXDGD[2][1] + DECDGD[2][1];
	  }

	}

	break;

      } /* switch(XC_switch) */
    }   /* MN */

    if (XC_switch==4){
#pragma omp flush(dEXC_dGD)
    }

  } /* #pragma omp parallel */

  /****************************************************
        calculate the second part of XC potential
               when GGA and XC_P_switch!=0
  ****************************************************/

  if (XC_switch==4 && (XC_P_switch==1 || XC_P_switch==2)){

    if (dDen_Grid_calc_method==1){

#pragma omp parallel shared(Min_Grid_Index_D,Max_Grid_Index_D,My_NumGridD,XC_P_switch,Vxc0,Vxc1,Vxc2,Vxc3,igtv,dEXC_dGD,Den0,Den1,Den2,Den3,den_min) private(OMPID,Nthrds,nmax,i,j,k,ri,ri1,ri2,i1,i2,j1,j2,k1,k2,MN,MN1,MN2,up_x_a,up_y_a,up_z_a,dn_x_a,dn_y_a,dn_z_a,up_x_b,up_y_b,up_z_b,dn_x_b,dn_y_b,dn_z_b,up_x_c,up_y_c,up_z_c,dn_x_c,dn_y_c,dn_z_c,tmp0,tmp1,Ng1,Ng2,Ng3)
      {

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

	Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
	Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
	Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;

	for (MN=OMPID; MN<My_NumGridD; MN+=Nthrds){

	  i = MN/(Ng2*Ng3);
	  j = (MN-i*Ng2*Ng3)/Ng3;
	  k = MN - i*Ng2*Ng3 - j*Ng3;

	  if ( i<=1 || (Ng1-2)<=i || j<=1 || (Ng2-2)<=j || k<=1 || (Ng3-2)<=k ){

	    Vxc0[MN] = 0.0;
	    Vxc1[MN] = 0.0;
	  }

	  else {

	    /* set i1, i2, j1, j2, k1, and k2 */

	    i1 = i - 1;
	    i2 = i + 1;

	    j1 = j - 1;
	    j2 = j + 1;

	    k1 = k - 1;
	    k2 = k + 1;

	    /* set Vxc_Grid */

	    if ( den_min<(Den0[MN]+Den1[MN]) ){

	      /* a-axis */

	      MN1 = i1*Ng2*Ng3 + j*Ng3 + k;
	      MN2 = i2*Ng2*Ng3 + j*Ng3 + k;

	      up_x_a = dEXC_dGD[0][0][MN2] - dEXC_dGD[0][0][MN1];
	      up_y_a = dEXC_dGD[0][1][MN2] - dEXC_dGD[0][1][MN1];
	      up_z_a = dEXC_dGD[0][2][MN2] - dEXC_dGD[0][2][MN1];

	      dn_x_a = dEXC_dGD[1][0][MN2] - dEXC_dGD[1][0][MN1];
	      dn_y_a = dEXC_dGD[1][1][MN2] - dEXC_dGD[1][1][MN1];
	      dn_z_a = dEXC_dGD[1][2][MN2] - dEXC_dGD[1][2][MN1];

	      /* b-axis */

	      MN1 = i*Ng2*Ng3 + j1*Ng3 + k;
	      MN2 = i*Ng2*Ng3 + j2*Ng3 + k;

	      up_x_b = dEXC_dGD[0][0][MN2] - dEXC_dGD[0][0][MN1];
	      up_y_b = dEXC_dGD[0][1][MN2] - dEXC_dGD[0][1][MN1];
	      up_z_b = dEXC_dGD[0][2][MN2] - dEXC_dGD[0][2][MN1];

	      dn_x_b = dEXC_dGD[1][0][MN2] - dEXC_dGD[1][0][MN1];
	      dn_y_b = dEXC_dGD[1][1][MN2] - dEXC_dGD[1][1][MN1];
	      dn_z_b = dEXC_dGD[1][2][MN2] - dEXC_dGD[1][2][MN1];

	      /* c-axis */

	      MN1 = i*Ng2*Ng3 + j*Ng3 + k1;
	      MN2 = i*Ng2*Ng3 + j*Ng3 + k2;

	      up_x_c = dEXC_dGD[0][0][MN2] - dEXC_dGD[0][0][MN1];
	      up_y_c = dEXC_dGD[0][1][MN2] - dEXC_dGD[0][1][MN1];
	      up_z_c = dEXC_dGD[0][2][MN2] - dEXC_dGD[0][2][MN1];

	      dn_x_c = dEXC_dGD[1][0][MN2] - dEXC_dGD[1][0][MN1];
	      dn_y_c = dEXC_dGD[1][1][MN2] - dEXC_dGD[1][1][MN1];
	      dn_z_c = dEXC_dGD[1][2][MN2] - dEXC_dGD[1][2][MN1];

	      /* up */

	      tmp0 = igtv[1][1]*up_x_a + igtv[1][2]*up_x_b + igtv[1][3]*up_x_c
		   + igtv[2][1]*up_y_a + igtv[2][2]*up_y_b + igtv[2][3]*up_y_c
		   + igtv[3][1]*up_z_a + igtv[3][2]*up_z_b + igtv[3][3]*up_z_c;
	      tmp0 = 0.5*tmp0;

	      /* down */

	      tmp1 = igtv[1][1]*dn_x_a + igtv[1][2]*dn_x_b + igtv[1][3]*dn_x_c
                   + igtv[2][1]*dn_y_a + igtv[2][2]*dn_y_b + igtv[2][3]*dn_y_c
		   + igtv[3][1]*dn_z_a + igtv[3][2]*dn_z_b + igtv[3][3]*dn_z_c;
	      tmp1 = 0.5*tmp1;

	      /* XC potential */

	      if (XC_P_switch==1){
		Vxc0[MN] -= tmp0;
		Vxc1[MN] -= tmp1;
	      }

	      /* XC energy density - XC potential */

	      else if (XC_P_switch==2){
		Vxc0[MN] += tmp0;
		Vxc1[MN] += tmp1;
	      }

	    }
	  }
	}

#pragma omp flush(Vxc0,Vxc1,Vxc2,Vxc3)

      } /* #pragma omp parallel */

    } // end of if (dDen_Grid_calc_method==1)

    else if (dDen_Grid_calc_method==2){

      /* calculation of dDen_Grid using an interpolation with 27 points */

      Ng1 = Max_Grid_Index_D[1] - Min_Grid_Index_D[1] + 1;
      Ng2 = Max_Grid_Index_D[2] - Min_Grid_Index_D[2] + 1;
      Ng3 = Max_Grid_Index_D[3] - Min_Grid_Index_D[3] + 1;

#if OPENMX_GPU_HIP
      /* The divergence at each interior grid point is independent.  Use
         private 27-point vector scratch per thread and preserve the original
         x, y, z and q accumulation order. */
#pragma omp parallel
      {
        double up_x_local[27], up_y_local[27], up_z_local[27];
        double dn_x_local[27], dn_y_local[27], dn_z_local[27];

#pragma omp for schedule(static)
        for (int MN_local=0; MN_local<My_NumGridD; MN_local++){
          if (den_min < (Den0[MN_local] + Den1[MN_local])){
            int i_local = MN_local/(Ng2*Ng3);
            int j_local = (MN_local-i_local*Ng2*Ng3)/Ng3;
            int k_local = MN_local-i_local*Ng2*Ng3-j_local*Ng3;

            if (i_local<=1 || (Ng1-2)<=i_local ||
                j_local<=1 || (Ng2-2)<=j_local ||
                k_local<=1 || (Ng3-2)<=k_local){
              Vxc0[MN_local] = 0.0;
              Vxc1[MN_local] = 0.0;
            }
            else {
              int p_local = 0;
              for (int di=-1; di<=1; di++){
                for (int dj=-1; dj<=1; dj++){
                  for (int dk=-1; dk<=1; dk++){
                    int ni = i_local + di;
                    int nj = j_local + dj;
                    int nk = k_local + dk;
                    int MN2_local = ni*Ng2*Ng3 + nj*Ng3 + nk;

                    up_x_local[p_local] = dEXC_dGD[0][0][MN2_local];
                    up_y_local[p_local] = dEXC_dGD[0][1][MN2_local];
                    up_z_local[p_local] = dEXC_dGD[0][2][MN2_local];
                    dn_x_local[p_local] = dEXC_dGD[1][0][MN2_local];
                    dn_y_local[p_local] = dEXC_dGD[1][1][MN2_local];
                    dn_z_local[p_local] = dEXC_dGD[1][2][MN2_local];
                    p_local++;
                  }
                }
              }

              double sum0_local = 0.0;
              double sum1_local = 0.0;
              for (int q_local=0; q_local<27; q_local++){
                sum0_local += InvMat[9][q_local]*up_x_local[q_local];
                sum1_local += InvMat[9][q_local]*dn_x_local[q_local];
              }
              for (int q_local=0; q_local<27; q_local++){
                sum0_local += InvMat[3][q_local]*up_y_local[q_local];
                sum1_local += InvMat[3][q_local]*dn_y_local[q_local];
              }
              for (int q_local=0; q_local<27; q_local++){
                sum0_local += InvMat[1][q_local]*up_z_local[q_local];
                sum1_local += InvMat[1][q_local]*dn_z_local[q_local];
              }

              if (XC_P_switch==1){
                Vxc0[MN_local] -= sum0_local;
                Vxc1[MN_local] -= sum1_local;
              }
              else if (XC_P_switch==2){
                Vxc0[MN_local] += sum0_local;
                Vxc1[MN_local] += sum1_local;
              }
            }
          }
          else {
            dDen_Grid[0][0][MN_local] = 0.0;
            dDen_Grid[0][1][MN_local] = 0.0;
            dDen_Grid[0][2][MN_local] = 0.0;
            dDen_Grid[1][0][MN_local] = 0.0;
            dDen_Grid[1][1][MN_local] = 0.0;
            dDen_Grid[1][2][MN_local] = 0.0;
          }
        }
      }
#else
      inv_calc_flag = 0;

      for (MN=0; MN<My_NumGridD; MN++){

	if ( den_min<(Den0[MN]+Den1[MN]) ){

	  i = MN/(Ng2*Ng3);
	  j = (MN-i*Ng2*Ng3)/Ng3;
	  k = MN - i*Ng2*Ng3 - j*Ng3;

	  if ( i<=1 || (Ng1-2)<=i || j<=1 || (Ng2-2)<=j || k<=1 || (Ng3-2)<=k ){

	    Vxc0[MN] = 0.0;
	    Vxc1[MN] = 0.0;
	  }

	  else {

	    if (inv_calc_flag==0){

	      p = 0;
	      for ( i1=-1; i1<=1; i1++ ){
		for ( j1=-1; j1<=1; j1++ ){
		  for ( k1=-1; k1<=1; k1++ ){

		    x = (double)i1*gtv[1][1] + (double)j1*gtv[2][1] + (double)k1*gtv[3][1];
		    y = (double)i1*gtv[1][2] + (double)j1*gtv[2][2] + (double)k1*gtv[3][2];
		    z = (double)i1*gtv[1][3] + (double)j1*gtv[2][3] + (double)k1*gtv[3][3];

		    q = 0;
		    for ( i2=0; i2<=2; i2++ ){
		      x1 = pow(x,(double)i2);
		      for ( j2=0; j2<=2; j2++ ){
			y1 = pow(y,(double)j2);
			for ( k2=0; k2<=2; k2++ ){
			  z1 = pow(z,(double)k2);

			  Mat[p][q] = x1*y1*z1;
			  q++;

			} // k2
		      } // j2
		    } // i2

		    p++;

		  } // k1
		} // j1
	      } // i1

	      Inverse( 26, Mat, InvMat );
	      inv_calc_flag = 1;

	    } // end of if (inv_calc_flag==0)

	    p = 0;
	    for ( i1=-1; i1<=1; i1++ ){
	      for ( j1=-1; j1<=1; j1++ ){
		for ( k1=-1; k1<=1; k1++ ){

		  i2 = i + i1;
		  j2 = j + j1;
		  k2 = k + k1;

		  MN2 = i2*Ng2*Ng3 + j2*Ng3 + k2;

                  up_x[p] = dEXC_dGD[0][0][MN2];
                  up_y[p] = dEXC_dGD[0][1][MN2];
                  up_z[p] = dEXC_dGD[0][2][MN2];

                  dn_x[p] = dEXC_dGD[1][0][MN2];
                  dn_y[p] = dEXC_dGD[1][1][MN2];
                  dn_z[p] = dEXC_dGD[1][2][MN2];

		  p++;

		} // k1
	      } // j1
	    } // i1

            /****************************************/
	    /* derivative of up_x and dn_x w.r.t. x */
            /****************************************/

	    sum0 = 0.0; sum1 = 0.0;

	    p = 9;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*up_x[q];
	      sum1 += InvMat[p][q]*dn_x[q];
	    }

            /****************************************/
	    /* derivative of up_y and dn_y w.r.t. y */
            /****************************************/

	    p = 3;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*up_y[q];
	      sum1 += InvMat[p][q]*dn_y[q];
	    }

            /****************************************/
	    /* derivative of up_z and dn_z w.r.t. z */
            /****************************************/

	    p = 1;
	    for (q=0; q<27; q++){
	      sum0 += InvMat[p][q]*up_z[q];
	      sum1 += InvMat[p][q]*dn_z[q];
	    }

            /* XC potential */

            if (XC_P_switch==1){
	      Vxc0[MN] -= sum0;
	      Vxc1[MN] -= sum1;
	    }

            /* XC energy density - XC potential */

	    else if (XC_P_switch==2){
	      Vxc0[MN] += sum0;
	      Vxc1[MN] += sum1;
	    }

	  } // else

	} // if ( den_min<(Den0[MN]+Den1[MN]) )

	else {

	  dDen_Grid[0][0][MN] = 0.0;
	  dDen_Grid[0][1][MN] = 0.0;
	  dDen_Grid[0][2][MN] = 0.0;
	  dDen_Grid[1][0][MN] = 0.0;
	  dDen_Grid[1][1][MN] = 0.0;
	  dDen_Grid[1][2][MN] = 0.0;

	} // else

      } // MN
#endif /* OPENMX_GPU_HIP */

    } // end of if (dDen_Grid_calc_method==2)

  } /* if (XC_switch==4 && XC_P_switch!=0) */

  /****************************************************
            In case of non-collinear spin DFT
  ****************************************************/

  if (SpinP_switch==3 && (XC_P_switch==1 || XC_P_switch==2)){

#pragma omp parallel shared(Den0,Den1,Den2,Den3,Vxc0,Vxc1,Vxc2,Vxc3,My_NumGridD) private(OMPID,Nthrds,MN,tmp0,tmp1,theta,phi,sit,cot,sip,cop)
    {

      OMPID = omp_get_thread_num();
      Nthrds = omp_get_num_threads();

      for (MN=OMPID; MN<My_NumGridD; MN+=Nthrds){

	tmp0 = 0.5*(Vxc0[MN] + Vxc1[MN]);
	tmp1 = 0.5*(Vxc0[MN] - Vxc1[MN]);
	theta = Den2[MN];
	phi   = Den3[MN];

	sit = sin(theta);
	cot = cos(theta);
	sip = sin(phi);
	cop = cos(phi);

        /*******************************************************************
           Since Set_XC_Grid is called as

           XC_P_switch = 1;
           Set_XC_Grid( XC_P_switch, 1,
                        ADensity_Grid_D, ADensity_Grid_D,
                        ADensity_Grid_D, ADensity_Grid_D,
                        RefVxc_Grid_D,   RefVxc_Grid_D,
                        RefVxc_Grid_D,   RefVxc_Grid_D );

           XC_P_switch = 0;
           Set_XC_Grid( XC_P_switch, 1,
                        ADensity_Grid_D, ADensity_Grid_D,
                        ADensity_Grid_D, ADensity_Grid_D,
                        RefVxc_Grid_D,   RefVxc_Grid_D,
                        RefVxc_Grid_D,   RefVxc_Grid_D );

           from Force.c and Total_Energy.c, respectively,

           data have to be stored in order of Vxc3, Vxc2, Vxc1, and Vxc0.
           Note that only Vxc0 will be used for those calling.
        ********************************************************************/

	Vxc3[MN] = -tmp1*sit*sip;     /* Im Vxc12 */
	Vxc2[MN] =  tmp1*sit*cop;     /* Re Vxc12 */
	Vxc1[MN] =  tmp0 - cot*tmp1;  /* Re Vxc22 */
	Vxc0[MN] =  tmp0 + cot*tmp1;  /* Re Vxc11 */
      }

#pragma omp flush(Vxc0,Vxc1,Vxc2,Vxc3)

    } /* #pragma omp parallel */
  }

  /****************************************************
                 freeing of arrays
  ****************************************************/

  if ( XC_switch==4 ){

    for (i=0; i<30; i++){
      free(Mat[i]);
    }
    free(Mat);

    for (i=0; i<30; i++){
      free(InvMat[i]);
    }
    free(InvMat);
  }

  if (dDen_Grid_NULL_flag==1){

    for (k=0; k<=1; k++){
      for (i=0; i<3; i++){
        free(dDen_Grid[k][i]);
      }
      free(dDen_Grid[k]);
    }
    free(dDen_Grid);
  }

  if (dEXC_dGD_NULL_flag==1){

    for (k=0; k<=1; k++){
      for (i=0; i<3; i++){
	free(dEXC_dGD[k][i]);
      }
      free(dEXC_dGD[k]);
    }
    free(dEXC_dGD);
  }

}

void Inverse(int n, double **a, double **ia)
{
  int method_flag=1;

  if (method_flag==0){

  /****************************************************
                  LU decomposition
                      0 to n
   NOTE:
   This routine does not consider the reduction of rank
  ****************************************************/

  int i,j,k;
  double w;
  double *x,*y;
  double **da;

  /***************************************************
    allocation of arrays:

     x[List_YOUSO[38]]
     y[List_YOUSO[38]]
     da[List_YOUSO[38]][List_YOUSO[38]]
  ***************************************************/

  x = (double*)malloc(sizeof(double)*List_YOUSO[38]);
  y = (double*)malloc(sizeof(double)*List_YOUSO[38]);
  for (i=0; i<List_YOUSO[38]; i++){
    x[i] = 0.0;
    y[i] = 0.0;
  }

  da = (double**)malloc(sizeof(double*)*List_YOUSO[38]);
  for (i=0; i<List_YOUSO[38]; i++){
    da[i] = (double*)malloc(sizeof(double)*List_YOUSO[38]);
    for (j=0; j<List_YOUSO[38]; j++){
      da[i][j] = 0.0;
    }
  }

  /* start calc. */

  if (n==-1){
    for (i=0; i<List_YOUSO[38]; i++){
      for (j=0; j<List_YOUSO[38]; j++){
	a[i][j] = 0.0;
      }
    }
  }
  else{
    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
	da[i][j] = a[i][j];
      }
    }

    /****************************************************
                     LU factorization
    ****************************************************/

    for (k=0; k<=n-1; k++){
      w = 1.0/a[k][k];
      for (i=k+1; i<=n; i++){
	a[i][k] = w*a[i][k];
	for (j=k+1; j<=n; j++){
	  a[i][j] = a[i][j] - a[i][k]*a[k][j];
	}
      }
    }

    for (k=0; k<=n; k++){

      /****************************************************
                             Ly = b
      ****************************************************/

      for (i=0; i<=n; i++){
	if (i==k)
	  y[i] = 1.0;
	else
	  y[i] = 0.0;
	for (j=0; j<=i-1; j++){
	  y[i] = y[i] - a[i][j]*y[j];
	}
      }

      /****************************************************
                             Ux = y
      ****************************************************/

      for (i=n; 0<=i; i--){
	x[i] = y[i];
	for (j=n; (i+1)<=j; j--){
	  x[i] = x[i] - a[i][j]*x[j];
	}
	x[i] = x[i]/a[i][i];
	ia[i][k] = x[i];
      }
    }

    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
	a[i][j] = da[i][j];
      }
    }
  }

  /***************************************************
    freeing of arrays:

     x[List_YOUSO[38]]
     y[List_YOUSO[38]]
     da[List_YOUSO[38]][List_YOUSO[38]]
  ***************************************************/

  free(x);
  free(y);

  for (i=0; i<List_YOUSO[38]; i++){
    free(da[i]);
  }
  free(da);

  }

  else if (method_flag==1){

    int i,j,M,N,LDA,INFO;
    int *IPIV,LWORK;
    double *A,*WORK;

    A = (double*)malloc(sizeof(double)*(n+2)*(n+2));
    WORK = (double*)malloc(sizeof(double)*(n+2));
    IPIV = (int*)malloc(sizeof(int)*(n+2));

    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
        A[i*(n+1)+j] = a[i][j];
      }
    }

    M = n + 1;
    N = M;
    LDA = M;
    LWORK = M;

    F77_NAME(dgetrf,DGETRF)( &M, &N, A, &LDA, IPIV, &INFO);
    F77_NAME(dgetri,DGETRI)( &N, A, &LDA, IPIV, WORK, &LWORK, &INFO);

    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
        ia[i][j] = A[i*(n+1)+j];
      }
    }

    free(A);
    free(WORK);
    free(IPIV);
  }

  else if (method_flag==2){

    int N,i,j,k;
    double *A,*B,*ko;
    double sum;

    N = n + 1;

    A = (double*)malloc(sizeof(double)*(N+2)*(N+2));
    B = (double*)malloc(sizeof(double)*(N+2)*(N+2));
    ko = (double*)malloc(sizeof(double)*(N+2));

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        A[j*N+i] = a[i][j];
      }
    }

    Eigen_lapack3(A, ko, N, N);

    for (i=0; i<N; i++){
      ko[i] = 1.0/(ko[i]+1.0e-13);
    }

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        B[i*N+j] = A[i*N+j]*ko[i];
      }
    }

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        ia[i][j] = 0.0;
      }
    }

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        sum = 0.0;
	for (k=0; k<N; k++){
	  sum += A[k*N+i]*B[k*N+j];
	}
        ia[i][j] = sum;
      }
    }

    free(A);
    free(B);
    free(ko);
  }
}
