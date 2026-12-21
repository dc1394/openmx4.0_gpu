#ifndef OPENMX_ADAPTIVE_MIXING_H
#define OPENMX_ADAPTIVE_MIXING_H

#include "openmx_adaptive_scf.h"
#include "openmx_core_solver_workspace.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>

typedef struct {
  double magnetic_alpha, screening_squared;
} OpenMXSpinPulay;

/* Both native mixers keep unnormalized FFT coefficients. xbar is already
   in slot 0, with the input and stored weighted residual in slots 1..n.
   No full grid is gathered, even on an empty FFT partition. */
static inline double OpenMX_AdaptivePulay(OpenMXAdaptiveScf *a, int history,
    const OpenMXReciprocalHistory *fft, const OpenMXSolverRealTensor *rbar_re,
    const OpenMXSolverRealTensor *rbar_im, const double *g2, const double *weight,
    double grid_size, double min_g2, double reciprocal[4][4], int precondition,
    int rows, const double *coefficients, const OpenMXSolverRealTensor *inverse,
    double kerker, double nominal, OpenMXSpinPulay *spin, size_t offset, size_t plane_size,
    double plane_g2, double normal_g2, MPI_Comm comm)
{
  if (spin) {
    spin->magnetic_alpha=nominal;
    spin->screening_squared=0.0;
  }
  if (!a || !a->mode || a->last_mix == a->step) return nominal;
  OpenMXScfResponseGrid h={0};
  const double *b=reciprocal[1], *c=reciprocal[2], *d=reciprocal[3];
  const double det=b[1]*(c[2]*d[3]-c[3]*d[2]) + b[2]*(c[3]*d[1]-c[1]*d[3])
                  +b[3]*(c[1]*d[2]-c[2]*d[1]);
  const double twopi=2.0*acos(-1.0);
  h.volume=det!=0.0 ? twopi*twopi*twopi/fabs(det) : 0.0;
  h.minimum_g2=min_g2;
  h.offset=offset;
  h.plane_size=plane_size;
  h.plane_g2=plane_g2;
  h.normal_g2=normal_g2;
  h.grid_size=grid_size;
  h.points=fft->real.points;
  h.channels=(int)fft->real.spins;
  if (h.channels < 1 || h.channels > 3) return nominal;
  h.rows=openmx_scf_adaptive_depth(a,history,rows);
  h.potential=a->method==OPENMX_SCF_MIX_DIIS_V;
  h.precondition=precondition;
  h.g2=g2;
  h.weight=weight;
  openmx_scf_perturb_history(a,&h,rows,coefficients,inverse->values,inverse->extent[1],kerker);
  for (int s=0; s<h.channels; ++s) {
    OpenMXScfChannel *ch=&h.channel[s];
    ch->xbar.real=openmx_mix_row(&fft->real,0,s);
    ch->xbar.imag=openmx_mix_row(&fft->imag,0,s);
    ch->rbar.real=openmx_solver_real_matrix_row(rbar_re,s);
    ch->rbar.imag=openmx_solver_real_matrix_row(rbar_im,s);
    for (int j=0; j<(h.perturbed>h.rows ? h.perturbed : h.rows); ++j) {
      ch->x[j].real=openmx_mix_row(&fft->real,j+1,s);
      ch->x[j].imag=openmx_mix_row(&fft->imag,j+1,s);
      ch->r[j].real=openmx_mix_residual(&fft->real,j+1,s);
      ch->r[j].imag=openmx_mix_residual(&fft->imag,j+1,s);
    }
  }
  /* Fixed partitions keep the local accumulation order independent of
     scheduling. Reduce the scalar quadratic once for every rank. */
  enum { chunks=32 };
  double parts[chunks][OPENMX_RESPONSE_SUMS], sums[OPENMX_RESPONSE_SUMS]={0};
  if (h.points) {
#pragma omp parallel for schedule(static) if(h.points>4096)
    for (int j=0; j<chunks; ++j)
      openmx_scf_response_sums(a,&h,h.points*j/chunks,h.points*(j+1)/chunks,parts[j]);
    for (int j=0; j<chunks; ++j)
      for (int k=0; k<OPENMX_RESPONSE_SUMS; ++k) sums[k]+=parts[j][k];
  }
  const int terms=openmx_scf_split_spin(a,&h) ? OPENMX_RESPONSE_MODEL : OPENMX_RESPONSE_BLOCK;
  MPI_Allreduce(MPI_IN_PLACE,sums,terms,MPI_DOUBLE,MPI_SUM,comm);
  /* A separate reduction keeps trace data out of the decision tree. */
  if (a->experiment.trace) {
    MPI_Allreduce(MPI_IN_PLACE,sums+OPENMX_RESPONSE_MODEL,OPENMX_RESPONSE_SUMS-OPENMX_RESPONSE_MODEL,
                  MPI_DOUBLE,MPI_SUM,comm);
    if (a->verbose)
      printf("<scf_trace> grid=%d low_n=%.9e low_m=%.9e m_zero=%.9e "
             "plane=%.9e plane_D=%.9e normal=%.9e normal_D=%.9e\n",
             a->step,sqrt(sums[OPENMX_LOW_N]),sqrt(sums[OPENMX_LOW_M]),sums[OPENMX_M_ZERO],
             sqrt(sums[OPENMX_PLANE_R2]),sums[OPENMX_PLANE_R2]>0 ?
             sums[OPENMX_PLANE_DR2]/sums[OPENMX_PLANE_R2] : 0.0,sqrt(sums[OPENMX_NORMAL_R2]),
             sums[OPENMX_NORMAL_R2]>0 ? sums[OPENMX_NORMAL_DR2]/sums[OPENMX_NORMAL_R2] : 0.0);
  }
  OpenMXScfPrediction p=openmx_scf_predict(a,history,rows,coefficients,nominal,0,sums);
  if (spin) {
    spin->magnetic_alpha=p.alpha_m;
    if (p.residual>0) spin->screening_squared=openmx_scf_screening_squared(a,&h);
  }
  if (a->verbose) {
    printf("<adaptive_scf> mix=%c step=%d response_of=%d solve=%d rows=%d alpha0=%.8g "
           "candidate=%.8g alpha=%.8g r=%.8e prior_q=%.8e q0=%.8e q=%.8e tau=%.8e "
           "oa=%d fp64=%d warm_start=%d nu_T=%.8e dN=%.3e sum_abs_c=%.5g "
           "history_error=%.3e sensitivity=%.3e release=%d fallback=%d "
           "alpha_m=%.8g candidate_m=%.8g r_m=%.8e\n",
           h.potential?'V':'K',a->step,a->step-h.potential,a->plan.solve,p.depth,nominal,
           p.candidate,p.alpha,p.residual,p.previous_prediction,p.nominal_prediction,
           p.prediction,a->plan.tolerance,a->plan.corrections,a->plan.fp64,a->plan.warm,a->derivative/h.volume,
           a->electron_error,p.amplification,p.uncertainty,p.sensitivity,p.released,p.fallback,
           p.alpha_m,p.candidate_m,p.residual_m);
    fflush(stdout);
  }
  return p.alpha;
}
#endif
