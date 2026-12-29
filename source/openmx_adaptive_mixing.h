#ifndef OPENMX_ADAPTIVE_MIXING_H
#define OPENMX_ADAPTIVE_MIXING_H

#include "openmx_adaptive_scf.h"
#include "openmx_autopath.h"
#include "openmx_core_solver_workspace.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#ifdef OPENMX_TEST_SCF_WIDTH
#include "scf_width.h"
#endif

typedef struct {
  double magnetic_alpha, screening_squared;
} OpenMXSpinPulay;

/* Both native mixers keep unnormalized FFT coefficients. xbar is already
   in slot 0, with the input and stored weighted residual in slots 1..n.
   No full grid is gathered, even on an empty FFT partition. */
static inline double OpenMX_AdaptivePulay(OpenMXAdaptiveScf *a, int history,
    const OpenMXReciprocalHistory *fft, const OpenMXSolverRealTensor *rbar_re,
    const OpenMXSolverRealTensor *rbar_im, const double *g2, const double *weight,
    double grid_size, double min_g2, double reciprocal[4][4], double norm,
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
  h.rows=rows;  /* Actual Pulay rows determine eligibility, not the fit depth. */
  h.potential=a->method==OPENMX_SCF_MIX_DIIS_V;
  h.precondition=1.0<norm;
  h.g2=g2;
  h.weight=weight;
  if (spin && openmx_scf_screen_only(a)) {
    /* All ranks have the adopted spectrum. The minimum comes from the
       native Kerker loop, including for skew cells. Publish one decision
       for the entire cycle. No fit, history scan or per-step vote. */
    OpenMXScfScreeningState *s=&a->screening;
    if (a->experiment.screening.rule && !s->decided) {
      openmx_scf_select_screening(a,h.volume,a->autopath.minimum_g2);
      MPI_Bcast(&s->selected,1,MPI_INT,0,comm);
      a->autopath.selected_step=a->step;
    }
    a->last_mix=a->step;
    const double k2=openmx_scf_screening_squared(a,&h);
    spin->screening_squared=k2;
    if (!s->updates) s->first_k2=k2;
    s->last_k2=k2;
    ++s->updates;
    s->applied+=k2>0;
    return nominal;
  }
  /* The native Gram reduction, DIIS coefficients, extrapolant and this
     step's nominal width are already committed. Skip only the extra fit. */
  const int observe=spin && (a->autopath.mode || a->experiment.trace);
  OpenMXAutoPathUpdate update={0};
  if (observe) {
    update=OpenMX_AutoPathChoose(a,&h,history,norm,comm);
    if (update.skip) {
      OpenMX_AutoPathFinish(a,&update,NULL,norm,nominal,nominal,0);
      return nominal;
    }
  }
  h.rows=openmx_scf_adaptive_depth(a,history,rows);
  const int profile=a->experiment.profile;
  const double scan_start=profile ? MPI_Wtime() : 0;
  openmx_scf_perturb_history(a,&h,rows,coefficients,inverse->values,inverse->extent[1],kerker);
  for (int s=0; h.points && s<h.channels; ++s) {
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
    const int used=a->experiment.trace ? OPENMX_RESPONSE_SUMS : OPENMX_RESPONSE_MODEL;
#pragma omp parallel for schedule(static) if(h.points>4096)
    for (int j=0; j<chunks; ++j)
      openmx_scf_response_sums(a,&h,h.points*j/chunks,h.points*(j+1)/chunks,parts[j]);
    for (int j=0; j<chunks; ++j)
      for (int k=0; k<used; ++k) sums[k]+=parts[j][k];
  }
  const int terms=openmx_scf_split_spin(a,&h) ? OPENMX_RESPONSE_MODEL : OPENMX_RESPONSE_BLOCK;
  const double sum_start=profile ? MPI_Wtime() : 0;
  MPI_Allreduce(MPI_IN_PLACE,sums,terms,MPI_DOUBLE,MPI_SUM,comm);
  ++a->autopath.reductions;
  if (profile) {
    a->autopath.seconds[OPENMX_AUTOPATH_SCAN]+=sum_start-scan_start;
    a->autopath.seconds[OPENMX_AUTOPATH_SUM]+=MPI_Wtime()-sum_start;
  }
  /* A separate reduction keeps trace data out of the decision tree. */
  if (a->experiment.trace) {
    MPI_Allreduce(MPI_IN_PLACE,sums+OPENMX_RESPONSE_MODEL,OPENMX_RESPONSE_SUMS-OPENMX_RESPONSE_MODEL,
                  MPI_DOUBLE,MPI_SUM,comm);
    if (a->verbose) {
      printf("<scf_trace> grid=%d low_n=%.9e low_m=%.9e m_zero=%.9e "
             "plane=%.9e plane_D=%.9e normal=%.9e normal_D=%.9e S_eff=%.17g\n",
             a->step,sqrt(sums[OPENMX_LOW_N]),sqrt(sums[OPENMX_LOW_M]),sums[OPENMX_M_ZERO],
             sqrt(sums[OPENMX_PLANE_R2]),sums[OPENMX_PLANE_R2]>0 ?
             sums[OPENMX_PLANE_DR2]/sums[OPENMX_PLANE_R2] : 0.0,sqrt(sums[OPENMX_NORMAL_R2]),
             sums[OPENMX_NORMAL_R2]>0 ? sums[OPENMX_NORMAL_DR2]/sums[OPENMX_NORMAL_R2] : 0.0,
             sums[OPENMX_DIRECTION_R2]>0 ? sqrt(sums[OPENMX_SUPPRESSED_R2]/sums[OPENMX_DIRECTION_R2]) : -1.0);
      if (h.channels==1 && !h.potential) {
        const double *bin=sums+OPENMX_SECANT_BEGIN;
        printf("<scf_trace> secants=%d bands=",a->step);
        for (int j=0;j<OPENMX_SECANT_BINS;++j,bin+=OPENMX_SECANT_STRIDE)
          printf("%s%.17g,%.17g,%.17g,%.17g",j ? ":" : "",bin[OPENMX_SECANT_XX],
                 bin[OPENMX_SECANT_MINUS_XR],bin[OPENMX_SECANT_PRIOR_XX],bin[OPENMX_SECANT_RESIDUAL]);
        printf("\n");
      }
    }
  }
  int keep_nominal=0;
#ifdef OPENMX_TEST_SCF_WIDTH
  keep_nominal=scf_width_hold(a->step);
#endif
  if (a->experiment.fixed_width[0] && (h.precondition || !(openmx_scf_screening_squared(a,&h)>0)))
    keep_nominal=1;
  const double predict_start=profile ? MPI_Wtime() : 0;
  OpenMXScfPrediction p=openmx_scf_predict(a,history,rows,coefficients,nominal,keep_nominal,sums);
  if (profile) a->autopath.seconds[OPENMX_AUTOPATH_PREDICT]+=MPI_Wtime()-predict_start;
  if (spin) {
    spin->magnetic_alpha=p.alpha_m;
    if (p.residual>0 && !(p.reasons & OPENMX_REJECT_INVALID))
      spin->screening_squared=openmx_scf_screening_squared(a,&h);
    if (observe) OpenMX_AutoPathFinish(a,&update,&p,norm,nominal,p.alpha,spin->screening_squared);
  }
  if (a->verbose) {
    if (a->experiment.fixed_width[0]) {
      const double *requested=a->experiment.fixed_width;
      const int capped=p.trial>=0 && (p.trial!=requested[0] || p.trial_m!=requested[1]);
      printf("<scf_fixed> step=%d request=%.17g request_m=%.17g effective=%.17g effective_m=%.17g "
             "released=%d capped=%d fallback=%d reject=%d charge_r=%.17g magnetic_r=%.17g\n",
             a->step,requested[0],requested[1],p.alpha,p.alpha_m,p.released,capped,p.fallback,p.reasons,
             sqrt(fmax(0.0,sums[OPENMX_R2])),p.residual_m);
    }
    printf("<adaptive_scf> mix=%c step=%d response_of=%d solve=%d rows=%d alpha0=%.8g "
           "candidate=%.8g alpha=%.8g r=%.8e prior_q=%.8e q0=%.8e q=%.8e tau=%.8e "
           "oa=%d fp64=%d warm_start=%d nu_T=%.8e dN=%.3e sum_abs_c=%.5g "
           "history_error=%.3e sensitivity=%.3e release=%d fallback=%d "
           "alpha_m=%.8g candidate_m=%.8g r_m=%.8e natural=%d forced=%d reject=%d "
           "trial=%.17g trial_m=%.17g trial_q=%.17g screen2=%.17g\n",
           h.potential?'V':'K',a->step,a->step-h.potential,a->plan.solve,p.depth,nominal,
           p.candidate,p.alpha,p.residual,p.previous_prediction,p.nominal_prediction,
           p.prediction,a->plan.tolerance,a->plan.corrections,a->plan.fp64,a->plan.warm,a->derivative/h.volume,
           a->electron_error,p.amplification,p.uncertainty,p.sensitivity,p.released,p.fallback,
           p.alpha_m,p.candidate_m,p.residual_m,p.natural,p.forced,p.reasons,
           p.trial,p.trial_m,p.trial_prediction,spin ? spin->screening_squared : 0);
    fflush(stdout);
  }
  return p.alpha;
}
#endif
