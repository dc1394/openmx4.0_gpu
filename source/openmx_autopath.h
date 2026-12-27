#ifndef OPENMX_NATIVE_AUTOPATH_H
#define OPENMX_NATIVE_AUTOPATH_H

#include "openmx_adaptive_scf.h"
#include <float.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <string.h>

/* The cell and global FFT dimensions are shared inputs. An empty local
   partition contributes +infinity and still enters every collective. */
static inline int OpenMX_AutoPathNewGrid(OpenMXAdaptiveScf *a, int n1, int n2, int n3,
                                         double reciprocal[4][4])
{
  OpenMXAutoPathState *s=&a->autopath;
  int changed=!s->cached || s->grid[0]!=n1 || s->grid[1]!=n2 || s->grid[2]!=n3;
  s->grid[0]=n1;
  s->grid[1]=n2;
  s->grid[2]=n3;
  for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
    const double v=reciprocal[i+1][j+1];
    if (s->reciprocal[3*i+j]!=v) changed=1;
    s->reciprocal[3*i+j]=v;
  }
  if (changed && s->cached && s->mode) {
    memset(&s->window,0,sizeof s->window);
    if (s->mode==OPENMX_AUTOPATH_ON) openmx_scf_reset_response(a);
  }
  return changed;
}

static inline void OpenMX_AutoPathGridMinimum(OpenMXAdaptiveScf *a, double local, MPI_Comm comm)
{
  const double start=a->experiment.profile ? MPI_Wtime() : 0;
  double minimum;
  MPI_Allreduce(&local,&minimum,1,MPI_DOUBLE,MPI_MIN,comm);
  a->autopath.minimum_g2=minimum>0 && minimum<DBL_MAX ? minimum : 0;
  a->autopath.cached=1;
  ++a->autopath.grid_reductions;
  if (a->experiment.profile) a->autopath.seconds[OPENMX_AUTOPATH_GRID]+=MPI_Wtime()-start;
}

static inline int OpenMX_AutoPathNeedsGrid(const OpenMXAutoPathState *s)
{
  return s->mode!=OPENMX_AUTOPATH_ON || !s->window.locked || s->window.path!=OPENMX_PATH_A;
}

typedef struct {
  OpenMXAutoPathSignal signal;
  OpenMXAutoPathDecision decision;
  int applied, skip, veto;
} OpenMXAutoPathUpdate;

static inline OpenMXAutoPathUpdate OpenMX_AutoPathChoose(OpenMXAdaptiveScf *a,
    OpenMXScfResponseGrid *h, int history, double norm, MPI_Comm comm)
{
  OpenMXAutoPathState *s=&a->autopath;
  const double start=a->experiment.profile ? MPI_Wtime() : 0;
  OpenMXAutoPathUpdate u={0};
  u.signal=openmx_scf_autopath_signal(a,h->volume,s->minimum_g2);
  u.applied=a->experiment.charge_screening ? OPENMX_PATH_K0S : OPENMX_PATH_K0;
  u.decision.ratio=-1;
  if (!s->mode) return u;

  OpenMXAutoPathWindow *w=&s->window;
  const int locked=w->locked, old=w->path;
  /* A unanimous A is terminal until an explicit cycle/window reset.
     No rank can enter a conditional fit, so there is nothing to vote on. */
  if (s->mode==OPENMX_AUTOPATH_ON && locked && old==OPENMX_PATH_A) {
    u.decision.reason=OPENMX_PATH_RETIRED;
    u.applied=OPENMX_PATH_A;
    u.skip=1;
    h->disable_screening=1;
    ++s->decisions;
    ++s->skipped;
    return u;
  }
  /* Spectrum samples follow consecutive SCF and mixer iterations.
     Validate the translated slot independently. The response fit still
     uses the native history number and resets at its discontinuities. */
  const int mapped=openmx_scf_diisk_history(s->iteration,s->pulay_start);
  u.decision=openmx_scf_autopath_observe(w,&a->experiment.autopath,u.signal,
      a->experiment.charge_screening,a->step,s->iteration,h->rows,norm,a->derivative);
  /* Agree on the transition before the conditional response allreduce.
     A rank with no points needs no storage. A rank reporting a missing
     array on a nonempty partition vetoes a fit even in shadow mode. */
  const int storage=!h->points || (h->g2 && h->weight);
  const int ready=history==mapped && h->channels==1 && a->method==OPENMX_SCF_MIX_DIIS_K &&
      (storage || (s->mode==OPENMX_AUTOPATH_ON && locked && old==OPENMX_PATH_A));
  /* Also agree on the fixed path used by shadow. The first update
     has no valid candidate yet, but can already use the fixed fit. */
  const int code=u.decision.candidate + 4*u.decision.valid + 8*w->path + 32*w->locked
      + 64*w->opportunities + 512*w->streak + 2048*u.decision.reset
      + 4096*u.applied + 16384*s->mode + 65536*u.signal.valid;
  const double k2=u.signal.raw_k2;
  double agreement[]={ready,code,-code,k2,-k2};
  MPI_Allreduce(MPI_IN_PLACE,agreement,5,MPI_DOUBLE,MPI_MIN,comm);
  ++s->votes;
  ++s->decisions;
  u.veto=!agreement[0] || agreement[1]!=-agreement[2] || agreement[3]!=-agreement[4];
  if (u.veto) {
    memset(w,0,sizeof *w);
    w->locked=1;
    w->opportunities=4;
    u.decision.reason=OPENMX_PATH_DISAGREE;
    u.decision.reset=1;
  }
  if (!locked && w->locked) s->selected_step=a->step;
  if (old!=OPENMX_PATH_A && w->path==OPENMX_PATH_A) s->retired_step=a->step;
  if (s->mode==OPENMX_AUTOPATH_ON || u.veto) {
    u.applied=u.veto ? OPENMX_PATH_A : w->path;
    if (u.decision.reset) openmx_scf_reset_response(a);
  }
  h->disable_screening=u.applied!=OPENMX_PATH_K0S;
  u.skip=u.applied==OPENMX_PATH_A;
  s->skipped+=u.skip;
  if (a->experiment.profile) s->seconds[OPENMX_AUTOPATH_VOTE]+=MPI_Wtime()-start;
  return u;
}

static inline void OpenMX_AutoPathFinish(OpenMXAdaptiveScf *a, const OpenMXAutoPathUpdate *u,
    const OpenMXScfPrediction *p, double norm, double nominal, double applied, double screen2)
{
  const OpenMXAutoPathState *s=&a->autopath;
  if (!a->verbose) return;
  if (s->mode) {
    const char *names[]={"A","K0","K0S"};
    printf("<adaptive_scf> path_step=%d candidate=%s valid=%d selected=%s locked=%d applied=%s "
           "reason=%s fit=%d screen2=%.17g\n",a->step,names[u->decision.candidate],u->decision.valid,
           names[s->window.path],s->window.locked,names[u->applied],
           openmx_scf_autopath_reason(u->decision.reason),!!p,screen2);
  }
  if (a->experiment.trace) {
    const OpenMXAutoPathWindow *w=&s->window;
    printf("<scf_trace> autopath=%d mode=%d fit=%d response_sums=%d valid=%d veto=%d "
           "spectrum_step=%d derivative=%.17g dN=%.17g tail=%.17g raw_k2=%.17g min_g2=%.17g S=%.17g B=%.17g "
           "dt=%.17g d2t=%.17g omitted=%.17g bands=%d basis=%d rho=%.17g ratio=%.17g "
           "opportunities=%d streak=%d path=%d locked=%d applied=%d alpha0=%.17g alpha=%.17g screen2=%.17g "
           "r=%.17g q0=%.17g q=%.17g\n",
           a->step,s->mode,!!p,s->reductions,u->signal.valid,u->veto,
           a->spectrum_step,a->derivative,a->electron_error,a->tail,u->signal.raw_k2,s->minimum_g2,
           u->signal.suppression,norm,a->thermal.dt,a->thermal.d2t,a->thermal.omitted,
           a->thermal.bands,a->thermal.basis,u->signal.rho,u->decision.ratio,
           w->opportunities,w->streak,w->path,w->locked,u->applied,nominal,applied,screen2,
           p ? p->residual : -1,p ? p->nominal_prediction : -1,p ? p->prediction : -1);
  }
}
#endif
