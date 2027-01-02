#ifndef OPENMX_TRANSPORT_GRID_H
#define OPENMX_TRANSPORT_GRID_H

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include "Inputtools.h"

#include <stdint.h>
#include <stdlib.h>
#include "openmx_io.h"

typedef struct {
  int enabled, points;
  double range[3], step, imaginary, cutoff;
  int channels, count, nk, ne;
  double *kpoint, *energy;
} OpenMXTransportGrid;

static inline int openmx_channel_rows(const char *name, int n, int columns, double **values)
{
  if ((size_t)n>SIZE_MAX/sizeof(double)/columns) return 0;
  *values=calloc((size_t)n*columns,sizeof(double));
  if (!*values) return 0;
  const int status=openmx_io_real_rows(input_keyword_files(),name,n,columns,*values);
  /* A single unspecified point defaults to Gamma or the left Fermi level. */
  return status==1 || (status==0 && n==1);
}

/* Validate at SCF input and again when the two postprocessors reopen the
   file. The central dimension becomes available after reading the HS file.
   The caller owns kpoint and energy on success. */
static inline int openmx_read_transmission_grid(OpenMXTransportGrid *grid, double ev_per_ha,
                                               int defaults, int dimension, int rank)
{
  double range[3]={-10.0,10.0,1.0e-3};
  OpenMXTransportGrid g={0};
  if (input_logical("NEGF.tran.on",&g.enabled,1)<0 ||
      input_logical("NEGF.tran.channel",&g.channels,1)<0) return 0;
  if (g.enabled || g.channels) {
    if (input_doublev("NEGF.tran.energyrange",3,g.range,range)<0) return 0;
    for (int i=0; i<3; ++i) g.range[i]/=ev_per_ha;
    if (!isfinite(g.range[0]) || !isfinite(g.range[1]) || !isfinite(g.range[2]) || !(g.range[2]>0)) {
      if (rank==0) fprintf(stderr,"NEGF.tran.energyrange requires finite energies and a positive imaginary part.\n");
      return 0;
    }
  }
  if (g.enabled) {
    /* The spacing divides by points-1. The single-rank MPI work array
       has points+1 entries, even when there is only one k point. */
    if (input_int("NEGF.tran.energydiv",&g.points,200)<0 || g.points<2 || g.points==INT_MAX) {
      if (rank==0) fprintf(stderr,"NEGF.tran.energydiv must be between 2 and %d.\n",INT_MAX-1);
      return 0;
    }
    OpenMXKeywordFiles *files=input_keyword_files();
    if (openmx_io_double(files,"NEGF.current.energy.step",&g.step,0.01)<0 ||
        openmx_io_double(files,"NEGF.current.im.energy",&g.imaginary,g.range[2]*ev_per_ha)<0 ||
        openmx_io_double(files,"NEGF.current.cutoff",&g.cutoff,1.e-8)<0) return 0;
    g.step/=ev_per_ha;
    g.imaginary/=ev_per_ha;
    if (!(g.step>0) || !(g.imaginary>0) || !(g.cutoff>0)) {
      if (rank==0) fprintf(stderr,"NEGF.current.energy.step, NEGF.current.im.energy and NEGF.current.cutoff must be positive.\n");
      return 0;
    }
  }
  if (g.channels) {
    if (dimension>0 && defaults>dimension) defaults=dimension;
    if (input_int("NEGF.Channel.Num",&g.count,defaults)<0 || g.count<0 || g.count==INT_MAX ||
        (dimension>0 && g.count>dimension)) {
      if (rank==0) fprintf(stderr,"Invalid NEGF.Channel.Num for the central basis.\n");
      return 0;
    }
    if (input_int("NEGF.Channel.Nkpoint",&g.nk,1)<0 || g.nk<1 ||
        input_int("NEGF.Channel.Nenergy",&g.ne,1)<0 || g.ne<1 || g.nk>INT_MAX/g.ne) {
      if (rank==0) fprintf(stderr,"Invalid NEGF.Channel.Nkpoint or NEGF.Channel.Nenergy.\n");
      return 0;
    }
    if (!openmx_channel_rows("NEGF.Channel.kpoint",g.nk,2,&g.kpoint) ||
        !openmx_channel_rows("NEGF.Channel.Energy",g.ne,1,&g.energy)) {
      if (rank==0) fprintf(stderr,"Invalid or missing NEGF.Channel.kpoint or NEGF.Channel.Energy.\n");
      free(g.kpoint);
      free(g.energy);
      return 0;
    }
    for (int i=0; i<g.ne; ++i) g.energy[i]/=ev_per_ha;
  }
  *grid=g;
  return 1;
}

static inline double openmx_fermi_difference(const double mu[2], double beta, double x)
{
  const double f0=1.0/(1.0+exp((x-mu[0])*beta));
  const double f1=1.0/(1.0+exp((x-mu[1])*beta));
  return fabs(f1-f0);
}

/* Preserve the original 0.1-step search for the current integration bounds.
   Check representability before looping. The occupation difference decreases
   away from the midpoint, so a window wider than INT_MAX steps cannot fit. */
static inline int openmx_current_window(const double mu[2], double beta, double step, double cutoff,
                                        double *lower, double *upper, int *steps)
{
  const double mid=0.5*(mu[0]+mu[1]);
  if (!isfinite(mid) || !isfinite(beta) || !(beta>0) || !isfinite(step) || !(step>0) ||
      !isfinite(cutoff) || !(cutoff>0)) return 0;
  const double limit=mid+0.5*INT_MAX*step;
  if (openmx_fermi_difference(mu,beta,limit)>=cutoff) return 0;
  double x=mid;
  while (openmx_fermi_difference(mu,beta,x)>=cutoff) {
    const double next=x+step*0.1;
    if (!(next>x) || next>limit || !isfinite(next)) return 0;
    x=next;
  }
  const double left=mid-(x-mid);
  const double count=(x-left)/step;
  if (!(count>=0) || !(count<INT_MAX)) return 0;
  *lower=left;
  *upper=x;
  *steps=(int)count;
  return 1;
}

/* Transmission energies are relative to the left lead. Locate the mean
   chemical potential on this grid, including either endpoint. Never
   extrapolate from a transmission spectrum that misses this energy. */
static inline int openmx_conductance_interval(const double range[3], int points,
                                             const double mu[2], int *lower, double *fraction)
{
  const double target=0.5*(mu[1]-mu[0]);
  const double width=range[1]-range[0];
  if (points<2 || !isfinite(target) || !isfinite(width)) return 0;
  if (width==0) {
    if (target!=range[0]) return 0;
    *lower=0;
    *fraction=0;
    return 1;
  }
  const double relative=(target-range[0])/width;
  if (!(relative>=0 && relative<=1)) return 0;
  const double x=relative*(points-1);
  *lower=x>=points-1 ? points-2 : (int)x;
  *fraction=x-*lower;
  return 1;
}
#endif
