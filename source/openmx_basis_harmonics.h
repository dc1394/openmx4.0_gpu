#ifndef OPENMX_SOURCE_BASIS_HARMONICS_H
#define OPENMX_SOURCE_BASIS_HARMONICS_H
#include "../modules/basis/include/openmx/basis/detail/harmonics.h"

/* In two-centre integrals, avoid reconstructing sin(theta) from cos(theta)
   close to a pole. At the axis the azimuthal channel carries the analytic
   limit of dY/dphi divided by sin(theta), including both signs of m=1. */
static inline void OpenMX_TwoCenterSH(int l,int m,double theta,double phi,
                                      double y[2],double dt[2],double dp[2])
{
  const double st=sin(theta);
  if (fabs(st)>1.e-4) {
    openmx_basis_detail_integral_harmonic(l,m,theta,phi,y,dt,dp);
  } else {
    const int axis=fabs(st)<1.e-13;
    openmx_basis_detail_orbital_harmonic(l,m,axis ? 0.0 : st,cos(theta),phi,y,dt,dp);
    if (!axis) { dp[0]*=st; dp[1]*=st; }
  }
}
#endif
