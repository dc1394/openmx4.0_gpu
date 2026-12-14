/******************************************************************

  zero_cfrac.c generates zero points and associated residues
  of a continued fraction expansion terminated at 2n+2 level
  of the Ferm-Dirac function, which is derived from 
  a hypergeometric function.

  This code is distributed under the constitution of GNU-GPL.

 (C) Taisuke Ozaki (AIST-RICS)
  
  Log of zero_cfrac.c:

     14/July/2005  Released by T.Ozaki

******************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_core_poles.h"
#include "lapack_prototypes.h"

int OpenMX_PoleEigenSolve(int order, double *a, double *b, double *w, double *work, void *user)
{
  char jobz = 'V', uplo = 'U';
  INTEGER itype = 1, n = order, lda = order, ldb = order, lwork = 3*order, info = 0;
  (void)user;
  F77_NAME(dsygv,DSYGV)(&itype,&jobz,&uplo,&n,a,&lda,b,&ldb,w,work,&lwork,&info);
  return (int)info;
}

/* Compatibility boundary for the transport arrays. Scaling by temperature
   and the bias integration stay with the NEGF integration path. */
int zero_cfrac(int count, dcomplex *zp, dcomplex *Rp)
{
  char message[192];
  OpenMXScfPoles *owner = openmx_scf_poles_create(OPENMX_SCF_FERMI,count,0.0,
      OpenMX_PoleEigenSolve,NULL,message,sizeof(message));
  if (!owner) {
    fprintf(stderr,"zero_cfrac: %s\n",message);
    return 0;
  }
  const OpenMXScfTable poles = openmx_scf_poles_view(owner).density;
  for (int i=0; i<count; ++i) {
    zp[i].r = poles.data[i].z.r;
    zp[i].i = poles.data[i].z.i;
    Rp[i].r = poles.data[i].residue.r;
    Rp[i].i = poles.data[i].residue.i;
  }
  openmx_scf_poles_destroy(owner);
  return 1;
}
