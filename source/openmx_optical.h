#ifndef OPENMX_OPTICAL_H
#define OPENMX_OPTICAL_H

#include "openmx_common.h"
#include "openmx_core_optical.h"
#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Select a common prefix over all k points and spins. Pair ownership is
   local to the ranks processing a single point, not the full SCF group. */
static inline int OpenMX_OpticalExtend(int current, const double *energy,
                                     int states, double mu, double beta, double window)
{
  const int count = openmx_optical_active_states(energy ? energy+1 : NULL,states,mu,beta,window);
  if (count < 0) return INT_MAX;
  return count > current ? count : current;
}

static inline OpenMXOpticalPairs OpenMX_OpticalRange(MPI_Comm comm, int local, int available,
                                                     int rank, int ranks)
{
  int states;
  OpenMXOpticalPairs pairs;
  if (MPI_Allreduce(&local,&states,1,MPI_INT,MPI_MAX,comm) != MPI_SUCCESS ||
      states == INT_MAX || states > available || !openmx_optical_pairs(states,rank,ranks,&pairs)) {
    fprintf(stderr,"Invalid optical energy spectrum or state distribution\n");
    MPI_Abort(comm,EXIT_FAILURE);
    abort();
  }
  return pairs;
}

void Calc_band_optical_col_1(OpenMXOpticalPairs pairs, double kx, double ky, double kz, int spin,
    int n, double *energy, dcomplex **coeff, double *occupation, double chemical_potential);
void Calc_band_optical_noncol_1(OpenMXOpticalPairs pairs, double kx, double ky, double kz,
    int n, double *energy, dcomplex **coeff, double *occupation, double chemical_potential);

/* Shared by the two native cluster entry points. Inputs are borrowed only
   for the optical calculation. */
double OpenMX_ClusterOpticalSpinor(OpenMXChemicalPotentials *chemical,
    const OpenMXAtomicViews *atomic, const char *mode, int iteration,
    double *****hamiltonian, double *****imaginary, double ****overlap,
    const OpenMXLocalBasisViews *local_basis);

#endif
