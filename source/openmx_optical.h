#ifndef OPENMX_OPTICAL_H
#define OPENMX_OPTICAL_H

#include "openmx_common.h"
#include "openmx_core_optical.h"
#include "openmx_core_optical_settings.h"
#include "openmx_solver_workspace.h"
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

/* Borrowed by the native solvers for one optical invocation. Atom offsets
   use one-based atom indices and zero-based orbital indices. */
typedef struct {
  OpenMXSolverInvocation *owner;
  MPI_Comm comm; /* Borrowed for the duration of the invocation. */
  int rank, ranks, verbosity;
  OpenMXOpticalResponse response;
  OpenMXOpticalOperators operators;
  const int *offset, *block_start;
  int atoms, spin_mode, approach;
  double core_charge, net_charge;
  double beta, hartree_ev, window, shift;
} OpenMXOpticalCalculation;

void Initialize_optical(OpenMXSolverInvocation *owner, const OpenMXIoOptical *settings,
    int spin_mode, OpenMXOpticalPacking packing, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic,
    OpenMXOpticalCalculation *calc);
void OpenMX_AssembleOpticalBlocks(OpenMXOpticalCalculation *calc, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic);
void OpenMX_OpticalGradient(OpenMXSolverInvocation *owner, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, int local, int columns,
    float *gradient);
void OpenMX_OpticalTransitions(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs,
    double kx, double ky, double kz, int spin, int orbitals, const double *energy,
    OpenMXOpticalCoefficients coefficients, const double *occupation, int levels, double mu);
void Calc_optical_2(const OpenMXOpticalCalculation *calc, double sum_weights);

OpenMXSpinSpiralMesh OpenMX_OpticalMesh(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k);
void OpenMX_OpticalBandMatrices(const OpenMXOpticalCalculation *calc, double k1, double k2, double k3,
    int spin, dcomplex *s, dcomplex *h, const OpenMXOpticalDistribution *distribution);
double Band_DFT_Col_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k);
double Band_DFT_NonCol_Optical(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k);

double Cluster_DFT_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, const char *mode, int SCF_iter, double **Cluster_ko,
    double *****nh, double *****ImNL, double ****OLP0, int myworld1, int *NPROCS_WD1,
    int *Comm_World_StartID1, MPI_Comm *MPI_CommWD1, int *is2, int *ie2,
    double *Ss, double *Cs, double *Hs, double **EVec1);

double OpenMX_ClusterOpticalSpinor(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, const char *mode, int iteration,
    double *****hamiltonian, double *****imaginary, double ****overlap);

#endif
