#ifndef OPENMX_OPTICAL_H
#define OPENMX_OPTICAL_H

#include "openmx_common.h"
#include "openmx_core_optical.h"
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

/* Each atom has a contiguous run of neighbor blocks, each block its
   own run of orbital pairs. Indices into the flat matrix count pairs. */
typedef struct {
  const int *atom_start, *pair_start;
  int pairs, fields;
  const double *data;
} OpenMXOpticalBlocks;

static inline size_t OpenMX_OpticalBlockOffset(const OpenMXOpticalBlocks *layout,
                                               int atom, int neighbor)
{
  return (size_t)layout->pair_start[layout->atom_start[atom]+neighbor];
}

/* Borrowed by the native solvers for one optical invocation. Atom offsets
   use one-based atom indices and zero-based orbital indices. */
typedef struct {
  OpenMXSolverInvocation *owner;
  OpenMXOpticalResponse response;
  OpenMXOpticalBlocks blocks;
  const int *offset;
  int spin_mode, approach;
  double beta, hartree_ev, window, shift;
} OpenMXOpticalCalculation;

/* Each block starts with [row][axis][column] for the gradient or
   position. In the position path this is followed by the overlap, the
   real Hamiltonians and (spinors only) the imaginary Hamiltonians, each
   a row-major matrix. Only the spin-diagonal channels enter the response. */
typedef struct {
  const double *vectors, *overlap, *hamiltonian, *imaginary;
} OpenMXOpticalOperator;

static inline OpenMXOpticalOperator OpenMX_OpticalOperator(const OpenMXOpticalCalculation *calc,
    int atom, int neighbor, int spin, size_t elements)
{
  const OpenMXOpticalBlocks *blocks = &calc->blocks;
  const double *values = blocks->data+blocks->fields*OpenMX_OpticalBlockOffset(blocks,atom,neighbor);
  OpenMXOpticalOperator op = {.vectors=values};
  if (calc->approach) {
    op.overlap = values+3*elements;
    op.hamiltonian = op.overlap+(1+spin)*elements;
    if (calc->spin_mode == 3) op.imaginary = op.hamiltonian+calc->response.channels*elements;
  }
  return op;
}

void Initialize_optical(OpenMXSolverInvocation *owner, int spin_mode, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic,
    OpenMXOpticalCalculation *calc);
void OpenMX_AssembleOpticalBlocks(OpenMXOpticalCalculation *calc, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic);
void OpenMX_OpticalGradient(OpenMXSolverInvocation *owner, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, int local, int columns,
    float *gradient);
void Calc_band_optical_col_1(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs,
    double kx, double ky, double kz, int spin, int n, double *energy, dcomplex **coeff,
    double *occupation, double chemical_potential);
void Calc_band_optical_noncol_1(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs,
    double kx, double ky, double kz, int n, double *energy, dcomplex **coeff,
    double *occupation, double chemical_potential);
void Calc_optical_2(const OpenMXOpticalCalculation *calc, double sum_weights);

double Band_DFT_Col_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, int SCF_iter, int knum_i, int knum_j, int knum_k,
    double *****nh, double ****CntOLP, int *MP, int *order_GA, double *ko, double *koS,
    double *H1, double *S1, double *CDM1, dcomplex **H);

double Band_DFT_NonCol_Optical(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, int SCF_iter, double *koS, dcomplex **S,
    int knum_i, int knum_j, int knum_k, double *****nh, double *****ImNL, double ****CntOLP);

double Cluster_DFT_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, const char *mode, int SCF_iter, double **Cluster_ko,
    double *****nh, double *****ImNL, double ****OLP0, int myworld1, int *NPROCS_WD1,
    int *Comm_World_StartID1, MPI_Comm *MPI_CommWD1, int *is2, int *ie2,
    double *Ss, double *Cs, double *Hs, double **EVec1);

double OpenMX_ClusterOpticalSpinor(const OpenMXOpticalCalculation *calc,
    const OpenMXAtomicViews *atomic, const char *mode, int iteration,
    double *****hamiltonian, double *****imaginary, double ****overlap);

#endif
