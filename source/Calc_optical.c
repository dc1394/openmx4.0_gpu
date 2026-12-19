/**********************************************************************
  Calc_optical.c:

     Calc_optical.c is a subroutine to calculate electric conductivity
     and dielectric function, and related optical properties.

  Log of Calc_optical.c:

     3/September/2018  Released by YT Lee 
    16/December /2019  Updated  by YT Lee
    30/July     /2021  Updated  by YT Lee
      (1) Update the code of optical calculations in collinear case. [1,2]
      (2) Add a function to calculate optical properties of a material
      in the non-collinear case by [2].
      (3) Remove a redundant option of matieral's type (metal/insulator).

  References:
  [1] PRB 102 (7), 143251 (2020) for collinear case (numerical approach).
  [2] PRB 98 (11), 115115 (2018) for collinear and non-collinear cases.

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "openmx_common.h"
#include "openmx_optical.h"
#include "mpi.h"

void Initialize_optical(OpenMXSolverInvocation *owner, int spin_mode, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic,
    OpenMXOpticalCalculation *calc)
{
  char error[256];
  *calc = (OpenMXOpticalCalculation){.owner=owner};
  calc->spin_mode = spin_mode;
  calc->approach = spin_mode == 3 ? 1 : CDDF_approach;
  calc->beta = Beta;
  calc->hartree_ev = eV2Hartree;
  const double range = (CDDF_max_eV-CDDF_min_eV)/calc->hartree_ev;
  calc->window = range+CDDF_AddMaxE/calc->hartree_ev;
  calc->shift = CDDF_Shift_ChemP;
  if (calc->approach != 0 && calc->approach != 1)
    OpenMX_Solver_Failure("CDDF.approach must be 0 or 1");
  if (!openmx_optical_response_init(owner,spin_mode,CDDF_freq_grid_number,
      range,CDDF_FWHM/calc->hartree_ev,
      &calc->response,error,sizeof(error))) OpenMX_Solver_Failure(error);

  if (atomnum < 1 || atomnum > INT_MAX-2) OpenMX_Solver_Failure("invalid optical atom count");
  int *offset = OpenMX_Solver_Int(owner,"opt:offset",(size_t)atomnum+2);
  offset[1] = 0;
  const int limit = (INT_MAX-2)/(spin_mode == 3 ? 2 : 1);
  for (int a=1; a<=atomnum; ++a) {
    const int count = atomic->species.contracted_orbitals[WhatSpecies[a]];
    if (count < 0 || count > limit-offset[a]) OpenMX_Solver_Failure("invalid optical basis size");
    offset[a+1] = offset[a]+count;
  }
  calc->offset = offset;
  OpenMX_AssembleOpticalBlocks(calc,atomic,local_basis,contracted,electronic);
}

static void Print_optical(const OpenMXOpticalCalculation *calc)
{
  char error[1024];
  if (!openmx_optical_write(&calc->response,calc->hartree_ev,filepath,filename,error,sizeof(error)))
    OpenMX_Solver_Failure(error);
}

static void dispatch_columns(int tasks, void (*work)(void *,int), void *context)
{
#pragma omp parallel for schedule(static) if(tasks > 1)
  for (int j=0; j<tasks; ++j) work(context,j);
}

void OpenMX_OpticalTransitions(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs,
    double kx, double ky, double kz, int spin, int orbitals, const double *energy,
    OpenMXOpticalCoefficients coefficients, const double *occupation, int levels, double mu)
{
  char error[256];
  if (orbitals != calc->operators.orbitals*(calc->spin_mode == 3 ? 2 : 1) || levels < 0)
    OpenMX_Solver_Failure("inconsistent optical basis");
  const OpenMXOpticalTransitions input = {
    pairs,spin,{kx,ky,kz},calc->beta,mu,energy+1,occupation,(size_t)levels,coefficients
  };
  if (!openmx_optical_accumulate(calc->owner,&calc->operators,&input,&calc->response,
                                  dispatch_columns,error,sizeof(error)))
    OpenMX_Solver_Failure(error);
}

void Calc_optical_2(const OpenMXOpticalCalculation *calc, double sum_weights)
{
  const OpenMXOpticalResponse *r = &calc->response;
  if (!openmx_optical_scale(r,Cell_Volume,sum_weights))
    OpenMX_Solver_Failure("invalid optical cell volume or k-point weight");

  int rank;
  MPI_Comm_rank(mpi_comm_level1,&rank);
  /* An integral number of complex pairs per chunk, even with int counts. */
  for (size_t i=0; i<r->size; ) {
    const size_t count = r->size-i > INT_MAX/2 ? INT_MAX/2 : r->size-i;
    dcomplex *chunk = r->values+i;
    if (MPI_Reduce(rank == Host_ID ? MPI_IN_PLACE : chunk,rank == Host_ID ? chunk : NULL,
                   (int)(2*count),MPI_DOUBLE,MPI_SUM,Host_ID,mpi_comm_level1) != MPI_SUCCESS)
      OpenMX_Solver_Failure("optical reduction failed");
    i += count;
  }
  if (rank == Host_ID) {
    if (!openmx_optical_extrapolate(r)) OpenMX_Solver_Failure("invalid optical grid");
    Print_optical(calc);
  }
}
