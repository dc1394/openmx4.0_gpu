/**********************************************************************
  NabraMatrixElements.c:

    NabraMatrixElements.c is a subroutine to calculate
    < PAO(atom i, orbital alpha) | nabla | PAO(atom j, orbital beta) >

  Log of Calc_MME.c:

     28/June/2018  Released by YT Lee

***********************************************************************/

#include "openmx_optical.h"
#include "openmx_mpi_rows.h"

/* All ranks have the same global neighbor list. Build offsets in that
   order, with each rank's orbital pairs in a single contiguous segment. */
static OpenMXOpticalBlocks plan_blocks(const OpenMXOpticalCalculation *calc, int ranks,
                                       int *first, int *last)
{
  OpenMXSolverInvocation *owner = calc->owner;
  const int *offset = calc->offset;
  int *atoms = OpenMX_Solver_Int(owner,"opt:block-start",(size_t)atomnum+2);
  atoms[1] = 0;
  for (int a=1; a<=atomnum; ++a) {
    if (FNAN[a] < 0 || FNAN[a] >= INT_MAX-atoms[a])
      OpenMX_Solver_Failure("invalid optical neighbor count");
    atoms[a+1] = atoms[a]+FNAN[a]+1;
  }
  const int blocks = atoms[atomnum+1];
  int *pairs = OpenMX_Solver_Int(owner,"opt:pair-start",blocks);
  for (int a=1; a<=atomnum; ++a) {
    const int rows = offset[a+1]-offset[a];
    for (int h=0; h<=FNAN[a]; ++h) {
      const int b = natn[a][h];
      if (b < 1 || b > atomnum) OpenMX_Solver_Failure("invalid optical neighbor atom");
      const int columns = offset[b+1]-offset[b];
      if (rows <= 0 || columns <= 0 || rows > INT_MAX/columns)
        OpenMX_Solver_Failure("invalid optical block dimensions");
      pairs[atoms[a]+h] = rows*columns;
    }
  }
  const int total = openmx_optical_block_offsets(ranks,atomnum,blocks,G2ID+1,atoms+1,
                                                 pairs,first,last);
  if (total <= 0) OpenMX_Solver_Failure("invalid optical pair count or atom ownership");
  return (OpenMXOpticalBlocks){atoms,pairs,total};
}

void Calc_NabraMatrixElements(OpenMXOpticalCalculation *calc, const OpenMXAtomicViews *atomic,
                              const OpenMXLocalBasisViews *local_basis, int contracted)
{
  MPI_Comm comm = mpi_comm_level1;
  int ranks, rank;
  MPI_Comm_size(comm,&ranks);
  MPI_Comm_rank(comm,&rank);
  OpenMXSolverInvocation *owner = calc->owner;
  int *ranges = OpenMX_Solver_IntView(owner,"opt:gradient-ranges",4,ranks).values;
  int *first = ranges, *last = ranges+ranks;
  const OpenMXOpticalBlocks blocks = plan_blocks(calc,ranks,first,last);
  const int *offset = calc->offset;
  double *matrix = OpenMX_Solver_OverwriteView(owner,"opt:gradient",blocks.pairs,3).values;

  /* Bound scratch by the largest local atom, including on ranks with
     dissimilar species. Never replicate a derivative grid for every atom. */
  size_t capacity = 1;
  int local = 0;
  for (int a=1; a<=atomnum; ++a) {
    if (G2ID[a] != rank) continue;
    const int m = F_G2M[a];
    if (m < 1 || m > Matomnum || M2G[m] != a || GridN_Atom[a] < 0)
      OpenMX_Solver_Failure("invalid local optical atom");
    ++local;
    const int rows = offset[a+1]-offset[a];
    if ((size_t)GridN_Atom[a] > SIZE_MAX/rows) OpenMX_Solver_Failure("optical grid too large");
    const size_t count = (size_t)GridN_Atom[a]*rows;
    if (capacity < count) capacity = count;
  }
  if (local != Matomnum) OpenMX_Solver_Failure("inconsistent local optical atom count");
  float *gradient = OpenMX_Solver_Bytes(owner,"opt:gradient-grid",capacity,3*sizeof(float));

  for (int m=1; m<=Matomnum; ++m) {
    double start, finish;
    dtime(&start);
    const int a = M2G[m], rows = offset[a+1]-offset[a];
    OpenMX_OpticalGradient(owner,atomic,local_basis,contracted,m,rows,gradient);

    int failed = 0;
#pragma omp parallel for schedule(dynamic,1) reduction(|:failed)
    for (int h=0; h<=FNAN[a]; ++h) {
      const int b = natn[a][h], columns = offset[b+1]-offset[b];
      const int owned = G2ID[b] == rank;
      const int points = NumOLG[m][h];
      /* truncation allocates one flat grid per local atom or halo block.
         A halo uses the overlap numbering directly. */
      const OpenMXOpticalGradientBlock block = {
        rows,columns,points,GridN_Atom[a],owned ? GridN_Atom[b] : points,
        atomic->species.orbitals[WhatSpecies[b]],GListTAtoms1[m][h],
        owned ? GListTAtoms2[m][h] : NULL,gradient,
        owned ? Orbs_Grid[F_G2M[b]][0] : Orbs_Grid_FNAN[m][h][0],
        matrix+3*OpenMX_OpticalBlockOffset(&blocks,a,h),(size_t)3*rows*columns,GridVol
      };
      failed |= !openmx_optical_gradient_block(&block);
    }
    if (failed) OpenMX_Solver_Failure("invalid optical grid overlap");
    dtime(&finish);
    time_per_atom[a] += finish-start;
  }

  /* MPI displacements are relative to each byte window. No full-size
     packing or receive buffer, including for empty ranks. */
  if (OpenMX_AllgatherRows(matrix,blocks.pairs,3*sizeof(double),first,last,ranks,
          ranges+2*(size_t)ranks,ranges+3*(size_t)ranks,INT_MAX,comm) != MPI_SUCCESS)
    OpenMX_Solver_Failure("cannot gather optical gradient blocks");
  calc->blocks = blocks;
  calc->gradient = matrix;
}
