/**********************************************************************
  NabraMatrixElements.c:

    Assemble the gradient or position matrix elements used by
    the collinear and spinor optical solvers.

  Log of Calc_MME.c:

     28/June/2018  Released by YT Lee

***********************************************************************/

#include "openmx_optical.h"
#include "openmx_mpi_rows.h"
#include <string.h>

/* Each atom has a contiguous run of neighbor blocks, each block its
   own run of orbital pairs. Indices into the flat matrix count pairs. */
typedef struct {
  const int *atom_start;
  const OpenMXOpticalNeighbor *neighbors;
  int pairs, fields;
} OpenMXOpticalBlocks;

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
  OpenMXOpticalNeighbor *neighbors = OpenMX_Solver_Bytes(owner,"opt:neighbors",blocks,sizeof(*neighbors));
  for (int a=1; a<=atomnum; ++a) {
    const int rows = offset[a+1]-offset[a];
    for (int h=0; h<=FNAN[a]; ++h) {
      const int b = natn[a][h];
      if (b < 1 || b > atomnum) OpenMX_Solver_Failure("invalid optical neighbor atom");
      const int columns = offset[b+1]-offset[b];
      if (rows <= 0 || columns <= 0 || rows > INT_MAX/columns)
        OpenMX_Solver_Failure("invalid optical block dimensions");
      const int index = atoms[a]+h, cell = ncn[a][h];
      pairs[index] = rows*columns;
      OpenMXOpticalNeighbor *block = neighbors+index;
      *block = (OpenMXOpticalNeighbor){
        offset[a],offset[b],rows,columns,{atv_ijk[cell][1],atv_ijk[cell][2],atv_ijk[cell][3]},
        {0.0,0.0,0.0},0
      };
      if (calc->approach)
        for (int d=0; d<3; ++d)
          block->translation[d] = block->cell[0]*tv[1][d+1]+block->cell[1]*tv[2][d+1]+
                                  block->cell[2]*tv[3][d+1];
    }
  }
  const int total = openmx_optical_block_offsets(ranks,atomnum,blocks,G2ID+1,atoms+1,
                                                 pairs,first,last);
  if (total <= 0) OpenMX_Solver_Failure("invalid optical pair count or atom ownership");
  const int fields = openmx_optical_fields(calc->spin_mode,calc->approach,calc->operators.packing);
  if (!fields) OpenMX_Solver_Failure("invalid optical block layout");
  for (int i=0; i<blocks; ++i) neighbors[i].pair_offset = (size_t)pairs[i];
  return (OpenMXOpticalBlocks){atoms,neighbors,total,fields};
}

/* SCF storage may have a wider primitive stride than the optical basis.
   Only the direct (legacy) cluster entry receives separate native rows. */
static int copy_plane(const OpenMXElectronicMatrixView *view, size_t channel,
                      size_t atom, size_t neighbor, int rows, int columns,
                      double *const *native, double *out)
{
  if (view->values)
    return openmx_core_electronic_copy_block(view,channel,atom,neighbor,rows,columns,
                                              out,(size_t)rows*columns);
  if (!native) return 0;
  for (int i=0; i<rows; ++i)
    memcpy(out+(size_t)i*columns,native[i],(size_t)columns*sizeof(double));
  return 1;
}

/* Pack H and S beside the three optical components. Band calculations
   reuse these exact blocks in both diagonalization passes. */
static int pack_electronic(const OpenMXOpticalCalculation *calc, const OpenMXElectronicViews *input,
                           int m, int h, const double *center, const OpenMXOpticalGridBlock *block)
{
  const int rows = block->rows, columns = block->columns;
  const size_t size = (size_t)rows*columns;
  double *overlap = block->result+3*size;
  const int legacy = !input->fields[OPENMX_ELECTRONIC_OVERLAP].values;
  if (!copy_plane(&input->fields[OPENMX_ELECTRONIC_OVERLAP],0,m,h,rows,columns,
                  legacy ? input->OLP[0][m][h] : NULL,overlap)) return 0;

  /* Translate position moments once. Gradient components need no shift. */
  if (calc->approach) for (int i=0; i<rows; ++i) {
    for (int d=0; d<3; ++d) {
      double *row = block->result+((size_t)i*3+d)*columns;
      for (int j=0; j<columns; ++j) row[j] += center[d]*overlap[(size_t)i*columns+j];
    }
  }
  for (int s=0; s<calc->response.channels; ++s) {
    double *real = overlap+(1+s)*size;
    if (!copy_plane(&input->fields[OPENMX_ELECTRONIC_HAMILTONIAN],s,m,h,rows,columns,
                    legacy ? input->H[s][m][h] : NULL,real)) return 0;
    if (calc->spin_mode == 3 &&
        !copy_plane(&input->fields[OPENMX_ELECTRONIC_IMAGINARY_NONLOCAL],s,m,h,rows,columns,
                    legacy ? input->iHNL[s][m][h] : NULL,real+calc->response.channels*size)) return 0;
  }
  if (calc->spin_mode == 3 && calc->operators.packing != OPENMX_OPTICAL_CLUSTER) {
    /* The response consumes diagonal spin blocks. The band Hamiltonian
       also needs H_ud and, for SOC and related terms, its correction. */
    for (int s=2; s<4; ++s)
      if (!copy_plane(&input->fields[OPENMX_ELECTRONIC_HAMILTONIAN],s,m,h,rows,columns,
                      NULL,block->result+(6+s)*size)) return 0;
    if (calc->operators.packing == OPENMX_OPTICAL_BAND_COMPLEX &&
        !copy_plane(&input->fields[OPENMX_ELECTRONIC_IMAGINARY_NONLOCAL],2,m,h,rows,columns,
                    NULL,block->result+10*size)) return 0;
  }
  return 1;
}

static void displacements(int m, const double *center, int points, double *relative)
{
#pragma omp parallel for schedule(static)
  for (int p=0; p<points; ++p) {
    double r[4];
    Get_Grid_XYZ(GridListAtom[m][p],r);
    const double *cell = atv[CellListAtom[m][p]];
    for (int d=0; d<3; ++d) relative[3*(size_t)p+d] = r[d+1]+cell[d+1]-center[d];
  }
}

void OpenMX_AssembleOpticalBlocks(OpenMXOpticalCalculation *calc, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, const OpenMXElectronicViews *electronic)
{
  MPI_Comm comm = mpi_comm_level1;
  int ranks, rank;
  MPI_Comm_size(comm,&ranks);
  MPI_Comm_rank(comm,&rank);
  OpenMXSolverInvocation *owner = calc->owner;
  int *ranges = OpenMX_Solver_IntView(owner,"opt:block-ranges",4,ranks).values;
  int *first = ranges, *last = ranges+ranks;
  OpenMXOpticalBlocks blocks = plan_blocks(calc,ranks,first,last);
  const int *offset = calc->offset;
  const int position = calc->approach == 1;
  const int need_matrices = position || calc->operators.packing != OPENMX_OPTICAL_CLUSTER;
  if (need_matrices && (!electronic || (!electronic->fields[OPENMX_ELECTRONIC_OVERLAP].values &&
      (!electronic->OLP || !electronic->OLP[0] || !electronic->H ||
       (calc->spin_mode == 3 && !electronic->iHNL)))))
    OpenMX_Solver_Failure("missing optical matrix input");
  double *matrix = OpenMX_Solver_OverwriteView(owner,"opt:operators",blocks.pairs,blocks.fields).values;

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
    const int rows = position ? 1 : offset[a+1]-offset[a];
    if ((size_t)GridN_Atom[a] > SIZE_MAX/rows) OpenMX_Solver_Failure("optical grid too large");
    const size_t count = (size_t)GridN_Atom[a]*rows;
    if (capacity < count) capacity = count;
  }
  if (local != Matomnum) OpenMX_Solver_Failure("inconsistent local optical atom count");
  float *gradient = position ? NULL :
      OpenMX_Solver_Bytes(owner,"opt:gradient-grid",capacity,3*sizeof(float));
  double *relative = position ?
      OpenMX_Solver_OverwriteView(owner,"opt:displacements",capacity,3).values : NULL;

  for (int m=1; m<=Matomnum; ++m) {
    double start, finish;
    dtime(&start);
    const int a = M2G[m], rows = offset[a+1]-offset[a];
    const double *center = Gxyz[a]+1;
    if (position) displacements(m,center,GridN_Atom[a],relative);
    else OpenMX_OpticalGradient(owner,atomic,local_basis,contracted,m,rows,gradient);
    const OpenMXOpticalPositionGrid left = {
      relative,(size_t)GridN_Atom[a]*3,Orbs_Grid[m][0],atomic->species.orbitals[WhatSpecies[a]]
    };

    int failed = 0;
#pragma omp parallel for schedule(dynamic,1) reduction(|:failed)
    for (int h=0; h<=FNAN[a]; ++h) {
      const OpenMXOpticalNeighbor *neighbor = blocks.neighbors+blocks.atom_start[a]+h;
      const int b = natn[a][h], columns = neighbor->columns;
      const int owned = G2ID[b] == rank;
      const int points = NumOLG[m][h];
      /* truncation allocates one flat grid per local atom or halo block.
         A halo uses the overlap numbering directly. */
      const OpenMXOpticalGridBlock block = {
        rows,columns,points,GridN_Atom[a],owned ? GridN_Atom[b] : points,
        atomic->species.orbitals[WhatSpecies[b]],GListTAtoms1[m][h],
        owned ? GListTAtoms2[m][h] : NULL,gradient,
        owned ? Orbs_Grid[F_G2M[b]][0] : Orbs_Grid_FNAN[m][h][0],
        matrix+blocks.fields*neighbor->pair_offset,
        (size_t)blocks.fields*rows*columns,GridVol
      };
      const int valid = position ? openmx_optical_position_block(&block,&left)
                                 : openmx_optical_gradient_block(&block);
      failed |= !valid || (need_matrices && !pack_electronic(calc,electronic,m,h,center,&block));
    }
    if (failed) OpenMX_Solver_Failure("invalid optical matrix or grid overlap");
    dtime(&finish);
    time_per_atom[a] += finish-start;
  }

  /* MPI displacements are relative to each byte window. No full-size
     packing or receive buffer, including for empty ranks. */
  if (OpenMX_AllgatherRows(matrix,blocks.pairs,blocks.fields*sizeof(double),first,last,ranks,
          ranges+2*(size_t)ranks,ranges+3*(size_t)ranks,INT_MAX,comm) != MPI_SUCCESS)
    OpenMX_Solver_Failure("cannot gather optical operator blocks");
  calc->block_start = blocks.atom_start+1;
  calc->operators = (OpenMXOpticalOperators){
    offset[atomnum+1],calc->spin_mode,calc->approach,blocks.neighbors,
    (size_t)blocks.atom_start[atomnum+1],
    matrix,(size_t)blocks.pairs*blocks.fields,calc->operators.packing
  };
}
