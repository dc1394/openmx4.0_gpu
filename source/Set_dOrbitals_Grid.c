/**********************************************************************
  Set_dOrbitals_Grid.c:

   Set_dOrbitals_Grid.c is a subroutine to calculate the value of basis
   functions on each grid point.

  Log of Set_dOrbitals_Grid_ByFukuda.c:

     30/Dec/2014  Released by M.Fukuda

     29/May/2018  Modified by YT Lee
                    for calculating momentum matrix elements

***********************************************************************/
#include "openmx_common.h"
#include "openmx_optical.h"
#include "openmx_orbitals.h"

typedef struct {
  const OpenMXAtomicViews *atomic;
  const OpenMXLocalBasisViews *basis;
  int contracted;
} OpticalGridInput;

/* A local grid uses consecutive points. A halo block selects the central
   atom's overlap points and translates their coordinates to the neighbor.
   The orbital grid has the primitive row stride even for a contracted basis. */
typedef struct {
  int local, species, points, columns;
  const int *grid, *cells, *index;
  const double *center, *translation;
  Type_Orbs_Grid *values;
  float *gradient;
} OpticalGridRows;

static void sample_grid(OpenMXSolverInvocation *owner, const OpticalGridInput *input,
                        const OpticalGridRows *rows)
{
  if (!rows->points) return;
  const OpenMXAtomicViews *atomic = input->atomic;
  const int stride = atomic->species.orbitals[rows->species];
  if (rows->points < 0 || rows->columns <= 0 || rows->columns > stride ||
      (!rows->values && !rows->gradient)) OpenMX_Solver_Failure("invalid optical grid shape");

#pragma omp parallel
  {
    OpenMXOrbitalBuffers buffer;
    OpenMX_Solver_Orbitals(owner,"opt:radial",(int)atomic->orbitals.extent[1]-1,
                           (int)atomic->orbitals.extent[2],1,&buffer);
    double *v = OpenMX_Solver_OverwriteView(owner,"opt:orbital",4,stride).values;
    const OpenMXOrbitalComponents result = {v,v+stride,v+2*(size_t)stride,v+3*(size_t)stride};
#pragma omp for schedule(static)
    for (int p=0; p<rows->points; ++p) {
      const int q = rows->index ? rows->index[p] : p;
      const double *cell = atv[rows->cells[q]];
      double r[4];
      Get_Grid_XYZ(rows->grid[q],r);
      for (int d=1; d<=3; ++d) {
        r[d] = r[d]+cell[d]-rows->center[d];
        if (rows->translation) r[d] -= rows->translation[d];
      }
      if (input->contracted)
        Get_Cnt_dOrbitals_gradient(atomic,rows->local,r[1],r[2],r[3],result,buffer,
                                   OPENMX_ORBITAL_POSITION,input->basis);
      else
        Get_dOrbitals_gradient(atomic,rows->species,r[1],r[2],r[3],result,buffer,
                               OPENMX_ORBITAL_POSITION);
      if (rows->values) {
        Type_Orbs_Grid *values = rows->values+(size_t)p*stride;
        for (int i=0; i<rows->columns; ++i) values[i] = (Type_Orbs_Grid)result.value[i];
      }
      if (rows->gradient) {
        const size_t n = rows->columns;
        float *gradient = rows->gradient+(size_t)p*3*n;
        for (int i=0; i<rows->columns; ++i) {
          gradient[i] = (float)result.dx[i];
          gradient[n+i] = (float)result.dy[i];
          gradient[2*n+i] = (float)result.dz[i];
        }
      }
    }
  }
}

static int fill_optical_grid(OpenMXSolverInvocation *owner, void *data, double *elapsed)
{
  const OpticalGridInput *input = data;
  const OpenMXSpeciesViews *species = &input->atomic->species;
  const int *width = input->contracted ? species->contracted_orbitals : species->orbitals;
  int rank;
  MPI_Comm_rank(mpi_comm_level1,&rank);
  double start, finish;
  dtime(&start);

  for (int m=1; m<=Matomnum; ++m) {
    const int a = M2G[m], s = WhatSpecies[a];
    const OpticalGridRows rows = {m,s,GridN_Atom[a],width[s],
        GridListAtom[m],CellListAtom[m],NULL,Gxyz[a],NULL,Orbs_Grid[m][0],NULL};
    double before, after;
    dtime(&before);
    sample_grid(owner,input,&rows);
    dtime(&after);
    time_per_atom[a] += after-before;
  }
  for (int m=1; m<=Matomnum; ++m) {
    const int a = M2G[m];
    for (int h=0; h<=FNAN[a]; ++h) {
      const int b = natn[a][h];
      if (G2ID[b] == rank) continue;
      const int s = WhatSpecies[b];
      const OpticalGridRows rows = {F_G2M[b],s,NumOLG[m][h],width[s],
          GridListAtom[m],CellListAtom[m],GListTAtoms1[m][h],Gxyz[b],atv[ncn[a][h]],
          Orbs_Grid_FNAN[m][h][0],NULL};
      sample_grid(owner,input,&rows);
    }
  }
  dtime(&finish);
  *elapsed = finish-start;
  return 1;
}

double Set_dOrbitals_Grid(const OpenMXAtomicViews *atomic, int contracted,
                          const OpenMXLocalBasisViews *local_basis)
{
  OpticalGridInput input = {atomic,local_basis,contracted};
  return OpenMX_Solver_Run(fill_optical_grid,&input);
}

/* One atom at a time, with no writes to the SCF orbital grid. Reuse the
   caller's buffer for all three components, rounded exactly as Orbs_Grid. */
void OpenMX_OpticalGradient(OpenMXSolverInvocation *owner, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, int contracted, int local, int columns,
    float *gradient)
{
  const OpticalGridInput input = {atomic,local_basis,contracted};
  const int a = M2G[local];
  const OpticalGridRows rows = {local,WhatSpecies[a],GridN_Atom[a],columns,
      GridListAtom[local],CellListAtom[local],NULL,Gxyz[a],NULL,NULL,gradient};
  sample_grid(owner,&input,&rows);
}
