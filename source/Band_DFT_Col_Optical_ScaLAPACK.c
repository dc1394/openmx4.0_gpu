/**********************************************************************
  Band_DFT_Col_Optical_ScaLAPACK.c:

  Band_DFT_Col_Optical_ScaLAPACK.c is a subroutine to calculate optical
  conductivities and dielectric functions based on a collinear DFT

  Log of Band_DFT_Col_Optical_ScaLAPACK.c:

     14/Sep./2018  Released by Yung-Ting Lee

***********************************************************************/

#include "openmx_optical.h"
#include "openmx_elpa_cpu.h"
#include "lapack_prototypes.h"
#include <math.h>
#include <string.h>

/* The process grid is unchanged across all k points, spins and passes
   assigned to this group. Only the Fortran solver needs the subcommunicators. */
typedef struct {
  OpenMXOpticalTile tile;
  MPI_Comm point;
  int rows, columns;
  int descriptor[9];
  double cutoff;
  double *overlap, *energy;
  dcomplex *x, *h, *c;
} OpticalGrid;

static void diagonalize(OpticalGrid *grid, int states, dcomplex *input,
                        double *energy, dcomplex *vectors)
{
  int n = grid->tile.orbitals;
  int stride = grid->descriptor[8];
  F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n,&states,input,&stride,energy,vectors,
      &stride,&grid->tile.grid.block,&grid->rows,&grid->columns);
}

/* All three products overwrite the requested rectangle (beta = 0). */
static void multiply(OpticalGrid *grid, char *op, int states, dcomplex *a, dcomplex *b, dcomplex *c)
{
  int n = grid->tile.orbitals, one = 1;
  int *desc = grid->descriptor;
  dcomplex alpha = {1.,0.}, beta = {0.,0.};
  F77_NAME(pzgemm,PZGEMM)(op,"N",&n,&states,&n,&alpha,a,&one,&one,desc,
                           b,&one,&one,desc,&beta,c,&one,&one,desc);
}

static void solve_point(OpticalGrid *grid, const OpenMXOpticalCalculation *calc,
                        const OpenMXSpinSpiralMesh *mesh, int spin, int k, int states)
{
  const int n = grid->tile.orbitals;
  OpenMX_OpticalBandMatrices(calc,mesh->coordinates[0][k],mesh->coordinates[1][k],
      mesh->coordinates[2][k],spin,grid->c,grid->h,&grid->tile.grid);

  diagonalize(grid,n,grid->c,grid->overlap,grid->x);
  if (!openmx_optical_scale_overlap(&grid->tile,grid->overlap,grid->x))
    OpenMX_Solver_Failure("invalid optical overlap eigenvectors");
  multiply(grid,"N",n,grid->h,grid->x,grid->c);
  multiply(grid,"C",n,grid->x,grid->c,grid->h);

  /* Each diagonal entry has exactly one owner. A single reduction supplies
     all decisions before any row or column is cleared. Reuse the eigenvalue
     buffer until the final diagonalization overwrites it. */
  if (!openmx_optical_shift_diagonal(&grid->tile,grid->overlap,grid->cutoff,grid->h,grid->energy) ||
      MPI_Allreduce(MPI_IN_PLACE,grid->energy,n,MPI_DOUBLE,MPI_SUM,grid->point) != MPI_SUCCESS ||
      !openmx_optical_decouple(&grid->tile,grid->energy,grid->h))
    OpenMX_Solver_Failure("cannot regularize the optical Hamiltonian");
  diagonalize(grid,states,grid->h,grid->energy,grid->c);
}

static int gather_columns(void *context, const dcomplex *send, int count, dcomplex *receive,
                          const int *counts, const int *offsets)
{
  const OpticalGrid *grid = context;
  return MPI_Allgatherv(send,count,MPI_DOUBLE,receive,counts,offsets,MPI_DOUBLE,
                        grid->point) == MPI_SUCCESS;
}

static void transitions(OpticalGrid *grid, const OpenMXOpticalCalculation *calc,
                        const OpenMXSpinSpiralMesh *mesh, int spin, int k,
                        const double *energies, double *occupation,
                        OpenMXOpticalPairs pairs, double mu)
{
  char error[256];
  OpenMXOpticalCoefficients coefficients;
  /* Transform only the prefix used by the response. Every process in this
     point group participates, including ranks without transition pairs. */
  multiply(grid,"N",pairs.states,grid->x,grid->c,grid->h);
  if (!openmx_optical_gather_coefficients(calc->owner,&grid->tile,pairs.states,grid->h,
      gather_columns,grid,&coefficients,error,sizeof(error))) OpenMX_Solver_Failure(error);
  for (int i=0; i<pairs.states; ++i) {
    const double x = (energies[i+1]-mu)*calc->beta;
    const double f = x < -30. ? 1. : x > 30. ? 0. : 1./(1.+exp(x));
    occupation[i] = (calc->spin_mode == 0 ? 2. : 1.)*f*mesh->weights[k];
  }
  OpenMX_OpticalTransitions(calc,pairs,mesh->coordinates[0][k],mesh->coordinates[1][k],
      mesh->coordinates[2][k],spin,grid->tile.orbitals,energies,coefficients,occupation,
      pairs.states,mu);
}

static double chemical_potential(const OpenMXOpticalCalculation *calc,
    const OpenMXSpinSpiralMesh *mesh, double charge, const double *eigen, int states)
{
  double lo = -10., hi = 10., mu = 0.;
  for (int iteration=0; iteration<2000; ++iteration) {
    mu = 0.5*(lo+hi);
    double occupied = 0.;
    for (int k=0; k<mesh->count; ++k) {
      for (int spin=0; spin<=calc->spin_mode; ++spin) {
        const double *level = eigen+((size_t)spin*mesh->count+k)*(states+1);
        for (int i=1; i<=states; ++i) {
          const double x = (level[i]-mu)*calc->beta;
          const double f = x <= -30. ? 1. : x >= 30. ? 0. : 1./(1.+exp(x));
          occupied += f*mesh->weights[k];
        }
      }
    }
    occupied = (calc->spin_mode == 0 ? 2. : 1.)*occupied/mesh->total_weight;
    const double difference = calc->core_charge-occupied-charge;
    if (fabs(difference) < 1.e-13) break;
    if (difference >= 0.) lo = mu;
    else hi = mu;
  }
  return mu;
}

double Band_DFT_Col_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k)
{
  double start, finish;
  dtime(&start);
  OpenMXSolverInvocation *owner = calc->owner;
  MPI_Comm world = calc->comm;
  const int rank = calc->rank, ranks = calc->ranks;
  const int n = calc->operators.orbitals;
  const int mode = calc->spin_mode;
  const double charge = calc->net_charge;
  const int states = openmx_optical_collinear_states(n,calc->core_charge-charge);
  if (!states) OpenMX_Solver_Failure("invalid collinear optical dimensions");
  const OpenMXSpinSpiralMesh mesh = OpenMX_OpticalMesh(calc,knum_i,knum_j,knum_k);
  const double sum_weights = mesh.total_weight;
  const int points = mesh.count;
  const OpenMXOpticalBandPlan plan = openmx_optical_band_plan(points,mode,ranks,rank);
  if (!plan.count) OpenMX_Solver_Failure("invalid collinear optical MPI partition");

  OpticalGrid grid = {0};
  grid.cutoff = Threshold_OLP_Eigen;
  grid.tile.orbitals = n;
  OpenMXOpticalDistribution *g = &grid.tile.grid;
  int point_rank, point_ranks, handle, context, max_rows, max_columns;
  MPI_Comm rows, columns;
  MPI_Comm_split(world,plan.group,rank,&grid.point);
  MPI_Comm_size(grid.point,&point_ranks);
  MPI_Comm_rank(grid.point,&point_rank);
  Set_BLACS_variables(grid.point,point_ranks,point_rank,n,n,&g->process_rows,&g->process_columns,
      &g->block,&g->row,&g->column,&g->local_rows,&g->local_columns,&handle,&context,
      &max_rows,&max_columns,grid.descriptor);
  MPI_Comm_split(grid.point,g->column,g->row,&rows);
  MPI_Comm_split(grid.point,g->row,g->column,&columns);
  grid.rows = MPI_Comm_c2f(rows);
  grid.columns = MPI_Comm_c2f(columns);

  /* The leading dimension is positive even on empty process rows. */
  grid.tile.elements = (size_t)g->local_rows*g->local_columns;
  const int ld = grid.descriptor[8], cols = g->local_columns > 0 ? g->local_columns : 1;
  grid.x = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Ss",ld,cols).values;
  grid.h = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Hs",ld,cols).values;
  grid.c = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Cs",ld,cols).values;
  grid.energy = OpenMX_Solver_Real(owner,"opt:band-energy",n);
  grid.overlap = OpenMX_Solver_Real(owner,"opt:band-overlap",n);
  const size_t stride = (size_t)states+1;
  double *eigen = OpenMX_Solver_RealView(owner,"opt:band-eigen",(size_t)(mode+1)*points,stride).values;
  const int last_spin = ranks == 1 ? mode : plan.spin;
  /* Store by global index, visiting the first response point last. Its
     eigenvectors survive the Fermi search even in a multi-point group.
     The charge and response sums below keep their original forward order. */
  for (int spin=last_spin; spin>=plan.spin; --spin) {
    for (int k=plan.first+plan.count-1; k>=plan.first; --k) {
      solve_point(&grid,calc,&mesh,spin,k,states);
      double *level = eigen+((size_t)spin*points+k)*stride;
      memcpy(level+1,grid.energy,(size_t)states*sizeof(double));
    }
  }
  for (int spin=0; spin<=mode; ++spin) {
    for (int k=0; k<points; ++k) {
      const int root = openmx_optical_band_root(points,mode,ranks,spin,k);
      double *level = eigen+((size_t)spin*points+k)*stride;
      if (MPI_Bcast(level+1,states,MPI_DOUBLE,root,world) != MPI_SUCCESS)
        OpenMX_Solver_Failure("cannot broadcast optical eigenvalues");
    }
  }

  const double original = chemical_potential(calc,&mesh,charge,eigen,states);
  const double mu = original+calc->shift;
  if (rank == Host_ID) {
    printf(" Chemical Potential + Shifted Chemical Potential = %8.5lf + %8.5lf = %8.5lf (eV)\n",
           original*calc->hartree_ev,calc->shift*calc->hartree_ev,mu*calc->hartree_ev);
    fflush(stdout);
  }
  int active = 0;
  for (int spin=0; spin<=mode; ++spin)
    for (int k=0; k<points; ++k)
      if (mesh.weights[k] > 0)
        active = OpenMX_OpticalExtend(active,eigen+((size_t)spin*points+k)*stride,states,
                                      mu,calc->beta,calc->window);
  const OpenMXOpticalPairs pairs = OpenMX_OpticalRange(world,active,states,point_rank,point_ranks);

  /* Reuse the retained eigensystem, replaying only subsequent points. */
  if (pairs.states) {
    double *occupation = OpenMX_Solver_Real(owner,"opt:occupations",pairs.states);
    for (int spin=plan.spin; spin<=last_spin; ++spin) {
      for (int k=plan.first; k<plan.first+plan.count; ++k) {
        if (spin != plan.spin || k != plan.first)
          solve_point(&grid,calc,&mesh,spin,k,states);
        transitions(&grid,calc,&mesh,spin,k,eigen+((size_t)spin*points+k)*stride,occupation,pairs,mu);
      }
    }
  }

  MPI_Comm_free(&rows);
  MPI_Comm_free(&columns);
  Cblacs_gridexit(context);
  Cfree_blacs_system_handle(handle);
  MPI_Comm_free(&grid.point);
  Calc_optical_2(calc,sum_weights);
  dtime(&finish);
  return finish-start;
}
