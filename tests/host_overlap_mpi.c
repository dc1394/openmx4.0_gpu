/* Exercise the native host fallback while a GPU eigensolver is selected.
   The index of the first distributed ELPA2 case is deliberately exact. */
#include "openmx_common.h"
#include <math.h>
#include <stdio.h>

static int solve(int solver)
{
  enum { n = 100 };
  double matrix[n+1][n+1] = {{0}}, *rows[n+1], eigen[n+1] = {0};
  for (int i=0; i<=n; ++i) rows[i] = matrix[i];
  for (int i=1; i<=n; ++i) {
    matrix[i][i] = 2.0;
    if (i<n) matrix[i][i+1] = matrix[i+1][i] = -1.0;
  }
  scf_eigen_lib_flag = solver;
  Eigen_PReHH(mpi_comm_level1,rows,eigen,n,n,1);
  for (int j=1; j<=n; ++j) {
    const double expected = 2.0-2.0*cos(j*acos(-1.0)/(n+1));
    if (!(fabs(eigen[j]-expected) < 1.e-10)) {
      fprintf(stderr,"solver %d eigenvalue %d: %.16g, expected %.16g\n",solver,j,eigen[j],expected);
      return 1;
    }
    double norm = 0.0;
    for (int i=1; i<=n; ++i) {
      const double v = rows[i][j];
      const double av = 2.0*v-(i>1 ? rows[i-1][j] : 0.0)-(i<n ? rows[i+1][j] : 0.0);
      norm += v*v;
      if (!(fabs(av-eigen[j]*v) < 1.e-10)) return 1;
    }
    if (!(fabs(norm-1.0) < 1.e-10)) return 1;
  }
  return 0;
}

int main(int argc, char **argv)
{
  int provided, ranks, failed, any;
  MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  mpi_comm_level1 = MPI_COMM_WORLD;
  MPI_Comm_size(mpi_comm_level1,&ranks);
  failed = ranks < 2;
  failed |= solve(ELPA2);
  failed |= solve(GPUSOLVER);
  MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
  MPI_Finalize();
  return any;
}
