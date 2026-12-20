/* Exercise the native host fallback while a GPU eigensolver is selected.
   The index of the first distributed ELPA2 case is deliberately exact. */
#include "openmx_common.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* The same upper triangle is read through three different C interfaces.
   Krylov overwrites the beginning of its padded input with packed columns. */
static int symmetric(int n, int wanted, int layout)
{
  enum { stride=53 };
  double a[stride*stride], before[stride*stride], *rows[stride], w[stride];
  const int offset=layout==2 ? 0 : 1;
  for (int i=0; i<stride; ++i) {
    rows[i]=a+i*stride;
    w[i]=-123;
  }
  for (int i=0; i<stride*stride; ++i) a[i]=-456;
  for (int i=0; i<n; ++i)
    for (int j=0; j<n; ++j) {
      const int pos=layout==2 ? i*n+j : (i+1)*stride+j+1;
      a[pos]=i>j ? NAN : i==j ? 2 : j==i+1 ? -1 : 0;
    }
  memcpy(before,a,sizeof(a));
  scf_eigen_lib_flag=GPUSOLVER;
  if (!layout) Eigen_lapack_cpu(rows,w,n,wanted);
  else if (layout==1) Eigen_lapack2(a,stride,w,n,wanted);
  else Eigen_lapack3(a,w,n,wanted);
  for (int i=0; i<stride; ++i)
    if ((i<offset || i>=offset+wanted) && w[i]!=-123) return 1;
  for (int i=0; i<stride*stride; ++i) {
    const int result=layout ? i<n*wanted :
      i/stride>=1 && i/stride<=n && i%stride>=1 && i%stride<=wanted;
    if (!result && memcmp(a+i,before+i,sizeof(double))) return 1;
  }
  for (int j=0; j<wanted; ++j) {
    const double lambda=w[j+offset], expected=2-2*cos((j+1)*acos(-1.0)/(n+1));
    if (!(fabs(lambda-expected)<1.e-12)) return 1;
    const double *q=layout ? a+j*n : rows[1]+j+1;
    const int step=layout ? 1 : stride;
    double norm=0;
    for (int i=0; i<n; ++i) {
      double r=(2-lambda)*q[i*step];
      if (i) r-=q[(i-1)*step];
      if (i+1<n) r-=q[(i+1)*step];
      if (!(fabs(r)<1.e-12)) return 1;
      norm+=q[i*step]*q[i*step];
    }
    if (!(fabs(norm-1)<1.e-12)) return 1;
  }
  return 0;
}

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

/* Known spectra exercise both a tridiagonal matrix and a dense Householder
   similarity of diag(1,...,n). A diagonal unitary phase rotates the complex
   problem without changing the spectrum. The third case rotates triply
   degenerate eigenvalues with an orthogonal sine transform. */
enum { order=24 };

static dcomplex coefficient(int i, int j, int real, int dense)
{
  double a;
  if (dense==2) {
    const double theta=acos(-1.0)/(order+1);
    a=0;
    for (int k=1; k<=order; ++k)
      a+=2.0*(1+(k-1)/3)*sin(i*k*theta)*sin(j*k*theta)/(order+1);
  }
  else if (dense) {
    const double c=2.0/order;
    a=(i==j ? i : 0) - c*(i+j) + c*(order+1);
  }
  else {
    a=(i==j ? 2.0 : (i==j-1 || i==j+1 ? 1.0 : 0.0));
  }
  switch (real ? 0 : (j-i+4*order)%4) {
    case 1: return (dcomplex){0,a};
    case 2: return (dcomplex){-a,0};
    case 3: return (dcomplex){0,-a};
    default: return (dcomplex){a,0};
  }
}

static int householder(int rank, int ranks, int wanted, int real, int dense, int method, int broadcast)
{
  double r[order+1][order+1]={{0}}, *rr[order+1], w[order+2];
  dcomplex z[order+1][order+1]={{{0}}}, *zr[order+1];
  for (int i=0; i<=order; ++i) {
    rr[i]=r[i];
    zr[i]=z[i];
    if (!i) continue;
    for (int j=1; j<=order; ++j) {
      z[i][j]=coefficient(i,j,real,dense);
      r[i][j]=z[i][j].r;
    }
  }
  for (int j=0; j<order+2; ++j) w[j]=-12.0;
  scf_eigen_lib_flag=0;
  dste_flag=method;
  if (real) Eigen_PReHH(mpi_comm_level1,rr,w,order,wanted,broadcast);
  else Eigen_PHH(mpi_comm_level1,zr,w,order,wanted,broadcast);

  const int first=wanted<ranks ? rank+1 : rank*wanted/ranks+1;
  const int last=wanted<ranks ? rank+1 : (rank+1)*wanted/ranks;
  int failed=w[0]!=-12.0 || w[wanted+1]!=-12.0;
  for (int k=1; k<=wanted; ++k) {
    double expected=dense==2 ? 1+(k-1)/3 : dense ? k : 2.0-2.0*cos(k*acos(-1.0)/(order+1));
    failed |= !(fabs(w[k]-expected)<1.e-10);
    if (!broadcast && (k<first || k>last)) continue;
    double norm=0, residual=0;
    for (int i=1; i<=order; ++i) {
      dcomplex v=real ? (dcomplex){r[i][k],0} : z[i][k];
      double x=-w[k]*v.r, y=-w[k]*v.i;
      for (int j=1; j<=order; ++j) {
        dcomplex a=coefficient(i,j,real,dense);
        dcomplex u=real ? (dcomplex){r[j][k],0} : z[j][k];
        x+=a.r*u.r-a.i*u.i;
        y+=a.r*u.i+a.i*u.r;
      }
      norm+=v.r*v.r+v.i*v.i;
      residual+=x*x+y*y;
    }
    failed |= !(fabs(norm-1)<1.e-10 && sqrt(residual)<1.e-10);
    for (int j=broadcast ? 1 : first; j<k; ++j) {
      double x=0, y=0;
      for (int i=1; i<=order; ++i) {
        dcomplex v=real ? (dcomplex){r[i][k],0} : z[i][k];
        dcomplex u=real ? (dcomplex){r[i][j],0} : z[i][j];
        x+=u.r*v.r+u.i*v.i;
        y+=u.r*v.i-u.i*v.r;
      }
      failed |= !(hypot(x,y)<1.e-10);
    }
  }
  if (failed)
    fprintf(stderr,"rank %d, method %d, %s, dense %d, states %d, broadcast %d failed\n",
            rank,method,real ? "real" : "complex",dense,wanted,broadcast);
  return failed;
}

/* Exercise the actual native bisection callbacks, including timing reduction
   with non-owner contributions and ranks with no atoms. */
static int atom_partition(int rank, int ranks)
{
  enum { limit = 13 };
  double x[limit+1][4] = {{0}}, *rows[limit+1] = {NULL};
  int failed = 0, expected[limit+1];
  char error[256];
  OpenMXCoreContext *core = openmx_core_create_host(error,sizeof(error));
  if (!core) {
    fprintf(stderr,"rank %d, atom partition context: %s\n",rank,error);
    MPI_Abort(mpi_comm_level1,1);
    return 1;
  }
  Gxyz=rows;
  for (int i=1; i<=limit; ++i) {
    rows[i]=x[i];
    x[i][1]=i%3; x[i][2]=i%5; x[i][3]=i/5;
  }
  for (int n=1; n<=limit; n+=2) {
    atomnum=n;
    Solver=n<=ranks ? 11 : 5;
    for (int step=1; step<=3; ++step) {
      Set_Allocate_Atom2CPU(core,step,step>1);
      const OpenMXAtomPartition *p=openmx_core_atom_partition(core);
      int local=0, largest=0, total=0;
      for (int i=1; i<=n; ++i) {
        if (step==1) expected[i]=G2ID[i];
        if (step==2) failed |= G2ID[i]!=expected[i];
        failed |= G2ID[i]<0 || G2ID[i]>=ranks || time_per_atom[i]!=0;
        if (G2ID[i]==rank) {
          ++local;
          failed |= local>Matomnum || M2G[local]!=i;
        }
        /* Ignore halo contributions even when they dwarf all owner times. */
        time_per_atom[i]=G2ID[i]!=rank ? 1.e6+rank : step==1 ? 0 : i*i;
      }
      if (n<=ranks) {
        int root=0;
        for (int i=0; i<n; ++i) root |= rank==(int)((long long)i*ranks/n);
        failed |= local!=root;
      }
      MPI_Allreduce(&local,&total,1,MPI_INT,MPI_SUM,mpi_comm_level1);
      MPI_Allreduce(&local,&largest,1,MPI_INT,MPI_MAX,mpi_comm_level1);
      failed |= total!=n || local!=Matomnum || M2G[0]!=0 || M2G[Matomnum+1]!=0 ||
                p->max_local!=largest || p->rank!=rank || p->ranks!=ranks;
    }
    openmx_core_atom_partition_release(core);
    G2ID=M2G=NULL;
    time_per_atom=NULL;
  }
  openmx_core_destroy(core);
  Gxyz=NULL;
  atomnum=Matomnum=Solver=0;
  if (failed) fprintf(stderr,"rank %d, atom partition failed\n",rank);
  return failed;
}

int main(int argc, char **argv)
{
  int provided, rank, ranks, failed, any;
  MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  mpi_comm_level1 = MPI_COMM_WORLD;
  MPI_Comm_size(mpi_comm_level1,&ranks);
  MPI_Comm_rank(mpi_comm_level1,&rank);
  failed = ranks < 2;
  failed |= atom_partition(rank,ranks);
  for (int layout=0; layout<3; ++layout) {
    if (symmetric(1,1,layout) || symmetric(5,1,layout) ||
        symmetric(48,12,layout) || symmetric(48,48,layout)) {
      fprintf(stderr,"rank %d, native symmetric layout %d failed\n",rank,layout);
      failed=1;
    }
  }
  /* Keep the same collective order even if one rank reports a failure. */
  for (int method=0; method<=3; ++method)
    for (int real=0; real<=1; ++real)
      for (int broadcast=0; broadcast<=1; ++broadcast) {
        failed |= householder(rank,ranks,1,real,0,method,broadcast);
        failed |= householder(rank,ranks,7,real,1,method,broadcast);
        failed |= householder(rank,ranks,order,real,1,method,broadcast);
        failed |= householder(rank,ranks,7,real,2,method,broadcast);
      }
  failed |= solve(ELPA2);
  failed |= solve(GPUSOLVER);
  MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
  MPI_Finalize();
  return any;
}
