/**********************************************************************
  Band_DFT_NonCol_Optical.c:

  Band_DFT_NonCol_Optical.c is a subroutine to calculate optical
  conductivities and dielectric functions based on a non-collinear DFT

  Log of Band_DFT_NonCol_Optical.c:

     13/Sep./2018  Released by Yung-Ting Lee

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "openmx_common.h"
#include "openmx_optical.h"
#include "openmx_core_partition.h"
#include "openmx_mpi_rows.h"
#include "mpi.h"
#include <omp.h>

#define  measure_time   0

static void get_LCAO_Coef(dcomplex **C, dcomplex *LCAO, dcomplex **S, int n, int states);

double Band_DFT_NonCol_Optical(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k)
{
  OpenMXSolverInvocation *scope = calc->owner;
  double optical_mu = 0.0;
  int l,n,n2;
  int i1,j1,jj1,jj2,po,n1;
  int l1,loop_num;
  double time0,sum_weights;
  double EV_cut0;
  double k1,k2,k3,Num_State,FermiF;
  double sum_r0,sum_i0;
  double sum_r1,sum_i1;
  double sum_r00,sum_i00;
  double sum_r01,sum_i01;
  double sum_r10,sum_i10;
  double sum_r11,sum_i11;
  double x,Dnum,ChemP_MAX,ChemP_MIN;
  double **EIGEN;
  dcomplex **H,**C;
  dcomplex Ctmp1,Ctmp2;
  int kloop,kloop0;
  double kw,eig;
  double TZ;

  double TStime,TEtime,SiloopTime,EiloopTime;
  double Stime,Etime;
  double x_cut=30.0;

  int *is1 = NULL, *ie1 = NULL, *is2 = NULL, *ie2 = NULL;
  int *counts = NULL, *displacements = NULL;
  int ID;
  int numprocs0,myid0;
  int numprocs1,myid1;
  MPI_Comm point_comm=MPI_COMM_NULL;

  double time2,time3;
  double time4,time5,time6;
  double time7,time8,time9;
  double time10,time11,time12;
  double time13,time14,time15;
  double time16,time17;

  /* for OpenMP */
  int OMPID,Nthrds;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  double *fd_dist;

  dtime(&TStime);

  time2 = 0.0;
  time3 = 0.0;
  time4 = 0.0;
  time5 = 0.0;
  time6 = 0.0;
  time7 = 0.0;
  time8 = 0.0;
  time9 = 0.0;
  time10 = 0.0;
  time11 = 0.0;
  time12 = 0.0;
  time13 = 0.0;
  time14 = 0.0;
  time15 = 0.0;
  time16 = 0.0;
  time17 = 0.0;

  n = calc->operators.orbitals;
  n2 = 2*n+2;
  TZ = calc->core_charge;

  /* The two spare one-based entries in n2 are not eigenstates. */
  const int MaxN=openmx_spin_spiral_states(n,TZ-system_charge);
  if (!MaxN) {
    if (myid0==Host_ID) fprintf(stderr,"Invalid noncollinear optical dimensions\n");
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }
  n1 = 2*n;
  H = OpenMX_Solver_ComplexMatrix(calc->owner,"opt:band-H",n2,n2);
  C = OpenMX_Solver_ComplexMatrix(calc->owner,"opt:band-C",n2,n2);

  dcomplex **S = OpenMX_Solver_ComplexMatrix(scope,"opt:band-S",n+1,n+1);
  double *ko = OpenMX_Solver_Real(scope,"opt:band-energy",n2);
  double *koS = OpenMX_Solver_Real(scope,"opt:band-overlap",n+1);

  const OpenMXSpinSpiralMesh mesh = OpenMX_OpticalMesh(calc,myid0,knum_i,knum_j,knum_k);
  const int T_knum = mesh.count;
  const int *T_k_op = mesh.weights;
  const double *T_KGrids1 = mesh.coordinates[0], *T_KGrids2 = mesh.coordinates[1], *T_KGrids3 = mesh.coordinates[2];
  sum_weights = mesh.total_weight;
  EIGEN = OpenMX_Solver_RealMatrix(scope,"opt:band-eigen",T_knum,MaxN+1);

  /* A point shared by multiple ranks needs only one diagonalization.
     With more points than ranks each rank repeats its assigned range. */
  const OpenMXOpticalBandPlan plan = openmx_optical_band_plan(T_knum,3,numprocs0,myid0);
  if (!plan.count) OpenMX_Solver_Failure("invalid noncollinear optical MPI partition");
  const int S_knum=plan.first, num_kloop0=plan.count;
  const int parallel_mode=plan.single_pass;
  if (parallel_mode) {
    MPI_Comm_split(mpi_comm_level1,plan.group,myid0,&point_comm);
    MPI_Comm_size(point_comm,&numprocs1);
    MPI_Comm_rank(point_comm,&myid1);
    int *ranges = OpenMX_Solver_IntView(scope,"opt:band-ranges",6,numprocs1).values;
    is1 = ranges;
    ie1 = is1+numprocs1;
    is2 = ie1+numprocs1;
    ie2 = is2+numprocs1;
    counts = ie2+numprocs1;
    displacements = counts+numprocs1;
    if (!openmx_eigenvector_ranges(n,numprocs1,is1,ie1,numprocs1) ||
        !openmx_eigenvector_ranges(MaxN,numprocs1,is2,ie2,numprocs1))
      OpenMX_Solver_Failure("invalid optical spinor partition");
  }

  /****************************************************
                      start kloop
  ****************************************************/

  dtime(&SiloopTime);

  for (kloop0=0; kloop0<num_kloop0; kloop0++){

    dtime(&Stime);

    kloop = S_knum + kloop0;

    k1 = T_KGrids1[kloop];
    k2 = T_KGrids2[kloop];
    k3 = T_KGrids3[kloop];

    OpenMX_OpticalBandMatrices(calc,k1,k2,k3,0,S[0],H[0],NULL);

    /* diagonalize S */

    dtime(&Stime);

    if (parallel_mode==0){
      EigenBand_lapack(S,ko,n,n,1);
    }
    else {
      Eigen_PHH(point_comm,S,ko,n,n,1);
    }

    dtime(&Etime);
    time3 += Etime - Stime; 

    {
/*
      if (3<=level_stdout){
	printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i=1; i<=n; i++){
	  printf("  Eigenvalues of OLP  %2d  %15.12f\n",i,ko[i]);
	}
      }
*/
      /* minus eigenvalues to 1.0e-14 */

      for (l=1; l<=n; l++){
	if (ko[l]<0.0) ko[l] = 1.0e-14;
	koS[l] = ko[l];
      }

      /* calculate S*1/sqrt(ko) */

      for (l=1; l<=n; l++) ko[l] = 1.0/sqrt(ko[l]);

      /* S * 1.0/sqrt(ko[l]) */

      for (i1=1; i1<=n; i1++){
	for (j1=1; j1<=n; j1++){
	  S[i1][j1].r = S[i1][j1].r*ko[j1];
	  S[i1][j1].i = S[i1][j1].i*ko[j1];
	} 
      } 
    }

    /****************************************************
                  set H' and diagonalize it
    ****************************************************/

    /* U'^+ * H * U * M1 */

    /* transpose S */

    for (i1=1; i1<=n; i1++){
      for (j1=i1+1; j1<=n; j1++){
	Ctmp1 = S[i1][j1];
	Ctmp2 = S[j1][i1];
	S[i1][j1] = Ctmp2;
	S[j1][i1] = Ctmp1;
      }
    }

    /* for parallelization in the first world */

    if (parallel_mode==1){

      /* H * U' */
      /* C is distributed by row in each processor */

      dtime(&Stime);

#pragma omp parallel shared(C,S,H,n,is1,ie1,myid1) private(OMPID,Nthrds,i1,j1,sum_r0,sum_i0,sum_r1,sum_i1,l)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

        for (i1=1+OMPID; i1<=2*n; i1+=Nthrds){
          for (j1=is1[myid1]; j1<=ie1[myid1]; j1++){

	    sum_r0 = 0.0;
	    sum_i0 = 0.0;

	    sum_r1 = 0.0;
	    sum_i1 = 0.0;

	    for (l=1; l<=n; l++){
	      sum_r0 += H[i1][l  ].r*S[j1][l].r - H[i1][l  ].i*S[j1][l].i;
	      sum_i0 += H[i1][l  ].r*S[j1][l].i + H[i1][l  ].i*S[j1][l].r;

	      sum_r1 += H[i1][n+l].r*S[j1][l].r - H[i1][n+l].i*S[j1][l].i;
	      sum_i1 += H[i1][n+l].r*S[j1][l].i + H[i1][n+l].i*S[j1][l].r;
	    }

	    C[2*j1-1][i1].r = sum_r0;
	    C[2*j1-1][i1].i = sum_i0;

	    C[2*j1  ][i1].r = sum_r1;
	    C[2*j1  ][i1].i = sum_i1;
	  }
	} 
    

      } /* #pragma omp parallel */

      dtime(&Etime);
      time4 += Etime - Stime; 

      /* U'^+ H * U' */
      /* H is distributed by row in each processor */

      dtime(&Stime);

#pragma omp parallel shared(C,S,H,n,is1,ie1,myid1) private(OMPID,Nthrds,i1,j1,sum_r00,sum_i00,sum_r01,sum_i01,sum_r10,sum_i10,sum_r11,sum_i11,l,jj1,jj2)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

        for (j1=is1[myid1]+OMPID; j1<=ie1[myid1]; j1+=Nthrds){
          for (i1=1; i1<=n; i1++){

	    sum_r00 = 0.0;
	    sum_i00 = 0.0;

	    sum_r01 = 0.0;
	    sum_i01 = 0.0;

	    sum_r10 = 0.0;
	    sum_i10 = 0.0;

	    sum_r11 = 0.0;
	    sum_i11 = 0.0;

	    jj1 = 2*j1 - 1;
	    jj2 = 2*j1;

	    for (l=1; l<=n; l++){

	      sum_r00 +=  S[i1][l].r*C[jj1][l  ].r + S[i1][l].i*C[jj1][l  ].i;
	      sum_i00 +=  S[i1][l].r*C[jj1][l  ].i - S[i1][l].i*C[jj1][l  ].r;

	      sum_r01 +=  S[i1][l].r*C[jj1][l+n].r + S[i1][l].i*C[jj1][l+n].i;
	      sum_i01 +=  S[i1][l].r*C[jj1][l+n].i - S[i1][l].i*C[jj1][l+n].r;

	      sum_r10 +=  S[i1][l].r*C[jj2][l  ].r + S[i1][l].i*C[jj2][l  ].i;
	      sum_i10 +=  S[i1][l].r*C[jj2][l  ].i - S[i1][l].i*C[jj2][l  ].r;

	      sum_r11 +=  S[i1][l].r*C[jj2][l+n].r + S[i1][l].i*C[jj2][l+n].i;
	      sum_i11 +=  S[i1][l].r*C[jj2][l+n].i - S[i1][l].i*C[jj2][l+n].r;
	    }

	    H[jj1][2*i1-1].r = sum_r00;
	    H[jj1][2*i1-1].i = sum_i00;

	    H[jj1][2*i1  ].r = sum_r01;
	    H[jj1][2*i1  ].i = sum_i01;

	    H[jj2][2*i1-1].r = sum_r10;
	    H[jj2][2*i1-1].i = sum_i10;

	    H[jj2][2*i1  ].r = sum_r11;
	    H[jj2][2*i1  ].i = sum_i11;

	  }
	}

      } /* #pragma omp parallel */

      /* Each spatial row owns its interleaved pair of spinor rows. */
      if (OpenMX_AllgatherRows(H[1],n,2*(size_t)n2*sizeof(dcomplex),is1,ie1,numprocs1,
            counts,displacements,INT_MAX,point_comm) != MPI_SUCCESS)
        OpenMX_Solver_Failure("cannot gather optical spinor Hamiltonian");

      dtime(&Etime);
      time5 += Etime - Stime; 

    }

    else{

      /* H * U' */

      dtime(&Stime);

#pragma omp parallel shared(C,S,H,n) private(OMPID,Nthrds,i1,j1,sum_r0,sum_i0,sum_r1,sum_i1,l)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

        for (i1=1+OMPID; i1<=2*n; i1+=Nthrds){
	  for (j1=1; j1<=n; j1++){

	    sum_r0 = 0.0;
	    sum_i0 = 0.0;

	    sum_r1 = 0.0;
	    sum_i1 = 0.0;

	    for (l=1; l<=n; l++){
	      sum_r0 += H[i1][l  ].r*S[j1][l].r - H[i1][l  ].i*S[j1][l].i;
	      sum_i0 += H[i1][l  ].r*S[j1][l].i + H[i1][l  ].i*S[j1][l].r;

	      sum_r1 += H[i1][n+l].r*S[j1][l].r - H[i1][n+l].i*S[j1][l].i;
	      sum_i1 += H[i1][n+l].r*S[j1][l].i + H[i1][n+l].i*S[j1][l].r;
	    }

	    C[2*j1-1][i1].r = sum_r0;
	    C[2*j1-1][i1].i = sum_i0;

	    C[2*j1  ][i1].r = sum_r1;
	    C[2*j1  ][i1].i = sum_i1;
	  }
	} 

      } /* #pragma omp parallel */

      dtime(&Etime);
      time6 += Etime - Stime; 

      /* U'^+ H * U' */

      dtime(&Stime);

#pragma omp parallel shared(C,S,H,n) private(OMPID,Nthrds,i1,j1,sum_r00,sum_i00,sum_r01,sum_i01,sum_r10,sum_i10,sum_r11,sum_i11,l,jj1,jj2)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

	for (j1=1+OMPID; j1<=n; j1+=Nthrds){
	  for (i1=1; i1<=n; i1++){

	    sum_r00 = 0.0;
	    sum_i00 = 0.0;

	    sum_r01 = 0.0;
	    sum_i01 = 0.0;

	    sum_r10 = 0.0;
	    sum_i10 = 0.0;

	    sum_r11 = 0.0;
	    sum_i11 = 0.0;

	    jj1 = 2*j1 - 1;
	    jj2 = 2*j1;

	    for (l=1; l<=n; l++){

	      sum_r00 +=  S[i1][l].r*C[jj1][l  ].r + S[i1][l].i*C[jj1][l  ].i;
	      sum_i00 +=  S[i1][l].r*C[jj1][l  ].i - S[i1][l].i*C[jj1][l  ].r;

	      sum_r01 +=  S[i1][l].r*C[jj1][l+n].r + S[i1][l].i*C[jj1][l+n].i;
	      sum_i01 +=  S[i1][l].r*C[jj1][l+n].i - S[i1][l].i*C[jj1][l+n].r;

	      sum_r10 +=  S[i1][l].r*C[jj2][l  ].r + S[i1][l].i*C[jj2][l  ].i;
	      sum_i10 +=  S[i1][l].r*C[jj2][l  ].i - S[i1][l].i*C[jj2][l  ].r;

	      sum_r11 +=  S[i1][l].r*C[jj2][l+n].r + S[i1][l].i*C[jj2][l+n].i;
	      sum_i11 +=  S[i1][l].r*C[jj2][l+n].i - S[i1][l].i*C[jj2][l+n].r;
	    }

	    H[jj1][2*i1-1].r = sum_r00;
	    H[jj1][2*i1-1].i = sum_i00;

	    H[jj1][2*i1  ].r = sum_r01;
	    H[jj1][2*i1  ].i = sum_i01;

	    H[jj2][2*i1-1].r = sum_r10;
	    H[jj2][2*i1-1].i = sum_i10;

	    H[jj2][2*i1  ].r = sum_r11;
	    H[jj2][2*i1  ].i = sum_i11;

	  }
	}

      } /* #pragma omp parallel */

      dtime(&Etime);
      time7 += Etime - Stime; 

    }

    /* H to C (transposition) */

    for (i1=1; i1<=2*n; i1++){
      for (j1=1; j1<=2*n; j1++){
	C[j1][i1].r = H[i1][j1].r;
	C[j1][i1].i = H[i1][j1].i;
      }
    }

    /* penalty for ill-conditioning states */

    EV_cut0 = Threshold_OLP_Eigen;

    for (i1=1; i1<=n; i1++){

      if (koS[i1]<EV_cut0){
	C[2*i1-1][2*i1-1].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
	C[2*i1  ][2*i1  ].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
      }

      /* cutoff the interaction between the ill-conditioned state */

      if (1.0e+3<C[2*i1-1][2*i1-1].r){
	for (j1=1; j1<=2*n; j1++){
	  C[2*i1-1][j1    ] = Complex(0.0,0.0);
	  C[j1    ][2*i1-1] = Complex(0.0,0.0);
	  C[2*i1  ][j1    ] = Complex(0.0,0.0);
	  C[j1    ][2*i1  ] = Complex(0.0,0.0);
	}
	C[2*i1-1][2*i1-1] = Complex(1.0e+4,0.0);
	C[2*i1  ][2*i1  ] = Complex(1.0e+4,0.0);
      }
    }

    /* solve the standard eigenvalue problem */

    dtime(&Stime);

    if (parallel_mode==0){
      EigenBand_lapack(C, ko, 2*n, MaxN, 0);
    }
    else{
      /*  The output C matrix is distributed by column. */
      Eigen_PHH(point_comm,C,ko,2*n,MaxN,0);
    }

    dtime(&Etime);
    time8 += Etime - Stime; 

    for (l=1; l<=MaxN; l++)  EIGEN[kloop][l] = ko[l];
/*
    if (3<=level_stdout && 0<=kloop){
      printf(" myid0=%2d  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
              myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
      for (i1=1; i1<=2*n; i1++){
	printf("  Eigenvalues of Kohn-Sham %2d  %15.12f\n", i1, ko[i1]);
      }
    }
*/
    /* calculation of wave functions */

    if (parallel_mode==1){

      dtime(&Stime);

      /*  The H matrix is distributed by row */

      for (i1=1; i1<=2*n; i1++){
	for (j1=is2[myid1]; j1<=ie2[myid1]; j1++){
	  H[j1][i1] = C[i1][j1];
	}
      }

      /* transpose */

      for (i1=1; i1<=n; i1++){
	for (j1=i1+1; j1<=n; j1++){
	  Ctmp1 = S[i1][j1];
	  Ctmp2 = S[j1][i1];
	  S[i1][j1] = Ctmp2;
	  S[j1][i1] = Ctmp1;
	}
      }

      /* C is distributed by row in each processor */

#pragma omp parallel shared(C,S,H,n,is2,ie2,myid1) private(OMPID,Nthrds,i1,j1,sum_r0,sum_i0,sum_r1,sum_i1,l,l1)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

	for (j1=is2[myid1]+OMPID; j1<=ie2[myid1]; j1+=Nthrds){
	  for (i1=1; i1<=n; i1++){

	    sum_r0 = 0.0; 
	    sum_i0 = 0.0;

	    sum_r1 = 0.0; 
	    sum_i1 = 0.0;

	    l1 = 0; 

	    for (l=1; l<=n; l++){

	      l1++; 

	      sum_r0 +=  S[i1][l].r*H[j1][l1].r - S[i1][l].i*H[j1][l1].i;
	      sum_i0 +=  S[i1][l].r*H[j1][l1].i + S[i1][l].i*H[j1][l1].r;

	      l1++; 

	      sum_r1 +=  S[i1][l].r*H[j1][l1].r - S[i1][l].i*H[j1][l1].i;
	      sum_i1 +=  S[i1][l].r*H[j1][l1].i + S[i1][l].i*H[j1][l1].r;
	    } 

	    C[j1][i1  ].r = sum_r0;
	    C[j1][i1  ].i = sum_i0;

	    C[j1][i1+n].r = sum_r1;
	    C[j1][i1+n].i = sum_i1;

	  }
	}
      } /* #pragma omp parallel */

      if (OpenMX_AllgatherRows(C[1],MaxN,(size_t)n2*sizeof(dcomplex),is2,ie2,numprocs1,
            counts,displacements,INT_MAX,point_comm) != MPI_SUCCESS)
        OpenMX_Solver_Failure("cannot gather optical spinor coefficients");

      /* C already contains the spin-blocked coefficients in state order. */
      dtime(&Etime);
      time9 += Etime - Stime; 
    } /* if (parallel_mode==1) */

  } /* kloop0 */

  /****************************************************
     MPI:

     EIGEN
  ****************************************************/

  dtime(&Stime);

  for (kloop=0; kloop<T_knum; kloop++){
    ID = openmx_optical_band_root(T_knum,3,numprocs0,0,kloop);
    MPI_Bcast(&EIGEN[kloop][0], MaxN+1, MPI_DOUBLE, ID, mpi_comm_level1);
  } 

  dtime(&Etime);
  time10 += Etime - Stime; 

  /****************************************************
                  find chemical potential
  ****************************************************/

  dtime(&Stime);

  po = 0;
  loop_num = 0;
  ChemP_MAX = 10.0;  
  ChemP_MIN =-10.0;
    
  do {
    loop_num++;

    optical_mu = 0.50*(ChemP_MAX + ChemP_MIN);
    Num_State = 0.0;

    for (kloop=0; kloop<T_knum; kloop++){

      for (l=1; l<=MaxN; l++){

	x = (EIGEN[kloop][l] - optical_mu)*calc->beta;

	if      (x<=-x_cut)  FermiF = 1.0;
	else if (x>=x_cut)   FermiF = 0.0;
	else                 FermiF = 1.0/(1.0 + exp(x));

	Num_State += FermiF*(double)T_k_op[kloop];

      } /* l */
    } /* kloop */

    Num_State = Num_State/sum_weights;

    Dnum = TZ - Num_State - system_charge;
    if (0.0<=Dnum) ChemP_MIN = optical_mu;
    else           ChemP_MAX = optical_mu;
    if (fabs(Dnum)<10e-14) po = 1;
  }
  while (po==0 && loop_num<2000);

  dtime(&Etime);
  time11 += Etime - Stime; 

  /*************************************************
     select the optical transition window
  *************************************************/

  /* YTL-start */
  fd_dist = OpenMX_Solver_Real(calc->owner,"opt:occupations",MaxN);
  /* YTL-end */

  /* determine the maximum unoccupied state */

  const double window = calc->window;

  /* YTL-New-start */
  /* Shifted Chemical Potential */
  double ChemP_ori=optical_mu;
  optical_mu=ChemP_ori+calc->shift;
  if (myid0==Host_ID){ printf(" Chemical Potential + Shifted Chemical Potential = %8.5lf + %8.5lf = %8.5lf (eV)\n",
                                ChemP_ori*calc->hartree_ev,calc->shift*calc->hartree_ev,optical_mu*calc->hartree_ev); fflush(stdout); }
  /* YTL-New-end */

  int local_states = 0;
  for (kloop=0; kloop<T_knum; ++kloop)
    if (T_k_op[kloop] > 0)
      local_states = OpenMX_OpticalExtend(local_states,EIGEN[kloop],MaxN,
                                          optical_mu,calc->beta,window);
  const OpenMXOpticalPairs pairs = OpenMX_OpticalRange(mpi_comm_level1,local_states,MaxN,
      parallel_mode ? myid1 : 0, parallel_mode ? numprocs1 : 1);

  /********************************************************
  if parallel_mode==1, calculate Fermi function and
  momentum matrix elements and optical conductivity and 
  dielectric functions at a given k-point 
  ********************************************************/

  if (parallel_mode==1){

    dtime(&Stime);

    kloop = S_knum;

    /* weight of k-point */

    kw = (double)T_k_op[kloop];

    /* store Fermi function */

    l = 1;
    do{

      eig = EIGEN[kloop][l];
      x = (eig - optical_mu)*calc->beta;

      if      (x<-x_cut)  FermiF = 1.0;
      else if (x>x_cut)   FermiF = 0.0;
      else                FermiF = 1.0/(1.0 + exp(x));
      fd_dist[l-1] = FermiF*kw;
      l++;
    } while(l<=MaxN);

    /* YTL-start */
    const OpenMXOpticalCoefficients coefficients = {C[1]+1,(size_t)MaxN*n2-1,1,(size_t)n2};
    OpenMX_OpticalTransitions(calc,pairs,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop],
                              0,n1,EIGEN[kloop],coefficients,fd_dist,MaxN,optical_mu);
    /* YTL-end */

    dtime(&Etime);
    time12 += Etime - Stime; 

  } /*if (parallel_mode==1) */

  dtime(&EiloopTime);
  if (myid0==Host_ID && 0<level_stdout){
  }
  SiloopTime=EiloopTime;
  fflush(stdout);

  /****************************************************
    if parallel_mode==0, calculate optical properties by
    diagonalizing again. 
  ****************************************************/

  dtime(&SiloopTime);

  if (parallel_mode==0){

    /* for kloop */

    for (kloop0=0; kloop0<num_kloop0; kloop0++){

      kloop = S_knum + kloop0;

      k1 = T_KGrids1[kloop];
      k2 = T_KGrids2[kloop];
      k3 = T_KGrids3[kloop];

      OpenMX_OpticalBandMatrices(calc,k1,k2,k3,0,S[0],H[0],NULL);

      /* diagonalize S */

      EigenBand_lapack(S,ko,n,n,1);
/*
      if (3<=level_stdout){
	printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i=1; i<=n; i++){
	  printf("  Eigenvalues of OLP  %2d  %15.12f\n",i1,ko[i]);
	}
      }
*/
      /* minus eigenvalues to 1.0e-14 */

      for (l=1; l<=n; l++){
	if (ko[l]<0.0) ko[l] = 1.0e-14;
	koS[l] = ko[l];
      }

      /* calculate S*1/sqrt(ko) */

      for (l=1; l<=n; l++) ko[l] = 1.0/sqrt(ko[l]);

      /* S * 1.0/sqrt(ko[l]) */

      for (i1=1; i1<=n; i1++){
	for (j1=1; j1<=n; j1++){
	  S[i1][j1].r = S[i1][j1].r*ko[j1];
	  S[i1][j1].i = S[i1][j1].i*ko[j1];
	} 
      } 

      /****************************************************
                  set H' and diagonalize it
      ****************************************************/

      /* U'^+ * H * U * M1 */

      /* transpose S */

      for (i1=1; i1<=n; i1++){
	for (j1=i1+1; j1<=n; j1++){
	  Ctmp1 = S[i1][j1];
	  Ctmp2 = S[j1][i1];
	  S[i1][j1] = Ctmp2;
	  S[j1][i1] = Ctmp1;
	}
      }

      /* H * U' */

#pragma omp parallel shared(C,S,H,n) private(OMPID,Nthrds,i1,j1,sum_r0,sum_i0,sum_r1,sum_i1,l)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

        for (i1=1+OMPID; i1<=2*n; i1+=Nthrds){
	  for (j1=1; j1<=n; j1++){

	    sum_r0 = 0.0;
	    sum_i0 = 0.0;

	    sum_r1 = 0.0;
	    sum_i1 = 0.0;

	    for (l=1; l<=n; l++){
	      sum_r0 += H[i1][l  ].r*S[j1][l].r - H[i1][l  ].i*S[j1][l].i;
	      sum_i0 += H[i1][l  ].r*S[j1][l].i + H[i1][l  ].i*S[j1][l].r;

	      sum_r1 += H[i1][n+l].r*S[j1][l].r - H[i1][n+l].i*S[j1][l].i;
	      sum_i1 += H[i1][n+l].r*S[j1][l].i + H[i1][n+l].i*S[j1][l].r;
	    }

	    C[2*j1-1][i1].r = sum_r0;
	    C[2*j1-1][i1].i = sum_i0;

	    C[2*j1  ][i1].r = sum_r1;
	    C[2*j1  ][i1].i = sum_i1;
	  }
	}     

      } /* #pragma omp parallel */

      /* U'^+ H * U' */

#pragma omp parallel shared(C,S,H,n) private(OMPID,Nthrds,i1,j1,sum_r0,sum_i0,sum_r1,sum_i1,l)
      { 

	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();

	for (i1=1+OMPID; i1<=n; i1+=Nthrds){
	  for (j1=1; j1<=2*n; j1++){

	    sum_r0 = 0.0;
	    sum_i0 = 0.0;

	    sum_r1 = 0.0;
	    sum_i1 = 0.0;

	    for (l=1; l<=n; l++){
	      sum_r0 +=  S[i1][l].r*C[j1][l  ].r + S[i1][l].i*C[j1][l  ].i;
	      sum_i0 +=  S[i1][l].r*C[j1][l  ].i - S[i1][l].i*C[j1][l  ].r;

	      sum_r1 +=  S[i1][l].r*C[j1][l+n].r + S[i1][l].i*C[j1][l+n].i;
	      sum_i1 +=  S[i1][l].r*C[j1][l+n].i - S[i1][l].i*C[j1][l+n].r;
	    }

	    H[2*i1-1][j1].r = sum_r0;
	    H[2*i1-1][j1].i = sum_i0;

	    H[2*i1  ][j1].r = sum_r1;
	    H[2*i1  ][j1].i = sum_i1;

	  }
	}

      } /* #pragma omp parallel */

      /* H to C */

      for (i1=1; i1<=2*n; i1++){
	for (j1=1; j1<=2*n; j1++){
	  C[i1][j1].r = H[i1][j1].r;
	  C[i1][j1].i = H[i1][j1].i;
	}
      }

      /* penalty for ill-conditioning states */

      EV_cut0 = Threshold_OLP_Eigen;

      for (i1=1; i1<=n; i1++){

	if (koS[i1]<EV_cut0){
	  C[2*i1-1][2*i1-1].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
	  C[2*i1  ][2*i1  ].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
	}

	/* cutoff the interaction between the ill-conditioned state */

	if (1.0e+3<C[2*i1-1][2*i1-1].r){
	  for (j1=1; j1<=2*n; j1++){
	    C[2*i1-1][j1    ] = Complex(0.0,0.0);
	    C[j1    ][2*i1-1] = Complex(0.0,0.0);
	    C[2*i1  ][j1    ] = Complex(0.0,0.0);
	    C[j1    ][2*i1  ] = Complex(0.0,0.0);
	  }
	  C[2*i1-1][2*i1-1] = Complex(1.0e+4,0.0);
	  C[2*i1  ][2*i1  ] = Complex(1.0e+4,0.0);
	}
      }

      /* solve eigenvalue problem */

      dtime(&Stime);

      EigenBand_lapack(C, ko, 2*n, MaxN, 1);
      /* H is dead after the solve. Reuse its contiguous allocation for
         the compact state-by-orbital transform until the next k point. */
      get_LCAO_Coef(C,H[0],S,n,MaxN);

      dtime(&Etime);
      time5 += Etime - Stime; 

      for (l=1; l<=MaxN; l++)  EIGEN[kloop][l] = ko[l];
/*
      if (3<=level_stdout && 0<=kloop){
	printf(" myid0=%2d  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=2*n; i1++){
	  printf("  Eigenvalues of Kohn-Sham %2d  %15.12f\n", i1, ko[i1]);
	}
      }
*/
      /****************************************************************
        calculate Fermi function and the optical transitions
      ****************************************************************/

      /* weight of k-point */

      kw = (double)T_k_op[kloop];

      /* store Fermi function */

      po = 0;
      l = 1;
      do{

	eig = EIGEN[kloop][l];
	x = (eig - optical_mu)*calc->beta;

	if      (x<-x_cut)  FermiF = 1.0;
	else if (x>x_cut)   FermiF = 0.0;
	else                FermiF = 1.0/(1.0 + exp(x));
  /* YTL-start */
	fd_dist[l-1] = FermiF*kw;
  /* YTL-end */
        l++;

      } while(po==0 && l<=MaxN);

      /* YTL-start */
      const OpenMXOpticalCoefficients coefficients = {H[0],(size_t)MaxN*n1,1,(size_t)n1};
      OpenMX_OpticalTransitions(calc,pairs,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop],
                                0,n1,EIGEN[kloop],coefficients,fd_dist,MaxN,optical_mu);
      /* YTL-end */

    } /* kloop0 */

  } /* if (parallel_mode==0) */

  dtime(&EiloopTime);
  SiloopTime=EiloopTime;
  fflush(stdout);

  /* YTL-start */

  /****************************************************
    collect all the contributions conductivities and 
    dielectric functions
  ****************************************************/

  Calc_optical_2(calc,sum_weights);

  /* YTL-end */

  /****************************************************
                       free arrays
  ****************************************************/

  if (parallel_mode) MPI_Comm_free(&point_comm);

  /* for timing */

  if (measure_time){
    printf("myid0=%2d  time2 =%10.5f\n",myid0,time2);fflush(stdout);
    printf("myid0=%2d  time3 =%10.5f\n",myid0,time3);fflush(stdout);
    printf("myid0=%2d  time4 =%10.5f\n",myid0,time4);fflush(stdout);
    printf("myid0=%2d  time5 =%10.5f\n",myid0,time5);fflush(stdout);
    printf("myid0=%2d  time6 =%10.5f\n",myid0,time6);fflush(stdout);
    printf("myid0=%2d  time7 =%10.5f\n",myid0,time7);fflush(stdout);
    printf("myid0=%2d  time8 =%10.5f\n",myid0,time8);fflush(stdout);
    printf("myid0=%2d  time9 =%10.5f\n",myid0,time9);fflush(stdout);
    printf("myid0=%2d  time10=%10.5f\n",myid0,time10);fflush(stdout);
    printf("myid0=%2d  time11=%10.5f\n",myid0,time11);fflush(stdout);
    printf("myid0=%2d  time12=%10.5f\n",myid0,time12);fflush(stdout);
    printf("myid0=%2d  time13=%10.5f\n",myid0,time13);fflush(stdout);
    printf("myid0=%2d  time14=%10.5f\n",myid0,time14);fflush(stdout);
    printf("myid0=%2d  time15=%10.5f\n",myid0,time15);fflush(stdout);
    printf("myid0=%2d  time16=%10.5f\n",myid0,time16);fflush(stdout);
    printf("myid0=%2d  time17=%10.5f\n",myid0,time17);fflush(stdout);
  }

  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
}

/* YTL-start */
/* calculation of wave functions */
static void get_LCAO_Coef(dcomplex **C, dcomplex *LCAO, dcomplex **S, int n, int states){
  int i1,j1,l1,l,i2,j2;
  double sum_r0,sum_i0,sum_r1,sum_i1;

  /* Read both matrices with transposed indices, without making a
     quadratic stack copy or mutating the shared overlap matrix. */
  for (j1=0; j1<states; j1++){
    j2 = j1 + 1;
    for (i1=0; i1<n; i1++){
      sum_r0 = 0.0; 
      sum_i0 = 0.0;
      sum_r1 = 0.0; 
      sum_i1 = 0.0;
      i2 = i1 + 1;
      l1 = 0; 
      for (l=1; l<=n; l++){
        l1++; 
        sum_r0 +=  S[l][i2].r*C[l1][j2].r - S[l][i2].i*C[l1][j2].i;
        sum_i0 +=  S[l][i2].r*C[l1][j2].i + S[l][i2].i*C[l1][j2].r;
        l1++; 
        sum_r1 +=  S[l][i2].r*C[l1][j2].r - S[l][i2].i*C[l1][j2].i;
        sum_i1 +=  S[l][i2].r*C[l1][j2].i + S[l][i2].i*C[l1][j2].r;
      } 
      const size_t index = (size_t)j1*(2*n)+i1;
      LCAO[index] = Complex(sum_r0,sum_i0);
      LCAO[index+n] = Complex(sum_r1,sum_i1);
    }
  }
}
/* YTL-end */
