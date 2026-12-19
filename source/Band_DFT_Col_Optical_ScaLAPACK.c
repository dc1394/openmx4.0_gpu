/**********************************************************************
  Band_DFT_Col_Optical_ScaLAPACK.c:

  Band_DFT_Col_Optical_ScaLAPACK.c is a subroutine to calculate optical
  conductivities and dielectric functions based on a collinear DFT

  Log of Band_DFT_Col_Optical_ScaLAPACK.c:

     14/Sep./2018  Released by Yung-Ting Lee

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_optical.h"
#include "lapack_prototypes.h"
#include <omp.h>

void solve_evp_complex_( int *n2, int *MaxN, dcomplex *Hs2, int *na_rows2_1, double *a, dcomplex *Cs2, int *na_rows2_2, 
                         int *nblk2, int *mpi_comm_rows_int, int *mpi_comm_cols_int );

#define  measure_time  0

double Band_DFT_Col_Optical_ScaLAPACK(const OpenMXOpticalCalculation *calc,
    int knum_i, int knum_j, int knum_k)
{
  OpenMXSolverInvocation *owner = calc->owner;
  double optical_mu = 0.0;
  const int SpinP_switch = calc->spin_mode;
  int i,j,l,n,MaxN;
  int i1,j1,po,spin;
  int loop_num;
  int num_kloop0;
  int T_knum,S_knum,kloop,kloop0;
  double lumos;
  double time0;
  double k1,k2,k3;
  double sum_weights;
  double Num_State;
  double FermiF;
  double kw,EV_cut0;
  double x,Dnum,ChemP_MAX,ChemP_MIN;
  double TZ;
  double TStime,TEtime,SiloopTime,EiloopTime;
  double Stime,Etime,Stime0,Etime0;
  double x_cut=30.0;

  int numprocs0,myid0,numprocs2,myid2,ID;
  MPI_Comm point_comm;

  double time1,time2,time3;
  double time4,time5,time6;
  double time8,time9;
  double time10,time11;
  double time81;
  double time51;

  int np_rows,np_cols,nblk,my_prow,my_pcol,na_rows,na_cols,na_rows_max,na_cols_max;
  int handle,context,descriptor[9];
  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  int ig,jg,il,jl,prow,pcol,brow,bcol;
  int ONE=1;
  dcomplex alpha = {1.0,0.0}; dcomplex beta = {0.0,0.0};
  int LOCr, LOCc, node, irow, icol;
  double mC_spin_i1,C_spin_i1;

  double *fd_dist;

  /* for time */
  dtime(&TStime);

  time1 = 0.0;
  time2 = 0.0;
  time3 = 0.0;
  time4 = 0.0;
  time5 = 0.0;
  time6 = 0.0;
  time8 = 0.0;
  time9 = 0.0;
  time10 = 0.0;
  time11 = 0.0;
  time81 = 0.0;
  time51 = 0.0;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);
  MPI_Barrier(mpi_comm_level1);

  n = calc->operators.orbitals;
  TZ = calc->core_charge;
  fd_dist = OpenMX_Solver_Real(owner,"opt:occupations",n);
  double *ko = OpenMX_Solver_Real(owner,"opt:band-energy",n+1);
  double *koS = OpenMX_Solver_Real(owner,"opt:band-overlap",n+1);
  dcomplex **H = OpenMX_Solver_ComplexMatrix(owner,"opt:band-H",n+1,n+1);
  const OpenMXOpticalCoefficients coefficients = {H[1]+1,(size_t)n*(n+1)-1,(size_t)n+1,1};

  /***********************************************
     find the number of states to be solved 
  ***********************************************/

  lumos = 0.4*((double)TZ-(double)system_charge)/2.0;
  if (lumos<50.0) lumos = 100.0;
  MaxN = (TZ-system_charge)/2 + (int)lumos;
  if (n<MaxN) MaxN = n;

  dtime(&Stime);
  const OpenMXSpinSpiralMesh mesh = OpenMX_OpticalMesh(calc,myid0,knum_i,knum_j,knum_k);
  T_knum = mesh.count;
  const int *T_k_op = mesh.weights;
  const double *T_KGrids1 = mesh.coordinates[0], *T_KGrids2 = mesh.coordinates[1], *T_KGrids3 = mesh.coordinates[2];
  sum_weights = mesh.total_weight;
  double **EIGEN = OpenMX_Solver_RealMatrix(owner,"opt:band-eigen",(size_t)(SpinP_switch+1)*T_knum,MaxN+1);

  /* Use a private grid. The SCF descriptors and BLACS handles must
     survive a CDDF mesh with a different rank distribution. */
  const OpenMXOpticalBandPlan plan = openmx_optical_band_plan(T_knum,SpinP_switch,numprocs0,myid0);
  if (!plan.count) OpenMX_Solver_Failure("invalid collinear optical MPI partition");
  const int all_knum = plan.single_pass;
  S_knum = plan.first;
  num_kloop0 = plan.count;
  MPI_Comm_split(mpi_comm_level1,plan.group,myid0,&point_comm);
  MPI_Comm_size(point_comm,&numprocs2);
  MPI_Comm_rank(point_comm,&myid2);
  Set_BLACS_variables(point_comm,numprocs2,myid2,n,n,&np_rows,&np_cols,&nblk,
      &my_prow,&my_pcol,&na_rows,&na_cols,&handle,&context,&na_rows_max,&na_cols_max,descriptor);
  const OpenMXOpticalDistribution distribution = {
    nblk,np_rows,np_cols,my_prow,my_pcol,na_rows,na_cols
  };
  /* A short axis can leave a process with no blocks. ScaLAPACK still
     needs valid argument addresses and a positive leading dimension. */
  const int storage_columns = na_cols > 0 ? na_cols : 1;
  dcomplex *Ss = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Ss",descriptor[8],storage_columns).values;
  dcomplex *Hs = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Hs",descriptor[8],storage_columns).values;
  dcomplex *Cs = OpenMX_Solver_OverwriteComplexView(owner,"opt:band-Cs",na_rows_max,na_cols_max).values;
  dtime(&Etime);
  time1 += Etime - Stime;

  spin = plan.spin;
 diagonalize1:
  /****************************************************
                      start kloop
  ****************************************************/

  dtime(&SiloopTime);

  for (kloop0=0; kloop0<num_kloop0; kloop0++){

    kloop = S_knum + kloop0;

    k1 = T_KGrids1[kloop];
    k2 = T_KGrids2[kloop];
    k3 = T_KGrids3[kloop];

    OpenMX_OpticalBandMatrices(calc,k1,k2,k3,spin,Cs,Hs,&distribution);

    /* diagonalize S */

    dtime(&Stime);

    {
      MPI_Comm_split(point_comm,my_pcol,my_prow,&mpi_comm_rows);
      MPI_Comm_split(point_comm,my_prow,my_pcol,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

      F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);
    }

    dtime(&Etime);
    time2 += Etime - Stime;

    {
      /*
	if (3<=level_stdout){
	printf(" myid0=%2d spin=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	myid0,spin,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n; i1++){
	printf("  Eigenvalues of OLP  %2d  %15.12f\n",i1,ko[i1]);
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

      for(i=0;i<na_rows;i++){
	for(j=0;j<na_cols;j++){
	  jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
	  Ss[j*na_rows+i].r = Ss[j*na_rows+i].r*ko[jg];
	  Ss[j*na_rows+i].i = Ss[j*na_rows+i].i*ko[jg];
	}
      }

    }

    /****************************************************
     1.0/sqrt(ko[l]) * U^t * H * U * 1.0/sqrt(ko[l])
    ****************************************************/

    dtime(&Stime);

    /* pzgemm */

    /* H * U * 1.0/sqrt(ko[l]) */

    for(i=0;i<na_rows_max*na_cols_max;i++){
      Cs[i].r = 0.0;
      Cs[i].i = 0.0;
    }
    Cblacs_barrier(context,"A");

    F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs,&ONE,&ONE,descriptor,Ss,&ONE,&ONE,descriptor,&beta,Cs,&ONE,&ONE,descriptor);

    /* 1.0/sqrt(ko[l]) * U^+ H * U * 1.0/sqrt(ko[l]) */

    for(i=0;i<na_rows*na_cols;i++){
      Hs[i].r = 0.0;
      Hs[i].i = 0.0;
    }
    Cblacs_barrier(context,"C");

    F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descriptor,Cs,&ONE,&ONE,descriptor,&beta,Hs,&ONE,&ONE,descriptor);

    /* penalty for ill-conditioning states */

    EV_cut0 = Threshold_OLP_Eigen;

    for (i1=1; i1<=n; i1++){

      ig = i1;
      jg = i1;
              
      brow = (ig-1)/nblk;
      bcol = (jg-1)/nblk;
    
      prow = brow%np_rows;
      pcol = bcol%np_cols;

      if(my_prow==prow && my_pcol==pcol){
	il = (brow/np_rows+1)*nblk+1;
	jl = (bcol/np_cols+1)*nblk+1;
	if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	  if(my_prow==prow){
	    il = il+(ig-1)%nblk;
	  }
	  il = il-nblk;
	}
	if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	  if(my_pcol==pcol){
	    jl = jl+(jg-1)%nblk;
	  }
	  jl = jl-nblk;
	}
	if(koS[i1]<EV_cut0){
	  Hs[(jl-1)*na_rows+il-1].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
	}
	mC_spin_i1 = Hs[(jl-1)*na_rows+il-1].r;
      }
      else{
	mC_spin_i1 = 0.0;
      }

      MPI_Allreduce(&mC_spin_i1, &C_spin_i1, 1, MPI_DOUBLE, MPI_SUM, point_comm);
 
      /* cutoff the interaction between the ill-conditioned state */

      if (1.0e+3<C_spin_i1){
	for (j1=1; j1<=n; j1++){

	  ig = i1;
	  jg = j1;
              
	  brow = (ig-1)/nblk;
	  bcol = (jg-1)/nblk;

	  prow = brow%np_rows;
	  pcol = bcol%np_cols;

	  if(my_prow==prow && my_pcol==pcol){
	    il = (brow/np_rows+1)*nblk+1;
	    jl = (bcol/np_cols+1)*nblk+1;
	    if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	      if(my_prow==prow){
		il = il+(ig-1)%nblk;
	      }
	      il = il-nblk;
	    }
	    if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	      if(my_pcol==pcol){
		jl = jl+(jg-1)%nblk;
	      }
	      jl = jl-nblk;
	    }
	    Hs[(jl-1)*na_rows+il-1] = Complex(0.0,0.0);
	  }

	  ig = j1;
	  jg = i1;
              
	  brow = (ig-1)/nblk;
	  bcol = (jg-1)/nblk;

	  prow = brow%np_rows;
	  pcol = bcol%np_cols;

	  if(my_prow==prow && my_pcol==pcol){
	    il = (brow/np_rows+1)*nblk+1;
	    jl = (bcol/np_cols+1)*nblk+1;
	    if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	      if(my_prow==prow){
		il = il+(ig-1)%nblk;
	      }
	      il = il-nblk;
	    }
	    if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	      if(my_pcol==pcol){
		jl = jl+(jg-1)%nblk;
	      }
	      jl = jl-nblk;
	    }
	    Hs[(jl-1)*na_rows+il-1] = Complex(0.0,0.0);
	  }
	}

	ig = i1;
	jg = i1;
              
	brow = (ig-1)/nblk;
	bcol = (jg-1)/nblk;

	prow = brow%np_rows;
	pcol = bcol%np_cols;

	if(my_prow==prow && my_pcol==pcol){
	  il = (brow/np_rows+1)*nblk+1;
	  jl = (bcol/np_cols+1)*nblk+1;
	  if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	    if(my_prow==prow){
	      il = il+(ig-1)%nblk;
	    }
	    il = il-nblk;
	  }
	  if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	    if(my_pcol==pcol){
	      jl = jl+(jg-1)%nblk;
	    }
	    jl = jl-nblk;
	  }
	  Hs[(jl-1)*na_rows+il-1].r = 1.0e+4;
	}
      }
      
    }

    dtime(&Etime);
    time3 += Etime - Stime;

    /* diagonalize H' */

    dtime(&Stime);

    MPI_Comm_split(point_comm,my_pcol,my_prow,&mpi_comm_rows);
    MPI_Comm_split(point_comm,my_prow,my_pcol,&mpi_comm_cols);

    mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
    mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);
	
    F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

    MPI_Comm_free(&mpi_comm_rows);
    MPI_Comm_free(&mpi_comm_cols);

    dtime(&Etime);
    time4 += Etime - Stime;

    for (l=1; l<=MaxN; l++){
      EIGEN[(size_t)spin*T_knum+kloop][l] = ko[l];
    }
    /*
      if (3<=level_stdout && 0<=kloop){
      printf(" myid0=%2d spin=%2d kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
      myid0,spin,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
      for (i1=1; i1<=n; i1++){
      if (SpinP_switch==0)
      printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
      i1,EIGEN[kloop][i1],EIGEN[kloop][i1]);
      else 
      printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
      i1,EIGEN[kloop][i1],EIGEN[T_knum+kloop][i1]);
      }
      }
    */
    /* calculation of wave functions */

    dtime(&Stime);

    if (all_knum==1){

      for(i=0;i<na_rows*na_cols;i++){
	Hs[i].r = 0.0;
	Hs[i].i = 0.0;
      }

      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descriptor,Cs,&ONE,&ONE,descriptor,&beta,Hs,&ONE,&ONE,descriptor);
      Cblacs_barrier(context,"A");

      if (myid2==0){

	for(node=0;node<numprocs2;node++){
     
	  if(node==0){

	    for(i=0;i<na_rows;i++){
	      for(j=0;j<na_cols;j++){
		ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;
		jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
		H[ig][jg].r = Hs[j*na_rows+i].r;
		H[ig][jg].i = Hs[j*na_rows+i].i;
	      }
	    }
	  }

	  else{
         
	    MPI_Recv(&irow, 1, MPI_INT, node, 10, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&icol, 1, MPI_INT, node, 20, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&LOCr, 1, MPI_INT, node, 40, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&LOCc, 1, MPI_INT, node, 50, point_comm, MPI_STATUS_IGNORE);
	    
	    MPI_Recv(Cs, LOCr*LOCc*2, MPI_DOUBLE, node, 30, point_comm, MPI_STATUS_IGNORE);

	    for(i=0;i<LOCr;i++){
	      for(j=0;j<LOCc;j++){
		ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+irow)%np_rows)*nblk + 1;
		jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+icol)%np_cols)*nblk + 1;
		H[ig][jg].r = Cs[j*LOCr+i].r;
		H[ig][jg].i = Cs[j*LOCr+i].i;
	      }
	    }
	  }
	}
      }
      else{
	MPI_Send(&my_prow, 1, MPI_INT, 0, 10, point_comm);
	MPI_Send(&my_pcol, 1, MPI_INT, 0, 20, point_comm);
	MPI_Send(&na_rows, 1, MPI_INT, 0, 40, point_comm);
	MPI_Send(&na_cols, 1, MPI_INT, 0, 50, point_comm);
	MPI_Send(Hs, na_rows*na_cols*2, MPI_DOUBLE, 0, 30, point_comm);
      } 

      /*
	! Broadcast the eigenvectors to all proceses 
      */

      for(i=1;i<=n;i++){
	MPI_Bcast(H[i],(n+1)*2,MPI_DOUBLE,0,point_comm);
      }

      dtime(&Etime0);
      time51 += Etime0 - Stime0;

    } /* if (all_knum==1) */

    dtime(&Etime);
    time5 += Etime - Stime;

  } /* kloop0 */

  dtime(&EiloopTime);

  if (SpinP_switch==1 && numprocs0==1 && spin==0){
    spin++;  
    goto diagonalize1; 
  }

  /****************************************************
     MPI:

     EIGEN
  ****************************************************/

  MPI_Barrier(mpi_comm_level1);
  dtime(&Stime);

  for (spin=0; spin<=SpinP_switch; spin++){
    for (kloop=0; kloop<T_knum; kloop++){

      /* get ID in the zeroth world */
      ID = openmx_optical_band_root(T_knum,SpinP_switch,numprocs0,spin,kloop);
      MPI_Bcast(&EIGEN[(size_t)spin*T_knum+kloop][0], MaxN+1, MPI_DOUBLE, ID, mpi_comm_level1);
    } 
  }

  dtime(&Etime);
  time6 += Etime - Stime;

  /**************************************
         find chemical potential
  **************************************/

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
      for (spin=0; spin<=SpinP_switch; spin++){
	for (l=1; l<=MaxN; l++){

	  x = (EIGEN[(size_t)spin*T_knum+kloop][l] - optical_mu)*calc->beta;

	  if (x<=-x_cut)      FermiF = 1.0;
	  else if (x>=x_cut)  FermiF = 0.0;
	  else                FermiF = 1.0/(1.0 + exp(x));

	  Num_State += FermiF*(double)T_k_op[kloop];

	} 
      }  
    } 

    if (SpinP_switch==0) 
      Num_State = 2.0*Num_State/sum_weights;
    else 
      Num_State = Num_State/sum_weights;
 
    Dnum = TZ - Num_State - system_charge;

    if (0.0<=Dnum) ChemP_MIN = optical_mu;
    else           ChemP_MAX = optical_mu;
    if (fabs(Dnum)<10e-14) po = 1;
  }
  while (po==0 && loop_num<2000);

  /*************************************************
     select the optical transition window
  *************************************************/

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
  for (spin=0; spin<=SpinP_switch; ++spin)
    for (kloop=0; kloop<T_knum; ++kloop)
      if (T_k_op[kloop] > 0)
        local_states = OpenMX_OpticalExtend(local_states,EIGEN[(size_t)spin*T_knum+kloop],MaxN,
                                            optical_mu,calc->beta,window);
  const OpenMXOpticalPairs pairs = OpenMX_OpticalRange(mpi_comm_level1,local_states,MaxN,myid2,numprocs2);

  /* YTL-end */

  /****************************************************
         if all_knum==1, calculate CDM and EDM
  ****************************************************/

  dtime(&Stime);

  if (all_knum==1){

    dtime(&Stime0);

    /* calculate CDM and EDM */

    spin = plan.spin;
    kloop = S_knum;

    k1 = T_KGrids1[kloop];
    k2 = T_KGrids2[kloop];
    k3 = T_KGrids3[kloop];

    /* weight of k-point */ 

    kw = (double)T_k_op[kloop];

    /* Refresh even the empty levels if the Fermi edge moved since the previous k point. */
    for (l=1; l<=pairs.states; ++l) {
      const double arg = (EIGEN[(size_t)spin*T_knum+kloop][l]-optical_mu)*calc->beta;
      const double occupation = arg < -x_cut ? 1.0 : arg > x_cut ? 0.0 : 1.0/(1.0+exp(arg));
      fd_dist[l-1] = (SpinP_switch==0 ? 2.0 : 1.0)*occupation*kw;
    }

    /* YTL-start */
    OpenMX_OpticalTransitions(calc,pairs,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop],
                             spin,n,EIGEN[(size_t)spin*T_knum+kloop],coefficients,fd_dist,MaxN,optical_mu);
    /* YTL-end */

    dtime(&Etime0);
    time81 += Etime0 - Stime0;

  } /* if (all_knum==1) */

  dtime(&Etime);
  time8 += Etime - Stime;

  dtime(&SiloopTime);

  /****************************************************
   ****************************************************
     diagonalization for calculating density matrix
     ****************************************************
     ****************************************************/

  if (all_knum!=1){

    spin = plan.spin;

  diagonalize2:

    /* for kloop */

    for (kloop0=0; kloop0<num_kloop0; kloop0++){

      kloop = kloop0 + S_knum;

      k1 = T_KGrids1[kloop];
      k2 = T_KGrids2[kloop];
      k3 = T_KGrids3[kloop];

      OpenMX_OpticalBandMatrices(calc,k1,k2,k3,spin,Cs,Hs,&distribution);

      /* diagonalize S */

      dtime(&Stime);

      MPI_Comm_split(point_comm,my_pcol,my_prow,&mpi_comm_rows);
      MPI_Comm_split(point_comm,my_prow,my_pcol,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

      F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);

      dtime(&Etime);
      time9 += Etime - Stime;
      /*
	if (3<=level_stdout){
	printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n; i1++){
	printf("  Eigenvalues of OLP  %2d  %15.12f\n",i1,ko[i1]);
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

      /* S * 1.0/sqrt(ko[l])  */

      for(i=0;i<na_rows;i++){
	for(j=0;j<na_cols;j++){
	  jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
	  Ss[j*na_rows+i].r = Ss[j*na_rows+i].r*ko[jg];
	  Ss[j*na_rows+i].i = Ss[j*na_rows+i].i*ko[jg];
	}
      }

      /****************************************************
          1/sqrt(ko) * U^t * H * U * 1/sqrt(ko)
      ****************************************************/

      /* pzgemm */

      /* H * U * 1/sqrt(ko) */
    
      for(i=0;i<na_rows_max*na_cols_max;i++){
	Cs[i].r = 0.0;
	Cs[i].i = 0.0;
      }

      Cblacs_barrier(context,"A");

      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs,&ONE,&ONE,descriptor,Ss,&ONE,&ONE,descriptor,&beta,Cs,&ONE,&ONE,descriptor);

      /* 1/sqrt(ko) * U^+ H * U * 1/sqrt(ko) */

      for(i=0;i<na_rows*na_cols;i++){
	Hs[i].r = 0.0;
	Hs[i].i = 0.0;
      }

      Cblacs_barrier(context,"C");

      F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descriptor,Cs,&ONE,&ONE,descriptor,&beta,Hs,&ONE,&ONE,descriptor);

      /* penalty for ill-conditioning states */

      EV_cut0 = Threshold_OLP_Eigen;

      for (i1=1; i1<=n; i1++){

	ig = i1;
	jg = i1;
              
	brow = (ig-1)/nblk;
	bcol = (jg-1)/nblk;
    
	prow = brow%np_rows;
	pcol = bcol%np_cols;

	if(my_prow==prow && my_pcol==pcol){
	  il = (brow/np_rows+1)*nblk+1;
	  jl = (bcol/np_cols+1)*nblk+1;
	  if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	    if(my_prow==prow){
	      il = il+(ig-1)%nblk;
	    }
	    il = il-nblk;
	  }
	  if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	    if(my_pcol==pcol){
	      jl = jl+(jg-1)%nblk;
	    }
	    jl = jl-nblk;
	  }
	  if(koS[i1]<EV_cut0){
	    Hs[(jl-1)*na_rows+il-1].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
	  }
	  mC_spin_i1 = Hs[(jl-1)*na_rows+il-1].r;
	}
	else{
	  mC_spin_i1 = 0.0;
	}

	MPI_Allreduce(&mC_spin_i1, &C_spin_i1, 1, MPI_DOUBLE, MPI_SUM, point_comm);
 
	/* cutoff the interaction between the ill-conditioned state */

	if (1.0e+3<C_spin_i1){
	  for (j1=1; j1<=n; j1++){

	    ig = i1;
	    jg = j1;
              
	    brow = (ig-1)/nblk;
	    bcol = (jg-1)/nblk;

	    prow = brow%np_rows;
	    pcol = bcol%np_cols;

	    if(my_prow==prow && my_pcol==pcol){
	      il = (brow/np_rows+1)*nblk+1;
	      jl = (bcol/np_cols+1)*nblk+1;
	      if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
		if(my_prow==prow){
		  il = il+(ig-1)%nblk;
		}
		il = il-nblk;
	      }
	      if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
		if(my_pcol==pcol){
		  jl = jl+(jg-1)%nblk;
		}
		jl = jl-nblk;
	      }
	      Hs[(jl-1)*na_rows+il-1] = Complex(0.0,0.0);
	    }

	    ig = j1;
	    jg = i1;
              
	    brow = (ig-1)/nblk;
	    bcol = (jg-1)/nblk;

	    prow = brow%np_rows;
	    pcol = bcol%np_cols;

	    if(my_prow==prow && my_pcol==pcol){
	      il = (brow/np_rows+1)*nblk+1;
	      jl = (bcol/np_cols+1)*nblk+1;
	      if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
		if(my_prow==prow){
		  il = il+(ig-1)%nblk;
		}
		il = il-nblk;
	      }
	      if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
		if(my_pcol==pcol){
		  jl = jl+(jg-1)%nblk;
		}
		jl = jl-nblk;
	      }
	      Hs[(jl-1)*na_rows+il-1] = Complex(0.0,0.0);
	    }
	  }

	  ig = i1;
	  jg = i1;
              
	  brow = (ig-1)/nblk;
	  bcol = (jg-1)/nblk;

	  prow = brow%np_rows;
	  pcol = bcol%np_cols;

	  if(my_prow==prow && my_pcol==pcol){
	    il = (brow/np_rows+1)*nblk+1;
	    jl = (bcol/np_cols+1)*nblk+1;
	    if(((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
	      if(my_prow==prow){
		il = il+(ig-1)%nblk;
	      }
	      il = il-nblk;
	    }
	    if(((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
	      if(my_pcol==pcol){
		jl = jl+(jg-1)%nblk;
	      }
	      jl = jl-nblk;
	    }
	    Hs[(jl-1)*na_rows+il-1].r = 1.0e+4;
	  }
	}
      
      }

      /* diagonalize H' */

      dtime(&Stime);

      MPI_Comm_split(point_comm,my_pcol,my_prow,&mpi_comm_rows);
      MPI_Comm_split(point_comm,my_prow,my_pcol,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

      F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);

      dtime(&Etime);
      time10 += Etime - Stime;
      /*
	if (3<=level_stdout && 0<=kloop){
	printf("  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
	kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n; i1++){
	printf("  Eigenvalues of Kohn-Sham(DM) spin=%2d i1=%2d %15.12f\n",
	spin,i1,ko[i1]);
	}
	}
      */
      /****************************************************
        transformation to the original eigenvectors.
	     NOTE JRCAT-244p and JAIST-2122p 
      ****************************************************/

      for(i=0;i<na_rows*na_cols;i++){
	Hs[i].r = 0.0;
	Hs[i].i = 0.0;
      }

      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descriptor,Cs,&ONE,&ONE,descriptor,&beta,Hs,&ONE,&ONE,descriptor);
      Cblacs_barrier(context,"A");

      if (myid2==0){

	for(node=0;node<numprocs2;node++){

	  if(node==0){

	    for(i=0;i<na_rows;i++){
	      for(j=0;j<na_cols;j++){
		ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;
		jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
		H[ig][jg].r = Hs[j*na_rows+i].r;
		H[ig][jg].i = Hs[j*na_rows+i].i;
	      }
	    }
	  }

	  else{
         
	    MPI_Recv(&irow, 1, MPI_INT, node, 10, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&icol, 1, MPI_INT, node, 20, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&LOCr, 1, MPI_INT, node, 40, point_comm, MPI_STATUS_IGNORE);
	    MPI_Recv(&LOCc, 1, MPI_INT, node, 50, point_comm, MPI_STATUS_IGNORE);
         
	    MPI_Recv(Cs, LOCr*LOCc*2, MPI_DOUBLE, node, 30, point_comm, MPI_STATUS_IGNORE);

	    for(i=0;i<LOCr;i++){
	      for(j=0;j<LOCc;j++){
		ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+irow)%np_rows)*nblk + 1;
		jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+icol)%np_cols)*nblk + 1;
		H[ig][jg].r = Cs[j*LOCr+i].r;
		H[ig][jg].i = Cs[j*LOCr+i].i;
	      }
	    }
	  }
	}
      }
      else{
	MPI_Send(&my_prow, 1, MPI_INT, 0, 10, point_comm);
	MPI_Send(&my_pcol, 1, MPI_INT, 0, 20, point_comm);
	MPI_Send(&na_rows, 1, MPI_INT, 0, 40, point_comm);
	MPI_Send(&na_cols, 1, MPI_INT, 0, 50, point_comm);
	MPI_Send(Hs, na_rows*na_cols*2, MPI_DOUBLE, 0, 30, point_comm);
      } 

      /*
	! Broadcast the eigenvectors to all proceses 
      */

      for(i=1;i<=n;i++){
	MPI_Bcast(H[i],(n+1)*2,MPI_DOUBLE,0,point_comm);
      }

      /* YTL-start */
      for (i=0; i<n; i++) fd_dist[i] = 0.0; /* initialize fermi-dirac distribution */
      /* YTL-end */

      /****************************************************
                   calculation of Fermi function
      ****************************************************/

      dtime(&Stime);

      /* weight of k-point */ 

      kw = (double)T_k_op[kloop];

      /* Refresh even the empty levels if the Fermi edge moved since the previous k point. */
      for (l=1; l<=pairs.states; ++l) {
        const double arg = (EIGEN[(size_t)spin*T_knum+kloop][l]-optical_mu)*calc->beta;
        const double occupation = arg < -x_cut ? 1.0 : arg > x_cut ? 0.0 : 1.0/(1.0+exp(arg));
        fd_dist[l-1] = (SpinP_switch==0 ? 2.0 : 1.0)*occupation*kw;
      }

      /* YTL-start */
      OpenMX_OpticalTransitions(calc,pairs,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop],
                               spin,n,EIGEN[(size_t)spin*T_knum+kloop],coefficients,fd_dist,MaxN,optical_mu);
      /* YTL-end */

      dtime(&Etime);
      time11 += Etime - Stime;

    } /* kloop0 */

    if (SpinP_switch==1 && numprocs0==1 && spin==0){
      spin++;  
      goto diagonalize2; 
    }

  } /* if (all_knum!=1) */

  /* YTL-start */

  /****************************************************
    collect all the contributions conductivities and 
    dielectric functions
  ****************************************************/

  Calc_optical_2(calc,sum_weights);

  /* YTL-end */

  Cblacs_gridexit(context);
  Cfree_blacs_system_handle(handle);
  MPI_Comm_free(&point_comm);

  /* for elapsed time */

  if (measure_time){
    printf("myid0=%2d time1 =%9.4f\n",myid0,time1);fflush(stdout);
    printf("myid0=%2d time2 =%9.4f\n",myid0,time2);fflush(stdout);
    printf("myid0=%2d time3 =%9.4f\n",myid0,time3);fflush(stdout);
    printf("myid0=%2d time4 =%9.4f\n",myid0,time4);fflush(stdout);
    printf("myid0=%2d time5 =%9.4f\n",myid0,time5);fflush(stdout);
    printf("myid0=%2d time51=%9.4f\n",myid0,time51);fflush(stdout);
    printf("myid0=%2d time6 =%9.4f\n",myid0,time6);fflush(stdout);
    printf("myid0=%2d time8 =%9.4f\n",myid0,time8);fflush(stdout);
    printf("myid0=%2d time81=%9.4f\n",myid0,time81);fflush(stdout);
    printf("myid0=%2d time9 =%9.4f\n",myid0,time9);fflush(stdout);
    printf("myid0=%2d time10=%9.4f\n",myid0,time10);fflush(stdout);
    printf("myid0=%2d time11=%9.4f\n",myid0,time11);fflush(stdout);
  }

  MPI_Barrier(mpi_comm_level1);
  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
}

