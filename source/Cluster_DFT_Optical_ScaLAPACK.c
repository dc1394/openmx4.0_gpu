/**********************************************************************
  Cluster_DFT_Optical_ScaLAPACK.c:

  Cluster_DFT_Optical_ScaLAPACK.c is a subroutine to calculate optical
  conductivities and dielectric functions based on a collinear DFT

  Log of Cluster_DFT_Optical_ScaLAPACK.c:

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
#include "openmx_core_optical.h"
#include "openmx_core_partition.h"
#include "openmx_mpi_rows.h"
#include "openmx_solver_workspace.h"
#include "lapack_prototypes.h"
#include <omp.h>

#define  measure_time   0


void solve_evp_real_( int *n1, int *n2, double *Cs, int *na_rows1, double *a, double *Ss, int *na_rows2, int *nblk, 
                      int *mpi_comm_rows_int, int *mpi_comm_cols_int);

void elpa_solve_evp_real_2stage_double_impl_( int *n1, int *n2, double *Cs, int *na_rows1, double *a, double *Ss, int *na_rows2, 
                                              int *nblk, int *na_cols1, int *mpi_comm_rows_int, int *mpi_comm_cols_int, int *mpiworld);



static double Cluster_collinear_Optical(OpenMXChemicalPotentials *chemical, const OpenMXAtomicViews *atomic,
				char *mode,
				int SCF_iter,
				int SpinP_switch,
				double **ko,
				double *****nh, double ****CntOLP,
				double *****CDM,
				double *****EDM,
				EXX_t *exx,
				dcomplex ****exx_CDM,
				double *Uexx,
				double Eele0[2], double Eele1[2],
				int myworld1,
				int *NPROCS_ID1,
				int *Comm_World1,
				int *NPROCS_WD1,
				int *Comm_World_StartID1,
				MPI_Comm *MPI_CommWD1,
                                int *is2,
                                int *ie2,
				double *Ss,
				double *Cs,
				double *Hs, 
				double *CDM1,
                                int size_H1, 
                                int *SP_NZeros,
                                int *SP_Atoms, 
                                double **EVec1,
                                double *Work1, const OpenMXLocalBasisViews *local_basis);



double Cluster_DFT_Optical_ScaLAPACK(OpenMXChemicalPotentials *chemical, const OpenMXAtomicViews *atomic,
                   char *mode,
                   int SCF_iter,
                   int SpinP_switch,
                   double **Cluster_ko,
                   double *****nh,
                   double *****ImNL,
                   double ****OLP0,
                   double *****CDM,
                   double *****EDM,
                   EXX_t *exx, 
                   dcomplex ****exx_CDM,
                   double *Uexx,
                   double Eele0[2], double Eele1[2],
		   int myworld1,
		   int *NPROCS_ID1,
		   int *Comm_World1,
		   int *NPROCS_WD1,
		   int *Comm_World_StartID1,
		   MPI_Comm *MPI_CommWD1,
		   int *is2,
		   int *ie2,
		   double *Ss,
		   double *Cs,
		   double *Hs, 
		   double *CDM1,
		   int size_H1, 
                   int *SP_NZeros,
                   int *SP_Atoms, 
                   double **EVec1,
                   double *Work1, const OpenMXLocalBasisViews *local_basis)
{
  double time0 = 0.0;

  /****************************************************
         collinear without spin-orbit coupling
  ****************************************************/

  if ( (SpinP_switch==0 || SpinP_switch==1) && SO_switch==0 ){

    time0 = Cluster_collinear_Optical(chemical, atomic,  mode,SCF_iter,SpinP_switch,Cluster_ko,
				       nh,  OLP0,CDM,EDM,exx,exx_CDM,Uexx,Eele0,Eele1,
				       myworld1,NPROCS_ID1,Comm_World1,NPROCS_WD1,
				       Comm_World_StartID1,MPI_CommWD1,is2,ie2,
				       Ss,Cs,Hs,CDM1,size_H1,SP_NZeros,SP_Atoms,EVec1,Work1 , local_basis);
  }

  /****************************************************
           collinear with spin-orbit coupling
  ****************************************************/

  else if ( (SpinP_switch==0 || SpinP_switch==1) && SO_switch==1 ){
    printf("Spin-orbit coupling is not supported for collinear DFT calculations.\n");
    MPI_Finalize();
    exit(1);
  }

  /****************************************************
   non-collinear with and without spin-orbit coupling
  ****************************************************/

  else if (SpinP_switch==3){
    time0 = OpenMX_ClusterOpticalSpinor(chemical,atomic,mode,SCF_iter,nh,ImNL,OLP0,local_basis);
  }

  return time0;
}




static double Cluster_collinear_Optical(OpenMXChemicalPotentials *chemical, const OpenMXAtomicViews *atomic,
				char *mode,
				int SCF_iter,
				int SpinP_switch,
				double **ko,
				double *****nh, double ****CntOLP,
				double *****CDM,
				double *****EDM,
				EXX_t *exx,
				dcomplex ****exx_CDM,
				double *Uexx,
				double Eele0[2], double Eele1[2],
				int myworld1,
				int *NPROCS_ID1,
				int *Comm_World1,
				int *NPROCS_WD1,
				int *Comm_World_StartID1,
				MPI_Comm *MPI_CommWD1,
                                int *is2,
                                int *ie2,
				double *Ss,
				double *Cs,
				double *Hs, 
				double *CDM1,
                                int size_H1, 
                                int *SP_NZeros,
                                int *SP_Atoms, 
                                double **EVec1,
                                double *Work1, const OpenMXLocalBasisViews *local_basis)
{
  int i,j,l,n,n2,n1,i1,i1s,j1,k1,l1;
  int wan,HOMO0,HOMO1;
  int *MP;
  int step,wstep,nstep,istart,iend;
  int spin,po,num0,num1,ires;
  int ct_AN,k,wanA,tnoA,wanB,tnoB;
  int GA_AN,Anum,loopN,Gc_AN;
  int MA_AN,LB_AN,GB_AN,Bnum,MaxN;
  int wan1,mul,m,bcast_flag;
  int *is1,*ie1;
  double time0,lumos,av_num;
  double *OneD_Mat1;
  double ***H;
  double TZ,my_sum,sum,sumE,max_x=60.0;
  double sum0,sum1,sum2,sum3;
  double tmp1,tmp2,eig;
  double Num_State,x,FermiF,Dnum,Dnum2;
  double dum,ChemP_MAX,ChemP_MIN,spin_degeneracy;
  double TStime,TEtime;
  double FermiEps = 1.0e-13;
  double EV_cut0;
  double res;
  int numprocs0,myid0;
  int numprocs1,myid1;
  int ID;
  char *Name_Angular[Supported_MaxL+1][2*(Supported_MaxL+1)+1];
  char *Name_Multiple[20];
  double OLP_eigen_cut=Threshold_OLP_Eigen;
  char file_EV[YOUSO10] = ".EV";
  char buf[fp_bsize];          /* setvbuf */
  FILE *fp_EV;
  double stime, etime;
  double time1,time2,time3,time4,time5,time6,time7;

  /* for OpenMP */
  int OMPID,Nthrds,Nprocs;

  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  int info,ig,jg,il,jl,prow,pcol,brow,bcol;
  int ZERO=0, ONE=1;
  double alpha = 1.0; double beta = 0.0;
  int LOCr, LOCc, node, irow, icol;
  double C_spin_i1,mC_spin_i1;
  int sp;

  int ID0,IDS,IDR,Max_Num_Snd_EV,Max_Num_Rcv_EV;
  int *Num_Snd_EV,*Num_Rcv_EV;
  int *index_Snd_i,*index_Snd_j,*index_Rcv_i,*index_Rcv_j;
  double *EVec_Snd,*EVec_Rcv;
  MPI_Status stat;
  MPI_Request request;

/* YTL-start */
  double* fd_dist;
  dcomplex** LCAO;
/* YTL-end */

  /* for time */
  MPI_Barrier(mpi_comm_level1);
  dtime(&TStime);

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  MPI_Comm_size(MPI_CommWD1[myworld1],&numprocs1);
  MPI_Comm_rank(MPI_CommWD1[myworld1],&myid1);

  /****************************************************
             calculation of the array size
  ****************************************************/

  n = 0;
  for (i=1; i<=atomnum; i++){
    wanA  = WhatSpecies[i];
    n = n + atomic->species.contracted_orbitals[wanA];
  }
  n2 = n + 2;

  /****************************************************
   Allocation

   int     MP[List_YOUSO[1]]
   double  H[List_YOUSO[23]][n2][n2]  
  ****************************************************/

  MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);

  is1 = (int*)malloc(sizeof(int)*numprocs1);
  ie1 = (int*)malloc(sizeof(int)*numprocs1);

  Num_Snd_EV = (int*)malloc(sizeof(int)*numprocs1);
  Num_Rcv_EV = (int*)malloc(sizeof(int)*numprocs1);

  /* YTL-start */

  /* Step (1) : calculate < phi( atom a, orbital alpha ) | nabla operator | phi( atom b, orbital beta ) > */
  Calc_NabraMatrixElements(atomic, local_basis);

  Initialize_optical();

  fd_dist = (double*)malloc(sizeof(double)*n);

  LCAO = (dcomplex**)malloc(sizeof(dcomplex*)*n2);
  for (i1=0;i1<n2;i1++) LCAO[i1] = (dcomplex*)malloc(sizeof(dcomplex)*n2);

  /* YTL-end */

  if (measure_time){
    time1 = 0.0;
    time2 = 0.0;
    time3 = 0.0;
    time4 = 0.0;
    time5 = 0.0;
    time6 = 0.0;
    time7 = 0.0;
  }

  if      (SpinP_switch==0) spin_degeneracy = 2.0;
  else if (SpinP_switch==1) spin_degeneracy = 1.0;

  /****************************************************
                   total core charge
  ****************************************************/

  TZ = 0.0;
  for (i=1; i<=atomnum; i++){
    wan = WhatSpecies[i];
    TZ = TZ + atomic->species.core_charge[wan];
  }

  /****************************************************
         set the matrix size n
  ****************************************************/

  n = Size_Total_Matrix;

  /****************************************************
         find the numbers of partions for MPI
  ****************************************************/

  if ( numprocs1<=n ){

    av_num = (double)n/(double)numprocs1;

    for (ID=0; ID<numprocs1; ID++){
      is1[ID] = (int)(av_num*(double)ID) + 1; 
      ie1[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is1[0] = 1;
    ie1[numprocs1-1] = n; 

  }

  else{

    for (ID=0; ID<n; ID++){
      is1[ID] = ID + 1; 
      ie1[ID] = ID + 1;
    }
    for (ID=n; ID<numprocs1; ID++){
      is1[ID] =  1;
      ie1[ID] = -2;
    }
  }

  /****************************************************
       1. diagonalize the overlap matrix     
       2. search negative eigenvalues
  ****************************************************/

  MPI_Barrier(mpi_comm_level1);

  if (SCF_iter==1){
    Overlap_Cluster_Ss(CntOLP,Cs,MP,myworld1);
  }

  if (SpinP_switch==1 && numprocs0==1){
    Hamiltonian_Cluster_Hs(nh[0],Hs,MP,0,0);
  }
  else{
    for (spin=0; spin<=SpinP_switch; spin++){
      Hamiltonian_Cluster_Hs(nh[spin],Hs,MP,spin,myworld1);
    } 
  }

  if (SCF_iter==1){

    if (measure_time) dtime(&stime);

    MPI_Comm_split(MPI_CommWD1[myworld1],my_pcol,my_prow,&mpi_comm_rows);
    MPI_Comm_split(MPI_CommWD1[myworld1],my_prow,my_pcol,&mpi_comm_cols);

    mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
    mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

    F77_NAME(solve_evp_real,SOLVE_EVP_REAL)(&n, &n, Cs, &na_rows, &ko[0][1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

    MPI_Comm_free(&mpi_comm_rows);
    MPI_Comm_free(&mpi_comm_cols);

    /* minus eigenvalues to 1.0e-10 */

    for (l=1; l<=n; l++){
      if (ko[0][l]<0.0) ko[0][l] = 1.0e-10;
      EV_S[l] = ko[0][l];
    }

    /* print to the standard output */

    if (2<=level_stdout && myid0==Host_ID){
      for (l=1; l<=n; l++){
	printf("  Eigenvalues of OLP  %2d  %18.15f\n",l,ko[0][l]);fflush(stdout);
      }
    }

    /* calculate S*1/sqrt(ko) */

    for (l=1; l<=n; l++){
      IEV_S[l] = 1.0/sqrt(ko[0][l]);
    }

    for(i=0;i<na_rows;i++){
      for(j=0;j<na_cols;j++){
	jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
	Ss[j*na_rows+i] = Ss[j*na_rows+i]*IEV_S[jg];
      }
    }

   if (measure_time){
      dtime(&etime);
      time1 += etime - stime; 
    }
  }

  /****************************************************
    calculations of eigenvalues for up and down spins

     Note:
         MP indicates the starting position of
              atom i in arraies H and S
  ****************************************************/

  MPI_Barrier(mpi_comm_level1);

  /* find the maximum states in solved eigenvalues */

  if (SCF_iter==1){
    MaxN = n;
  }
  else {

    if ( strcasecmp(mode,"scf")==0 ) 
      lumos = (double)n*0.100;      
    else if ( strcasecmp(mode,"dos")==0 )
      lumos = (double)n*0.200;      

    if (lumos<400.0) lumos = 400.0;
    MaxN = (TZ-system_charge)/2 + (int)lumos;
    if (n<MaxN) MaxN = n;
    
    if (cal_partial_charge) MaxN = n; 
  }

  if ( numprocs1<=MaxN ){
    
    av_num = (double)MaxN/(double)numprocs1;
    for (ID=0; ID<numprocs1; ID++){
      is2[ID] = (int)(av_num*(double)ID) + 1; 
      ie2[ID] = (int)(av_num*(double)(ID+1)); 
    }
    
    is2[0] = 1;
    ie2[numprocs1-1] = MaxN; 
  }

  else{

    for (ID=0; ID<MaxN; ID++){
      is2[ID] = ID + 1; 
      ie2[ID] = ID + 1;
    }

    for (ID=MaxN; ID<numprocs1; ID++){
      is2[ID] =  1;
      ie2[ID] =  0;
    }
  }

  /* making data structure of MPI communicaition for eigenvectors */

  for (ID=0; ID<numprocs1; ID++){
    Num_Snd_EV[ID] = 0;
    Num_Rcv_EV[ID] = 0;
  }

  for(i=0; i<na_rows; i++){

    ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;

    po = 0;
    for (ID=0; ID<numprocs1; ID++){
      if (is2[ID]<=ig && ig <=ie2[ID]){
        po = 1;
        ID0 = ID;
        break;
      }
    }

    if (po==1) Num_Snd_EV[ID0] += na_cols;
  }

  for (ID=0; ID<numprocs1; ID++){
    IDS = (myid1 + ID) % numprocs1;
    IDR = (myid1 - ID + numprocs1) % numprocs1;
    if (ID!=0){
      MPI_Isend(&Num_Snd_EV[IDS], 1, MPI_INT, IDS, 999, MPI_CommWD1[myworld1], &request);
      MPI_Recv(&Num_Rcv_EV[IDR], 1, MPI_INT, IDR, 999, MPI_CommWD1[myworld1], &stat);
      MPI_Wait(&request,&stat);
    }
    else{
      Num_Rcv_EV[IDR] = Num_Snd_EV[IDS];
    }
  }

  Max_Num_Snd_EV = 0;
  Max_Num_Rcv_EV = 0;
  for (ID=0; ID<numprocs1; ID++){
    if (Max_Num_Snd_EV<Num_Snd_EV[ID]) Max_Num_Snd_EV = Num_Snd_EV[ID];
    if (Max_Num_Rcv_EV<Num_Rcv_EV[ID]) Max_Num_Rcv_EV = Num_Rcv_EV[ID];
  }  

  index_Snd_i = (int*)malloc(sizeof(int)*Max_Num_Snd_EV);
  index_Snd_j = (int*)malloc(sizeof(int)*Max_Num_Snd_EV);
  EVec_Snd = (double*)malloc(sizeof(double)*Max_Num_Snd_EV);
  index_Rcv_i = (int*)malloc(sizeof(int)*Max_Num_Rcv_EV);
  index_Rcv_j = (int*)malloc(sizeof(int)*Max_Num_Rcv_EV);
  EVec_Rcv = (double*)malloc(sizeof(double)*Max_Num_Rcv_EV);

  /* initialize ko */
  for (spin=0; spin<=SpinP_switch; spin++){
    for (i1=1; i1<=n; i1++){
      ko[spin][i1] = 10000.0;
    }
  }

  /* spin=myworld1 */

  spin = myworld1;

 diagonalize:

  if (measure_time) dtime(&stime);

  /* pdgemm */

  /* H * U * 1.0/sqrt(ko[l]) */

  for(i=0;i<na_rows_max*na_cols_max;i++){
    Cs[i] = 0.0;
  }

  Cblacs_barrier(ictxt1,"A");
  F77_NAME(pdgemm,PDGEMM)("N","N",&n,&n,&n,&alpha,Hs,&ONE,&ONE,descH,Ss,&ONE,&ONE,descS,&beta,Cs,&ONE,&ONE,descC);

  /* 1.0/sqrt(ko[l]) * U^+ H * U * 1.0/sqrt(ko[l]) */

  for(i=0;i<na_rows*na_cols;i++){
    Hs[i] = 0.0;
  }

  Cblacs_barrier(ictxt1,"C");
  F77_NAME(pdgemm,PDGEMM)("T","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descS,Cs,&ONE,&ONE,descC,&beta,Hs,&ONE,&ONE,descH);

  if (measure_time){
    dtime(&etime);
    time2 += etime - stime;
  }

  /*  The output C matrix is distributed by column. */

  if (measure_time) dtime(&stime);

  MPI_Comm_split(MPI_CommWD1[myworld1],my_pcol,my_prow,&mpi_comm_rows);
  MPI_Comm_split(MPI_CommWD1[myworld1],my_prow,my_pcol,&mpi_comm_cols);

  mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
  mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

  F77_NAME(solve_evp_real,SOLVE_EVP_REAL)(&n, &MaxN, Hs, &na_rows, &ko[spin][1], Cs, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int);

  MPI_Comm_free(&mpi_comm_rows);
  MPI_Comm_free(&mpi_comm_cols);

  if (measure_time){
    dtime(&etime);
    time3 += etime - stime;
  }

  /****************************************************
      transformation to the original eigenvectors.
                       NOTE 244P
  ****************************************************/

  if (measure_time) dtime(&stime);

  for(i=0;i<na_rows*na_cols;i++){
    Hs[i] = 0.0;
  }

  F77_NAME(pdgemm,PDGEMM)("T","T",&n,&n,&n,&alpha,Cs,&ONE,&ONE,descC,Ss,&ONE,&ONE,descS,&beta,Hs,&ONE,&ONE,descH);
  Cblacs_barrier(ictxt1,"A");

  /* MPI communications of Hs, and store them into EVec1 */

  for (ID=0; ID<numprocs1; ID++){
    
    IDS = (myid1 + ID) % numprocs1;
    IDR = (myid1 - ID + numprocs1) % numprocs1;

    k = 0;
    for(i=0; i<na_rows; i++){

      ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;
      if (is2[IDS]<=ig && ig <=ie2[IDS]){

        for (j=0; j<na_cols; j++){
          jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
 
          index_Snd_i[k] = ig;
          index_Snd_j[k] = jg;
          EVec_Snd[k] = Hs[j*na_rows+i];
          k++; 
	}
      }
    }

    if (ID!=0){

      MPI_Isend(index_Snd_i, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD1[myworld1], &request);
      MPI_Recv(index_Rcv_i, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD1[myworld1], &stat);
      MPI_Wait(&request,&stat);
      MPI_Isend(index_Snd_j, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD1[myworld1], &request);
      MPI_Recv(index_Rcv_j, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD1[myworld1], &stat);
      MPI_Wait(&request,&stat);
      MPI_Isend(EVec_Snd, Num_Snd_EV[IDS], MPI_DOUBLE, IDS, 999, MPI_CommWD1[myworld1], &request);
      MPI_Recv(EVec_Rcv, Num_Rcv_EV[IDR], MPI_DOUBLE, IDR, 999, MPI_CommWD1[myworld1], &stat);
      MPI_Wait(&request,&stat);
    }
    else{
      for(k=0; k<Num_Snd_EV[IDS]; k++){
        index_Rcv_i[k] = index_Snd_i[k];
        index_Rcv_j[k] = index_Snd_j[k];
        EVec_Rcv[k] = EVec_Snd[k];
      } 
    }

    for(k=0; k<Num_Rcv_EV[IDR]; k++){
      ig = index_Rcv_i[k];
      jg = index_Rcv_j[k];
      m = (ig-is2[myid1])*n + jg - 1;
      EVec1[spin][m] = EVec_Rcv[k];
    }
  }

  if (measure_time){
    dtime(&etime);
    time4 += etime - stime;
  }
  
  if (SpinP_switch==1 && numprocs0==1 && spin==0){
    spin++;
    Hamiltonian_Cluster_Hs(nh[spin],Hs,MP,spin,spin);
    goto diagonalize; 
  }
  
  if (measure_time) dtime(&stime);
  
  /*********************************************** 
    MPI: ko
  ***********************************************/
  
  for (sp=0; sp<=SpinP_switch; sp++){
    MPI_Bcast(&ko[sp][1],MaxN,MPI_DOUBLE,Comm_World_StartID1[sp],mpi_comm_level1);
  }
 
  if ( strcasecmp(mode,"scf")==0 ){

    if (2<=level_stdout){
      for (i1=1; i1<=MaxN; i1++){
	if (SpinP_switch==0){
	  printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
		 i1,ko[0][i1],ko[0][i1]);
	}
	else{
	  printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
		 i1,ko[0][i1],ko[1][i1]);
	}
      }
    }

    /****************************************************
              searching of chemical potential
    ****************************************************/

    po = 0;
    loopN = 0;

    ChemP_MAX = 30.0;  
    ChemP_MIN =-30.0;
  
    do {

      chemical->chemical_potential = 0.50*(ChemP_MAX + ChemP_MIN);
      Num_State = 0.0;

      for (spin=0; spin<=SpinP_switch; spin++){
	for (i1=1; i1<=MaxN; i1++){
	  x = (ko[spin][i1] - chemical->chemical_potential)*Beta;
	  if (x<=-max_x) x = -max_x;
	  if (max_x<=x)  x = max_x;
	  FermiF = 1.0/(1.0 + exp(x));
	  Num_State = Num_State + spin_degeneracy*FermiF;
	  if (0.5<FermiF) Cluster_HOMO[spin] = i1;
	}
      }

      Dnum = (TZ - Num_State) - system_charge;
      if (0.0<=Dnum) ChemP_MIN = chemical->chemical_potential;
      else           ChemP_MAX = chemical->chemical_potential;
      if (fabs(Dnum)<1.0e-14) po = 1;

      if (myid1==Host_ID && 2<=level_stdout){
	printf("ChemP=%15.12f TZ=%15.12f Num_state=%15.12f\n",chemical->chemical_potential,TZ,Num_State);
      }

      loopN++;

    } 
    while (po==0 && loopN<1000); 

    if (2<=level_stdout){
      printf("  ChemP=%15.12f\n",chemical->chemical_potential);
    }

    if (measure_time){
      dtime(&etime);
      time5 += etime - stime;
    }

    /* YTL-start */

    /*************************************************
        select the optical transition window
    *************************************************/

    /* determine the maximum unoccupied state */

    const double window = (CDDF_max_eV-CDDF_min_eV)/eV2Hartree + CDDF_AddMaxE/eV2Hartree;

    /* YTL-New-start */
    /* Shifted Chemical Potential */
    double ChemP_ori=chemical->chemical_potential;
    chemical->chemical_potential=ChemP_ori+CDDF_Shift_ChemP;
    if (myid1==Host_ID){ printf(" Chemical Potential + Shifted Chemical Potential = %8.5lf + %8.5lf = %8.5lf (eV)\n",ChemP_ori*eV2Hartree,CDDF_Shift_ChemP*\
				eV2Hartree,chemical->chemical_potential*eV2Hartree); fflush(stdout); }
    /* YTL-New-end */

    int local_states = 0;
    for (spin=0; spin<=SpinP_switch; ++spin)
      local_states = OpenMX_OpticalExtend(local_states,ko[spin],MaxN,chemical->chemical_potential,Beta,window);
    const OpenMXOpticalPairs pairs = OpenMX_OpticalRange(mpi_comm_level1,local_states,MaxN,myid0,numprocs0);


    /* YTL-end */

    /*
      if (spin==1){
	printf("ABC3 myid0=%2d\n",myid0);
	MPI_Finalize(); 
	exit(0);
      }
    */

    /****************************************************
            calculation of Fermi function
    ****************************************************/

    for (spin=0; spin<=SpinP_switch; spin++){
      for (i1=1; i1<=MaxN; i1++){

	x = (ko[spin][i1] - chemical->chemical_potential)*Beta;
	if (x<=-max_x) x = -max_x;
	if (max_x<=x)  x = max_x;
	FermiF = 1.0/(1.0 + exp(x));

        /* YTL-start */
        /* get Fermi-Dirac distribution */
        if (SpinP_switch==0){
          fd_dist[i1-1] = 2.0*FermiF;
        }else if (SpinP_switch==1){
          fd_dist[i1-1] = FermiF;
        }
        /* YTL-end */
      }

      /* YTL-start */

      double *array0;    
      int *is3,*ie3;
      int numprocs3,ID1,max_width;

      numprocs3 = NPROCS_WD1[spin];

      is3 = (int*)malloc(sizeof(int)*numprocs3);
      ie3 = (int*)malloc(sizeof(int)*numprocs3);

      if ( numprocs3<=MaxN ){

	av_num = (double)MaxN/(double)numprocs3;
	for (ID=0; ID<numprocs3; ID++){
	  is3[ID] = (int)(av_num*(double)ID) + 1; 
	  ie3[ID] = (int)(av_num*(double)(ID+1)); 
	}

	is3[0] = 1;
	ie3[numprocs3-1] = MaxN; 
      }

      else{
	for (ID=0; ID<MaxN; ID++){
	  is3[ID] = ID + 1; 
	  ie3[ID] = ID + 1;
	}
	for (ID=MaxN; ID<numprocs3; ID++){
	  is3[ID] =  1;
	  ie3[ID] = -2;
	}
      }

      max_width = -100;
      for (ID=0; ID<numprocs3; ID++){
        if (max_width<(ie3[ID]-is3[ID]+1)) max_width = ie3[ID] - is3[ID] + 1;
      }

      array0 = (double*)malloc(sizeof(double)*n*max_width);

      for (ID=0; ID<numprocs3; ID++){

	ID0 = Comm_World_StartID1[spin] + ID; 

        if (myid0==ID0){
          for (i1=0; i1<(ie3[ID]-is3[ID]+1)*n; i1++){
            array0[i1] = EVec1[spin][i1]; 
	  }
	}

        if (0<(ie3[ID]-is3[ID]+1)){

	  /*
          printf("VVV1 n=%2d ID0=%2d  %2d\n",n,ID0,(ie3[ID]-is3[ID]+1));
	  */

	  MPI_Bcast(array0,(ie3[ID]-is3[ID]+1)*n,MPI_DOUBLE,ID0,mpi_comm_level1);

	  k = 0;
	  for (i1=is3[ID]; i1<=ie3[ID]; i1++){
	    for (j1=1; j1<=n; j1++){
	      LCAO[j1][i1] = Complex(array0[k],0.0); 
	      k++;
	    }
	  }
	}
      }

      /*
      printf("ABC6 spin=%2d myid0=%2d numprocs3=%2d max_width=%2d MaxN=%2d Comm_World_StartID1=%2d\n",
      spin,myid0,numprocs3,max_width,MaxN,Comm_World_StartID1[spin]);
      if (spin==1){
	MPI_Finalize(); 
	exit(0);
      }
      */

      Calc_band_optical_col_1(pairs,0.0,0.0,0.0,spin,n,ko[spin],LCAO,fd_dist,chemical->chemical_potential);

      free(is3);
      free(ie3);
      free(array0);

      /* YTL-end */

    } /* spin */

    if (measure_time){
      dtime(&etime);
      time6 += etime - stime;
    }

  } /* if ( strcasecmp(mode,"scf")==0 ) */

  if (measure_time){
    printf("Cluster_DFT myid=%2d time1=%7.3f time2=%7.3f time3=%7.3f time4=%7.3f time5=%7.3f time6=%7.3f time7=%7.3f\n",
            myid0,time1,time2,time3,time4,time5,time6,time7);fflush(stdout); 
  }

  /* YTL-start */

  /****************************************************
    collect all the contributions conductivities and 
    dielectric functions
  ****************************************************/

  Calc_optical_col_2(n,1.0);

  /* YTL-end */

  /****************************************************
                          Free
  ****************************************************/

  free(MP);

  free(is1);
  free(ie1);

  free(Num_Snd_EV);
  free(Num_Rcv_EV);
  
  free(index_Snd_i);
  free(index_Snd_j);
  free(EVec_Snd);
  free(index_Rcv_i);
  free(index_Rcv_j);
  free(EVec_Rcv);

  free(fd_dist);

  for (i1=0;i1<n2;i1++) free(LCAO[i1]);
  free(LCAO);

  /* for elapsed time */

  MPI_Barrier(mpi_comm_level1);
  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
}

/* Both cluster drivers use the same complete spinor problem. Keep the
   overlap and its spectrum local even when the SCF solver used a distributed
   or device-only representation of S. */
typedef struct {
  OpenMXChemicalPotentials *chemical;
  const OpenMXAtomicViews *atomic;
  const OpenMXLocalBasisViews *local_basis;
  const char *mode;
  int iteration;
  double *****hamiltonian, *****imaginary, ****overlap;
} ClusterSpinorInput;

static void transpose_overlap(double **overlap, int n)
{
#pragma omp parallel for schedule(static)
  for (int i=1; i<=n; ++i) {
    for (int j=i+1; j<=n; ++j) {
      const double temp = overlap[i][j];
      overlap[i][j] = overlap[j][i];
      overlap[j][i] = temp;
    }
  }
}

static void gather_spinors(MPI_Comm comm, dcomplex **matrix, size_t stride,
                           int rows, int group, int ranks, int *ranges)
{
  const int status = OpenMX_AllgatherRows(matrix[1], rows, stride*group*sizeof(dcomplex),
      ranges, ranges+ranks, ranks, ranges+2*(size_t)ranks, ranges+3*(size_t)ranks, INT_MAX, comm);
  if (status != MPI_SUCCESS) OpenMX_Solver_Failure("cannot gather cluster optical rows");
}

static int Cluster_non_collinear_Optical(OpenMXSolverInvocation *owner, void *data, double *elapsed)
{
  const ClusterSpinorInput *input = data;
  const OpenMXAtomicViews *atomic = input->atomic;
  OpenMXChemicalPotentials *chemical = input->chemical;
  MPI_Comm comm = mpi_comm_level1;
  int ranks, rank;
  MPI_Comm_size(comm,&ranks);
  MPI_Comm_rank(comm,&rank);
  double start, finish;
  MPI_Barrier(comm);
  dtime(&start);

  int n = 0;
  double charge = 0.0;
  for (int a=1; a<=atomnum; ++a) {
    const int species = WhatSpecies[a];
    const int count = atomic->species.contracted_orbitals[species];
    if (count < 0 || count > (INT_MAX-2)/2-n)
      OpenMX_Solver_Failure("invalid cluster optical dimension");
    n += count;
    charge += atomic->species.core_charge[species];
  }
  if (n <= 0) OpenMX_Solver_Failure("empty cluster optical basis");

  const int m = 2*n;
  const size_t stride = (size_t)m+1;
  int *mp = OpenMX_Solver_Int(owner,"opt:atoms",(size_t)atomnum+1);
  int *ranges = OpenMX_Solver_IntView(owner,"opt:ranges",4,ranks).values;
  int *first = ranges, *last = ranges+ranks;
  double *energy = OpenMX_Solver_Real(owner,"opt:energy",stride);
  double *overlap_eigen = OpenMX_Solver_Real(owner,"opt:overlap-eigen",n+1);
  double *inverse = OpenMX_Solver_Real(owner,"opt:inverse",n+1);
  double **x = OpenMX_Solver_RealMatrix(owner,"opt:overlap",n+1,n+1);
  dcomplex **h = OpenMX_Solver_ComplexMatrix(owner,"opt:h",stride,stride);
  dcomplex **c = OpenMX_Solver_ComplexMatrix(owner,"opt:c",stride,stride);
  const OpenMXOpticalSpinor matrices = {n,x[0],(size_t)(n+1)*(n+1),h[0],stride*stride,c[0],stride*stride};

  Calc_NabraMatrixElements(atomic,input->local_basis);
  Initialize_optical();

  Overlap_Cluster(input->overlap,x,mp);
  /* The small replicated case follows the unfolding path. Avoid splitting
     nearly degenerate levels through the intermediate Householder solver. */
  if (n < 100 || ranks == 1 || ranks >= n)
    Eigen_lapack(x,overlap_eigen,n,n);
  else
    Eigen_PReHH(comm,x,overlap_eigen,n,n,1);
  for (int j=1; j<=n; ++j) {
    if (overlap_eigen[j] <= 0.0) overlap_eigen[j] = 1.0e-14;
    inverse[j] = 1.0/sqrt(overlap_eigen[j]);
  }
#pragma omp parallel for schedule(static)
  for (int i=1; i<=n; ++i)
    for (int j=1; j<=n; ++j) x[i][j] *= inverse[j];

  Hamiltonian_Cluster_NC(input->hamiltonian,input->imaginary,h,mp);
  transpose_overlap(x,n);
  if (!openmx_eigenvector_ranges(n,ranks,first,last,ranks))
    OpenMX_Solver_Failure("invalid cluster orbital ranges");

  /* The implicit barrier separates all readers and writers of H. */
  int failed = 0;
#pragma omp parallel reduction(|:failed)
  {
#pragma omp for schedule(static)
    for (int j=first[rank]; j<=last[rank]; ++j)
      failed |= !openmx_optical_spinor_right(&matrices,j);
#pragma omp for schedule(static)
    for (int j=first[rank]; j<=last[rank]; ++j)
      failed |= !openmx_optical_spinor_left(&matrices,j);
  }
  if (failed) OpenMX_Solver_Failure("invalid cluster optical matrix view");
  gather_spinors(comm,h,stride,n,2,ranks,ranges);
#pragma omp parallel for schedule(static)
  for (int i=1; i<=m; ++i)
    for (int j=1; j<=m; ++j) c[i][j] = h[j][i];

  const double cutoff = Threshold_OLP_Eigen;
  for (int i=1; i<=n; ++i) {
    const int u = 2*i-1, d = 2*i;
    if (overlap_eigen[i] < cutoff) {
      const double penalty = pow(overlap_eigen[i]/cutoff,-2.0)-1.0;
      c[u][u].r += penalty;
      c[d][d].r += penalty;
    }
    if (c[u][u].r > 1.0e3) {
      for (int j=1; j<=m; ++j) {
        c[u][j] = Complex(0.0,0.0);
        c[j][u] = Complex(0.0,0.0);
        c[d][j] = Complex(0.0,0.0);
        c[j][d] = Complex(0.0,0.0);
      }
      c[u][u] = c[d][d] = Complex(1.0e4,0.0);
    }
  }

  int states = m;
  const int scf = strcasecmp(input->mode,"scf")==0;
  if (input->iteration > 1 && !cal_partial_charge) {
    const int extra = (int)fmax(400.0,m*(scf ? 0.20 : 0.40));
    if (Cluster_HOMO[0] >= 0 && Cluster_HOMO[0] < m-extra) states = Cluster_HOMO[0]+extra;
  }
  if (m < 100 || ranks == 1 || ranks >= m)
    EigenBand_lapack(c,energy,m,states,1);
  else
    Eigen_PHH(comm,c,energy,m,states,0);

  if (!openmx_eigenvector_ranges(states,ranks,first,last,ranks))
    OpenMX_Solver_Failure("invalid cluster optical state ranges");
  transpose_overlap(x,n);
#pragma omp parallel for schedule(static)
  for (int j=first[rank]; j<=last[rank]; ++j)
    for (int i=1; i<=m; ++i) h[j][i] = c[i][j];
#pragma omp parallel for schedule(static) reduction(|:failed)
  for (int j=first[rank]; j<=last[rank]; ++j)
    failed |= !openmx_optical_spinor_back(&matrices,j);
  if (failed) OpenMX_Solver_Failure("invalid cluster optical eigenvector view");
  gather_spinors(comm,c,stride,states,1,ranks,ranges);

  if (scf) {
    double lo = -5.0, hi = 5.0;
    for (int iter=0; iter<1000; ++iter) {
      chemical->chemical_potential = 0.5*(lo+hi);
      double electrons = 0.0;
      for (int j=1; j<=states; ++j) {
        const double arg = (energy[j]-chemical->chemical_potential)*Beta;
        const double occupation = 1.0/(1.0+exp(fmin(60.0,fmax(-60.0,arg))));
        electrons += occupation;
        if (occupation > 0.5) Cluster_HOMO[0] = j;
      }
      const double residual = (charge-electrons)-system_charge;
      if (residual >= 0.0) lo = chemical->chemical_potential;
      else hi = chemical->chemical_potential;
      if (fabs(residual) < 1.0e-14) break;
    }

    const double initial = chemical->chemical_potential;
    chemical->chemical_potential += CDDF_Shift_ChemP;
    if (rank == Host_ID) {
      printf(" Chemical Potential + Shifted Chemical Potential = %8.5lf + %8.5lf = %8.5lf (eV)\n",
             initial*eV2Hartree,CDDF_Shift_ChemP*eV2Hartree,chemical->chemical_potential*eV2Hartree);
      fflush(stdout);
    }

    const double range = (CDDF_max_eV-CDDF_min_eV)/eV2Hartree + CDDF_AddMaxE/eV2Hartree;
    double *occupations = OpenMX_Solver_Real(owner,"opt:occupations",states);
    const int local = OpenMX_OpticalExtend(0,energy,states,chemical->chemical_potential,Beta,range);
    const OpenMXOpticalPairs pairs = OpenMX_OpticalRange(comm,local,states,rank,ranks);

    /* The transition kernel uses zero-based states and orbitals. Borrow the
       interior of C instead of copying the full spinor eigenvector matrix. */
    dcomplex **coefficients = OpenMX_Solver_Bytes(owner,"opt:rows",states,sizeof(*coefficients));
    for (int i=0; i<states; ++i) {
      coefficients[i] = c[i+1]+1;
      const double arg = (energy[i+1]-chemical->chemical_potential)*Beta;
      occupations[i] = 1.0/(1.0+exp(fmin(60.0,fmax(-60.0,arg))));
    }
    Calc_band_optical_noncol_1(pairs,0.0,0.0,0.0,m,energy,coefficients,occupations,chemical->chemical_potential);
  }

  Calc_optical_noncol_2(m,1.0);
  MPI_Barrier(comm);
  dtime(&finish);
  *elapsed = finish-start;
  return 1;
}

double OpenMX_ClusterOpticalSpinor(OpenMXChemicalPotentials *chemical,
    const OpenMXAtomicViews *atomic, const char *mode, int iteration,
    double *****hamiltonian, double *****imaginary, double ****overlap,
    const OpenMXLocalBasisViews *local_basis)
{
  ClusterSpinorInput input = {chemical,atomic,local_basis,mode,iteration,hamiltonian,imaginary,overlap};
  return OpenMX_Solver_Run(Cluster_non_collinear_Optical,&input);
}
