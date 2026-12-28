/**********************************************************************
  EGAC_DFT.c:

   EGAC_DFT.c is a subroutine to perform a divide and conquer method 
   of embedding Green functions with analytic continuation. 

  Log of EGAC_DFT.c:

     10/Nov/2017  Released by T. Ozaki

***********************************************************************/

#include <stdio.h>
#include "openmx_failure.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_core_poles.h"
#include "lapack_prototypes.h"
#include <omp.h>
#include <complex.h>

#define  measure_time   0


int Lapack_LU_Zinverse(int , dcomplex *);

static void EGAC_Col(const OpenMXCorePoleView *poles, OpenMXChemicalPotentials *chemical, char *mode,
		     int SCF_iter,
		     double *****Hks, double ****OLP0,
		     double *****CDM);

static void Calc_GF(const OpenMXCorePoleView *poles, char *mode,
                     int myid,
                     int numprocs,
                     double *tmp_ga_array, 
                     double *tmp_ga_array2, 
                     int *MP, int *MP_A,
                     dcomplex *GA,
                     dcomplex *GB,
                     dcomplex *B,
                     dcomplex *Mat, 
                     dcomplex *Mat2, 
                     double Trial_ChemP );

static void Mixing_Sigma(int myid, int numprocs, int job_id, int method, double alphai);

static double Calc_Number_of_Electrons();
static dcomplex Tfunc(int k, dcomplex z0);
static dcomplex Tfunc_deri(int k, dcomplex z0);




double EGAC_DFT(const OpenMXCorePoleView *poles, OpenMXChemicalPotentials *chemical,
                char *mode, int SCF_iter, int SpinP_switch, const OpenMXElectronicViews *electronic)
{
  double time0,TStime,TEtime;

  dtime(&TStime);

  /****************************************************
          collinear without spin-orbit coupling
  ****************************************************/

  if ( SpinP_switch==0 || SpinP_switch==1 ){

    EGAC_Col(poles,chemical,mode,SCF_iter,electronic->H,electronic->OLP[0],electronic->DM[0]);
  }

  /* for time */
  dtime(&TEtime);
  time0 = TEtime - TStime;

  return time0;
}



static void EGAC_Col(const OpenMXCorePoleView *poles, OpenMXChemicalPotentials *chemical, char *mode,
		     int SCF_iter,
		     double *****Hks, double ****OLP0,
		     double *****CDM)
{
  int i,j,k,i0,j0,Mc_AN,Gc_AN,h_AN,Gh_AN,Lc_AN,tno1,tno2;
  int m,n,num,num2,spin,Cwan,Hwan,size1,size2;
  int job_id,job_gid,N3[4],lpole,pole;
  int kl,ig,jg,ian,jan,Anum,Bnum,Gi,ih;
  int *MP,*MP_A;
  double *tmp_array,*tmp_array2;
  double *tmp_ga_array,*tmp_ga_array2;
  int ID,IDS,IDR,myid,numprocs,tag;
  dcomplex *GA,*GB,*B,*Mat,*Mat2;
  int wan,iter_calc_G,iter_ChemP;
  int end_outer_flag,end_inner_flag,norecalc_flag;
  double TZ,Trial_ChemP,Nele,Nele_prev,x3,y3;
  MPI_Status stat;
  MPI_Request request;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /****************************************************
    allocation of arrays:
  ****************************************************/

  tmp_array  = (double*)malloc(sizeof(double)*Max_Snd_OLP_EGAC_Size*(SpinP_switch+1));
  tmp_array2 = (double*)malloc(sizeof(double)*Max_Rcv_OLP_EGAC_Size*(SpinP_switch+1));

  tmp_ga_array  = (double*)malloc(sizeof(double)*Max_Snd_GA_EGAC_Size*2);
  tmp_ga_array2 = (double*)malloc(sizeof(double)*Max_Rcv_GA_EGAC_Size*2);

  MP = (int*)malloc(sizeof(int)*List_YOUSO[2]);
  MP_A = (int*)malloc(sizeof(int)*Max_ONAN);

  GA = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GA_EGAC*Max_dim_GA_EGAC);
  GB = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GA_EGAC*Max_dim_GD_EGAC);
  B = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GA_EGAC*Max_dim_GD_EGAC);

  if (Max_dim_GA_EGAC<Max_dim_GD_EGAC){
    Mat  = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GD_EGAC*Max_dim_GD_EGAC);
    Mat2 = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GD_EGAC*Max_dim_GD_EGAC);
  }
  else{
    Mat  = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GA_EGAC*Max_dim_GA_EGAC);
    Mat2 = (dcomplex*)malloc(sizeof(dcomplex)*Max_dim_GA_EGAC*Max_dim_GA_EGAC);
  }

  /****************************************************
   initialize arrays if SCF_iter==1
  ****************************************************/

  if (SCF_iter==1){

    /* GD_EGAC */
      
    for (job_id=0; job_id<poles->egac.jobs.count; job_id++){ /* job_id: local job_id */

      job_gid = job_id + poles->egac.jobs.first; /* job_gid: global job_id */
      openmx_scf_job_indices(poles->egac.jobs,job_gid,N3);

      Gc_AN = N3[1];
      Cwan = WhatSpecies[Gc_AN]; 
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=(FNAN[Gc_AN]+SNAN[Gc_AN]); h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];        
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
	    GD_EGAC[job_id][h_AN][i][j].r = 0.0;
	    GD_EGAC[job_id][h_AN][i][j].i = 0.0;
	  }
	}
      } 
    }

    /* Sigma_EGAC */

    for (m=0; m<poles->egac.diis_history; m++){
      for (job_id=0; job_id<poles->egac.jobs.count; job_id++){
	for (i=0; i<dim_GD_EGAC[job_id]*dim_GD_EGAC[job_id]; i++){
	  Sigma_EGAC[m][job_id][i].r = 0.0;
	  Sigma_EGAC[m][job_id][i].i = 0.0;
	}
      }  
    }

  }

  /****************************************************
   MPI

   Hks
  ****************************************************/

  tag = 999;
  for (ID=0; ID<numprocs; ID++){

    IDS = (myid + ID) % numprocs;
    IDR = (myid - ID + numprocs) % numprocs;

    /*****************************
           sending of data 
    *****************************/

    if ( Num_Snd_HS_EGAC[IDS]!=0 ){

      size1 = Snd_OLP_EGAC_Size[IDS]*(SpinP_switch+1);

      /* multidimentional array to vector array */

      num = 0;
      for (spin=0; spin<=SpinP_switch; spin++){
	for (n=0; n<Num_Snd_HS_EGAC[IDS]; n++){

	  Mc_AN = Indx_Snd_HS_EGAC[IDS][n];
	  Gc_AN = M2G[Mc_AN];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		tmp_array[num] = Hks[spin][Mc_AN][h_AN][i][j];
		num++;
	      } 
	    } 
	  }
	}
      }

      if (ID!=0) MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
    }

    /*****************************
       receiving of block data
    *****************************/

    if ( Num_Rcv_HS_EGAC[IDR]!=0 ){

      size2 = Rcv_OLP_EGAC_Size[IDR]*(SpinP_switch+1);

      if (ID!=0)
        MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
      else{ 
        for (i=0; i<size2; i++) tmp_array2[i] = tmp_array[i];
      }

      num = 0;
      for (spin=0; spin<=SpinP_switch; spin++){

	Lc_AN = Top_Index_HS_EGAC[IDR];

	for (n=0; n<Num_Rcv_HS_EGAC[IDR]; n++){

	  Gc_AN = Indx_Rcv_HS_EGAC[IDR][n];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		H_EGAC[spin][Lc_AN][h_AN][i][j] = tmp_array2[num];
		num++;
	      }
	    }
	  }

	  Lc_AN++;
	}        
      }
    }

    if ( Num_Snd_HS_EGAC[IDS]!=0 && ID!=0 ) MPI_Wait(&request,&stat);
  }

  /****************************************************
   MPI

   OLP0
  ****************************************************/

  if (SCF_iter==1){

    tag = 999;
    for (ID=0; ID<numprocs; ID++){

      IDS = (myid + ID) % numprocs;
      IDR = (myid - ID + numprocs) % numprocs;

      /*****************************
              sending of data 
      *****************************/

      if ( Num_Snd_HS_EGAC[IDS]!=0 ){

	size1 = Snd_OLP_EGAC_Size[IDS];

	/* multidimentional array to vector array */

	num = 0;

	for (n=0; n<Num_Snd_HS_EGAC[IDS]; n++){

	  Mc_AN = Indx_Snd_HS_EGAC[IDS][n];
	  Gc_AN = M2G[Mc_AN];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		tmp_array[num] = OLP0[Mc_AN][h_AN][i][j];
		num++;
	      } 
	    } 
	  }
	}

        if (ID!=0) MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
      }

      /*****************************
         receiving of block data
      *****************************/

      if ( Num_Rcv_HS_EGAC[IDR]!=0 ){
          
	size2 = Rcv_OLP_EGAC_Size[IDR];

        if (ID!=0)
          MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
        else{ 
          for (i=0; i<size2; i++) tmp_array2[i] = tmp_array[i];
	}

	num = 0;
	Lc_AN = Top_Index_HS_EGAC[IDR];

	for (n=0; n<Num_Rcv_HS_EGAC[IDR]; n++){

	  Gc_AN = Indx_Rcv_HS_EGAC[IDR][n];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		OLP_EGAC[Lc_AN][h_AN][i][j] = tmp_array2[num];
		num++;
	      }
	    }
	  }

	  Lc_AN++;
	}        
      }

      if ( Num_Snd_HS_EGAC[IDS]!=0 && ID!=0 ) MPI_Wait(&request,&stat);
    }
  }

  /****************************************************
                  total core charge
  ****************************************************/

  TZ = 0.0;
  for (i=1; i<=atomnum; i++){
    wan = WhatSpecies[i];
    TZ = TZ + Spe_Core_Charge[wan];
  }

  /************************************************************************
                       Calculation of Green functions
  *************************************************************************/

  /* loop for adjusting chemical potential */

  Trial_ChemP = chemical->chemical_potential;
  iter_ChemP = 1;
  end_outer_flag = 0;

  if ( strcasecmp(mode,"oneshot")==0 ){

    do {

      /* loop for Green functions */

      iter_calc_G = 1;
      end_inner_flag = 0;
      norecalc_flag = 0;
      Nele_prev = 0.0;

      do {

	if (iter_ChemP==1 && iter_calc_G<=4){
	  Calc_GF(poles,"recalc", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	}

	else{
	  Calc_GF(poles,"norecalc", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	  norecalc_flag = 1;
	}

	/* calculate the number of electrons */
	Nele = Calc_Number_of_Electrons();
    
	if (myid==Host_ID){
	  printf("GGG iter_ChemP=%3d iter_calc_G=%2d Trial_ChemP=%15.12f Nele=%15.12f\n",
		 iter_ChemP,iter_calc_G,Trial_ChemP,Nele);
	}

	/* check convergence */

	if (fabs(Nele-Nele_prev)<1.0e-8){
	  end_inner_flag = 1;
	}
	else if (poles->egac.green_function==0 && norecalc_flag==1){
	  end_inner_flag = 1;
	}

	Nele_prev = Nele;
 
	/* increment of iter_calc_G */
	iter_calc_G++; 

      } while (iter_calc_G<50 && end_inner_flag==0);

      /* set x3 and y3 */

      x3 = Trial_ChemP;
      y3 = -TZ + Nele + system_charge;


      Trial_ChemP = openmx_scf_mu_next(poles->history,SCF_iter,iter_ChemP,x3,y3);

      /* check its convergence */

      if (    fabs(y3)<1.0e-8
	      || (fabs(y3)<1.0e-7 && SCF_iter<5) 
	      || fabs(Trial_ChemP-x3)<1.0e-10 ){

	end_outer_flag = 1;
      }
      else {
	iter_ChemP++;
      }

    } while (iter_ChemP<20 && end_outer_flag==0);

  }


  else if ( strcasecmp(mode,"force")==0 ){

    Calc_GF(poles,"force", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
  }

  else if ( strcasecmp(mode,"scf")==0 ){

    do {

      /* loop for Green functions */

      iter_calc_G = 1;
      end_inner_flag = 0;
      norecalc_flag = 0;
      Nele_prev = 0.0;

      do {

	/* Calculation of Green functions in a non-self consistent way */
     
	if (poles->egac.green_function==0){

	  if (SCF_iter==1 && iter_ChemP==1 && iter_calc_G<=1){
	    Calc_GF(poles,"recalc_nomix", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	  }

	  else if ( SCF_iter<=4 && iter_ChemP<=1 && iter_calc_G<=1 ){
	    Calc_GF(poles,"recalc", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	  }

	  else{
	    Calc_GF(poles,"norecalc", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	    norecalc_flag = 1;
	  }
	}

	/* Calculation of Green functions in a self consistent way */

	else {

	  if (SCF_iter==1 && iter_ChemP==1 && iter_calc_G<=2){
	    Calc_GF(poles,"recalc_nomix", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	  }
	  else {
	    Calc_GF(poles,"recalc", myid, numprocs,tmp_ga_array,tmp_ga_array2,MP,MP_A,GA,GB,B,Mat,Mat2,Trial_ChemP );
	  }
	}

	/* calculate the number of electrons */
	Nele = Calc_Number_of_Electrons();
    
	if (myid==Host_ID){
	  printf("GGG iter_ChemP=%3d iter_calc_G=%2d Trial_ChemP=%15.12f Nele=%15.12f\n",
		 iter_ChemP,iter_calc_G,Trial_ChemP,Nele);
	}

	/* check convergence */

	if (fabs(Nele-Nele_prev)<1.0e-8){
	  end_inner_flag = 1;
	}
	else if (poles->egac.green_function==0 && norecalc_flag==1){
	  end_inner_flag = 1;
	}

	Nele_prev = Nele;
 
	/* increment of iter_calc_G */
	iter_calc_G++; 

      } while (iter_calc_G<50 && end_inner_flag==0);

      /* set x3 and y3 */

      x3 = Trial_ChemP;
      y3 = -TZ + Nele + system_charge;


      Trial_ChemP = openmx_scf_mu_next(poles->history,SCF_iter,iter_ChemP,x3,y3);

      /* check its convergence */

      if (    fabs(y3)<1.0e-9
	      || (fabs(y3)<1.0e-7 && SCF_iter<5) 
	      || fabs(Trial_ChemP-x3)<1.0e-10 ){

	end_outer_flag = 1;
      }
      else {
	iter_ChemP++;
      }

    } while (iter_ChemP<20 && end_outer_flag==0);

  } /* else if ( strcasecmp(mode,"scf")==0 ) */

  /* update the new ChemP */

  chemical->chemical_potential = Trial_ChemP;

  /************************************************************************
      MPI communication of DM_Snd_EGAC             
  *************************************************************************/

  /*
  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=0; Mc_AN<Matomnum_DM_Snd_EGAC; Mc_AN++){

      Gc_AN = M2G_DM_Snd_EGAC[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
	    printf("ABC6 spin=%2d Mc_AN=%2d h_AN=%2d i=%2d j=%2d %15.12f\n",
		   spin,Mc_AN,h_AN,i,j,DM_Snd_EGAC[spin][Mc_AN][h_AN][i][j]);fflush(stdout);
	  }
	}      
      }
    }
  }
  */

  /* initialize CDM */

  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      Gc_AN = M2G[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
            CDM[spin][Mc_AN][h_AN][i][j] = 0.0;
	  }
	}      
      }
    }
  }

  /* MPI communication */
  
  tag = 999;
  for (ID=0; ID<numprocs; ID++){

    IDS = (myid + ID) % numprocs;
    IDR = (myid - ID + numprocs) % numprocs;

    /*****************************
           sending of data 
    *****************************/

    if ( Num_Snd_DM_EGAC[IDS]!=0 ){

      size1 = Snd_DM_EGAC_Size[IDS];

      /* multidimentional array to vector array */

      num = 0;
      for (spin=0; spin<=SpinP_switch; spin++){
	for (n=0; n<Num_Snd_DM_EGAC[IDS]; n++){

	  Gc_AN = Indx_Snd_DM_EGAC[IDS][n];
	  Mc_AN = G2M_DM_Snd_EGAC[Gc_AN];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	    Gh_AN = natn[Gc_AN][h_AN];
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		tmp_array[num] = DM_Snd_EGAC[spin][Mc_AN][h_AN][i][j];
		num++;
	      } 
	    } 
	  }
	}
      }

      if (ID!=0) MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
    }

    /*****************************
       receiving of block data
    *****************************/

    if ( Num_Rcv_DM_EGAC[IDR]!=0 ){

      size2 = Rcv_DM_EGAC_Size[IDR];

      if (ID!=0)
        MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
      else{ 
        for (i=0; i<size2; i++) tmp_array2[i] = tmp_array[i];
      }

      num = 0;
      for (spin=0; spin<=SpinP_switch; spin++){
	for (n=0; n<Num_Rcv_DM_EGAC[IDR]; n++){

          Gc_AN = Indx_Rcv_DM_EGAC[IDR][n];

          Mc_AN = F_G2M[Gc_AN];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];
	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		CDM[spin][Mc_AN][h_AN][i][j] += tmp_array2[num];
		num++;
	      }
	    }
	  }
	}        
      }
    }

    if ( Num_Snd_DM_EGAC[IDS]!=0 && ID!=0 ) MPI_Wait(&request,&stat);
  }

  /*
  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

      Gc_AN = M2G[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

        printf("CDM myid =%2d spin=%2d Mc_AN=%2d Gc_AN=%2d h_AN=%2d Gh_AN=%2d\n",
                myid,spin,Mc_AN,Gc_AN,h_AN,Gh_AN);fflush(stdout);

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
            printf("%15.12f ",CDM[spin][Mc_AN][h_AN][i][j]);fflush(stdout);
	  }
          printf("\n");fflush(stdout);
	}      
      }
    }
  }
  */

  /****************************************************
    freeing of arrays:
  ****************************************************/

  free(tmp_array);
  free(tmp_array2);
  free(tmp_ga_array);
  free(tmp_ga_array2);
  free(MP_A);
  free(MP);
  free(GA);
  free(GB);
  free(B);
  free(Mat);
  free(Mat2);

}




static void Calc_GF(const OpenMXCorePoleView *poles, char *mode,
                     int myid,
                     int numprocs,
                     double *tmp_ga_array, 
                     double *tmp_ga_array2, 
                     int *MP, int *MP_A,
                     dcomplex *GA,
                     dcomplex *GB,
                     dcomplex *B,
                     dcomplex *Mat, 
                     dcomplex *Mat2, 
                     double Trial_ChemP )
{
  int m,n,i,j,tno1,tno2,Anum,Bnum;
  int h_AN,Gh_AN,Cwan,Hwan,Gi,ih,ian,jan;
  int ig,jg,kl,Mc_AN,k,i0,j0,Gc_AN;
  int spin,job_id,job_gid,num,num2,N3[4];
  int size1,size2,lpole,pole,sigma_loop;
  int M,N,K,LDA,LDB,LDC;  
  int ID,IDS,IDR,tag;
  int dim_matD,dim_matA;
  char nanchar[300];
  dcomplex al,be,alpha,weight;
  MPI_Status stat;
  MPI_Request request;

  /*******************************************************************************
      MPI communication of Green's funcitons associated with the outer region
  *******************************************************************************/

  if ( strcasecmp(mode,"recalc")==0 || 
       strcasecmp(mode,"recalc_nomix")==0 ) {

    tag = 999;
    for (ID=0; ID<numprocs; ID++){

      IDS = (myid + ID) % numprocs;
      IDR = (myid - ID + numprocs) % numprocs;

      /*****************************
           sending of data 
      *****************************/

      if ( Num_Snd_GA_EGAC[IDS]!=0 ){

	size1 = Snd_GA_EGAC_Size[IDS];

	/* multidimentional array to vector array */

	num = 0;
	for (m=0; m<Num_Snd_GA_EGAC[IDS]; m++){

	  n = Indx_Snd_GA_EGAC[IDS][m]; /* n: global job_id */
	  openmx_scf_job_indices(poles->egac.jobs,n,N3);
	  job_id = n - poles->egac.jobs.first; /* job_id: local job_id */

	  Gc_AN = N3[1];
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=(FNAN[Gc_AN]+SNAN[Gc_AN]); h_AN++){

	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];

	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		tmp_ga_array[num] = GD_EGAC[job_id][h_AN][i][j].r; num++; 
		tmp_ga_array[num] = GD_EGAC[job_id][h_AN][i][j].i; num++;
	      } 
	    } 
	  }
	}

	if (ID!=0) MPI_Isend(&tmp_ga_array[0], size1*2, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
      }

      /*****************************
       receiving of block data
      *****************************/

      if ( Num_Rcv_GA_EGAC[IDR]!=0 ){

	size2 = Rcv_GA_EGAC_Size[IDR];

	if (ID!=0)
	  MPI_Recv(&tmp_ga_array2[0], size2*2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
	else{ 
	  for (i=0; i<(size2*2); i++) tmp_ga_array2[i] = tmp_ga_array[i];
	}

	num = 0;
	for (m=0; m<Num_Rcv_GA_EGAC[IDR]; m++){

	  k = Top_Index_GA_EGAC[IDR] + m;       /* serial index of GA */
	  job_gid = Indx_Rcv_GA_EGAC[IDR][m];   /* job_gid */
	  openmx_scf_job_indices(poles->egac.jobs,job_gid,N3);
	  Gc_AN = N3[1]; 
	  Cwan = WhatSpecies[Gc_AN]; 
	  tno1 = Spe_Total_CNO[Cwan];

	  for (h_AN=0; h_AN<=(FNAN[Gc_AN]+SNAN[Gc_AN]); h_AN++){

	    Gh_AN = natn[Gc_AN][h_AN];        
	    Hwan = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[Hwan];

	    for (i=0; i<tno1; i++){
	      for (j=0; j<tno2; j++){
		GA_EGAC[k][h_AN][i][j].r = tmp_ga_array2[num]; num++; 
		GA_EGAC[k][h_AN][i][j].i = tmp_ga_array2[num]; num++;
	      } 
	    } 
	  }
	}
      }

      if ( Num_Snd_GA_EGAC[IDS]!=0 && ID!=0 ) MPI_Wait(&request,&stat);
    }
  }

  /*******************************************
           initialize DM_Snd_EGAC
  *******************************************/

  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=0; Mc_AN<Matomnum_DM_Snd_EGAC; Mc_AN++){

      Gc_AN = M2G_DM_Snd_EGAC[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
            DM_Snd_EGAC[spin][Mc_AN][h_AN][i][j] = 0.0;
	  }
	}      
      }
    }
  }

  /*******************************************
                 loop of job_id 
  *******************************************/

  for (job_id=0; job_id<poles->egac.jobs.count; job_id++){

    job_gid = job_id + poles->egac.jobs.first;
    openmx_scf_job_indices(poles->egac.jobs,job_gid,N3);

    Gc_AN = N3[1];
    spin  = N3[2];
    pole = N3[3];

    const OpenMXScfPole entry = poles->tables.density.data[pole];
    const OpenMXScfPoint point = openmx_scf_point(entry,Trial_ChemP,Beta,0);
    alpha.r = point.alpha.r;
    alpha.i = point.alpha.i;
    weight.r = point.weight.r;
    weight.i = point.weight.i;

    /* MP */
    
    dim_matD = 0;
    for (i=0; i<=(FNAN[Gc_AN]+SNAN[Gc_AN]); i++){
      MP[i] = dim_matD;
      Gi = natn[Gc_AN][i];
      Cwan = WhatSpecies[Gi];
      dim_matD += Spe_Total_CNO[Cwan];
    }

    /* MP_A */

    dim_matA = 0;
    for (i0=0; i0<ONAN[Gc_AN]; i0++){
      MP_A[i0] = dim_matA;
      ig = natn_onan[Gc_AN][i0];
      Cwan = WhatSpecies[ig]; 
      dim_matA += Spe_Total_CNO[Cwan];
    }

#define Sigma_ref(m,job_id,i,j)  Sigma_EGAC[m][job_id][dim_matD*(j)+(i)]
#define fGD_ref(job_id,i,j)      fGD_EGAC[job_id][dim_matD*(j)+(i)]
#define GA_ref(i,j)              GA[dim_matA*(j)+(i)]
#define GB_ref(i,j)              GB[dim_matA*(j)+(i)]
#define B_ref(i,j)               B[dim_matA*(j)+(i)]

    /*********************************************
             self-energy is recalculated
    *********************************************/

    if ( strcasecmp(mode,"recalc")==0 ||
         strcasecmp(mode,"recalc_nomix")==0 ) {

      /* construction of GA */

      for (i0=0; i0<ONAN[Gc_AN]; i0++){

	i = i0 + FNAN[Gc_AN] + SNAN[Gc_AN] + 1;
	ig = natn_onan[Gc_AN][i0];
	ian = Spe_Total_CNO[WhatSpecies[ig]];
	k = L2L_ONAN[job_id][i0];
	Anum = MP_A[i0];

	for (j0=0; j0<ONAN[Gc_AN]; j0++){
      
	  j = j0 + FNAN[Gc_AN] + SNAN[Gc_AN] + 1;
	  jg = natn_onan[Gc_AN][j0];
	  jan = Spe_Total_CNO[WhatSpecies[jg]];
	  Bnum = MP_A[j0];
	  kl = RMI2_EGAC[job_id][i][j]; 

	  if (0<=kl){

	    for (m=0; m<ian; m++){
	      for (n=0; n<jan; n++){
		GA_ref(Anum+m,Bnum+n) = GA_EGAC[k][kl][m][n];
	      }
	    }
	  }

	  else{
	    for (m=0; m<ian; m++){
	      for (n=0; n<jan; n++){
		GA_ref(Anum+m,Bnum+n).r = 0.0;
		GA_ref(Anum+m,Bnum+n).i = 0.0;
	      }
	    }
	  }

	}
      }

      /* construction of B */

      for (i0=0; i0<ONAN[Gc_AN]; i0++){

	i = i0 + FNAN[Gc_AN] + SNAN[Gc_AN] + 1;
	ig = natn_onan[Gc_AN][i0];
	ian = Spe_Total_CNO[WhatSpecies[ig]];
	ih = G2M_EGAC[ig];
	Anum = MP_A[i0];

	for (j=0; j<=(FNAN[Gc_AN]+SNAN[Gc_AN]); j++){

	  jg = natn[Gc_AN][j];
	  jan = Spe_Total_CNO[WhatSpecies[jg]];
	  Bnum = MP[j];
	  kl = RMI1_EGAC[job_id][i][j]; 

	  if (0<=kl){

	    for (m=0; m<ian; m++){
	      for (n=0; n<jan; n++){

		B_ref(Anum+m,Bnum+n).r = alpha.r*OLP_EGAC[ih][kl][m][n] - H_EGAC[spin][ih][kl][m][n];
		B_ref(Anum+m,Bnum+n).i = alpha.i*OLP_EGAC[ih][kl][m][n];
	      }
	    }
	  }

	  else{

	    for (m=0; m<ian; m++){
	      for (n=0; n<jan; n++){
		B_ref(Anum+m,Bnum+n).r = 0.0;
		B_ref(Anum+m,Bnum+n).i = 0.0;
	      }
	    }
	  }

	}
      }

      /* C*GA -> Mat */

      al.r = 1.0; al.i = 0.0;
      be.r = 0.0; be.i = 0.0;
      M = dim_matD; N = dim_matA; K = dim_matA; LDA = K; LDB = K; LDC = M;
      if (M!=0 && N!=0 && K!=0){
	F77_NAME(zgemm,ZGEMM)("T","N",&M,&N,&K,&al,B,&LDA,GA,&LDB,&be,Mat,&LDC);
      }

      /* Mat*B -> Mat2 */    

      al.r = 1.0; al.i = 0.0;
      be.r = 0.0; be.i = 0.0;
      M = dim_matD; N = dim_matD; K = dim_matA; LDA = M; LDB = K; LDC = M;
      if (M!=0 && N!=0 && K!=0){
	F77_NAME(zgemm,ZGEMM)("N","N",&M,&N,&K,&al,Mat,&LDA,B,&LDB,&be,Mat2,&LDC);
      }
      else{
	for (i=0; i<dim_matD*dim_matD; i++){
	  Mat2[i].r = 0.0;
	  Mat2[i].i = 0.0;
	}     
      }

      /* fGD_EGAC*Sigma -> Mat */

      al.r = 1.0; al.i = 0.0;
      be.r = 0.0; be.i = 0.0;
      M = dim_matD; N = dim_matD; K = dim_matD; LDA = K; LDB = K; LDC = M;
      if (M!=0 && N!=0 && K!=0){
	F77_NAME(zgemm,ZGEMM)("N","N",&M,&N,&K,&al,fGD_EGAC[job_id],&LDA,Sigma_EGAC[0][job_id],&LDB,&be,Mat,&LDC); 
      }
      
      /* Mat + I -> Mat */

#define Mat_ref(i,j)  Mat[dim_matD*(j)+(i)]

      for (i=0; i<dim_matD; i++){
        Mat_ref(i,i).r = Mat_ref(i,i).r + 1.0;
      }

      /* Mat^-1 -> Mat */

       Lapack_LU_Zinverse(dim_matD,Mat);

      /* shift of Sigma_EGAC */

      for (m=(poles->egac.diis_history-1); 0<m; m--){
	for (i=0; i<dim_matD*dim_matD; i++){
	  Sigma_EGAC[m][job_id][i] = Sigma_EGAC[m-1][job_id][i];
	}
      }

      /* Mat2*Mat -> Sigma_EGAC[0][job_id] */

      al.r = 1.0; al.i = 0.0;
      be.r = 0.0; be.i = 0.0;
      M = dim_matD; N = dim_matD; K = dim_matD; LDA = K; LDB = K; LDC = M;
      if (M!=0 && N!=0 && K!=0){
	F77_NAME(zgemm,ZGEMM)("N","N",&M,&N,&K,&al,Mat2,&LDA,Mat,&LDB,&be,Sigma_EGAC[0][job_id],&LDC); 
      }

      /* mixing of Sigma_EGAC */

      if ( strcasecmp(mode,"recalc")==0){
        Mixing_Sigma( myid, numprocs, job_id, entry.method, alpha.i );
      }
      else if ( strcasecmp(mode,"recalc_nomix")==0){
	for (i=0; i<dim_matD*dim_matD; i++){
	  Sigma_EGAC[1][job_id][i] = Sigma_EGAC[0][job_id][i];
	}     
      }

    } /* end of if (strcasecmp(mode,"recalc")==0 ||  strcasecmp(mode,"recalc_nomix")==0) */


    /* Sigma_EGAC */
    /*
    for (m=0; m<poles->egac.diis_history; m++){
      for (i=0; i<dim_GD_EGAC[job_id]*dim_GD_EGAC[job_id]; i++){
	Sigma_EGAC[m][job_id][i].r = 0.0;
	Sigma_EGAC[m][job_id][i].i = 0.0;
      }
    }
    */

    /*************************************************
             calculation of (D - Sigma)^{-1}
    *************************************************/

    /* construction of D */

    for (i=0; i<=(FNAN[Gc_AN]+SNAN[Gc_AN]); i++){

      ig = natn[Gc_AN][i];
      ian = Spe_Total_CNO[WhatSpecies[ig]];
      Anum = MP[i];
      ih = G2M_EGAC[ig];

      for (j=0; j<=(FNAN[Gc_AN]+SNAN[Gc_AN]); j++){

	jg = natn[Gc_AN][j];
        jan = Spe_Total_CNO[WhatSpecies[jg]];
        Bnum = MP[j];
        kl = RMI1_EGAC[job_id][i][j];

        if (0<=kl){

	  for (m=0; m<ian; m++){
	    for (n=0; n<jan; n++){

              fGD_ref(job_id,Anum+m,Bnum+n).r = alpha.r*OLP_EGAC[ih][kl][m][n] - H_EGAC[spin][ih][kl][m][n];
	      fGD_ref(job_id,Anum+m,Bnum+n).i = alpha.i*OLP_EGAC[ih][kl][m][n];
	    }
	  }
	}

        else{

	  for (m=0; m<ian; m++){
	    for (n=0; n<jan; n++){
              fGD_ref(job_id,Anum+m,Bnum+n).r = 0.0;
	      fGD_ref(job_id,Anum+m,Bnum+n).i = 0.0;
	    }
	  }
	} 

      }
    }    

    /* GD - Sigma -> fGD_EGAC */

    for (i=0; i<dim_matD; i++){
      for (j=0; j<dim_matD; j++){
	fGD_ref(job_id,i,j).r = fGD_ref(job_id,i,j).r - Sigma_ref(0,job_id,i,j).r;
	fGD_ref(job_id,i,j).i = fGD_ref(job_id,i,j).i - Sigma_ref(0,job_id,i,j).i;
      }
    }


    /*
    if (job_gid==0){

      printf("VVV1 Sigma.r\n");
      for (i=0; i<dim_matD; i++){
	for (j=0; j<dim_matD; j++){
	  printf("%10.5f ",Sigma_ref(0,job_id,i,j).r);
	}
        printf("\n");
      }
    }
    */

    /* calculate the inverse of (GD - Sigma)^{-1} */

    Lapack_LU_Zinverse(dim_matD,fGD_EGAC[job_id]);

    /* calculation of the partial DM */

    Mc_AN = G2M_DM_Snd_EGAC[Gc_AN]; 
    Cwan = WhatSpecies[Gc_AN];
    tno1 = Spe_Total_CNO[Cwan];

    for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

      Gh_AN = natn[Gc_AN][h_AN];
      Hwan = WhatSpecies[Gh_AN];
      tno2 = Spe_Total_CNO[Hwan];
      Bnum = MP[h_AN];

      for (i=0; i<tno1; i++){
	for (j=0; j<tno2; j++){

	  DM_Snd_EGAC[spin][Mc_AN][h_AN][i][j] += fGD_ref(job_id,i,Bnum+j).r*weight.r
	                                        - fGD_ref(job_id,i,Bnum+j).i*weight.i;
	}
      }
    }

    /* copy the Green's function associated with the central atom to GD_EGAC */

    for (h_AN=0; h_AN<=(FNAN[Gc_AN]+SNAN[Gc_AN]); h_AN++){

      Gh_AN = natn[Gc_AN][h_AN];
      Hwan = WhatSpecies[Gh_AN];
      tno2 = Spe_Total_CNO[Hwan];
      Bnum = MP[h_AN];
       
      for (i=0; i<tno1; i++){
        for (j=0; j<tno2; j++){

          GD_EGAC[job_id][h_AN][i][j] = fGD_ref(job_id,i,Bnum+j);

          sprintf(nanchar,"%8.4f",GD_EGAC[job_id][h_AN][i][j].r);
	  if (strstr(nanchar,"nan")!=NULL || strstr(nanchar,"NaN")!=NULL 
	      || strstr(nanchar,"inf")!=NULL || strstr(nanchar,"Inf")!=NULL){

	    printf("ABC1 myid=%2d job_id=%2d job_gid=%2d Gc_AN=%2d i=%2d j=%2d alpha=%15.12f %15.12f\n",
		   myid,job_id,job_gid,Gc_AN,i,j,alpha.r,alpha.i );fflush(stdout);

            openmx_fatal_exit();

	  }

	}
      }
    }

  } /* end of job_id */  

}







double Calc_Number_of_Electrons()
{
  int spin,Mc_AN,Gc_AN,Cwan,tno1,h_AN;
  int Gh_AN,Hwan,tno2,i,j,Mc_AN_OLP;
  double my_N,N;

  my_N  = 0.0;

  for (spin=0; spin<=SpinP_switch; spin++){
    for (Mc_AN=0; Mc_AN<Matomnum_DM_Snd_EGAC; Mc_AN++){

      Gc_AN = M2G_DM_Snd_EGAC[Mc_AN];
      Mc_AN_OLP = G2M_EGAC[Gc_AN]; 

      Cwan = WhatSpecies[Gc_AN];
      tno1 = Spe_Total_CNO[Cwan];

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	Gh_AN = natn[Gc_AN][h_AN];
	Hwan = WhatSpecies[Gh_AN];
	tno2 = Spe_Total_CNO[Hwan];

	for (i=0; i<tno1; i++){
	  for (j=0; j<tno2; j++){
            my_N  +=  DM_Snd_EGAC[spin][Mc_AN][h_AN][i][j]*OLP_EGAC[Mc_AN_OLP][h_AN][i][j];
	  }
	}      
      }
    }
  }

  MPI_Allreduce(&my_N,  &N,  1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

  if (SpinP_switch==0) N *= 2.0;

  return N;  
}


static void Mixing_Sigma(int myid, int numprocs, int job_id, int method, double alphai)
{
  int i,dim_matD;
  double coe0,coe1;
  double cutval;

  coe0 = 1.0;
  coe1 = 1.0 - coe0;

  /* simple mixing of Sigma_EGAC */

  dim_matD = dim_GD_EGAC[job_id];

  for (i=0; i<dim_matD*dim_matD; i++){
    Sigma_EGAC[0][job_id][i].r = coe0*Sigma_EGAC[0][job_id][i].r + coe1*Sigma_EGAC[1][job_id][i].r;  
    Sigma_EGAC[0][job_id][i].i = coe0*Sigma_EGAC[0][job_id][i].i + coe1*Sigma_EGAC[1][job_id][i].i;  
  }
}
