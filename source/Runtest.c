/**********************************************************************
  Runtest.c:

     Runtest.c is a subroutine to check whether OpenMX runs normally 
     on many platforms or not by comparing the stored *.out and generated
     *.out on your machine.

  Log of Runtest.c:

     25/Oct/2004  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
/*  stat section */
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
/*  end stat section */
#include "openmx_common.h"
#include "openmx_core_wannier.h"
#include "openmx_local_basis.h"
#include "openmx_electronic.h"
#include "openmx_atomic.h"
#include "Inputtools.h"
#include "mpi.h"
#include "tran_prototypes.h"
#include "tran_variables.h"


int run_main(int argc, char *argv[], int numprocs0, int myid0);
static int run_main_with_context(int argc, char *argv[], int numprocs0, int myid0,
                                 OpenMXCoreContext *core);
int stringcomp( const void *a, const void *b);

static int has_dat_suffix(const char *name)
{
  size_t len = strlen(name);
  return (4<=len && strcmp(name + len - 4, ".dat")==0);
}


typedef struct {
  char fn[YOUSO10];
} fname_type;

 

void Runtest(char *mode, int argc, char *argv[], OpenMXCoreContext *core)
{ 
  FILE *fp,*fp0,*fp1,*fp2,*fp3;
  int Num_DatFiles,i,j,k,fp_OK;
  int Num_Atoms;
  int NGrid1_1,NGrid1_2,NGrid1_3;
  int NGrid2_1,NGrid2_2,NGrid2_3;
  double Utot1,Utot2,dU,dF;
  double Spread1,Spread2;
  double Omega1,Omega2;
  double DM_func1,DM_func2;
  /*S Mitsuaki Kawamura*/
  double AveCurrent1, AveCurrent2, EigenChannel1, EigenChannel2;
  /*E Mitsuaki Kawamura*/
  double gx,gy,gz,fx,fy,fz;
  double sum1,sum2;
  double time1,TotalTime;
  char fname[YOUSO10];
  char fname0[YOUSO10];
  char fname1[YOUSO10];
  char fname2[YOUSO10];
  char fname_dat[YOUSO10];
  char fname_dat2[YOUSO10];
  char fname_out1[2*YOUSO10+16];
  char fname_out2[2*YOUSO10+16];
  char fname_re1[2*YOUSO10+16];
  char fname_re2[2*YOUSO10+16];
  char fname_im1[2*YOUSO10+16];
  char fname_im2[2*YOUSO10+16];
  char ftmp[YOUSO10];
  fname_type *fndat;
  char operate[800];
  int numprocs,myid;

  char *dir;
  char *input_dir;
  char *output_file;
  DIR *dp;
  struct dirent *entry;

  MPI_Request request;
  MPI_Status  status;

  /* set up MPI */

  MPI_Comm_size(mpi_comm_level1, &numprocs);
  MPI_Comm_rank(mpi_comm_level1, &myid);

  if (strcasecmp(mode,"S")==0){  
    input_dir = "input_example";
    output_file = "runtest.result";
  }
  else if (strcasecmp(mode,"L")==0){  
    input_dir = "large_example";
    output_file = "runtestL.result";
  }
  else if (strcasecmp(mode,"L2")==0){  
    input_dir = "large2_example";
    output_file = "runtestL2.result";
  }
  else if (strcasecmp(mode,"L3")==0){  
    input_dir = "large3_example";
    output_file = "runtestL3.result";
  }
  else if (strcasecmp(mode,"G")==0){  
    input_dir = "geoopt_example";
    output_file = "runtestG.result";
  }
  else if (strcasecmp(mode,"C")==0){
    input_dir = "cellopt_example";
    output_file = "runtestC.result";
  }
  else if (strcasecmp(mode,"CWF")==0){  
    input_dir = "cwf_example";
    output_file = "runtestCWF.result";
  }
  else if (strcasecmp(mode,"WF")==0){  
    input_dir = "wf_example";
    output_file = "runtestWF.result";
  }
  else if (strcasecmp(mode,"NEGF")==0){  
    input_dir = "negf_example";
    output_file = "runtestNEGF.result";
  }
  else if (strcasecmp(mode,"CDDF")==0){  
    input_dir = "cddf_example";
    output_file = "runtestCDDF.result";
  }
  else if (strcasecmp(mode,"DCLNO")==0){  
    input_dir = "dclno_example";
    output_file = "runtestDCLNO.result";
  }

  /* set Runtest_flag */

  Runtest_flag = 1;

  /* initialize TotalTime */

  TotalTime = 0.0;

  /* print the header */

  if (myid==Host_ID){

    printf("\n*******************************************************\n");  fflush(stdout);
    printf("*******************************************************\n");    fflush(stdout);
    printf(" Welcome to OpenMX   Ver. %s                           \n",openmx_core_version()); fflush(stdout);
    printf(" Copyright (C), 2002-2026, T. Ozaki                    \n");    fflush(stdout);
    printf(" OpenMX comes with ABSOLUTELY NO WARRANTY.             \n");    fflush(stdout);
    printf(" This is free software, and you are welcome to         \n");    fflush(stdout);
    printf(" redistribute it under the constitution of the GNU-GPL.\n");    fflush(stdout);
    printf("*******************************************************\n");    fflush(stdout);
    printf("*******************************************************\n\n\n");fflush(stdout);  

    printf("\n");
    printf(" OpenMX is now in the mode to check whether OpenMX runs normally\n"); fflush(stdout);
    printf(" on your machine or not by comparing reference and generated files.\n");        fflush(stdout);
    printf("\n");fflush(stdout);

    /* set dir */

    dir = input_dir;

    /* count the number of dat files */

    if(( dp = opendir(dir) ) == NULL ){
      printf("could not find the directory '%s'\n",input_dir);
      openmx_core_finish(core);
      MPI_Finalize();
      return;
    }

    Num_DatFiles = 0;
    while((entry = readdir(dp)) != NULL){

      if ( has_dat_suffix(entry->d_name) ){

        Num_DatFiles++;
      }
    }
    closedir(dp);

    fndat = (fname_type*)malloc(sizeof(fname_type)*Num_DatFiles);

    /* store the name of dat files */

    if(( dp = opendir(dir) ) == NULL ){
      printf("could not find the directory '%s'\n",input_dir);
      openmx_core_finish(core);
      MPI_Finalize();
      return;
    }

    Num_DatFiles = 0;
    while((entry = readdir(dp)) != NULL){

      if ( has_dat_suffix(entry->d_name) ){

        sprintf(fndat[Num_DatFiles].fn,"%s/%s",input_dir,entry->d_name);  
        Num_DatFiles++;
      }
    }
    closedir(dp);

    /* sorting fndat */

    qsort(fndat, Num_DatFiles, sizeof(fname_type), stringcomp);  

    /*
    for (i=0; i<Num_DatFiles; i++){
      printf("i=%2d %s\n",i,fndat[i].fn);
    } 
    */

  } /* if (myid==Host_ID) */

  sprintf(fname2,"%s",output_file);

  if (myid==Host_ID){
    fp = fopen(fname2, "r");   
    if (fp!=NULL){
      fclose(fp); 
      sprintf(operate,"%s",fname2);
      remove(operate);
    }
  }

  if (myid==Host_ID){
    printf(" %2d dat files are found in the directory '%s'.\n\n\n",Num_DatFiles,input_dir);
  }

  MPI_Bcast(&Num_DatFiles, 1, MPI_INT, Host_ID, mpi_comm_level1);

  if (strcasecmp(mode,"CDDF")!=0){

    /***********************************************************
                 start calculations for !CDDF
    ***********************************************************/

    for (i=0; i<Num_DatFiles; i++){

      if (myid==Host_ID){
	sprintf(fname_dat,"%s",fndat[i].fn);
      }  

      MPI_Bcast(&fname_dat, YOUSO10, MPI_CHAR, Host_ID, mpi_comm_level1);

      if (myid==Host_ID){
	input_open(fname_dat);
	input_string_n("System.Name",fname_dat2,sizeof(fname_dat2),"default");
	input_close();
	sprintf(fname_out1,"%s.out",fname_dat2);
	remove(fname_out1);
      }
      MPI_Barrier(mpi_comm_level1);

      /* run openmx */

      argv[1] = fname_dat;
      run_main_with_context(argc, argv, numprocs, myid, core);

      /***********************************************************
          comparison between two files and save the result               
      ***********************************************************/

      if (myid==Host_ID){

	input_open(fname_dat);
	input_string_n("System.Name",fname_dat2,sizeof(fname_dat2),"default");
	input_close();

	sprintf(fname_out1,"%s.out",fname_dat2);
	sprintf(fname_out2,"%s/%s.out",input_dir,fname_dat2);

	/* generated file */

	input_open(fname_out1);
	input_double("Utot.",&Utot1,(double)0.0);

	/* for closest Wannier functions */
	if (strcasecmp(mode,"CWF")==0){  
	  input_double("DM_func.",&DM_func1,(double)0.0);
	}
	/* for Wannier functions */
	if (strcasecmp(mode,"WF")==0){  
	  input_double("Sum.of.Spreads.",&Spread1,(double)0.0);
	  input_double("Total.Omega.=",&Omega1,(double)0.0);
	}
	/*S MitsuakiKAWAMURA*/
	else if (strcasecmp(mode, "NEGF") == 0) {
	  input_double("Sum.Eigentrans.k0.E0.S0", &EigenChannel1, (double)0.0);
	  input_double("Max.Currentdensity", &AveCurrent1, (double)0.0);
	}
	/*E MitsuakiKAWAMURA*/

	input_int("Num.Grid1.",&NGrid1_1,(int)0);
	input_int("Num.Grid2.",&NGrid1_2,(int)0);
	input_int("Num.Grid3.",&NGrid1_3,(int)0);

	input_double("Elapsed.Time.",&time1,(double)0.0);

	TotalTime += time1;

	if ( (fp3=input_find("<coordinates.forces")) != NULL ) {
          
	  fscanf(fp3,"%d",&Num_Atoms);

	  sum1 = 0.0;
	  for (j=1; j<=Num_Atoms; j++){  
	    fscanf(fp3,"%d %s %lf %lf %lf %lf %lf %lf",
		   &k,ftmp,&gx,&gy,&gz,&fx,&fy,&fz);
	    sum1 += fx + fy + fz;
	  }

	  if ( ! input_last("coordinates.forces>") ) {
	    printf("Format error for coordinates.forces\n");
	  }
	}
	else {
	  sum1 = 1000.0;
	}

	input_close();

	/* stored file */

	input_open(fname_out2);

	/* Utot */

	input_double("Utot.",&Utot2,(double)0.0);

	/* for closest Wannier functions */
	if (strcasecmp(mode,"CWF")==0){  
	  input_double("DM_func.",&DM_func2,(double)0.0);
	}
	/* for Wannier functions */
	else if (strcasecmp(mode,"WF")==0){  
	  input_double("Sum.of.Spreads.",&Spread2,(double)0.0);
	  input_double("Total.Omega.=",&Omega2,(double)0.0);
	}
	/*S MitsuakiKAWAMURA*/
	else if (strcasecmp(mode, "NEGF") == 0) {
	  input_double("Sum.Eigentrans.k0.E0.S0", &EigenChannel2, (double)0.0);
	  input_double("Max.Currentdensity", &AveCurrent2, (double)0.0);
	}
	/*E MitsuakiKAWAMURA*/

	/* grids */

	input_int("Num.Grid1.",&NGrid2_1,(int)0);
	input_int("Num.Grid2.",&NGrid2_2,(int)0);
	input_int("Num.Grid3.",&NGrid2_3,(int)0);

	/* coordinates and forces */

	if ( (fp3=input_find("<coordinates.forces")) != NULL ) {
          
	  fscanf(fp3,"%d",&Num_Atoms);

	  sum2 = 0.0;
	  for (j=1; j<=Num_Atoms; j++){  
	    fscanf(fp3,"%d %s %lf %lf %lf %lf %lf %lf",
		   &k,ftmp,&gx,&gy,&gz,&fx,&fy,&fz);
	    sum2 += fx + fy + fz;
	  }

	  if ( ! input_last("coordinates.forces>") ) {
	    /* format error */
	    printf("Format error for coordinates.forces\n");
	  }
	}
	else {
	  sum2 = 100.0;
	}

	input_close();

	dU = fabs(Utot1 - Utot2);
	dF = fabs(sum1 - sum2);

	/* write the result to a file, runtest.result */

	if ( (fp2 = fopen(fname2,"a")) != NULL ){

	  if (  (NGrid1_1!=NGrid2_1)
		|| (NGrid1_2!=NGrid2_2)
		|| (NGrid1_3!=NGrid2_3) )
	    {
	      fprintf(fp2,"  Invalid comparison due to the different number of grids.\n");
	      fprintf(fp2,"  You may use a different radix for FFT.\n");
	    }

          /* CWF */
	  if (strcasecmp(mode,"CWF")==0){  
	    fprintf(fp2,"%4d  %-32.30s Elapsed time(s)=%8.2f  diff DM_func=%15.12f\n",
		    i+1,fname_dat,time1,fabs(DM_func1-DM_func2));
	  }
          /* WF */
	  else if (strcasecmp(mode,"WF")==0){  
	    fprintf(fp2,"%4d  %-32.30s Elapsed time(s)=%8.2f  diff spread=%15.12f  diff Omega=%15.12f\n",
		    i+1,fname_dat,time1,fabs(Spread1-Spread2),fabs(Omega1-Omega2));
	  }
	  /*S MitsuakiKAWAMURA*/
	  else if(strcasecmp(mode, "NEGF") == 0){

	    fprintf(fp2, "%4d  %-32.30s Elapsed time(s)=%8.2f  diff Utot=%15.12f  diff Force=%15.12f\n",
		    i + 1, fname_dat, time1, dU, dF);
	    fprintf(fp2, "                                       diff EigenChannel=%15.12f  diff CurrentDensity=%15.12f\n",
		    fabs(EigenChannel1 - EigenChannel2), fabs(AveCurrent1 - AveCurrent2));
	  }
	  /*E MitsuakiKAWAMURA*/
	  else{

	    fprintf(fp2,"%4d  %-32.30s Elapsed time(s)=%8.2f  diff Utot=%15.12f  diff Force=%15.12f\n",
		    i+1,fname_dat,time1,dU,dF);
	  }

	  if (i==(Num_DatFiles-1)){
	    fprintf(fp2,"\n\nTotal elapsed time (s) %11.2f\n",TotalTime);
	  }

	  fclose(fp2);
	}
      }
    }

  }

  else {

    /***********************************************************
                 start calculations for CDDF
    ***********************************************************/

    for (i=0; i<Num_DatFiles; i++){

      if (myid==Host_ID){
	sprintf(fname_dat,"%s",fndat[i].fn);
      }  

      MPI_Bcast(&fname_dat, YOUSO10, MPI_CHAR, Host_ID, mpi_comm_level1);

      /* run openmx */

      argv[1] = fname_dat;
      run_main_with_context(argc, argv, numprocs, myid, core);

      /***********************************************************
          comparison between two files and save the result               
      ***********************************************************/

      if (myid==Host_ID){

	input_open(fname_dat);
	input_string_n("System.Name",fname_dat2,sizeof(fname_dat2),"default");
	input_close();

	sprintf(fname_re1,"./%s.df_re",fname_dat2);
	sprintf(fname_re2,"./%s/%s.df_re",input_dir,fname_dat2);
	sprintf(fname_im1,"./%s.df_im",fname_dat2);
	sprintf(fname_im2,"./%s/%s.df_im",input_dir,fname_dat2);

	FILE *fp_cddf1,*fp_cddf2; 
	int po,num;
	double tmp1,tmp2;
	double abst_sum_re;
	double abst_sum_im;
	char readline[1000]; 

	/* compare two df_re files */

	po = 0;
	if ( (fp_cddf1=fopen(fname_re1,"r"))!=NULL ) {
	  if ( (fp_cddf2=fopen(fname_re2,"r"))!=NULL ) {

	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf2);
	    fgets(readline, 1000, fp_cddf2);
	    fgets(readline, 1000, fp_cddf2);

	    abst_sum_re = 0.0;
	    num = 0;

	    do {

	      if (fscanf(fp_cddf1,"%lf",&tmp1)==EOF) po = 1;
	      if (fscanf(fp_cddf2,"%lf",&tmp2)==EOF) po = 1;

	      abst_sum_re += fabs(tmp1-tmp2);

	      if (po==0){
		num++;
	      }

	    } while (po==0);

	    fclose(fp_cddf2);
	  }
	  else{
	    printf("error #2 in reading %s\n",fname_out2); 
	  }

	  fclose(fp_cddf1);
	}
	else{
	  printf("error #1 in reading %s\n",fname_out1); 
	}

	/* compare two df_im files */

	po = 0;
	if ( (fp_cddf1=fopen(fname_im1,"r"))!=NULL ) {
	  if ( (fp_cddf2=fopen(fname_im2,"r"))!=NULL ) {

	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf1);
	    fgets(readline, 1000, fp_cddf2);
	    fgets(readline, 1000, fp_cddf2);
	    fgets(readline, 1000, fp_cddf2);

	    abst_sum_im = 0.0;
	    num = 0;

	    do {

	      if (fscanf(fp_cddf1,"%lf",&tmp1)==EOF) po = 1;
	      if (fscanf(fp_cddf2,"%lf",&tmp2)==EOF) po = 1;

	      abst_sum_im += fabs(tmp1-tmp2);

	      if (po==0){
		num++;
	      }

	    } while (po==0);

	    fclose(fp_cddf2);
	  }
	  else{
	    printf("error #2 in reading %s\n",fname_out2); 
	  }

	  fclose(fp_cddf1);
	}
	else{
	  printf("error #1 in reading %s\n",fname_out1); 
	}

	/* compare two out files */

	sprintf(fname_out1,"%s.out",fname_dat2);
	sprintf(fname_out2,"%s/%s.out",input_dir,fname_dat2);

	input_open(fname_out1);
	input_double("Elapsed.Time.",&time1,(double)0.0);
        input_double("CDDF.maximum_energy",&CDDF_max_eV,(double)10.0); /* default: 10.0 eV */
        input_double("CDDF.minimum_energy",&CDDF_min_eV,(double) 0.0); /* default: 0.0 eV */
	input_close();

	/* write the result to a file, runtest.result */

	if ( (fp2 = fopen(fname2,"a")) != NULL ){

          abst_sum_re = abst_sum_re/(10.0*(CDDF_max_eV-CDDF_min_eV));
          abst_sum_im = abst_sum_im/(10.0*(CDDF_max_eV-CDDF_min_eV));

	  fprintf(fp2,"%4d  %-42.40s Elapsed time(s)=%8.2f  diff Real=%15.12f  diff Imag=%15.12f\n",
		  i+1,fname_dat,time1,abst_sum_re,abst_sum_im);

	  fclose(fp2);
	}

      } /* if (myid==Host_ID) */

    }
  }

  /* tell us the end of calculation */
  if (myid==Host_ID){
    printf("\n\n\n\n");
    printf("The comparison can be found in a file '%s'.\n\n\n",output_file);
  }

  if (myid==Host_ID){
    free(fndat);
  }

#ifdef LEAK_DETECT
  leak_detect_check();
#endif

  MPI_Barrier(mpi_comm_level1);
  openmx_core_finish(core);
  MPI_Finalize();
  return;
}



int stringcomp( const void *a, const void *b)
{
  return strcmp( (char*)a, (char*)b);
}



int run_main(int argc, char *argv[], int numprocs0, int myid0)
{
  return run_main_with_context(argc,argv,numprocs0,myid0,NULL);
}

static int run_main_with_context(int argc, char *argv[], int numprocs0, int myid0,
                                 OpenMXCoreContext *core)
{
  OpenMXLocalBasisViews local_basis_storage;

  OpenMXElectronicViews electronic_storage;

  int MD_iter,i,j,po,ip;
  char fileE[YOUSO10] = ".ene"; 
  char fileDRC[YOUSO10] = ".md";
  char fileMemory[YOUSO10]; 
  char fileRestart[YOUSO10];
  char operate[200];
  double TStime,TEtime;

  /* for idle CPUs */
  int tag;
  int complete;
  MPI_Request request;
  MPI_Status  status;

#ifdef LEAK_DETECT
  leak_detect_init();
#endif

  /* for measuring elapsed time */

  dtime(&TStime);

  /* allocation of CompTime */
  CompTime = (double**)malloc(sizeof(double*)*numprocs0); 
  for (i=0; i<numprocs0; i++){
    CompTime[i] = (double*)malloc(sizeof(double)*30); 
    for (j=0; j<30; j++) CompTime[i][j] = 0.0;
  }

  if (myid0==Host_ID){  
    printf("\n*******************************************************\n"); 
    printf("*******************************************************\n"); 
    printf(" Welcome to OpenMX   Ver. %s                           \n",openmx_core_version());
    printf(" Copyright (C), 2002-2026, T.Ozaki                     \n"); 
    printf(" OpenMX comes with ABSOLUTELY NO WARRANTY.             \n"); 
    printf(" This is free software, and you are welcome to         \n"); 
    printf(" redistribute it under the constitution of the GNU-GPL.\n");
    printf("*******************************************************\n"); 
    printf("*******************************************************\n\n"); 
  } 

  Init_List_YOUSO();
  remake_headfile = 0;
  ScaleSize = 1.2; 

  /****************************************************
                   Read the input file
  ****************************************************/

  init_alloc_first();
  CompTime[myid0][1] = readfile(argv,core);
  if (CompTime[myid0][1]<0) {
    if (myid0==Host_ID) fprintf(stderr,"Failed to read input file %s.\n",argv[1]);
    return EXIT_FAILURE;
  }
  const OpenMXAtomicViews atomic_views=OpenMX_AtomicTables(core);
  const OpenMXAtomicViews *atomic=&atomic_views;
  MPI_Barrier(mpi_comm_level1);

  /* initialize PrintMemory routine */

  sprintf(fileMemory,"%s%s.memory%i",filepath,filename,myid0);
  PrintMemory(fileMemory,0,"init"); 
  PrintMemory_Fix();
 
  /* initialize */
  
  init(core);


  OpenMXChemicalPotentials *chemical=NULL;
  char chemical_error[256];
  if(!openmx_core_chemical_potentials(core,&chemical,chemical_error,sizeof(chemical_error))) {
    fprintf(stderr,"OpenMX chemical potentials: %s\n",chemical_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }
  OpenMXDynamicsState *dynamics=NULL;
  char dynamics_error[256];
  if(!openmx_core_dynamics(core,&dynamics,dynamics_error,sizeof(dynamics_error))) {
    fprintf(stderr,"OpenMX dynamics state: %s\n",dynamics_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }


  OpenMXThermodynamicEnergies *thermo=NULL;
  char thermodynamic_error[256];
  if(!openmx_core_thermodynamic_energies(core,&thermo,thermodynamic_error,sizeof(thermodynamic_error))) {
    fprintf(stderr,"OpenMX thermodynamic energies: %s\n",thermodynamic_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  fnjoint(filepath,filename,fileE);
  fnjoint(filepath,filename,fileDRC);

  /****************************************************
      SCF-DFT calculations and MD and geometrical
      optimization.
  ****************************************************/

  MD_iter = 1;

  do {

    /* Match normal main: prepare coefficients and periodic-image extents
       before truncation/DFT, including every system in the test suite. */
    if (dftD_switch==1 && version_dftD==2) DFTDvdW_init(MD_iter);
    if (dftD_switch==1 && version_dftD==3) DFTD3vdW_init(MD_iter);

    CompTime[myid0][2] += truncation(MD_iter,1,core);

    if (ML_flag==1 && myid0==Host_ID) Get_VSZ(MD_iter);  

    if (Solver==4) {
      TRAN_Calc_GridBound( mpi_comm_level1, atomnum, WhatSpecies, atomic->species.cutoff,
                           Ngrid1, Grid_Origin, Gxyz, tv, gtv, rgtv, Left_tv, Right_tv );

      /* output: TRAN_region[], TRAN_grid_bound */
    }

    CompTime[myid0][3] += DFT(MD_iter,(MD_iter-1)%orbitalOpt_per_MDIter+1,core);
    if (myid0==Host_ID) {
      const int step=MD_iter+dynamics->previous_steps;
      iterout(dynamics,thermo,step,dynamics->time_step_fs*step,filepath,filename);
    }

    if (ML_flag==0) CompTime[myid0][4] += MD_pac(core, MD_iter,argv[1]);

  } while (openmx_core_next_iteration(&MD_iter,dynamics->previous_steps,
                                       &dynamics->optimization,dynamics->converged));

  int output_status=EXIT_SUCCESS;
  if ( TRAN_output_hks ) {
    /* left is dummy */
    if (TRAN_RestartFile(chemical, mpi_comm_level1, "write","left",filepath,TRAN_hksoutfilename, OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage)))
       output_status=EXIT_FAILURE;
  }

  /****************************************************
               calculate Voronoi charge
  ****************************************************/
 
  if (Voronoi_Charge_flag==1) Voronoi_Charge();

  /****************************************************
  making of a file *.frac for the fractional coordinates
  ****************************************************/

  Make_FracCoord(argv[1]);

  /****************************************************
   generate Wannier functions added by Hongming Weng
  ****************************************************/

  /* hmweng */
  if(openmx_core_wannier_settings(core)->enabled){
    if (myid0==Host_ID) printf("Calling Generate_Wannier...\n");fflush(0);

    Generate_Wannier(argv[1],core);
  }

  /*S MitsuakiKAWAMURA*/
  /*********************************************************
  Electronic transport calculations based on NEGF:
  transmission, current, eigen channel analysis, and
  real space analysis of current
  *********************************************************/

  if (Solver == 4 && TRAN_analysis == 1) {

    /* if SCF is skipped, calculate values of basis functions on each grid */
    if (TRAN_SCF_skip == 1) i = Set_Orbitals_Grid(Set_Hamiltonian_GPU_Bind_Resources(core), Set_Orbitals_Grid_GPU_Bind_Resources(core), Set_Density_Grid_GPU_Bind_Resources(core), atomic, 0, OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

    if (SpinP_switch == 3) {
      TRAN_Main_Analysis_NC(atomic, mpi_comm_level1, argc, argv, Matomnum, M2G,
        GridN_Atom, GridListAtom, CellListAtom,
        Orbs_Grid, TNumGrid);
    }
    else {
      TRAN_Main_Analysis(atomic, mpi_comm_level1, argc, argv, Matomnum, M2G,
        GridN_Atom, GridListAtom, CellListAtom,
        Orbs_Grid, TNumGrid);
    }
  }
  /*E MitsuakiKAWAMURA*/

  /****************************************************
                  Making of output files
  ****************************************************/

  CompTime[myid0][20] = OutData(chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

  /****************************************************
    write connectivity, Hamiltonian, overlap, density
    matrices, and etc. to a file, filename.scfout 
  ****************************************************/

  if (HS_fileout==1) SCF2File(chemical, atomic, "write",argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));

  /* elapsed time */

  dtime(&TEtime);
  CompTime[myid0][0] = TEtime - TStime;
  Output_CompTime();
  for (i=0; i<numprocs0; i++){
    free(CompTime[i]);
  }
  free(CompTime);

  /* merge log files */

  Merge_LogFile(argv[1]);

  /* free arrays for NEGF */

  if (Solver==4){

    TRAN_Deallocate_Atoms();
    TRAN_Deallocate_RestartFile("left");
    TRAN_Deallocate_RestartFile("right");
  }

  /* free arrays */

  Free_Arrays_with_context(0,core);

  /* print memory */

  PrintMemory("total",0,"sum");

  MPI_Barrier(mpi_comm_level1);
  if (myid0==Host_ID){
    printf("%s",output_status==EXIT_SUCCESS ? "\nThe calculation was normally finished.\n" : "\nHKS output failed.\n");
  }

#ifdef LEAK_DETECT
  leak_detect_check();
#endif

  return output_status;
}


