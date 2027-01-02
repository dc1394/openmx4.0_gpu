/**********************************************************************
  RestartFileDFT.c:

   RestartFileDFT.c is a subroutine to make a set of restart files whose 
   file name is 'filename', and to read a set of restart files whose file 
   name is 'restart_filename'.

  Log of RestartFileDFT.c:

   22/Nov/2001  Released by T. Ozaki 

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
#include <complex.h> /*pohao*/
/*  end stat section */
#include "openmx_common.h"
#include "openmx_restart_layout.h"
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include "mpi.h"
#include "openmx_failure.h"


static int  Input_HKS( int validate_only, double *Uele, double *****CH , const OpenMXElectronicViews *electronic);
static void Output_HKS(int MD_iter, double *Uele, double *****CH , const OpenMXElectronicViews *electronic);
static void Output_Charge_Density(int MD_iter, int depth);
static int Input_Charge_Density(OpenMXMemoryLog *memory_log, int MD_iter, const double *extpln_coes, int depth);


int RestartFileDFT(char *mode, int MD_iter, double *Uele, double *****H, double *****CntH, double *etime, const OpenMXElectronicViews *electronic, OpenMXCoreContext *core)
{
  OpenMXMemoryLog *memory_log = openmx_core_memory_log(core);
  int ret;
  int numprocs,myid;
  const int depth=openmx_core_coordinate_history(core).charge.count;
  double Stime,Etime;

  *etime = 0.0; 
  dtime(&Stime);

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  if (ML_flag) return 0;

  ret = 1;

  /* write */
  if ( strcasecmp(mode,"write")==0 ) {

    MPI_Barrier(mpi_comm_level1);

    if      (Cnt_switch==0)  Output_HKS(MD_iter, Uele, H, electronic);
    else if (Cnt_switch==1)  Output_HKS(MD_iter, Uele, CntH, electronic);

    MPI_Barrier(mpi_comm_level1);

    Output_Charge_Density(MD_iter,depth);
  }

  /* read */
  else if (strcasecmp(mode,"read")==0) {
    
    char error[160];
    const double *extpln_coes=openmx_core_predict_charge(core,MD_iter,Cnt_switch,atomnum,
                                                         Gxyz,Eigen_lapack,rnd,error,sizeof(error));
    if (!extpln_coes) {
      /* Other ranks may already be entering the collective restart reads. */
      fprintf(stderr,"Charge prediction on rank %d: %s\n",myid,error);
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }

    /* Do not replace the native H or imaginary spin-orbit terms unless
       every rank has a complete density and matching Hamiltonian files. */
    ret=Input_Charge_Density(memory_log,MD_iter,extpln_coes,depth);
    if (ret && !Use_of_Collinear_Restart) {
      double *****target=Cnt_switch ? CntH : H;
      ret=Input_HKS(1,Uele,target,electronic);
      MPI_Allreduce(MPI_IN_PLACE,&ret,1,MPI_INT,MPI_MIN,mpi_comm_level1);
      if (ret && !Input_HKS(0,Uele,target,electronic)) {
        /* A file changed after validation. Partially restored H/DM cannot
           be used as a fresh SCF state. */
        fprintf(stderr,"Hamiltonian restart changed while reading on rank %d.\n",myid);
        MPI_Abort(mpi_comm_level1,EXIT_FAILURE);
        abort();
      }
    }
  }

  dtime(&Etime);
  *etime = Etime - Stime;

  return ret;
}

/* A correct size does not make a checkpoint usable. Inspect H, iHNL and
   DM before publishing any rows, including rows owned by other ranks.
   Keep the scratch size independent of the basis and neighbourhood. */
static int valid_hks_payload(FILE *fp, uint64_t values)
{
  double block[4096];
  while (values) {
    const size_t n=values>4096 ? 4096 : (size_t)values;
    if (fread(block,sizeof(*block),n,fp)!=n) return 0;
    for (size_t i=0; i<n; ++i) if (!isfinite(block[i])) return 0;
    values-=n;
  }
  return fgetc(fp)==EOF && !ferror(fp);
}

int Input_HKS( int validate_only, double *Uele, double *****CH , const OpenMXElectronicViews *electronic)
{
  double ******DM=electronic->DM;
  double *****HNL=electronic->HNL;
  double *****iHNL=electronic->iHNL;
  double *****iHNL0=electronic->iHNL0;

  int Mc_AN,Gc_AN,h_AN,i,j,can;
  int Gh_AN,pSCF,spin,Rn;
  int wan1,wan2,TNO1,TNO2;
  int h_AN0,Gh_AN0,Rn0,wan20,TNO20;
  int i_vec[20],*p_vec=NULL,po;
  int my_check,exit_flag;
  int pFNAN;
  int l1,l2,l3,l10,l20,l30;
  int numprocs,myid;
  char fileHKS[YOUSO10];
  FILE *fp;
  double *tmpvec;  
  char buf[fp_bsize];          /* setvbuf */

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* allocation of array */ 
  tmpvec = (double*)malloc(sizeof(double)*List_YOUSO[7]);
  if (!tmpvec) return 0;

  /****************************************************
   List_YOUSO[23] spin poralized     1
                  non spin poralized 0
   List_YOUSO[1]  atomnum
   List_YOUSO[8]  max # of atoms in a rcut-off cluster
   List_YOUSO[7]  max # of orbitals in an atom
  ****************************************************/

  my_check = 1;

  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

    Gc_AN = M2G[Mc_AN];
    wan1 = WhatSpecies[Gc_AN];
    TNO1 = Spe_Total_CNO[wan1];

    sprintf(fileHKS,"%s%s_rst/%s.rst%i",filepath,restart_filename,restart_filename,Gc_AN);

    if ((fp = fopen(fileHKS,"rb")) != NULL){

      setvbuf(fp,buf,_IOFBF,fp_bsize);  /* setvbuf */

      /****************************************************
       List_YOUSO[23] 0:  non spin poralized
                      1:  spin poralized
                      3:  spin non-collinear
       List_YOUSO[1]  atomnum
       List_YOUSO[8]  max # of atoms in a rcut-off cluster
       List_YOUSO[7]  max # of orbitals in an atom
      ****************************************************/

      p_vec=NULL;
      if (fread(i_vec,sizeof(int),10,fp)!=10) goto invalid_hks;
      pFNAN = i_vec[8];
      struct stat file;
      if (pFNAN<0 || pFNAN>=INT_MAX/6 || TNO1<1 || TNO1>List_YOUSO[7] || i_vec[7]!=TNO1 ||
          fstat(fileno(fp),&file)!=0 || file.st_size<0 ||
          (uint64_t)(pFNAN+1)>(uint64_t)file.st_size/(6*sizeof(int))) goto invalid_hks;

      if ( i_vec[0]!=SpinP_switch   ||
           i_vec[1]!=List_YOUSO[23] || 
           i_vec[2]!=List_YOUSO[1]  ||
           i_vec[4]!=List_YOUSO[7]  ||
           i_vec[5]!=atomnum        ||
           i_vec[6]!=wan1 )
      {

        if ( core_hole_state_flag==0 ){

	  printf("Failed (1) in reading the restart file %s\n",fileHKS); fflush(stdout);     
	  my_check = 0;
	}
        else if ( core_hole_state_flag==1  && 
                  i_vec[0]==SpinP_switch   &&
                  i_vec[1]==List_YOUSO[23] && 
                  i_vec[2]==List_YOUSO[1]  &&
                  i_vec[4]==List_YOUSO[7]  &&
                  i_vec[5]==atomnum)        
        {
          /* nothing is done. */
	}
        else {

	  printf("Failed (1) in reading the restart file %s\n",fileHKS); fflush(stdout);     
	  my_check = 0;
	}
      }
      
      if (my_check!=0){

        /****************************************************
              read Gh_AN0, l10, l20, l30, wan20, TNO20
        ****************************************************/

        size_t metadata=6*(size_t)(pFNAN+1);
        p_vec = (int*)malloc(sizeof(int)*metadata);
        double energy;
        if (!p_vec || fread(p_vec,sizeof(int),metadata,fp)!=metadata ||
            fread(&energy,sizeof(double),1,fp)!=1 || !isfinite(energy)) goto invalid_hks;
        /* Check the exact payload before writing into any live matrix.
           A previous geometry may have a different neighbour list. */
        const uint64_t planes=2*(1+SpinP_switch)+(SpinP_switch==3 ? 3 : 0);
        const uint64_t header=(10+metadata)*sizeof(int)+sizeof(double);
        uint64_t bytes=header;
        for (int k=0;k<=pFNAN;++k) {
          int orbitals=p_vec[5*(pFNAN+1)+k];
          if (p_vec[k]<1 || p_vec[k]>atomnum || orbitals<1 || orbitals>List_YOUSO[7]) goto invalid_hks;
          uint64_t block=planes*sizeof(double)*(uint64_t)TNO1;
          if ((uint64_t)orbitals>(UINT64_MAX-bytes)/block) goto invalid_hks;
          bytes+=block*orbitals;
        }
        if (bytes!=(uint64_t)file.st_size) goto invalid_hks;
        if (validate_only) {
          if (!valid_hks_payload(fp,(bytes-header)/sizeof(double))) goto invalid_hks;
          free(p_vec);
          fclose(fp);
          continue;
        }
        *Uele=energy;

        /****************************************************
          store Hamiltonian to appropriate position while 
          comparing Gh_AN, l1, l2, l3, wan2, TNO2
        ****************************************************/

        for (spin=0; spin<=SpinP_switch; spin++){ 
	  for (h_AN0=0; h_AN0<=pFNAN; h_AN0++){
	    Gh_AN0 = p_vec[              h_AN0];
	    l10    = p_vec[(pFNAN+1)*1 + h_AN0];
	    l20    = p_vec[(pFNAN+1)*2 + h_AN0];
	    l30    = p_vec[(pFNAN+1)*3 + h_AN0];
	    wan20  = p_vec[(pFNAN+1)*4 + h_AN0];
	    TNO20  = p_vec[(pFNAN+1)*5 + h_AN0]; 
 
	    exit_flag = 0;
	    h_AN = 0;

	    do {

	      Gh_AN = natn[Gc_AN][h_AN];
	      Rn    = ncn[Gc_AN][h_AN];
              l1 = atv_ijk[Rn][1];
              l2 = atv_ijk[Rn][2];
              l3 = atv_ijk[Rn][3];
	      wan2  = WhatSpecies[Gh_AN];
	      TNO2  = Spe_Total_CNO[wan2];

	      if ( Gh_AN==Gh_AN0 &&
		   l1==l10 &&
		   l2==l20 &&
		   l3==l30 &&
		   wan2==wan20   &&
		   TNO2==TNO20 )
		{

		  for (i=0; i<TNO1; i++){
		    if (fread(&CH[spin][Mc_AN][h_AN][i][0],sizeof(double),TNO2,fp)!=(size_t)TNO2) goto invalid_hks;
		  }

		  /* add contribution of SO coupling */
		  if (i_vec[9]==0 && SO_switch==1 && spin==2){

		    for (i=0; i<TNO1; i++){
		      for (j=0; j<TNO2; j++){
			CH[2][Mc_AN][h_AN][i][j] += HNL[2][Mc_AN][h_AN][i][j];
		      }
		    }
		  }

		  exit_flag = 1;
		}

	      h_AN++;

	    } while (h_AN<=FNAN[Gc_AN] && exit_flag==0);

            /* In case appropriate one is not found, just read the Hamiltonian */ 

            if (exit_flag==0){
	      for (i=0; i<TNO1; i++){
	        if (fread(&tmpvec[0],sizeof(double),TNO20,fp)!=(size_t)TNO20) goto invalid_hks;
	      }
            }

	  } /* h_AN */
	} /* spin */

        /****************************************************
          store iHNL to appropriate position while 
          comparing Gh_AN, Rn, wan2, TNO2
        ****************************************************/

        if (SpinP_switch==3){

	  for (spin=0; spin<SpinP_switch; spin++){
	    for (h_AN0=0; h_AN0<=pFNAN; h_AN0++){

	      Gh_AN0 = p_vec[              h_AN0];
	      l10    = p_vec[(pFNAN+1)*1 + h_AN0];
	      l20    = p_vec[(pFNAN+1)*2 + h_AN0];
	      l30    = p_vec[(pFNAN+1)*3 + h_AN0];
	      wan20  = p_vec[(pFNAN+1)*4 + h_AN0];
	      TNO20  = p_vec[(pFNAN+1)*5 + h_AN0]; 
 
	      exit_flag = 0;
	      h_AN = 0;

	      do {

		Gh_AN = natn[Gc_AN][h_AN];
		Rn    = ncn[Gc_AN][h_AN];
                l1 = atv_ijk[Rn][1];
                l2 = atv_ijk[Rn][2];
                l3 = atv_ijk[Rn][3];
		wan2  = WhatSpecies[Gh_AN];
		TNO2  = Spe_Total_CNO[wan2];

		if ( Gh_AN==Gh_AN0 &&
		     l1==l10 &&
		     l2==l20 &&
		     l3==l30 &&
		     wan2==wan20   &&
		     TNO2==TNO20 )
		  {

		    for (i=0; i<TNO1; i++){
		      if (fread(&iHNL[spin][Mc_AN][h_AN][i][0],sizeof(double),TNO2,fp)!=(size_t)TNO2) goto invalid_hks;
		    }

                    /* add contribution of SO coupling */
                    if (i_vec[9]==0 && SO_switch==1){

  	  	      for (i=0; i<TNO1; i++){
    	    	        for (j=0; j<TNO2; j++){
                          iHNL[spin][Mc_AN][h_AN][i][j] += iHNL0[spin][Mc_AN][h_AN][i][j];
			}
		      }
                    }

		    exit_flag = 1;
		  }

		h_AN++;

	      } while (h_AN<=FNAN[Gc_AN] && exit_flag==0);

	      /* In case appropriate one is not found, just read the iHNL */ 

	      if (exit_flag==0){
		for (i=0; i<TNO1; i++){
		  if (fread(&tmpvec[0],sizeof(double),TNO20,fp)!=(size_t)TNO20) goto invalid_hks;
		}
	      }

	    } /* h_AN */
	  } /* spin */

	} /* if (SpinP_switch==3) */

        /****************************************************
          store DM[0] to appropriate position while 
          comparing Gh_AN, l1, l2, l3, wan2, TNO2
        ****************************************************/

        for (spin=0; spin<=SpinP_switch; spin++){ 
	  for (h_AN0=0; h_AN0<=pFNAN; h_AN0++){
	    Gh_AN0 = p_vec[              h_AN0];
	    l10    = p_vec[(pFNAN+1)*1 + h_AN0];
	    l20    = p_vec[(pFNAN+1)*2 + h_AN0];
	    l30    = p_vec[(pFNAN+1)*3 + h_AN0];
	    wan20  = p_vec[(pFNAN+1)*4 + h_AN0];
	    TNO20  = p_vec[(pFNAN+1)*5 + h_AN0]; 
 
	    exit_flag = 0;
	    h_AN = 0;

	    do {

	      Gh_AN = natn[Gc_AN][h_AN];
	      Rn    = ncn[Gc_AN][h_AN];
              l1 = atv_ijk[Rn][1];
              l2 = atv_ijk[Rn][2];
              l3 = atv_ijk[Rn][3];
	      wan2  = WhatSpecies[Gh_AN];
	      TNO2  = Spe_Total_CNO[wan2];

	      if ( Gh_AN==Gh_AN0 &&
		   l1==l10 &&
		   l2==l20 &&
		   l3==l30 &&
		   wan2==wan20   &&
		   TNO2==TNO20 )
		{

		  for (i=0; i<TNO1; i++){
		    if (fread(&DM[0][spin][Mc_AN][h_AN][i][0],sizeof(double),TNO2,fp)!=(size_t)TNO2) goto invalid_hks;
		  }

		  exit_flag = 1;
		}

	      h_AN++;

	    } while (h_AN<=FNAN[Gc_AN] && exit_flag==0);

            /* In case appropriate one is not found, just read the DM */ 

            if (exit_flag==0){
	      for (i=0; i<TNO1; i++){
	        if (fread(&tmpvec[0],sizeof(double),TNO20,fp)!=(size_t)TNO20) goto invalid_hks;
	      }
            }

	  } /* h_AN */
	} /* spin */

        /* freeing of array */ 
        free(p_vec);
      }

      /* close the file */

      fclose(fp);
    }
    else{
      printf("Failed (2) in reading the restart file %s\n",fileHKS); fflush(stdout);     
      my_check = 0;
    }
  }

  /* freeing of array */ 
  free(tmpvec);

  return my_check;

invalid_hks:
  fprintf(stderr,"Incomplete, non-finite or incompatible Hamiltonian restart %s\n",fileHKS);
  free(tmpvec);
  free(p_vec);
  fclose(fp);
  return 0;
}





/* A failed writer must not publish a success marker or leave the other
   ranks waiting in the next checkpoint barrier. */
static void restart_write_error(const char *path)
{
  fprintf(stderr,"Failed to save restart file %s.\n",path);
  openmx_fatal_exit();
}

static void restart_close(FILE *fp, const char *path)
{
  int failed=ferror(fp);
  if (fclose(fp)!=0 || failed) restart_write_error(path);
}

static void write_slab(const char *path, const double *data, size_t count)
{
  FILE *fp=fopen(path,"wb");
  if (!fp || (count && fwrite(data,sizeof(*data),count,fp)!=count)) restart_write_error(path);
  restart_close(fp,path);
}

static void write_hks_planes(FILE *fp, const char *path, double *****matrix,
                             int spins, int local, int rows, int neighbours, const int *width)
{
  for (int spin=0; spin<spins; ++spin) {
    for (int h=0; h<neighbours; ++h) {
      const size_t n=width[h];
      for (int i=0; i<rows; ++i) {
        if (fwrite(matrix[spin][local][h][i],sizeof(double),n,fp)!=n) restart_write_error(path);
      }
    }
  }
}

void Output_HKS(int MD_iter, double *Uele, double *****CH , const OpenMXElectronicViews *electronic)
{
  double ******DM=electronic->DM;
  double *****iHNL=electronic->iHNL;

  int Mc_AN,Gc_AN,h_AN,Gh_AN,wan1,TNO1,Rn;
  int myid;
  char operate[YOUSO10],fileHKS[YOUSO10];
  FILE *fp;
  char buf[fp_bsize];

  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* delete if there are */

  if (myid==Host_ID){

    if (MD_iter==1){
      sprintf(operate,"%s%s_rst",filepath,filename);
      if (mkdir(operate,0775)!=0 && errno!=EEXIST) restart_write_error(operate);
    }

    /* Invalidate the old set before replacing even one atom or slab. */
    sprintf(operate,"%s%s_rst/%s.crst_check",filepath,filename,filename);
    if (unlink(operate)!=0 && errno!=ENOENT) restart_write_error(operate);

    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
      sprintf(operate,"%s%s_rst/%s.rst%i",filepath,filename,filename,Gc_AN);
      if (unlink(operate)!=0 && errno!=ENOENT) restart_write_error(operate);
    }
  }

  MPI_Barrier(mpi_comm_level1);

  /* write */

  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){

    Gc_AN = M2G[Mc_AN];
    wan1 = WhatSpecies[Gc_AN];
    TNO1 = Spe_Total_CNO[wan1];

    sprintf(fileHKS,"%s%s_rst/%s.rst%i",filepath,filename,filename,Gc_AN);

    fp=fopen(fileHKS,"wb");
    if (!fp) restart_write_error(fileHKS);
    setvbuf(fp,buf,_IOFBF,fp_bsize);

    /* Preserve the on-disk sequence of ten integers, six neighbour
       columns, energy, H, optional imaginary nonlocal terms, then DM. */
    const int header[10]={SpinP_switch,List_YOUSO[23],List_YOUSO[1],List_YOUSO[8],List_YOUSO[7],
                          atomnum,wan1,TNO1,FNAN[Gc_AN],SO_switch};
    if (fwrite(header,sizeof(header),1,fp)!=1 || FNAN[Gc_AN]<0 || FNAN[Gc_AN]>=INT_MAX/6)
      restart_write_error(fileHKS);
    const int n=FNAN[Gc_AN]+1;
    const size_t length=6*(size_t)n;
    int *metadata=malloc(length*sizeof(*metadata));
    if (!metadata) restart_write_error(fileHKS);
    for (h_AN=0; h_AN<n; ++h_AN) {
      Gh_AN=natn[Gc_AN][h_AN];
      Rn=ncn[Gc_AN][h_AN];
      metadata[h_AN]=Gh_AN;
      for (int j=1; j<=3; ++j) metadata[j*n+h_AN]=atv_ijk[Rn][j];
      metadata[4*n+h_AN]=WhatSpecies[Gh_AN];
      metadata[5*n+h_AN]=Spe_Total_CNO[WhatSpecies[Gh_AN]];
    }
    if (fwrite(metadata,sizeof(*metadata),length,fp)!=length ||
        fwrite(Uele,sizeof(*Uele),1,fp)!=1) restart_write_error(fileHKS);
    const int *width=metadata+5*n;
    write_hks_planes(fp,fileHKS,CH,SpinP_switch+1,Mc_AN,TNO1,n,width);
    if (SpinP_switch==3) write_hks_planes(fp,fileHKS,iHNL,3,Mc_AN,TNO1,n,width);
    write_hks_planes(fp,fileHKS,DM[0],SpinP_switch+1,Mc_AN,TNO1,n,width);
    free(metadata);
    restart_close(fp,fileHKS);
  }

  /**************************************************
               save core charge in *.cc       
  **************************************************/

  if (myid==Host_ID){

    int Cwan;
    double *d_vec,Zc;
    d_vec = (double*)malloc(sizeof(double)*(atomnum+1));

    sprintf(fileHKS,"%s%s_rst/%s.cc",filepath,filename,filename);

    if (!d_vec) restart_write_error(fileHKS);
    d_vec[0] = system_charge;
    for (Gc_AN=1; Gc_AN<=atomnum; ++Gc_AN) {
      Cwan = WhatSpecies[Gc_AN];
      Zc = Spe_Core_Charge[Cwan];
      d_vec[Gc_AN] = Zc;
    }
    write_slab(fileHKS,d_vec,(size_t)atomnum+1);
    free(d_vec);
  }

}





void Output_Charge_Density(int MD_iter, int depth)
{
  int i,spin,BN;
  int numprocs,myid;
  double *TmpRho;
  FILE *fp;
  char file_check[YOUSO10];
  char fileCD0[YOUSO10];
  char fileCD1[YOUSO10];
  char fileCD2[YOUSO10];

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* allocation of array */
  TmpRho=malloc(sizeof(*TmpRho)*(size_t)My_NumGridB_AB);
  if (My_NumGridB_AB && !TmpRho) restart_write_error("charge density");

  /****************************************************
     output data for  
     Density_Grid_B - ADensity_Grid_B
     or 
     Density_Grid_B
  ****************************************************/

  for (spin=0; spin<=SpinP_switch; spin++){

    /* store data to TmpRho */

    if (spin<=1){
      for (BN=0; BN<My_NumGridB_AB; BN++){
        TmpRho[BN] = Density_Grid_B[spin][BN] - ADensity_Grid_B[BN];
      }
    }
    else{
      for (BN=0; BN<My_NumGridB_AB; BN++){
        TmpRho[BN] = Density_Grid_B[spin][BN];
      }
    } 

    /* shift the index of stored data */

    for (i=(depth-2); 0<=i; i--){
 
      sprintf(fileCD1,"%s%s_rst/%s.crst%i_%i_%i",filepath,filename,filename,spin,myid,i);
      sprintf(fileCD2,"%s%s_rst/%s.crst%i_%i_%i",filepath,filename,filename,spin,myid,i+1);

      if (rename(fileCD1,fileCD2)!=0 && errno!=ENOENT) restart_write_error(fileCD2);
    }

    sprintf(fileCD0,"%s%s_rst/%s.crst%i_%i_0",filepath,filename,filename,spin,myid);
    write_slab(fileCD0,TmpRho,My_NumGridB_AB);
  }

  /****************************************************
            output data for ADensity_Grid_B 
  ****************************************************/
 
  sprintf(fileCD0,"%s%s_rst/%s.adrst%i",filepath,filename,filename,myid);

  write_slab(fileCD0,ADensity_Grid_B,My_NumGridB_AB);
  free(TmpRho);

  /* A reader may use the checkpoint only after every rank has closed
     its last file. Publish all five fields in one rename. */
  MPI_Barrier(mpi_comm_level1);
  if (myid==Host_ID) {
    char staged[YOUSO10+8];
    sprintf(file_check,"%s%s_rst/%s.crst_check",filepath,filename,filename);
    snprintf(staged,sizeof(staged),"%s.XXXXXX",file_check);
    int fd=mkstemp(staged);
    if (fd<0) restart_write_error(file_check);
    fp=fdopen(fd,"w");
    if (!fp) {
      close(fd);
      unlink(staged);
      restart_write_error(file_check);
    }
    int ok=fprintf(fp,"%d %d %d %d %d\n",numprocs,Ngrid1,Ngrid2,Ngrid3,SpinP_switch)>0;
    if (fclose(fp)!=0 || !ok || rename(staged,file_check)!=0) {
      unlink(staged);
      restart_write_error(file_check);
    }
  }
  MPI_Barrier(mpi_comm_level1);
}








int Input_Charge_Density(OpenMXMemoryLog *memory_log, int MD_iter, const double *extpln_coes, int depth)
{
  double phi[2],theta[2],si_sq,co_sq,sc, Qx; /*pohao*/
  double Re11,Re22,Re12,Im12;    /*pohao*/
  int j,k, l, rest_col;    /*pohao*/
  double complex z;    /*pohao*/
  double complex N_spin_rot[2][2];    /*pohao*/
  double complex U_nQx[2][2];    /*pohao*/
  double complex U_nQx_h[2][2];  /*pohao*/
  double complex N_spin[2][2];   /*pohao*/
  double n_r[3];   /*pohao*/           
  double Nu,Nd;    /*pohao*/
  double t,p;

  int spin,i,BN,ret;
  int numprocs,myid;
  FILE *fp;
  char fileCD[YOUSO10];
  char file_check[YOUSO10];
  double *tmp_array;
  int i_vec[10];

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* check consistency in the number of grids */

  sprintf(file_check,"%s%s_rst/%s.crst_check",filepath,restart_filename,restart_filename);

  int valid=openmx_restart_marker(file_check,i_vec)==1 &&
      i_vec[0]==numprocs && i_vec[1]==Ngrid1 && i_vec[2]==Ngrid2 && i_vec[3]==Ngrid3 &&
      i_vec[4]==(Use_of_Collinear_Restart ? SpinP_switch_RestartFiles : SpinP_switch);
  tmp_array=valid ? (double*)malloc(sizeof(double)*(My_NumGridB_AB ? My_NumGridB_AB : 1)) : NULL;
  valid=tmp_array!=NULL;
  MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,mpi_comm_level1);
  if (valid){
    /* Only read spin components present in the checkpoint. */
    for (spin=0; spin<=i_vec[4] && valid; spin++){
      for (i=0; i<depth; i++){

        /* An unused older slab need not exist. In particular, do not
           multiply an old NaN by a zero extrapolation coefficient. */
        if (i>0 && extpln_coes[i]==0.0) continue;
	sprintf(fileCD,"%s%s_rst/%s.crst%i_%i_%i",filepath,restart_filename,restart_filename,spin,myid,i);

	if ((fp = fopen(fileCD,"rb")) != NULL){

          valid=fread(tmp_array,sizeof(double),My_NumGridB_AB,fp)==(size_t)My_NumGridB_AB &&
                fgetc(fp)==EOF && !ferror(fp);
          fclose(fp);
          if (!valid) break;

	  if (i==0){

	    if (spin<=1){
	      for (BN=0; BN<My_NumGridB_AB; BN++){
		Density_Grid_B[spin][BN] = ADensity_Grid_B[BN] + extpln_coes[i]*tmp_array[BN];
	      }
	    }
	    else{
	      for (BN=0; BN<My_NumGridB_AB; BN++){
		Density_Grid_B[spin][BN] = extpln_coes[i]*tmp_array[BN];
	      }
	    }

	  }

	  else{
	    for (BN=0; BN<My_NumGridB_AB; BN++){
	      Density_Grid_B[spin][BN] += extpln_coes[i]*tmp_array[BN];
	    }
	  }

	}
        else {
          valid=0;
          break;
        }
      }
      /* Check the extrapolated density as well as the read counts. This
         catches a non-finite input and overflow of a weighted sum. */
      for (BN=0; valid && BN<My_NumGridB_AB; ++BN) {
        if (!isfinite(Density_Grid_B[spin][BN])) valid=0;
      }
    }
    /* Density_Grid_Copy_B2D communicates. No peer may enter it after
       another rank failed to read a complete slab. */
    MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (!valid) {
      free(tmp_array);
      if (myid==Host_ID) fprintf(stderr,"Incomplete or non-finite density restart files.\n");
      return 0;
    }

    /* A restart file generated by a collinear calculation is used for the non-collinear calculation. */

    if (Use_of_Collinear_Restart==1){

      if (myid==0) printf("The collinear charge density is read for the non-collinear calculation.\n"); fflush(stdout);     

      /* copy rho11 to rho22 */

      if (SpinP_switch_RestartFiles==0){
        for (BN=0; BN<My_NumGridB_AB; BN++){
	  Density_Grid_B[1][BN] = Density_Grid_B[0][BN];
	}
      }

      /****************************************************************************
                               rotation of spin angle 
      ******************************************************************************/
      
      t = Restart_Spin_Angle_Theta/180.0*PI*0.5; 
      p = Restart_Spin_Angle_Phi/180.0*PI*0.5; 
      
      U_nQx[0][0]  = cos(p)*cos(t)+I*sin(p)*cos(t);
      U_nQx[1][0]  =-cos(p)*sin(t)-I*sin(p)*sin(t);
      U_nQx[0][1]  = cos(p)*sin(t)-I*sin(p)*sin(t);
      U_nQx[1][1]  = cos(p)*cos(t)-I*sin(p)*cos(t);

      U_nQx_h[0][0]= cos(p)*cos(t)-I*sin(p)*cos(t);
      U_nQx_h[1][0]= cos(p)*sin(t)+I*sin(p)*sin(t);
      U_nQx_h[0][1]=-cos(p)*sin(t)+I*sin(p)*sin(t); 
      U_nQx_h[1][1]= cos(p)*cos(t)+I*sin(p)*cos(t);

      for (BN=0; BN<My_NumGridB_AB; BN++){

	N_spin[0][0] = Density_Grid_B[0][BN]; 
	N_spin[1][0] = 0.0; 
	N_spin[0][1] = 0.0; 
	N_spin[1][1] = Density_Grid_B[1][BN];

	for (k=0; k <2; k++) {
	  for (j=0; j <2; j++) {
	    N_spin_rot[k][j] = 0.0;
	  }
	}

	/*  U(q)*N_spinU_dagger*(q)  */

	for (j=0; j<2; j++) {
	  for (k=0; k<2; k++) {
	    for (l=0; l<2; l++) {
	      N_spin_rot[j][l] += U_nQx_h[j][k] * N_spin[k][k] * U_nQx[k][l];
	    }    
	  }
	} 

	Re11 = creal(N_spin_rot[0][0]); 
	Re22 = creal(N_spin_rot[1][1]);
	Re12 = creal(N_spin_rot[0][1]);
	Im12 = cimag(N_spin_rot[0][1]);

	Density_Grid_B[0][BN] = Re11;  
	Density_Grid_B[1][BN] = Re22;
	Density_Grid_B[2][BN] = Re12;
	Density_Grid_B[3][BN] = Im12;

      }

    } /* if (Use_of_Collinear_Restart==1) */

    /* MPI: from the partitions B to D */

    Density_Grid_Copy_B2D(memory_log, Density_Grid_B);

    /* copy Density_Grid_B in a core hole calculation to Density_Periodic_Grid_B */

    if (core_hole_state_flag || scf_coulomb_cutoff_CoreHole==1){

      if (SpinP_switch==0){
	for (BN=0; BN<My_NumGridB_AB; BN++){
	  Density_Periodic_Grid_B[BN] = 2.0*Density_Grid_B[0][BN];
	}  
      }
      else{
	for (BN=0; BN<My_NumGridB_AB; BN++){
	  Density_Periodic_Grid_B[BN] = Density_Grid_B[0][BN] + Density_Grid_B[1][BN];
	}  
      }
    }

    /* free */
    free(tmp_array);

    /* ret1 */
    ret = 1;
  }

  else{
    free(tmp_array);
    if (myid==0) printf("Failed (3) in reading the restart files\n"); fflush(stdout);     
    ret = 0;
  }

  return ret;  
}

