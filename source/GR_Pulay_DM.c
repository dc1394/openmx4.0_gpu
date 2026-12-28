/**********************************************************************
  GR_Pulay_DM.c:
  
     GR_Pulay_DM.c is a subroutine to achieve self-consistent field
     using the guaranteed-reduction Pulay method proposed by D.Bowler.

   Ref:
     D.R.Bowler and M.J.Gillan, Chem.Phys.Lett. 325, 475(2000)

  Log of GR_Pulay_DM.c:

     22/Nov/2001  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "openmx_common.h"
#include "openmx_mixing_dm_workspace.h"
#include "openmx_env.h"
#include "mpi.h"
#include "lapack_prototypes.h"
#include <omp.h>

/* Fast path (active under scf.eigen.lib gpusolver, disabled with
   OPENMX_MIX_FAST=0): batch the residual Gram matrix into ONE structure
   sweep + ONE MPI_Allreduce, fuse the optimized-residual and mixing
   sweeps, and turn the ResidualDM history shift into a slot-pointer
   rotation.  Same construction as in DIIS_Mixing_DM.c. */

static int MixGR_Fast_Enabled(void)
{
  if (scf_eigen_lib_flag != GPUSOLVER) return 0;
  return openmx_env_flag_at(OPENMX_ENV_MIX_FAST, 1);
}

/* rotate the slot pointers 1..nslot-1; slot 0 is left untouched */
static void MixGR_RotateSlots1(double ******arr, int nslot)
{
  double *****tmp = arr[nslot-1];
  int m;
  for (m=nslot-1; 2<=m; m--) arr[m] = arr[m-1];
  arr[1] = tmp;
}


/* Solve the symmetric Gram system against ones with pivoting. Normalizing
   the result gives the constrained least-squares weights without forming
   an inverse. A dependent history is a normal reason to use simple mixing. */
static int gr_pulay_weights(int n,int stride,double *gram,int *pivots,double *weights)
{
  int one=1,info=0;
  char triangle='L';
  double work,denominator=0.0,magnitude=0.0;
  const double scale=gram[0];
  if (!(scale>0.0) || !isfinite(scale)) return 0;
  for (int i=0;i<n;++i) {
    weights[i]=1.0;
    for (int j=0;j<n;++j) {
      double *value=&gram[(size_t)i*stride+j];
      *value/=scale;
      if (!isfinite(*value)) return 0;
    }
  }
  F77_NAME(dsysv,DSYSV)(&triangle,&n,&one,gram,&stride,pivots,weights,&n,&work,&one,&info);
  if (info) return 0;
  for (int i=0;i<n;++i) {
    denominator+=weights[i];
    magnitude+=fabs(weights[i]);
  }
  if (!isfinite(magnitude) || !(fabs(denominator)>DBL_EPSILON*magnitude)) return 0;
  for (int i=0;i<n;++i) weights[i]/=denominator;
  return 1;
}

static void GR_Pulay_DM_Compute(OpenMXSolverInvocation *scratch,const MixDM_ScratchArguments *arguments)
{
  int SCF_iter=arguments->iteration;
  double ******ResidualDM=arguments->residual;
  const OpenMXElectronicViews *electronic=arguments->electronic;
  OpenMXMixingDMState *state=arguments->state;
  const int history_slots=state->history->density_slots;
  double ******DM=electronic->DM;
  double *****PDM=electronic->PDM;
  double ******iDM=electronic->iDM;
  double ******iResidualDM=electronic->iResidualDM;

  int spin,Gc_AN,Mc_AN,wan1,TNO1,h_AN,Gh_AN;
  int wan2,TNO2,i,j,k,NumMix,NumSlide;
  int SCFi,SCFj,tno0,tno1,Cwan,Hwan; 
  int pSCF_iter,size_OptRDM;
  double *alden;
  OpenMXSolverRealTensor A;
  double My_A;
  double dum1,dum2,sum;
  double coef_OptRDM;
  double OptNorm_RDM,My_OptNorm_RDM;
  OpenMXElectronicMatrixView OptRDM;
  int numprocs,myid;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /****************************************************
    allocation of arrays:

    double alden[history_slots];
    double A[history_slots][history_slots];
    int pivots[history_slots];
    double OptRDM[SpinP_switch+1]
                        [Matomnum+1]
                        [FNAN[Gc_AN]+1]
                        [Spe_Total_NO[Cwan]]
                        [Spe_Total_NO[Hwan]];
  ****************************************************/

  alden = OpenMX_Solver_OverwriteReal(scratch,"GR_Pulay_DM-alden",history_slots);
  A = OpenMX_Solver_OverwriteView(scratch,"GR_Pulay_DM-A",history_slots,history_slots);
  int *pivots = OpenMX_Solver_Int(scratch,"GR_Pulay_DM-pivots",history_slots);
  FNAN[0] = 0;
  OptRDM = OpenMX_Solver_MatrixScratch(scratch,&electronic->fields[OPENMX_ELECTRONIC_DENSITY],0);
  size_OptRDM = (int)OptRDM.elements;

  /****************************************************
     start calc.
  ****************************************************/

  if (SCF_iter==1){
    if (state->gr_first) {
      openmx_memory_record(state->memory_log, "GR_Pulay_DM: OptRDM",sizeof(double)*size_OptRDM);
      state->gr_first=0;
    }

    Simple_Mixing_DM(state->history, state->energies,0,1.00,DM[0],DM[1],DM[2],
		     iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);

  } 

  else if (SCF_iter==2){

    for (spin=0; spin<=SpinP_switch; spin++){
      for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
        Gc_AN = M2G[Mc_AN];
	wan1 = WhatSpecies[Gc_AN];
	TNO1 = Spe_Total_CNO[wan1];
	for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	  Gh_AN = natn[Gc_AN][h_AN];
	  wan2 = WhatSpecies[Gh_AN];
	  TNO2 = Spe_Total_CNO[wan2];
	  for (i=0; i<TNO1; i++){
	    for (j=0; j<TNO2; j++){
	      ResidualDM[2][spin][Mc_AN][h_AN][i][j] =
		      DM[0][spin][Mc_AN][h_AN][i][j]
		     -DM[1][spin][Mc_AN][h_AN][i][j];
	    }
	  }
	}
      }
    }

    for (spin=0; spin<=SpinP_switch; spin++){
      for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
        Gc_AN = M2G[Mc_AN];
	wan1 = WhatSpecies[Gc_AN];
	TNO1 = Spe_Total_CNO[wan1];
	for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	  Gh_AN = natn[Gc_AN][h_AN];
	  wan2 = WhatSpecies[Gh_AN];
	  TNO2 = Spe_Total_CNO[wan2];
	  for (i=0; i<TNO1; i++){
	    for (j=0; j<TNO2; j++){
	      DM[2][spin][Mc_AN][h_AN][i][j] = DM[1][spin][Mc_AN][h_AN][i][j];
	    }
	  }
	}
      }
    }

    Simple_Mixing_DM(state->history, state->energies,0,state->history->weight,DM[0],DM[1],DM[2],
		     iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);

  } 
  else {

    if (SCF_iter%2==1){

      /****************************************************
                             PDM
      ****************************************************/

      for (spin=0; spin<=SpinP_switch; spin++){
        for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
          Gc_AN = M2G[Mc_AN];
          wan1 = WhatSpecies[Gc_AN]; 
          TNO1 = Spe_Total_CNO[wan1];
          for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];          
	    TNO2 = Spe_Total_CNO[wan2]; 
	    for (i=0; i<TNO1; i++){
	      for (j=0; j<TNO2; j++){
	        PDM[spin][Mc_AN][h_AN][i][j]
                =
                DM[0][spin][Mc_AN][h_AN][i][j];
	      }
	    }
	  }
        }
      }

      /****************************************************
                          Calc of RDM1
      ****************************************************/

      for (spin=0; spin<=SpinP_switch; spin++){
        for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
          Gc_AN = M2G[Mc_AN];
	  wan1 = WhatSpecies[Gc_AN];
	  TNO1 = Spe_Total_CNO[wan1];
	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];
	    TNO2 = Spe_Total_CNO[wan2];
	    for (i=0; i<TNO1; i++){
	      for (j=0; j<TNO2; j++){
	        ResidualDM[1][spin][Mc_AN][h_AN][i][j] =
 		        DM[0][spin][Mc_AN][h_AN][i][j]
		      -
		        DM[1][spin][Mc_AN][h_AN][i][j];
	      }
	    }
	  }
        }
      }

    }

    else {

      /****************************************************
                          Calc of RDM0
      ****************************************************/

      for (spin=0; spin<=SpinP_switch; spin++){
        for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
          Gc_AN = M2G[Mc_AN];
	  wan1 = WhatSpecies[Gc_AN];
	  TNO1 = Spe_Total_CNO[wan1];
	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];
	    TNO2 = Spe_Total_CNO[wan2];
	    for (i=0; i<TNO1; i++){
	      for (j=0; j<TNO2; j++){
		ResidualDM[0][spin][Mc_AN][h_AN][i][j] =
		        DM[0][spin][Mc_AN][h_AN][i][j]
		      -
 		          PDM[spin][Mc_AN][h_AN][i][j];
	      }
	    }
	  }
	}
      }
               
      if (((SCF_iter-2)/2 + 2 - 1)<state->history->settings.history_length){
	NumMix   = (SCF_iter-2)/2 + 2 - 1;
	NumSlide = NumMix + 1;
      }
      else{
	NumMix   = state->history->settings.history_length;
	NumSlide = NumMix;
      }

      /****************************************************
                          alpha from RDM
      ****************************************************/
      
      if (MixGR_Fast_Enabled()){

        /* every Gram pair in ONE sweep + ONE Allreduce (per-pair order
           identical to the legacy loops with one thread) */

        int npair = (NumMix+1)*(NumMix+2)/2;
        int nth = omp_get_max_threads();
        double *part = OpenMX_Solver_OverwriteReal(scratch,"GR_Pulay_DM-part",(size_t)nth*(size_t)npair);
      memset(part,0,((size_t)nth*(size_t)npair)*sizeof(double));
        double *my_tri = OpenMX_Solver_OverwriteReal(scratch,"GR_Pulay_DM-my_tri",(size_t)npair);
        double *tri = OpenMX_Solver_OverwriteReal(scratch,"GR_Pulay_DM-tri",(size_t)npair);

        if (part==NULL || my_tri==NULL || tri==NULL){
          printf("GR_Pulay_DM: failed to allocate the Gram buffers.\n");
          MPI_Abort(mpi_comm_level1,1);
        }

        for (spin=0; spin<=SpinP_switch; spin++){

#pragma omp parallel private(Mc_AN,Gc_AN,wan1,TNO1,h_AN,Gh_AN,wan2,TNO2,i,j)
          {
            int tid = omp_get_thread_num();
            double *acc = &part[(size_t)tid*(size_t)npair];
            const double *rows[history_slots];
            double vals[history_slots];

#pragma omp for schedule(static)
            for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
              Gc_AN = M2G[Mc_AN];
              wan1 = WhatSpecies[Gc_AN];
              TNO1 = Spe_Total_CNO[wan1];
              for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
                Gh_AN = natn[Gc_AN][h_AN];
                wan2 = WhatSpecies[Gh_AN];
                TNO2 = Spe_Total_CNO[wan2];

                for (i=0; i<TNO1; i++){
                  int m,a,b,p;
                  for (m=0; m<=NumMix; m++) rows[m] = ResidualDM[m][spin][Mc_AN][h_AN][i];
                  for (j=0; j<TNO2; j++){
                    for (m=0; m<=NumMix; m++) vals[m] = rows[m][j];
                    p = 0;
                    for (a=0; a<=NumMix; a++){
                      double va = vals[a];
                      for (b=a; b<=NumMix; b++){
                        acc[p] += va*vals[b];
                        p++;
                      }
                    }
                  }
                }

              }
            }
          }
        }

        {
          int p,t;
          for (p=0; p<npair; p++){
            double s = 0.0;
            for (t=0; t<nth; t++) s += part[(size_t)t*(size_t)npair+p];
            my_tri[p] = s;
          }
        }

        MPI_Allreduce(my_tri, tri, npair, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

        {
          int p = 0;
          for (SCFi=0; SCFi<=NumMix; SCFi++){
            for (SCFj=SCFi; SCFj<=NumMix; SCFj++){
              openmx_solver_real_matrix_row(&A,SCFi)[SCFj] = tri[p];
              openmx_solver_real_matrix_row(&A,SCFj)[SCFi] = tri[p];
              p++;
            }
          }
        }



      }

      else{

      for (SCFi=0; SCFi<=NumMix; SCFi++){
	for (SCFj=SCFi; SCFj<=NumMix; SCFj++){

          My_A = 0.0;

	  for (spin=0; spin<=SpinP_switch; spin++){
            for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
              Gc_AN = M2G[Mc_AN];
	      wan1 = WhatSpecies[Gc_AN];
	      TNO1 = Spe_Total_CNO[wan1];
	      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
		Gh_AN = natn[Gc_AN][h_AN];
		wan2 = WhatSpecies[Gh_AN];
		TNO2 = Spe_Total_CNO[wan2];
		for (i=0; i<TNO1; i++){
		  for (j=0; j<TNO2; j++){
		    dum1 = ResidualDM[SCFi][spin][Mc_AN][h_AN][i][j];
		    dum2 = ResidualDM[SCFj][spin][Mc_AN][h_AN][i][j];
		    My_A += dum1*dum2;
		  }
		}
	      }
	    }
	  }

          /* MPI My_A */
          MPI_Allreduce(&My_A, &openmx_solver_real_matrix_row(&A,SCFi)[SCFj], 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

          openmx_solver_real_matrix_row(&A,SCFj)[SCFi] = openmx_solver_real_matrix_row(&A,SCFi)[SCFj];
	}
      }

      } /* else (legacy Gram) */

      state->history->norm[0] = openmx_solver_real_matrix_row(&A,0)[0];
      if (!gr_pulay_weights(NumMix+1,history_slots,openmx_solver_real_matrix_row(&A,0),pivots,alden)) {
        /* Slot zero contains the current input and its residual. Do not
           even multiply a discarded (possibly non-finite) slot by zero. */
        NumMix=0;
        alden[0]=1.0;
      }

      /****************************************************
                Calculate optimized residual DM
      ****************************************************/

      if (MixGR_Fast_Enabled()){

        /* fused optimized-residual + mixing sweep (slot 0 of the mixing
           reads PDM as in the legacy code) */

        int nth = omp_get_max_threads();
        double *norm_part = OpenMX_Solver_OverwriteReal(scratch,"GR_Pulay_DM-norm_part",(size_t)nth);
      memset(norm_part,0,((size_t)nth)*sizeof(double));

        if (norm_part==NULL){
          printf("GR_Pulay_DM: failed to allocate the norm buffer.\n");
          MPI_Abort(mpi_comm_level1,1);
        }

        if (1.0e-2<=state->history->norm[0])
          coef_OptRDM = 0.2;
        else if (1.0e-4<=state->history->norm[0] && state->history->norm[0]<1.0e-2)
          coef_OptRDM = 0.3;
        else if (1.0e-6<=state->history->norm[0] && state->history->norm[0]<1.0e-4)
          coef_OptRDM = 0.4;
        else if (1.0e-8<=state->history->norm[0] && state->history->norm[0]<1.0e-6)
          coef_OptRDM = 0.5;
        else
          coef_OptRDM = 1.0;

        for (spin=0; spin<=SpinP_switch; spin++){

#pragma omp parallel private(Mc_AN,Gc_AN,wan1,TNO1,h_AN,Gh_AN,wan2,TNO2,i,j)
          {
            int tid = omp_get_thread_num();
            double my_norm = 0.0;
            const double *rrows[history_slots];
            const double *drows[history_slots];

#pragma omp for schedule(static)
            for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
              Gc_AN = M2G[Mc_AN];
              wan1 = WhatSpecies[Gc_AN];
              TNO1 = Spe_Total_CNO[wan1];
              for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
                Gh_AN = natn[Gc_AN][h_AN];
                wan2 = WhatSpecies[Gh_AN];
                TNO2 = Spe_Total_CNO[wan2];

                for (i=0; i<TNO1; i++){
                  int m;
                  for (m=0; m<=NumMix; m++){
                    rrows[m] = ResidualDM[m][spin][Mc_AN][h_AN][i];
                    drows[m] = (m==0) ? PDM[spin][Mc_AN][h_AN][i]
                                      : DM[m][spin][Mc_AN][h_AN][i];
                  }
                  for (j=0; j<TNO2; j++){
                    double sum_r = 0.0;
                    double sum_d = 0.0;
                    for (m=0; m<=NumMix; m++){
                      sum_r += alden[m]*rrows[m][j];
                      sum_d += alden[m]*drows[m][j];
                    }
                    my_norm += sum_r*sum_r;
                    DM[0][spin][Mc_AN][h_AN][i][j] = sum_d + coef_OptRDM*sum_r;
                  }
                }

              }
            }

            norm_part[tid] += my_norm;
          }
        }

        {
          int t;
          My_OptNorm_RDM = 0.0;
          for (t=0; t<nth; t++) My_OptNorm_RDM += norm_part[t];
        }


        /* MPI My_OptNorm_RDM */
        MPI_Allreduce(&My_OptNorm_RDM, &OptNorm_RDM, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
      }

      else{

      My_OptNorm_RDM = 0.0;

      for (spin=0; spin<=SpinP_switch; spin++){
        for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
          Gc_AN = M2G[Mc_AN];
	  wan1 = WhatSpecies[Gc_AN];
	  TNO1 = Spe_Total_CNO[wan1];
	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];
	    TNO2 = Spe_Total_CNO[wan2];
	    for (i=0; i<TNO1; i++){
	      for (j=0; j<TNO2; j++){

		/* Pulay mixing */

		sum = 0.0;
		for (pSCF_iter=0; pSCF_iter<=NumMix; pSCF_iter++){
		  sum += alden[pSCF_iter]*ResidualDM[pSCF_iter][spin][Mc_AN][h_AN][i][j];
		}

                openmx_electronic_row(&OptRDM,spin,Mc_AN,h_AN,i)[j] = sum;
		My_OptNorm_RDM += sum*sum;
	      }
	    }
	  }
	}
      }

      /* MPI My_OptNorm_RDM */
      MPI_Allreduce(&My_OptNorm_RDM, &OptNorm_RDM, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

      if (1.0e-2<=state->history->norm[0])
	coef_OptRDM = 0.2;
      else if (1.0e-4<=state->history->norm[0] && state->history->norm[0]<1.0e-2)
	coef_OptRDM = 0.3;
      else if (1.0e-6<=state->history->norm[0] && state->history->norm[0]<1.0e-4)
	coef_OptRDM = 0.4;
      else if (1.0e-8<=state->history->norm[0] && state->history->norm[0]<1.0e-6)
	coef_OptRDM = 0.5;
      else
	coef_OptRDM = 1.0;

      /****************************************************
                          Mixing of DM 
      ****************************************************/

      for (spin=0; spin<=SpinP_switch; spin++){
        for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
          Gc_AN = M2G[Mc_AN];
	  wan1 = WhatSpecies[Gc_AN];
	  TNO1 = Spe_Total_CNO[wan1];
	  for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	    Gh_AN = natn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];
	    TNO2 = Spe_Total_CNO[wan2];
	    for (i=0; i<TNO1; i++){
	      for (j=0; j<TNO2; j++){

                /* Pulay mixing */

		sum = 0.0;
		for (pSCF_iter=0; pSCF_iter<=NumMix; pSCF_iter++){

                  if (pSCF_iter==0){
		    sum += alden[pSCF_iter]*PDM[spin][Mc_AN][h_AN][i][j];
                  }
                  else{
		    sum += alden[pSCF_iter]*DM[pSCF_iter][spin][Mc_AN][h_AN][i][j];
                  }
		}

                /* Correction by optimized RDM */

                DM[0][spin][Mc_AN][h_AN][i][j] =
                  sum + coef_OptRDM*openmx_electronic_row(&OptRDM,spin,Mc_AN,h_AN,i)[j];
	      }
	    }
	  }
	}
      }

      } /* else (legacy Opt+Mix) */

      /****************************************************
                           Shift of DM
      ****************************************************/

      for (pSCF_iter=NumSlide; 0<pSCF_iter; pSCF_iter--){
	for (spin=0; spin<=SpinP_switch; spin++){

          for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
            Gc_AN = M2G[Mc_AN];
	    wan1 = WhatSpecies[Gc_AN]; 
	    TNO1 = Spe_Total_CNO[wan1];
	    for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	      Gh_AN = natn[Gc_AN][h_AN];
	      wan2 = WhatSpecies[Gh_AN];          
	      TNO2 = Spe_Total_CNO[wan2]; 
	      for (i=0; i<TNO1; i++){
		for (j=0; j<TNO2; j++){
		  DM[pSCF_iter][spin][Mc_AN][h_AN][i][j]
		    =
 	          DM[pSCF_iter-1][spin][Mc_AN][h_AN][i][j];
		}
	      }
	    }
	  }
	}
      }

      /****************************************************
                           Shift of RDM
      ****************************************************/

      if (MixGR_Fast_Enabled()){

        /* pointer rotation of the slots 1..history_slots-1; slots 0 and 1
           are always rewritten before their next read */

        MixGR_RotateSlots1(ResidualDM, history_slots);
      }
      else
      for (pSCF_iter=NumSlide; 1<pSCF_iter; pSCF_iter--){
	for (spin=0; spin<=SpinP_switch; spin++){
          for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
            Gc_AN = M2G[Mc_AN];
	    wan1 = WhatSpecies[Gc_AN]; 
	    TNO1 = Spe_Total_CNO[wan1];
	    for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){
	      Gh_AN = natn[Gc_AN][h_AN];
	      wan2 = WhatSpecies[Gh_AN];          
	      TNO2 = Spe_Total_CNO[wan2]; 
	      for (i=0; i<TNO1; i++){
		for (j=0; j<TNO2; j++){
		  ResidualDM[pSCF_iter][spin][Mc_AN][h_AN][i][j]
		    =
                  ResidualDM[pSCF_iter-1][spin][Mc_AN][h_AN][i][j];
		}
	      }
	    }
	  }
	}
      }

    }
  }

  /* Invocation exit releases scratch without reading atom topology. */
  FNAN[0] = 0;
}



void GR_Pulay_DM(OpenMXMixingDMState *state, int SCF_iter, double ******ResidualDM, const OpenMXElectronicViews *electronic)
{
  MixDM_WithScratch(GR_Pulay_DM_Compute,state,SCF_iter,ResidualDM,NULL,electronic);
}
