#include <stdio.h>
#include "openmx_failure.h"
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "openmx_common.h"
#include "mpi.h"



double Mixing_DM(OpenMXMixingHistory *history, const OpenMXBandEnergies *energies, OpenMXMixingDMState *dm_state, OpenMXMixingRhokState *state, int MD_iter,
                 int SCF_iter,
                 int SCF_iter0,
                 int SucceedReadingDMfile,
                 OpenMXDFTGrid *grid, const OpenMXElectronicViews *electronic)
{
  const OpenMXMixingSettings *mix=&history->settings;
  double ******DM=electronic->DM;
  double ******ResidualDM=electronic->ResidualDM;
  double ******iDM=electronic->iDM;
  double ******iResidualDM=electronic->iResidualDM;

  int pSCF_iter,NumMix,NumSlide;
  int spin,ct_AN,wan1,TNO1,h_AN,Gh_AN,wan2;
  int TNO2,i,j,ian,jan,m,n;
  int spinmax,k1,k2,k3;
  int Mc_AN,Gc_AN;
  double time0;
  double TStime,TEtime;
  int numprocs,myid,ID;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  MPI_Barrier(mpi_comm_level1);
  dtime(&TStime);

  /* In case of rmm-diish or rmm-diisv, then return. */
  if ( Cnt_switch!=1 && (mix->method==OPENMX_SCF_MIX_DIIS_H || mix->method==OPENMX_SCF_MIX_DIIS_V) ) return 0.0;

  /* In case of (rmm-diis || rmm-adiis) && SCF_iter<(Pulay_SCF/2)), then return. */
  if ( Cnt_switch!=1 && SucceedReadingDMfile!=1 
       && openmx_scf_starts_with_hamiltonian(mix->method) && SCF_iter<=(mix->pulay_start/2) && Solver!=4){

    return 0.0; 
  }

  /*******************************************************
                     Simple Mixing
  *******************************************************/

  if (mix->method==OPENMX_SCF_MIX_SIMPLE){

    if (MD_iter==1 && SCF_iter==1){

      Simple_Mixing_DM(history, energies,0,1.0,DM[0],DM[1],DM[2],
		       iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);
    }
    else{

      Simple_Mixing_DM(history, energies,1,history->weight,DM[0],DM[1],DM[2],
		       iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);
    }
  }

  /*******************************************************
    Pulay's method

    Residual Minimazation Method (RMM) using
    Direct Inversion in the Iterative Subspace (DIIS)
  *******************************************************/

  else if (mix->method==OPENMX_SCF_MIX_DIIS){

    if (SCF_iter==1){
      DIIS_Mixing_DM(dm_state, 1,ResidualDM,iResidualDM, electronic);
    }
    else if (SCF_iter<=(mix->pulay_start-1)){

      Simple_Mixing_DM(history, energies,1,history->weight,DM[0],DM[1],DM[2],
		       iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);
    }
    else if (SCF_iter==mix->pulay_start)
      DIIS_Mixing_DM(dm_state, 2,ResidualDM,iResidualDM, electronic);
    else 
      DIIS_Mixing_DM(dm_state, SCF_iter-(mix->pulay_start-2),ResidualDM,iResidualDM, electronic);
  }

  /*********************************************************
     Guaranteed-Reduction Pulay's method (GR-Pulay method)
  *********************************************************/

  else if (mix->method==OPENMX_SCF_MIX_GR_PULAY){
    if (SCF_iter==1){
      GR_Pulay_DM(dm_state, 1,ResidualDM, electronic);
    }
    else if (SCF_iter<=(mix->pulay_start-1))
      Simple_Mixing_DM(history, energies,1,history->weight,DM[0],DM[1],DM[2],
		       iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);
    else if (SCF_iter==mix->pulay_start)
      GR_Pulay_DM(dm_state, 2,ResidualDM, electronic);
    else 
      GR_Pulay_DM(dm_state, SCF_iter-(mix->pulay_start-2),ResidualDM, electronic);
  }
  
  /*********************************************************
               Kerker simple mixing in k-space
  *********************************************************/

  else if (mix->method==OPENMX_SCF_MIX_KERKER){

    if (MD_iter==1 && SCF_iter0==1 && SucceedReadingDMfile==0){
      Kerker_Mixing_Rhok(state, 0, history->weight,grid);
    }

    else if (MD_iter==1 && SCF_iter==1){
      Kerker_Mixing_Rhok(state, 0, history->weight,grid);
    }

    else if ( (SCF_iter%30)==1) {
      Kerker_Mixing_Rhok(state, 1,mix->maximum_weight,grid);
    }

    else{
      Kerker_Mixing_Rhok(state, 1,history->weight,grid);
    }
  }

  /*********************************************************
   RMM-DIIS mixing with Kerker's weighting factor in k-space
  *********************************************************/

  else if (mix->method==OPENMX_SCF_MIX_DIIS_K){
 
    if (MD_iter==1 && SCF_iter==1){
      Kerker_Mixing_Rhok(state, 0,history->weight,grid);
    }

    else if (SCF_iter<mix->pulay_start){
      Kerker_Mixing_Rhok(state, 1,history->weight,grid);
    }

    else{

      if (6<SCF_iter){
	DIIS_Mixing_Rhok(state, SCF_iter-(mix->pulay_start-3),
			 history->weight,grid);
      }
      else{
	DIIS_Mixing_Rhok(state, SCF_iter,
			 history->weight,grid);
      }  

    }
  }

  /*******************************************************
    ADIIS method:
    Augmented Roothaan-Hall (ARH) energy function 
    +
    Direct Inversion in the Iterative Subspace (DIIS)
  *******************************************************/

  else if (mix->method==OPENMX_SCF_MIX_ADIIS){

    if (SCF_iter<=(mix->pulay_start-1)){
      Simple_Mixing_DM(history, energies,1,history->weight,DM[0],DM[1],DM[2],
		       iDM[0],iDM[1],iDM[2],ResidualDM[2],iResidualDM[2]);

    }
    else 
      ADIIS_Mixing_DM(dm_state, SCF_iter-mix->pulay_start+2,ResidualDM,iResidualDM, electronic);
  }

  /*******************************************************
                       not supported 
  *******************************************************/

  else {
    printf("scf.Mixing.Type=%i is not supported.\n",mix->method);
    openmx_fatal_exit();
  }

  /* if SCF_iter0==1, then NormRD[0]=1 */

  if (SCF_iter0==1) history->norm[0] = 1.0;

  MPI_Barrier(mpi_comm_level1);
  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
} 



