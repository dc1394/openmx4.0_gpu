/**********************************************************************
  Kerker_Mixing_Rhok.c:

     Kerker_Mixing_Rhok.c is a subroutine to achieve self-consistent
     field using the Kerker mixing in k-space. 

  Log of Kerker_Mixing_Rhok.c

     30/Dec/2004  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "openmx_common.h"
#include "openmx_mixing_policy.h"
#include "openmx_env.h"
#include "openmx_mixing_rhok_workspace.h"
#include "tran_prototypes.h"
#include "tran_variables.h"
#include "mpi.h"
#include <omp.h>


#define  maxima_step  1000000.0

/* Fast history shifts (active under scf.eigen.lib gpusolver, disabled with
   OPENMX_MIX_FAST=0): under RMM-DIISK/RMM-DIISV the Rhok history is
   History+2 slots deep and Kerker mixing runs for every
   iteration below scf.Mixing.StartPulay, so the O(List38*Ngrid) content
   shifts matter.  Replace them by a slot-index rotation (plus one slot
   copy: the legacy shift leaves slot 0 in place and the tail reads it)
   and one memmove per spin — both bitwise-identical to the legacy loops. */

static int MixKK_Fast_Enabled(void)
{
  if (scf_eigen_lib_flag != GPUSOLVER) return 0;
  return openmx_env_flag_at(OPENMX_ENV_MIX_FAST, 1);
}

static void Kerker_Mixing_Rhok_Normal(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int Change_switch, double Mix_wgt, OpenMXDFTGrid *grid);
static void Kerker_Mixing_Rhok_NEGF(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int Change_switch, double Mix_wgt, OpenMXDFTGrid *grid);

void Kerker_Mixing_Rhok(MixingRhokState *state, int Change_switch, double Mix_wgt, OpenMXDFTGrid *grid)
{
  MixRhok_NumericalOperation operation=(Solver!=4 || TRAN_Poisson_flag==2)
      ? Kerker_Mixing_Rhok_Normal : Kerker_Mixing_Rhok_NEGF;
  MixRhok_WithScratch(operation,state,Change_switch,Mix_wgt,grid);
}

void Kerker_Mixing_Rhok_Normal(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int Change_switch, double Mix_wgt, OpenMXDFTGrid *grid)
{
  const OpenMXMixingSettings *mix=&state->history->settings;
  const OpenMXReciprocalPlane *re=&grid->density.real, *im=&grid->density.imag;
  double *ReVk=grid->potential_real, *ImVk=grid->potential_imag;
  const double *ReRhoAtomk=grid->atomic_real, *ImRhoAtomk=grid->atomic_imag;
  int ian,jan,Mc_AN,Gc_AN,spin,spinmax;
  int h_AN,Gh_AN,m,n,i,j,k,k1,k2,k3;
  int MN;
  int GN,GNs,N2D,BN_AB,N3[4];
  double Mix_wgt2,Norm,My_Norm,tmp0,tmp1;
  double Min_Weight,Max_Weight,wgt0,wgt1;
  double Gx,Gy,Gz,G2,size_Kerker_weight;
  double sk1,sk2,sk3,G12,G22,G32;
  double G0,G02,G02p,weight;
  int numprocs,myid,ID;
  double *Kerker_weight;
  /* for OpenMP */
  int OMPID,Nthrds,Nprocs,Nloop,Nthrds0;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* allocate arrays */

  size_Kerker_weight = My_NumGridB_CB;
  Kerker_weight = OpenMX_Solver_OverwriteReal(scratch,"rhok-Kerker_Mixing_Rhok_Normal-weight",My_NumGridB_CB);

  if (state->kerker_first_normal)
  openmx_memory_record(state->memory_log, "Kerker_Mixing_Rhok: Kerker_weight",sizeof(double)*size_Kerker_weight);
  state->kerker_first_normal=0;

  /* find an optimum G0 */

  G12 = rtv[1][1]*rtv[1][1] + rtv[1][2]*rtv[1][2] + rtv[1][3]*rtv[1][3]; 
  G22 = rtv[2][1]*rtv[2][1] + rtv[2][2]*rtv[2][2] + rtv[2][3]*rtv[2][3]; 
  G32 = rtv[3][1]*rtv[3][1] + rtv[3][2]*rtv[3][2] + rtv[3][3]*rtv[3][3]; 

  if (G12<G22) G0 = G12;
  else         G0 = G22;
  if (G32<G0)  G0 = G32;

  if (Change_switch==0) G0 = 0.0;
  else                  G0 = sqrt(G0);

  G02 = mix->kerker_factor*mix->kerker_factor*G0*G0;
  G02p = (0.2*mix->kerker_factor*G0)*(0.2*mix->kerker_factor*G0);

  spinmax = (int)re->spins;

  /***********************************
            set Kerker_weight 
  ************************************/

  N2D = Ngrid3*Ngrid2;
  GNs = ((myid*N2D+numprocs-1)/numprocs)*Ngrid1;

  for (k=0; k<My_NumGridB_CB; k++){

    /* get k3, k2, and k1 */

    GN = k + GNs;     
    k3 = GN/(Ngrid2*Ngrid1);    
    k2 = (GN - k3*Ngrid2*Ngrid1)/Ngrid1;
    k1 = GN - k3*Ngrid2*Ngrid1 - k2*Ngrid1; 

    if (k1<Ngrid1/2)  sk1 = (double)k1;
    else              sk1 = (double)(k1 - Ngrid1);

    if (k2<Ngrid2/2)  sk2 = (double)k2;
    else              sk2 = (double)(k2 - Ngrid2);

    if (k3<Ngrid3/2)  sk3 = (double)k3;
    else              sk3 = (double)(k3 - Ngrid3);

    Gx = sk1*rtv[1][1] + sk2*rtv[2][1] + sk3*rtv[3][1];
    Gy = sk1*rtv[1][2] + sk2*rtv[2][2] + sk3*rtv[3][2]; 
    Gz = sk1*rtv[1][3] + sk2*rtv[2][3] + sk3*rtv[3][3];
    G2 = Gx*Gx + Gy*Gy + Gz*Gz;

    if (k1==0 && k2==0 && k3==0)  weight = 1.0;
    else                          weight = (G2 + G02)/(G2+G02p);

    Kerker_weight[k] = sqrt(weight);

  } /* k */

  /* start... */

  Min_Weight = mix->minimum_weight;
  Max_Weight = OpenMX_Mixing_PrepareLimit(state->history, mix->maximum_weight);

  /****************************************************
       norm of residual charge density in k-space
  ****************************************************/

  MPI_Barrier(mpi_comm_level1);

  My_Norm = 0.0;
  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++){

      weight = Kerker_weight[k];
      tmp0 = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*weight;
      tmp1 = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*weight;
      openmx_mix_residual(re,1,spin)[k] = tmp0;
      openmx_mix_residual(im,1,spin)[k] = tmp1;
      My_Norm += tmp0*tmp0 + tmp1*tmp1;

    } /* k */
  } 

  /****************************************************
    MPI: 

    My_Norm
  ****************************************************/

  MPI_Allreduce(&My_Norm, &Norm, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

  /* normalization by the number of grids */
  Norm = Norm/(double)(Ngrid1*Ngrid2*Ngrid3);

  /****************************************************
    find an optimum mixing weight
  ****************************************************/

  OpenMX_Mixing_Shift(state->history);
  state->history->norm[0] = Norm;
  state->history->energy[0] = state->energies->band;

  if (Change_switch==1){

    OpenMX_Mixing_Adapt(state->history, OPENMX_MIXING_DENSITY_RATIO, Min_Weight, Max_Weight);

    Mix_wgt = state->history->weight;
  }

  /****************************************************
                        Mixing
  ****************************************************/

  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++){

      weight = 1.0/Kerker_weight[k];

      if (Change_switch==0){
	wgt0 = 0.0;
	wgt1 = 1.0;
      }
      else{
	wgt0  = Mix_wgt*weight;
	wgt1 =  1.0 - wgt0;
      }

      openmx_mix_row(re,0,spin)[k] = wgt0*openmx_mix_row(re,0,spin)[k] + wgt1*openmx_mix_row(re,1,spin)[k];
      openmx_mix_row(im,0,spin)[k] = wgt0*openmx_mix_row(im,0,spin)[k] + wgt1*openmx_mix_row(im,1,spin)[k];

      /* correction to largely changing components */

      tmp0 = openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k];
      tmp1 = openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k];

      if ( maxima_step<(fabs(tmp0)+fabs(tmp1)) ){
	openmx_mix_row(re,0,spin)[k] = sgn(tmp0)*maxima_step + openmx_mix_row(re,1,spin)[k];
	openmx_mix_row(im,0,spin)[k] = sgn(tmp1)*maxima_step + openmx_mix_row(im,1,spin)[k];
      }

    } /* k */
  } /* spin */

  openmx_core_shift_reciprocal_history(&grid->density,MixKK_Fast_Enabled());

  /************************************************************
    find the charge density for the partition B in real space 
  ************************************************************/

  tmp0 = 1.0/(double)(Ngrid1*Ngrid2*Ngrid3);

  for (spin=0; spin<spinmax; spin++){

    for (k=0; k<My_NumGridB_CB; k++){
      ReVk[k] = openmx_mix_row(re,0,spin)[k];
      ImVk[k] = openmx_mix_row(im,0,spin)[k];
    }

    if (spin==0 || spin==1){

      Get_Value_inReal(0,Density_Grid_B[spin],Density_Grid_B[spin],ReVk,ImVk);

      for (BN_AB=0; BN_AB<My_NumGridB_AB; BN_AB++){
	Density_Grid_B[spin][BN_AB] = Density_Grid_B[spin][BN_AB]*tmp0;
      }
    }

    else if (spin==2){

      Get_Value_inReal(1,Density_Grid_B[2],Density_Grid_B[3],ReVk,ImVk);

      for (BN_AB=0; BN_AB<My_NumGridB_AB; BN_AB++){
	Density_Grid_B[2][BN_AB] = Density_Grid_B[2][BN_AB]*tmp0;
	Density_Grid_B[3][BN_AB] = Density_Grid_B[3][BN_AB]*tmp0;
      }
    }
  }

  /******************************************************
             MPI: from the partitions B to D
  ******************************************************/

  Density_Grid_Copy_B2D(state->memory_log, Density_Grid_B);

  /****************************************************
      set ReVk and ImVk which are used in Poisson.c
  ****************************************************/

  if (spinmax==1){
    for (k=0; k<My_NumGridB_CB; k++){
      ReVk[k] = 2.0*openmx_mix_row(re,0,0)[k] - ReRhoAtomk[k];
      ImVk[k] = 2.0*openmx_mix_row(im,0,0)[k] - ImRhoAtomk[k];
    }
  }
  
  else {
    for (k=0; k<My_NumGridB_CB; k++){
      ReVk[k] = openmx_mix_row(re,0,0)[k] + openmx_mix_row(re,0,1)[k] - ReRhoAtomk[k];
      ImVk[k] = openmx_mix_row(im,0,0)[k] + openmx_mix_row(im,0,1)[k] - ImRhoAtomk[k];
    }
  }

  /* freeing of arrays */


}



void Kerker_Mixing_Rhok_NEGF(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int Change_switch, double Mix_wgt, OpenMXDFTGrid *grid)
{
  const OpenMXMixingSettings *mix=&state->history->settings;
  const OpenMXReciprocalPlane *re=&grid->density.real, *im=&grid->density.imag;
  double *ReVk=grid->potential_real, *ImVk=grid->potential_imag;
  int ian,jan,Mc_AN,Gc_AN,spin,spinmax;
  int h_AN,Gh_AN,m,n,n1,i,j,k,k1,k2,k3;
  int MN;
  int BN_AB,N2D,GN,GNs,N3[4];
  double Mix_wgt2,Norm,My_Norm,tmp0,tmp1;
  double Min_Weight,Max_Weight,wgt0,wgt1;
  double Gx,Gy,Gz,G2,size_Kerker_weight;
  double sk1,sk2,sk3,G12,G22,G32;
  double G0,G02,G02p,weight;
  double Q,sumL,sumR;
  int numprocs,myid,ID;
  double *Kerker_weight;
  /* for OpenMP */
  int OMPID,Nthrds,Nprocs,Nloop,Nthrds0;
  double *My_Norm_threads;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* allocate arrays */

  size_Kerker_weight = My_NumGridB_CB;
  Kerker_weight = OpenMX_Solver_OverwriteReal(scratch,"rhok-Kerker_Mixing_Rhok_NEGF-weight",My_NumGridB_CB);
  
  /* find an optimum G0 */

  G22 = rtv[2][1]*rtv[2][1] + rtv[2][2]*rtv[2][2] + rtv[2][3]*rtv[2][3]; 
  G32 = rtv[3][1]*rtv[3][1] + rtv[3][2]*rtv[3][2] + rtv[3][3]*rtv[3][3]; 

  if (G22<G32) G0 = G22;
  else         G0 = G32;

  if (Change_switch==0) G0 = 0.0;
  else                  G0 = sqrt(G0);

  G02 = mix->kerker_factor*mix->kerker_factor*G0*G0;
  G02p = (0.1*mix->kerker_factor*G0)*(0.1*mix->kerker_factor*G0);

  spinmax = (int)re->spins;

  /***********************************
            set Kerker_weight 
  ************************************/

  N2D = Ngrid3*Ngrid2;
  GNs = ((myid*N2D+numprocs-1)/numprocs)*Ngrid1;

  if (state->kerker_first_negf)
  openmx_memory_record(state->memory_log, "Kerker_Mixing_Rhok: Kerker_weight",sizeof(double)*size_Kerker_weight);
  state->kerker_first_negf=0;

  for (k=0; k<My_NumGridB_CB; k+=Ngrid1){

    /* get k3, k2, and k1 */

    GN = k + GNs;     
    k3 = GN/(Ngrid2*Ngrid1);    
    k2 = (GN - k3*Ngrid2*Ngrid1)/Ngrid1;
 
    if (k2<Ngrid2/2)  sk2 = (double)k2;
    else              sk2 = (double)(k2 - Ngrid2);

    if (k3<Ngrid3/2)  sk3 = (double)k3;
    else              sk3 = (double)(k3 - Ngrid3);

    Gx = sk2*rtv[2][1] + sk3*rtv[3][1];
    Gy = sk2*rtv[2][2] + sk3*rtv[3][2]; 
    Gz = sk2*rtv[2][3] + sk3*rtv[3][3];
    G2 = Gx*Gx + Gy*Gy + Gz*Gz;

    for (k1=0; k1<Ngrid1; k1++){

      if (Change_switch==0){
	weight = (G2 + G02 + 0.1)/(G2 + 0.01);
      }
      else{

	if (k2==0 && k3==0){

	  sumL = 0.0;
	  sumR = 0.0; 

	  if (spinmax==1){

	    for (n1=0; n1<k1; n1++){
	      sumL += 2.0*openmx_mix_row(re,0,0)[k+n1];
	    }

	    for (n1=k1+1; n1<Ngrid1; n1++){
	      sumR += 2.0*openmx_mix_row(re,0,0)[k+n1];
	    }
	  }
        
	  else if (spinmax==2 || spinmax==3){

	    for (n1=0; n1<k1; n1++){
	      sumL += openmx_mix_row(re,0,0)[k+n1] + openmx_mix_row(re,0,1)[k+n1];
	    }

	    for (n1=k1+1; n1<Ngrid1; n1++){
	      sumR += openmx_mix_row(re,0,0)[k+n1] + openmx_mix_row(re,0,1)[k+n1];
	    }
	  }

	  Q = 4.0*fabs(sumL - sumR)*GridVol + 1.0;
	}    
	else {
	  Q = 1.0;
	}

	weight = (G2 + G02)/(G2 + G02p)*Q;
      }

      Kerker_weight[k+k1] = sqrt(weight);

    } /* k1 */
  } /* k */

  /* start... */

  Min_Weight = mix->minimum_weight;
  Max_Weight = OpenMX_Mixing_PrepareLimit(state->history, mix->maximum_weight);

  /****************************************************
       norm of residual charge density in k-space
  ****************************************************/

  My_Norm = 0.0;
  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++){

      weight = Kerker_weight[k];
      tmp0 = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*weight;
      tmp1 = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*weight;
      openmx_mix_residual(re,1,spin)[k] = tmp0;
      openmx_mix_residual(im,1,spin)[k] = tmp1;
      My_Norm += tmp0*tmp0 + tmp1*tmp1;

    } /* k */
  }/* spin */

  /****************************************************
    MPI: 

    My_Norm
  ****************************************************/

  MPI_Allreduce(&My_Norm, &Norm, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

  /****************************************************
    find an optimum mixing weight
  ****************************************************/

  OpenMX_Mixing_Shift(state->history);
  state->history->norm[0] = Norm;
  state->history->energy[0] = state->energies->band;

  if (Change_switch==1){

    OpenMX_Mixing_Adapt(state->history, OPENMX_MIXING_DENSITY_RATIO, Min_Weight, Max_Weight);

    Mix_wgt = state->history->weight;
  }

  /****************************************************
                        Mixing
  ****************************************************/

  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++){

      weight = 1.0/Kerker_weight[k];
      wgt0  = Mix_wgt*weight;
      wgt1 =  1.0 - wgt0;

      /***********************************
       [0]: output at n -> input at n+1
       [1]: input  at n
      ***********************************/

      openmx_mix_row(re,0,spin)[k] = wgt0*openmx_mix_row(re,0,spin)[k] + wgt1*openmx_mix_row(re,1,spin)[k];
      openmx_mix_row(im,0,spin)[k] = wgt0*openmx_mix_row(im,0,spin)[k] + wgt1*openmx_mix_row(im,1,spin)[k];

      /* correction to large changing components */

      tmp0 = openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k];
      tmp1 = openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k];

      if ( maxima_step<(fabs(tmp0)+fabs(tmp1)) ){
	openmx_mix_row(re,0,spin)[k] = sgn(tmp0)*maxima_step + openmx_mix_row(re,1,spin)[k];
	openmx_mix_row(im,0,spin)[k] = sgn(tmp1)*maxima_step + openmx_mix_row(im,1,spin)[k];
      }

    } /* k */
  } /* spin */

  openmx_core_shift_reciprocal_history(&grid->density,0);

  /****************************************************
        find the charge density in real space 
  ****************************************************/

  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++){
      ReVk[k] = openmx_mix_row(re,0,spin)[k];
      ImVk[k] = openmx_mix_row(im,0,spin)[k];
    }

    /* revised by Y. Xiao for Noncollinear NEGF calculations */
    if (spin==0 || spin==1) {
      Get_Value_inReal2D(0, Density_Grid_B[spin], NULL, ReVk, ImVk);
    } else {
      Get_Value_inReal2D(1, Density_Grid_B[2], Density_Grid_B[3], ReVk, ImVk);
    }
    /* until here by Y. Xiao for Noncollinear NEGF calculations */

    /*  Get_Value_inReal2D(0, Density_Grid_B[spin], NULL, ReVk, ImVk); */
  }

  /******************************************************
             MPI: from the partitions B to D
  ******************************************************/

  Density_Grid_Copy_B2D(state->memory_log, Density_Grid_B);

  /* freeing of arrays */

}
