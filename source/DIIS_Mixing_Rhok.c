/**********************************************************************
  DIIS_Mixing_Rhok.c:

     DIIS_Mixing_Rhok.c is a subroutine to achieve self-consistent field
     using the direct inversion in the iterative subspace in k-space.

  Log of DIIS_Mixing_Rhok.c:

     3/Jan/2005  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_mixing_policy.h"
#include "openmx_env.h"
#include "openmx_mixing_rhok_workspace.h"
#include "tran_prototypes.h"
#include "tran_variables.h"
#include "lapack_prototypes.h"
#include "openmx_mixing_lapack.h"
#include "openmx_mixing_gram.h"
#include "openmx_adaptive_mixing.h"
#ifdef OPENMX_TEST_SCF_OPERATOR
#include "scf_matched_pulay.h"
#endif
#include <omp.h>


#define  measure_time   0
#define  maxima_step  10000000.0

#ifdef MIN
#undef MIN
#endif
#define MIN(a,b) ((a)<(b))?  (a):(b)


static void Inverse(OpenMXSolverInvocation *scratch, int n, const OpenMXSolverRealTensor *a, const OpenMXSolverRealTensor *ia);
static void Complex_Inverse(OpenMXSolverInvocation *scratch, int n, const OpenMXSolverRealTensor *a, const OpenMXSolverRealTensor *ia, const OpenMXSolverRealTensor *b, const OpenMXSolverRealTensor *ib);

/*******************************************************************************
  Fast path of the k-space DIIS (active under scf.eigen.lib gpusolver,
  disabled with OPENMX_MIX_FAST=0):

  - The stored residual columns are pre-weighted and only slide between
    iterations, so the Gram matrix entries of the older pairs stay valid.
    On a continuity iteration only the new row (fresh residual against all
    live columns) is computed with dgemv and reduced with one short
    MPI_Allreduce; the rest of A comes from the host cache of the previous
    (already Allreduced, hence rank-uniform) matrix.  Any break in the
    SCF-iteration continuity falls back to the legacy dgemm+harvest.
  - The O(history_slots*Ngrid) shifts become an index rotation of the
    top-level Rhok slots (plus one slot copy: the legacy shift leaves
    slot 0 in place and the tail reads it) and a single memmove per spin
    for the flat residual matrix.  Both are bitwise-identical to the
    legacy shifts.
*******************************************************************************/

static int Mix_Fast_Enabled(void)
{
  if (scf_eigen_lib_flag != GPUSOLVER) return 0;
  return openmx_env_flag_at(OPENMX_ENV_MIX_FAST, 1);
}

static void DIIS_Mixing_Rhok_Normal(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int SCF_iter, double Mix_wgt, OpenMXDFTGrid *grid);
static void DIIS_Mixing_Rhok_NEGF(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int SCF_iter, double Mix_wgt, OpenMXDFTGrid *grid);

void DIIS_Mixing_Rhok(MixingRhokState *state, int SCF_iter, double Mix_wgt, OpenMXDFTGrid *grid)
{
  MixRhok_NumericalOperation operation=(Solver!=4 || TRAN_Poisson_flag==2)
      ? DIIS_Mixing_Rhok_Normal : DIIS_Mixing_Rhok_NEGF;
  MixRhok_WithScratch(operation,state,SCF_iter,Mix_wgt,grid);
}

void DIIS_Mixing_Rhok_Normal(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int SCF_iter, double Mix_wgt, OpenMXDFTGrid *grid)
{
  const int history_slots=state->history->reciprocal_slots;
  const OpenMXMixingSettings *mix=&state->history->settings;
  const OpenMXReciprocalPlane *re=&grid->density.real, *im=&grid->density.imag;
  double *ReVk=grid->potential_real, *ImVk=grid->potential_imag;
  const double *ReRhoAtomk=grid->atomic_real, *ImRhoAtomk=grid->atomic_imag;
  int spin,Mc_AN,Gc_AN,wan1,TNO1,h_AN,Gh_AN;
  int wan2,TNO2,i,j,k,NumMix,NumSlide;
  int SCFi,SCFj,tno1,tno0,Cwan,Hwan,k1,k2,k3,kk2; 
  int pSCF_iter,size_Re_OptRhok,size_Kerker_weight;
  int spinmax,MN,flag_nan,refiter,po3,po4,refiter2;
  int N2D,GN,GNs,N3[4],BN_AB;
  double time1,time2,time3,time4,time5; 
  double Stime1,Etime1,scale,be;
  double *alden,*alden0,*gradF;
  OpenMXSolverRealTensor A,IA;
  double tmp0,itmp0,tmp1;
  double im1,im2,re1,re2; 
  double OptRNorm,My_OptRNorm,sum0,sum1;
  double dum1,dum2,bunsi,bunbo,sum,coef_OptRho;
  double Gx,Gy,Gz,G2,G12,G22,G32,F,F0;
  double Min_Weight;
  double Max_Weight;
  double G0,G02,G02p,weight,wgt0,wgt1;
  double sk1,sk2,sk3;
  OpenMXSolverRealTensor Re_OptRhok;
  OpenMXSolverRealTensor Im_OptRhok;
  double *Kerker_weight;
  int numprocs,myid;
  char nanchar[300];
  /* for OpenMP */
  int OMPID,Nthrds,Nprocs,Nloop,Nthrds0;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* find an optimum G0 */

  G12 = rtv[1][1]*rtv[1][1] + rtv[1][2]*rtv[1][2] + rtv[1][3]*rtv[1][3]; 
  G22 = rtv[2][1]*rtv[2][1] + rtv[2][2]*rtv[2][2] + rtv[2][3]*rtv[2][3]; 
  G32 = rtv[3][1]*rtv[3][1] + rtv[3][2]*rtv[3][2] + rtv[3][3]*rtv[3][3]; 

  if (G12<G22) G0 = G12;
  else         G0 = G22;
  if (G32<G0)  G0 = G32;

  G0 = sqrt(G0);
  G02 = mix->kerker_factor*mix->kerker_factor*G0*G0;
  G02p = (0.1*mix->kerker_factor*G0)*(0.1*mix->kerker_factor*G0);

  spinmax = (int)re->spins;

  /****************************************************
    allocation of arrays:
  ****************************************************/
  
  alden = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_Normal-alden",history_slots);
  alden0 = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_Normal-alden0",history_slots);
  gradF = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_Normal-gradF",history_slots);
  
  A = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_Normal-A",history_slots,history_slots);
  
  IA = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_Normal-IA",history_slots,history_slots);

  /* Re_OptRhok and Im_OptRhok */

  size_Re_OptRhok = spinmax*My_NumGridB_CB;

  Re_OptRhok = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_Normal-Re_OptRhok",spinmax,My_NumGridB_CB);


  Im_OptRhok = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_Normal-Im_OptRhok",spinmax,My_NumGridB_CB);


  size_Kerker_weight = My_NumGridB_CB;
  Kerker_weight = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_Normal-Kerker_weight",My_NumGridB_CB);
  int predict=state->adaptive->mode && SCF_iter>=3 && mix->pulay_interval>0 &&
              SCF_iter%mix->pulay_interval==0;
  const int select_once=state->adaptive->experiment.screening.rule;
  if (select_once && state->adaptive->screening.decided && !state->adaptive->screening.selected)
    predict=0;
#ifdef OPENMX_TEST_SCF_WIDTH
  if (scf_width_bypass(state->adaptive->step)) predict=0;
#endif
  const int profile=state->adaptive->experiment.profile;
  const double allocation_start=profile ? MPI_Wtime() : 0;
  const int find_min=predict && (state->adaptive->autopath.mode || state->adaptive->experiment.trace ||
      (select_once && !state->adaptive->screening.decided)) &&
      OpenMX_AutoPathNewGrid(state->adaptive,Ngrid1,Ngrid2,Ngrid3,rtv);
  const int need_g2=predict && OpenMX_AutoPathNeedsGrid(&state->adaptive->autopath);
  double *response_g2=need_g2 ? OpenMX_Solver_OverwriteReal(scratch,"adaptive-g2",My_NumGridB_CB) : NULL;
  const double kerker_start=profile ? MPI_Wtime() : 0;
  if (profile) state->adaptive->autopath.seconds[OPENMX_AUTOPATH_ALLOC]+=kerker_start-allocation_start;
  double local_min=INFINITY;

  /***********************************
            set Kerker_weight 
  ************************************/

  if (measure_time==1) dtime(&Stime1);

  N2D = Ngrid3*Ngrid2;
  GNs = ((myid*N2D+numprocs-1)/numprocs)*Ngrid1;

  for (k=0; k<My_NumGridB_CB; k++){

    /* get k3, k2, and k1 */

    GN = k + GNs;     
    k3 = GN/(Ngrid2*Ngrid1);    
    k2 = (GN - k3*Ngrid2*Ngrid1)/Ngrid1;
    k1 = GN - k3*Ngrid2*Ngrid1 - k2*Ngrid1; 

    if (k1<Ngrid1/2) sk1 = (double)k1;
    else             sk1 = (double)(k1 - Ngrid1);

    if (k2<Ngrid2/2) sk2 = (double)k2;
    else             sk2 = (double)(k2 - Ngrid2);

    if (k3<Ngrid3/2) sk3 = (double)k3;
    else             sk3 = (double)(k3 - Ngrid3);

    Gx = sk1*rtv[1][1] + sk2*rtv[2][1] + sk3*rtv[3][1];
    Gy = sk1*rtv[1][2] + sk2*rtv[2][2] + sk3*rtv[3][2]; 
    Gz = sk1*rtv[1][3] + sk2*rtv[2][3] + sk3*rtv[3][3];

    G2 = Gx*Gx + Gy*Gy + Gz*Gz;

    if (k1==0 && k2==0 && k3==0)  weight = 0.5;
    else                          weight = (G2 + G02)/(G2 + G02p);

    if (response_g2) response_g2[k]=G2;
    if (find_min && (k1 || k2 || k3))
      local_min=G2>0 && isfinite(G2) ? fmin(local_min,G2) : -1;
    Kerker_weight[k] = sqrt(weight);

  } /* k */
  if (profile) state->adaptive->autopath.seconds[OPENMX_AUTOPATH_KERKER]+=MPI_Wtime()-kerker_start;
  if (find_min) OpenMX_AutoPathGridMinimum(state->adaptive,local_min,mpi_comm_level1);

  if (measure_time==1){ 
    dtime(&Etime1);
    time1 = Etime1 - Stime1;      
  }

  /****************************************************
     start calc.
  ****************************************************/
 
  if (SCF_iter==1){
    /* memory calc. done, only 1st iteration */
    if (state->diis_first_normal) {
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Re_OptRhok",sizeof(double)*size_Re_OptRhok);
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Im_OptRhok",sizeof(double)*size_Re_OptRhok);
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Kerker_weight",sizeof(double)*size_Kerker_weight);
      state->diis_first_normal=0;
    }

    Kerker_Mixing_Rhok(state, 0,1.00,grid);
  } 

  else if (SCF_iter==2){

    if (measure_time==1) dtime(&Stime1);

    /* construct residual rho */

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){

	openmx_mix_residual(re,2,spin)[k] = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*Kerker_weight[k];
	openmx_mix_residual(im,2,spin)[k] = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*Kerker_weight[k];

      } /* k */
    } /* spin */

    if (measure_time==1){ 
      dtime(&Etime1);
      time2 = Etime1 - Stime1;      
    }

    /* rho1 to rho2 */

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){
	openmx_mix_row(re,2,spin)[k] = openmx_mix_row(re,1,spin)[k];
	openmx_mix_row(im,2,spin)[k] = openmx_mix_row(im,1,spin)[k];
      }
    }

    Kerker_Mixing_Rhok(state, 0,state->history->weight,grid);
  } 

  else {

    /****************************************************
                   construct residual rho1
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){

	openmx_mix_residual(re,1,spin)[k] = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*Kerker_weight[k];
	openmx_mix_residual(im,1,spin)[k] = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*Kerker_weight[k];

      } /* k */
    } /* spin */

    if (measure_time==1){ 
      dtime(&Etime1);
      time3 = Etime1 - Stime1;      
    }

    if ((SCF_iter-1)<mix->history_length){
      NumMix   = SCF_iter - 1;
      NumSlide = NumMix + 1;
    }
    else{
      NumMix   = mix->history_length;
      NumSlide = NumMix;
    }
    /* Row 1 is this solve. Limit the leading square before the Gram
       product and constrained solve, never truncate a solved vector.
       A decrease in active rows invalidates the incremental Gram cache. */
    NumMix=openmx_scf_history_rows(state->adaptive,NumMix);

    /****************************************************
                    alpha from residual rho
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    int fast_gram=Mix_Fast_Enabled();
#ifdef OPENMX_TEST_SCF_WIDTH
    /* Rebuild from the actual rows on both sides of a recorded split. */
    if (scf_width_marked(state->adaptive->step)) fast_gram=0;
#endif
#ifdef OPENMX_TEST_SCF_CHECKPOINT
    /* Invalidate the prefix cache on both the capture and the replays. */
    if (state->adaptive->step==OPENMX_TEST_SCF_CHECKPOINT+1) fast_gram=0;
#endif
    OpenMX_Mixing_Gram(&grid->density,SCF_iter,NumMix,fast_gram,&A,mpi_comm_level1);

    if (measure_time==1){ 
      dtime(&Etime1);
      time4 = Etime1 - Stime1;      
    }

    /* store NormRD */

    OpenMX_Mixing_Shift(state->history);
    state->history->norm[0] = openmx_solver_real_matrix_row(&A,0)[0]/(double)Ngrid1/(double)Ngrid2/(double)Ngrid3/(double)spinmax;
    state->history->energy[0] = state->energies->band;

    /* Trace the same weighted residual as NormRD. With two spins,
       ||u+d||^2 + ||u-d||^2 = 2 (||u||^2 + ||d||^2), so the printed
       components add in quadrature. Never enter this reduction in timing. */
    if (state->adaptive->experiment.trace && spinmax==2 && state->adaptive->step) {
      double part[2]={0,0};
      if (My_NumGridB_CB) {
        const double *ur=openmx_mix_residual(re,1,0), *ui=openmx_mix_residual(im,1,0);
        const double *dr=openmx_mix_residual(re,1,1), *di=openmx_mix_residual(im,1,1);
        for (int j=0;j<My_NumGridB_CB;++j) {
          const double nr=ur[j]+dr[j], ni=ui[j]+di[j], mr=ur[j]-dr[j], mi=ui[j]-di[j];
          part[0]+=nr*nr+ni*ni;
          part[1]+=mr*mr+mi*mi;
        }
      }
      MPI_Allreduce(MPI_IN_PLACE,part,2,MPI_DOUBLE,MPI_SUM,mpi_comm_level1);
      if (myid==Host_ID) {
        const double den=4.0*Ngrid1*Ngrid2*Ngrid3;
        printf("<scf_trace> spin_norm=%d charge=%.17g magnetic=%.17g total=%.17g\n",
               state->adaptive->step,sqrt(part[0]/den),sqrt(part[1]/den),
               sqrt(fabs(state->history->norm[0])));
      }
    }

    /* set matrix elements on lammda */

    for (SCFi=1; SCFi<=NumMix; SCFi++){
       openmx_solver_real_matrix_row(&A,SCFi-1)[NumMix] = -1.0;
       openmx_solver_real_matrix_row(&A,NumMix)[SCFi-1] = -1.0;
    }
    openmx_solver_real_matrix_row(&A,NumMix)[NumMix] = 0.0;

    /* solve the linear equation */

    Inverse(scratch, NumMix,&A,&IA);

    for (SCFi=1; SCFi<=NumMix; SCFi++){
      alden[SCFi] = -openmx_solver_real_matrix_row(&IA,SCFi-1)[NumMix];
    }

    /*************************************
      check "nan", "NaN", "inf" or "Inf"
    *************************************/

    flag_nan = 0;
    for (SCFi=1; SCFi<=NumMix; SCFi++){

      sprintf(nanchar,"%8.4f",alden[SCFi]);
      if (strstr(nanchar,"nan")!=NULL || strstr(nanchar,"NaN")!=NULL 
       || strstr(nanchar,"inf")!=NULL || strstr(nanchar,"Inf")!=NULL){

        flag_nan = 1;
      }
    }

    if (flag_nan==1){
      for (SCFi=1; SCFi<=NumMix; SCFi++){
        alden[SCFi] = 0.0;
      }
      alden[1] = NumMix==1 ? 1.0 : 0.1;
      if (NumMix>1) alden[2] = 0.9;
    }

    /****************************************************
              calculate optimized residual rho
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){
        openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k] = 0.0;
        openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k] = 0.0;
      }
    }   

    /* Pulay mixing for residual Rhok */

    for (pSCF_iter=1; pSCF_iter<=NumMix; pSCF_iter++){

      tmp0 = alden[pSCF_iter]; 

#pragma omp parallel for collapse(2) schedule(static)
      for (spin=0; spin<spinmax; ++spin) {
        for (k=0; k<size_Kerker_weight; ++k) {
          openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k] += tmp0*openmx_mix_residual(re,pSCF_iter,spin)[k];
          openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k] += tmp0*openmx_mix_residual(im,pSCF_iter,spin)[k];
        }
      }
    } /* pSCF_iter */

    if      (1.0e-2<=state->history->norm[0])                        coef_OptRho = 0.5;
    else if (1.0e-4<=state->history->norm[0]  && state->history->norm[0]<1.0e-2)   coef_OptRho = 0.6;
    else if (1.0e-6<=state->history->norm[0]  && state->history->norm[0]<1.0e-4)   coef_OptRho = 0.7;
    else if (1.0e-8<=state->history->norm[0]  && state->history->norm[0]<1.0e-6)   coef_OptRho = 0.8;
    else if (1.0e-10<=state->history->norm[0] && state->history->norm[0]<1.0e-8)   coef_OptRho = 0.9;
    else                                               coef_OptRho = 1.0;

    /****************************************************
                        mixing of rho 
    ****************************************************/

    /****************************************************
       Pulay mixing
    ****************************************************/

    if ( SCF_iter%mix->pulay_interval==0 ) {

      /* reduce Mixing_weight so that charge sloshing can be avoided at the next SCF */

      state->history->weight = 0.1*mix->maximum_weight;
      if (state->history->weight<mix->minimum_weight) state->history->weight = mix->minimum_weight;
      
      /* initial ReRhok and ImRhok */
      
      for (spin=0; spin<spinmax; spin++){
        for (k=0; k<My_NumGridB_CB; k++){
          openmx_mix_row(re,0,spin)[k] = 0.0;
	  openmx_mix_row(im,0,spin)[k] = 0.0;
	}
      }

      /* Pulay mixing */

      for (pSCF_iter=1; pSCF_iter<=NumMix; pSCF_iter++){

	tmp0 =  alden[pSCF_iter];

#pragma omp parallel for collapse(2) schedule(static)
        for (spin=0; spin<spinmax; ++spin) {
          for (k=0; k<size_Kerker_weight; ++k) {
            openmx_mix_row(re,0,spin)[k] += tmp0*openmx_mix_row(re,pSCF_iter,spin)[k];
            openmx_mix_row(im,0,spin)[k] += tmp0*openmx_mix_row(im,pSCF_iter,spin)[k];
          }
        }
      } /* pSCF_iter */

      OpenMXSpinPulay widths={coef_OptRho,0.0};
      if (predict)
        coef_OptRho=OpenMX_AdaptivePulay(state->adaptive,SCF_iter,&grid->density,
            &Re_OptRhok,&Im_OptRhok,response_g2,Kerker_weight,(double)Ngrid1*Ngrid2*Ngrid3,
            G0*G0,rtv,state->history->norm[0],NumMix,alden+1,&IA,mix->kerker_factor,
            coef_OptRho,&widths,GNs,(size_t)Ngrid1*Ngrid2,fmin(G12,G22),G32,mpi_comm_level1);
      if (state->adaptive->experiment.trace && state->adaptive->step && myid==Host_ID) {
        const int now=state->adaptive->step;
        const int start=state->adaptive->reference_from;
        double old=0.0;
        for (int j=1;j<=NumMix;++j) if (now+1-j<start) old+=fabs(alden[j]);
        printf("<scf_trace> pulay=%d history=%d rows=%d linear=%d alpha=%.17g alpha_m=%.17g screen2=%.17g old=%.17g c=",
               now,SCF_iter,NumMix,NumMix==1,coef_OptRho,widths.magnetic_alpha,widths.screening_squared,old);
        for (int j=1;j<=NumMix;++j) printf("%s%.17g",j==1?"":",",alden[j]);
        printf("\n");
      }

      /* Correction by optimized residual rho */

      const double filter_floor=state->adaptive->experiment.screening.floor;
      const int count_limits=state->adaptive->experiment.fixed_width[0]>0 && predict;
      long long limits=0;
#ifdef OPENMX_TEST_SCF_OPERATOR
      int precondition=1.0<state->history->norm[0];
      scf_test_pulay(state->adaptive,myid,re,im,&Re_OptRhok,&Im_OptRhok,alden[1],
                     &coef_OptRho,&precondition);
#endif
      for (spin=0; spin<spinmax; spin++){

        for (k=0; k<My_NumGridB_CB; k++){

#ifdef OPENMX_TEST_SCF_OPERATOR
          if (precondition)
#else
          if (1.0<state->history->norm[0])
#endif
  	    weight = 1.0/(Kerker_weight[k]*Kerker_weight[k]);
          else 
            weight = 1.0/Kerker_weight[k];

          const double charge=widths.screening_squared>0 ?
              coef_OptRho/openmx_scf_bounded_divisor(response_g2[k],widths.screening_squared,filter_floor) : coef_OptRho;
          if (spinmax==2 && widths.magnetic_alpha!=charge) {
            /* Invert n=up+down, m=up-down on the immutable residuals
               before applying the native per-component safeguard. */
            const double same=0.5*(charge+widths.magnetic_alpha);
            const double cross=0.5*(charge-widths.magnetic_alpha);
            openmx_mix_row(re,0,spin)[k] += weight*(
                same*openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k]+
                cross*openmx_solver_real_matrix_row(&Re_OptRhok,1-spin)[k]);
            openmx_mix_row(im,0,spin)[k] += weight*(
                same*openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k]+
                cross*openmx_solver_real_matrix_row(&Im_OptRhok,1-spin)[k]);
          } else {
            openmx_mix_row(re,0,spin)[k] += charge*openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k]*weight;
            openmx_mix_row(im,0,spin)[k] += charge*openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k]*weight;
          }

	  /* correction to large changing components */

          tmp0 = openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k];
          tmp1 = openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k];

          if ( maxima_step<(fabs(tmp0)+fabs(tmp1)) ){
            if (count_limits) ++limits;
            openmx_mix_row(re,0,spin)[k] = sgn(tmp0)*maxima_step + openmx_mix_row(re,1,spin)[k];
            openmx_mix_row(im,0,spin)[k] = sgn(tmp1)*maxima_step + openmx_mix_row(im,1,spin)[k];
          }

	} /* k */
      } /* spin */

      if (count_limits) state->adaptive->screening.limited_components+=limits;

      if (measure_time==1){ 
        dtime(&Etime1);
        time5 = Etime1 - Stime1;      
      }

    }

    /****************************************************
       Kerker mixing
    ****************************************************/

    else {

      /* find an optimum mixing weight */

      Min_Weight = mix->minimum_weight;
      Max_Weight = mix->maximum_weight;

      OpenMX_Mixing_Adapt(state->history, OPENMX_MIXING_DENSITY_RATIO, Min_Weight, Max_Weight);

      Mix_wgt = state->history->weight;

      for (spin=0; spin<spinmax; spin++){
        for (k=0; k<My_NumGridB_CB; k++){
         
	  weight = 1.0/(Kerker_weight[k]*Kerker_weight[k]);
	  wgt0  = Mix_wgt*weight;
	  wgt1 =  1.0 - wgt0;
        
	  openmx_mix_row(re,0,spin)[k] = wgt0*openmx_mix_row(re,0,spin)[k] + wgt1*openmx_mix_row(re,1,spin)[k];
	  openmx_mix_row(im,0,spin)[k] = wgt0*openmx_mix_row(im,0,spin)[k] + wgt1*openmx_mix_row(im,1,spin)[k];
        
	} /* k */
      } /* spin */
    } /* else */

    if (state->adaptive->experiment.verify_update && state->adaptive->step) {
      /* Diagnostic fingerprint of the actual post-safeguard density.
         Compare only runs with identical rank layouts. No grid gather. */
      unsigned long long hash=14695981039346656037ULL ^ (unsigned long long)myid, combined;
      double local[2]={0}, sums[2];
      for (spin=0; spin<spinmax && My_NumGridB_CB; ++spin) {
        const double *real=openmx_mix_row(re,0,spin), *imag=openmx_mix_row(im,0,spin);
        const double *old_re=openmx_mix_row(re,1,spin), *old_im=openmx_mix_row(im,1,spin);
        for (k=0; k<My_NumGridB_CB; ++k) {
          const double dr=real[k]-old_re[k], di=imag[k]-old_im[k];
          local[0]+=real[k]*real[k]+imag[k]*imag[k];
          local[1]+=dr*dr+di*di;
          unsigned long long x=0, y=0;
          memcpy(&x,real+k,sizeof(double));
          memcpy(&y,imag+k,sizeof(double));
          hash=(hash^x)*1099511628211ULL;
          hash=(hash^y)*1099511628211ULL;
        }
      }
      MPI_Reduce(&hash,&combined,1,MPI_UNSIGNED_LONG_LONG,MPI_BXOR,Host_ID,mpi_comm_level1);
      MPI_Reduce(local,sums,2,MPI_DOUBLE,MPI_SUM,Host_ID,mpi_comm_level1);
      if (myid==Host_ID) {
        /* Parseval for OpenMX's unnormalised Fourier coefficients.
           Distinguish roundoff between GPU runs from a changed update. */
        const double n=(double)Ngrid1*Ngrid2*Ngrid3;
        printf("<scf_verify> step=%d history=%d density=%016llx mixed_rms=%.17g change_rms=%.17g\n",
               state->adaptive->step,SCF_iter,combined,sqrt(sums[0])/n,sqrt(sums[1])/n);
      }
    }
    openmx_core_shift_reciprocal_history(&grid->density,Mix_Fast_Enabled());

  } /* else */

  /****************************************************
        find the charge density in real space
  ****************************************************/

  tmp0 = 1.0/(double)Ngrid1/(double)Ngrid2/(double)Ngrid3;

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
      set ReV2 and ImV2 which are used in Poisson.c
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

  if (measure_time==1){ 
    printf("time1=%12.6f time2=%12.6f time3=%12.6f time4=%12.6f time5=%12.6f\n",
            time1,time2,time3,time4,time5);
  }

  /****************************************************
    freeing of arrays:
  ****************************************************/

















}



void DIIS_Mixing_Rhok_NEGF(OpenMXSolverInvocation *scratch, MixingRhokState *state,
    int SCF_iter, double Mix_wgt, OpenMXDFTGrid *grid)
{
  const int history_slots=state->history->reciprocal_slots;
  const OpenMXMixingSettings *mix=&state->history->settings;
  const OpenMXReciprocalPlane *re=&grid->density.real, *im=&grid->density.imag;
  double *ReVk=grid->potential_real, *ImVk=grid->potential_imag;
  int spin,Mc_AN,Gc_AN,wan1,TNO1,h_AN,Gh_AN;
  int wan2,TNO2,i,j,k,NumMix,NumSlide;
  int SCFi,SCFj,tno1,tno0,Cwan,Hwan,n1,k1,k2,k3,kk2; 
  int pSCF_iter,size_Re_OptRhok,size_Kerker_weight;
  int spinmax,MN,flag_nan;
  int N2D,GN,GNs,N3[4],BN_AB;
  double time1,time2,time3,time4,time5; 
  double Stime1,Etime1;
  double *alden;
  OpenMXSolverRealTensor A,IA;
  double tmp0,itmp0,tmp1,im1,im2,re1,re2;
  double OptRNorm,My_OptRNorm,x,wt;
  double dum1,dum2,bunsi,bunbo,sum,coef_OptRho;
  double Gx,Gy,Gz,G2,G12,G22,G32;
  double Min_Weight,Q,sumL,sumR;
  double Max_Weight;
  double G0,G02,G02p,weight,wgt0,wgt1;
  double sk1,sk2,sk3;
  OpenMXSolverRealTensor Re_OptRhok;
  OpenMXSolverRealTensor Im_OptRhok;
  double *Kerker_weight;
  int numprocs,myid;
  char nanchar[300];
  /* for OpenMP */
  int OMPID,Nthrds,Nprocs,Nloop,Nthrds0;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /* find an optimum G0 */

  G22 = rtv[2][1]*rtv[2][1] + rtv[2][2]*rtv[2][2] + rtv[2][3]*rtv[2][3]; 
  G32 = rtv[3][1]*rtv[3][1] + rtv[3][2]*rtv[3][2] + rtv[3][3]*rtv[3][3]; 

  if (G22<G32) G0 = G22;
  else         G0 = G32;

  G0 = sqrt(G0);
  G02 = mix->kerker_factor*mix->kerker_factor*G0*G0;
  G02p = (0.1*mix->kerker_factor*G0)*(0.1*mix->kerker_factor*G0);

  spinmax = (int)re->spins;

  /****************************************************
    allocation of arrays:
  ****************************************************/
  
  alden = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-alden",history_slots);

  A = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-A",history_slots,history_slots);

  IA = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-IA",history_slots,history_slots);

  /* Re_OptRhok and Im_OptRhok */

  size_Re_OptRhok = spinmax*My_NumGridB_CB;

  Re_OptRhok = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-Re_OptRhok",spinmax,My_NumGridB_CB);
  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++) openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k] = 0.0;
  }

  Im_OptRhok = OpenMX_Solver_OverwriteView(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-Im_OptRhok",spinmax,My_NumGridB_CB);
  for (spin=0; spin<spinmax; spin++){
    for (k=0; k<My_NumGridB_CB; k++) openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k] = 0.0;
  }

  size_Kerker_weight = My_NumGridB_CB;
  Kerker_weight = OpenMX_Solver_OverwriteReal(scratch,"rhok-DIIS_Mixing_Rhok_NEGF-Kerker_weight",My_NumGridB_CB);

  /***********************************
            set Kerker_weight 
  ************************************/

  N2D = Ngrid3*Ngrid2;
  GNs = ((myid*N2D+numprocs-1)/numprocs)*Ngrid1;

  if (measure_time==1) dtime(&Stime1);

  for (k=0; k<My_NumGridB_CB; k+=Ngrid1){

    /* get k3 and k2 */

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
      Kerker_weight[k+k1] = sqrt(weight);

    } /* k1 */
  } /* k */

  if (measure_time==1){ 
    dtime(&Etime1);
    time1 = Etime1 - Stime1;      
  }

  /****************************************************
     start calc.
  ****************************************************/
 
  if (SCF_iter==1){
    /* memory calc. done, only 1st iteration */
    if (state->diis_first_negf) {
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Re_OptRhok",sizeof(double)*size_Re_OptRhok);
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Im_OptRhok",sizeof(double)*size_Re_OptRhok);
      openmx_memory_record(state->memory_log, "DIIS_Mixing_Rhok: Kerker_weight",sizeof(double)*size_Kerker_weight);
      state->diis_first_negf=0;
    }

    Kerker_Mixing_Rhok(state, 0, 1.0,grid);
  } 

  else if (SCF_iter==2){

    if (measure_time==1) dtime(&Stime1);

    /* construct residual rho */

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){

	openmx_mix_residual(re,2,spin)[k] = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*Kerker_weight[k];
	openmx_mix_residual(im,2,spin)[k] = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*Kerker_weight[k];

      } /* k */
    }

    if (measure_time==1){ 
      dtime(&Etime1);
      time2 = Etime1 - Stime1;      
    }

    /* rho1 to rho2 */

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){
	openmx_mix_row(re,2,spin)[k] = openmx_mix_row(re,1,spin)[k];
	openmx_mix_row(im,2,spin)[k] = openmx_mix_row(im,1,spin)[k];
      }
    }

    Kerker_Mixing_Rhok(state, 0, state->history->weight,grid);
  }

  else {

    /****************************************************
                   construct residual rho1
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    for (spin=0; spin<spinmax; spin++){
      for (k=0; k<My_NumGridB_CB; k++){

	openmx_mix_residual(re,1,spin)[k] = (openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k])*Kerker_weight[k];
	openmx_mix_residual(im,1,spin)[k] = (openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k])*Kerker_weight[k];
      }
    }

    if (measure_time==1){ 
      dtime(&Etime1);
      time3 = Etime1 - Stime1;      
    }

    if ((SCF_iter-1)<mix->history_length){
      NumMix   = SCF_iter - 1;
      NumSlide = NumMix + 1;
    }
    else{
      NumMix   = mix->history_length;
      NumSlide = NumMix;
    }

    /****************************************************
                    alpha from residual rho
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    /* NEGF always reduces the complete matrix. */
    OpenMX_Mixing_Gram(&grid->density,SCF_iter,NumMix,0,&A,mpi_comm_level1);

    if (measure_time==1){ 
      dtime(&Etime1);
      time4 = Etime1 - Stime1;      
    }

    /* store NormRD */

    OpenMX_Mixing_Shift(state->history);
    state->history->norm[0] = openmx_solver_real_matrix_row(&A,0)[0];
    state->history->energy[0] = state->energies->band;

    /* solve the linear equation */

    for (SCFi=1; SCFi<=NumMix; SCFi++){
       openmx_solver_real_matrix_row(&A,SCFi-1)[NumMix] = -1.0;
       openmx_solver_real_matrix_row(&A,NumMix)[SCFi-1] = -1.0;
    }
    openmx_solver_real_matrix_row(&A,NumMix)[NumMix] = 0.0;

    Inverse(scratch, NumMix,&A,&IA);

    for (SCFi=1; SCFi<=NumMix; SCFi++){
      alden[SCFi] = -openmx_solver_real_matrix_row(&IA,SCFi-1)[NumMix];
    }

    /*************************************
      check "nan", "NaN", "inf" or "Inf"
    *************************************/

    flag_nan = 0;
    for (SCFi=1; SCFi<=NumMix; SCFi++){

      sprintf(nanchar,"%8.4f",alden[SCFi]);
      if (strstr(nanchar,"nan")!=NULL || strstr(nanchar,"NaN")!=NULL 
       || strstr(nanchar,"inf")!=NULL || strstr(nanchar,"Inf")!=NULL){

        flag_nan = 1;
      }
    }

    if (flag_nan==1){
      for (SCFi=1; SCFi<=NumMix; SCFi++){
        alden[SCFi] = 0.0;
      }
      alden[1] = 0.1;
      alden[2] = 0.9;
    }

    /****************************************************
              calculate optimized residual rho
    ****************************************************/

    if (measure_time==1) dtime(&Stime1);

    for (pSCF_iter=1; pSCF_iter<=NumMix; pSCF_iter++){

      tmp0 =  alden[pSCF_iter]; 

      for (spin=0; spin<spinmax; spin++){
	for (k=0; k<My_NumGridB_CB; k++){

	  /* Pulay mixing */

          openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k] += tmp0*openmx_mix_residual(re,pSCF_iter,spin)[k];
          openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k] += tmp0*openmx_mix_residual(im,pSCF_iter,spin)[k];

	} /* k */
      } /* spin */

    } /* pSCF_iter */

    if      (1.0e-2<=state->history->norm[0])                        coef_OptRho = 0.5;
    else if (1.0e-4<=state->history->norm[0]  && state->history->norm[0]<1.0e-2)   coef_OptRho = 0.6;
    else if (1.0e-6<=state->history->norm[0]  && state->history->norm[0]<1.0e-4)   coef_OptRho = 0.7;
    else if (1.0e-8<=state->history->norm[0]  && state->history->norm[0]<1.0e-6)   coef_OptRho = 0.8;
    else if (1.0e-10<=state->history->norm[0] && state->history->norm[0]<1.0e-8)   coef_OptRho = 0.9;
    else                                               coef_OptRho = 1.0;

    /****************************************************
                        mixing of rho 
    ****************************************************/

    /****************************************************
       Pulay mixing
    ****************************************************/

    if ( SCF_iter%mix->pulay_interval==0 ) {

      /* reduce Mixing_weight so that charge sloshing can be avoided at the next SCF */

      state->history->weight = 0.1*mix->maximum_weight;
      if (state->history->weight<mix->minimum_weight) state->history->weight = mix->minimum_weight;

      /* initial ReRhok and ImRhok */

      for (spin=0; spin<spinmax; spin++){
        for (k=0; k<My_NumGridB_CB; k++){
          openmx_mix_row(re,0,spin)[k] = 0.0;
          openmx_mix_row(im,0,spin)[k] = 0.0;
	}
      }

      /* Pulay mixing */

      for (pSCF_iter=1; pSCF_iter<=NumMix; pSCF_iter++){

	tmp0 =  alden[pSCF_iter];

        for (spin=0; spin<spinmax; spin++){
          for (k=0; k<My_NumGridB_CB; k++){

	    openmx_mix_row(re,0,spin)[k] += tmp0*openmx_mix_row(re,pSCF_iter,spin)[k];
	    openmx_mix_row(im,0,spin)[k] += tmp0*openmx_mix_row(im,pSCF_iter,spin)[k];

	  } /* k */
	} /* spin */
      } /* pSCF_iter */

      /* Correction by optimized residual rho */

      for (spin=0; spin<spinmax; spin++){
        for (k=0; k<My_NumGridB_CB; k++){
 
	  weight = 1.0/(Kerker_weight[k]*Kerker_weight[k]);

          openmx_mix_row(re,0,spin)[k] += coef_OptRho*openmx_solver_real_matrix_row(&Re_OptRhok,spin)[k]*weight;
          openmx_mix_row(im,0,spin)[k] += coef_OptRho*openmx_solver_real_matrix_row(&Im_OptRhok,spin)[k]*weight;

	  /* correction to large changing components */

          tmp0 = openmx_mix_row(re,0,spin)[k] - openmx_mix_row(re,1,spin)[k];
          tmp1 = openmx_mix_row(im,0,spin)[k] - openmx_mix_row(im,1,spin)[k];

          if ( maxima_step<(fabs(tmp0)+fabs(tmp1)) ){
            openmx_mix_row(re,0,spin)[k] = sgn(tmp0)*maxima_step + openmx_mix_row(re,1,spin)[k];
            openmx_mix_row(im,0,spin)[k] = sgn(tmp1)*maxima_step + openmx_mix_row(im,1,spin)[k];
          }

	} /* k */
      } /* spin */

      if (measure_time==1){ 
        dtime(&Etime1);
        time5 = Etime1 - Stime1;      
      }

    }

    /****************************************************
       Kerker mixing
    ****************************************************/

    else {

      /* find an optimum mixing weight */

      Min_Weight = mix->minimum_weight;
      Max_Weight = mix->maximum_weight;

      OpenMX_Mixing_Adapt(state->history, OPENMX_MIXING_DENSITY_RATIO, Min_Weight, Max_Weight);

      /* Kerer mixing */

      Mix_wgt = state->history->weight;

      for (spin=0; spin<spinmax; spin++){
        for (k=0; k<My_NumGridB_CB; k++){

	  weight = 1.0/(Kerker_weight[k]*Kerker_weight[k]);
	  wgt0  = Mix_wgt*weight;
	  wgt1 =  1.0 - wgt0;

	  openmx_mix_row(re,0,spin)[k] = wgt0*openmx_mix_row(re,0,spin)[k] + wgt1*openmx_mix_row(re,1,spin)[k];
	  openmx_mix_row(im,0,spin)[k] = wgt0*openmx_mix_row(im,0,spin)[k] + wgt1*openmx_mix_row(im,1,spin)[k];

	} /* k */
      } /* spin */
    } /* else */

    openmx_core_shift_reciprocal_history(&grid->density,0);

  } /* else */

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

/*    Get_Value_inReal2D(0, Density_Grid_B[spin], NULL, ReVk, ImVk); */
  }

  /******************************************************
             MPI: from the partitions B to D
  ******************************************************/

  Density_Grid_Copy_B2D(state->memory_log, Density_Grid_B);

  if (measure_time==1){ 
    printf("time1=%12.6f time2=%12.6f time3=%12.6f time4=%12.6f time5=%12.6f\n",
            time1,time2,time3,time4,time5);
  }

  /****************************************************
    freeing of arrays:
  ****************************************************/
  
















}














void Inverse(OpenMXSolverInvocation *scratch, int n, const OpenMXSolverRealTensor *a, const OpenMXSolverRealTensor *ia)
{
  const int order=(int)a->extent[0];
  int method_flag=1;

  if (method_flag==0){

    /****************************************************
                  LU decomposition
                      0 to n
    NOTE:
    This routine does not consider the reduction of rank
    ****************************************************/

    int i,j,k;
    double w;
    double *x,*y;
    OpenMXSolverRealTensor da;

    /***************************************************
     allocation of arrays: 

     x[order]
     y[order]
     da[order][order]
    ***************************************************/

    x = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse-x",order);
    y = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse-y",order);
    for (i=0; i<order; i++){
      x[i] = 0.0;
      y[i] = 0.0;
    }

    da = OpenMX_Solver_OverwriteView(scratch,"rhok-Inverse-da",order,order);
    for (i=0; i<order; i++){
        for (j=0; j<order; j++){
        openmx_solver_real_matrix_row(&da,i)[j] = 0.0;
      }
    }

    /* start calc. */

    if (n==-1){
      for (i=0; i<order; i++){
	for (j=0; j<order; j++){
          openmx_solver_real_matrix_row(a,i)[j] = 0.0;
	}
      }
    }
    else{
      for (i=0; i<=n; i++){
	for (j=0; j<=n; j++){
          openmx_solver_real_matrix_row(&da,i)[j] = openmx_solver_real_matrix_row(a,i)[j];
	}
      }

      /****************************************************
                     LU factorization
      ****************************************************/

      for (k=0; k<=n-1; k++){
        w = 1.0/openmx_solver_real_matrix_row(a,k)[k];
	for (i=k+1; i<=n; i++){
          openmx_solver_real_matrix_row(a,i)[k] = w*openmx_solver_real_matrix_row(a,i)[k];
	  for (j=k+1; j<=n; j++){
            openmx_solver_real_matrix_row(a,i)[j] = openmx_solver_real_matrix_row(a,i)[j] - openmx_solver_real_matrix_row(a,i)[k]*openmx_solver_real_matrix_row(a,k)[j];
	  }
	}
      }

      for (k=0; k<=n; k++){

	/****************************************************
                             Ly = b
	****************************************************/

	for (i=0; i<=n; i++){
	  if (i==k)
	    y[i] = 1.0;
	  else
	    y[i] = 0.0;
	  for (j=0; j<=i-1; j++){
            y[i] = y[i] - openmx_solver_real_matrix_row(a,i)[j]*y[j];
	  }
	}

	/****************************************************
                             Ux = y 
	****************************************************/

	for (i=n; 0<=i; i--){
	  x[i] = y[i];
	  for (j=n; (i+1)<=j; j--){
            x[i] = x[i] - openmx_solver_real_matrix_row(a,i)[j]*x[j];
	  }
          x[i] = x[i]/openmx_solver_real_matrix_row(a,i)[i];
          openmx_solver_real_matrix_row(ia,i)[k] = x[i];
	}
      }

      for (i=0; i<=n; i++){
	for (j=0; j<=n; j++){
          openmx_solver_real_matrix_row(a,i)[j] = openmx_solver_real_matrix_row(&da,i)[j];
	}
      }
    }

    /***************************************************
    freeing of arrays: 

     x[order]
     y[order]
     da[order][order]
    ***************************************************/





  }
  
  else if (method_flag==1){
    OpenMXRealLuOperations operations;
    operations.context=NULL;
    operations.factor=OpenMX_Mixing_LuFactor;
    operations.invert=OpenMX_Mixing_LuInvert;
    OpenMX_Solver_InversePivoted(scratch,n,a,ia,&operations);
  }

  else if (method_flag==2){

    int N,i,j,k;
    double *A,*B,*ko;
    double sum;

    N = n + 1;

    A = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse-eigen-A",(size_t)(N+2)*(size_t)(N+2));
    B = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse-eigen-B",(size_t)(N+2)*(size_t)(N+2));
    ko = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse-eigen-ko",(N+2));

    /*
    printf("N=%2d\n",N);

    N = 3;

    a[0][0] =-1.2; a[0][1] =-1.0; a[0][2] = -0.0;
    a[1][0] =-1.0; a[1][1] =-1.2; a[1][2] = -1.0;
    a[2][0] =-0.0; a[2][1] =-1.0; a[2][2] = -1.2;
    */

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        A[j*N+i] = openmx_solver_real_matrix_row(a,i)[j];
      }
    }

    Eigen_lapack3(A, ko, N, N); 

    /*
    printf("ko\n");
    for (i=0; i<N; i++){
      printf("ko i=%2d %15.12f\n",i,ko[i]);
    } 

    printf("A\n");
    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        printf("%10.5f ",A[i*N+j]); 
      }
      printf("\n");
    }
    */

    for (i=0; i<N; i++){
      /*
      printf("i=%2d ko=%18.15f iko=%18.15f\n",i,ko[i],1.0/ko[i]);
      */

      ko[i] = 1.0/(ko[i]+1.0e-13);
    } 

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        B[i*N+j] = A[i*N+j]*ko[i];
      }
    }

    /*
    printf("A*ko\n");
    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        printf("%10.5f ",B[i*N+j]); 
      }
      printf("\n");
    }
    */

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        openmx_solver_real_matrix_row(ia,i)[j] = 0.0;
      }
    }

    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        sum = 0.0;
	for (k=0; k<N; k++){
	  sum += A[k*N+i]*B[k*N+j];
	}
        openmx_solver_real_matrix_row(ia,i)[j] = sum;
      }
    }

    /*	
    printf("ia\n");
    for (i=0; i<N; i++){
      for (j=0; j<N; j++){
        printf("%10.5f ",ia[i][j]);
      }
      printf("\n");
    }

    MPI_Finalize();
    exit(0);
    */




  }
}


void Inverse2(OpenMXSolverInvocation *scratch, int n, const OpenMXSolverRealTensor *a, const OpenMXSolverRealTensor *ia)
{
  int N,i,j,k;
  double *A,*B,*ko;
  double sum;

  N = n + 1;

  A = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse2-eigen-A",(size_t)(N+2)*(size_t)(N+2));
  B = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse2-eigen-B",(size_t)(N+2)*(size_t)(N+2));
  ko = OpenMX_Solver_OverwriteReal(scratch,"rhok-Inverse2-eigen-ko",(N+2));

  /*
    printf("N=%2d\n",N);

    N = 3;

    a[0][0] =-1.2; a[0][1] =-1.0; a[0][2] = -0.0;
    a[1][0] =-1.0; a[1][1] =-1.2; a[1][2] = -1.0;
    a[2][0] =-0.0; a[2][1] =-1.0; a[2][2] = -1.2;
  */

  for (i=0; i<N; i++){
    for (j=0; j<N; j++){
      A[j*N+i] = openmx_solver_real_matrix_row(a,i)[j];
    }
  }

  Eigen_lapack3(A, ko, N, N); 

  /*
    printf("ko\n");
    for (i=0; i<N; i++){
    printf("ko i=%2d %15.12f\n",i,ko[i]);
    } 

    printf("A\n");
    for (i=0; i<N; i++){
    for (j=0; j<N; j++){
    printf("%10.5f ",A[i*N+j]); 
    }
    printf("\n");
    }
  */

  for (i=0; i<N; i++){

    printf("i=%2d ko=%18.15f iko=%18.15f\n",i,ko[i],1.0/ko[i]);

    ko[i] = 1.0/ko[i];
  } 
 
  for (i=0; i<N; i++){
    for (j=0; j<N; j++){
      B[i*N+j] = A[i*N+j]*ko[i];
    }
  }

  /*
    printf("A*ko\n");
    for (i=0; i<N; i++){
    for (j=0; j<N; j++){
    printf("%10.5f ",B[i*N+j]); 
    }
    printf("\n");
    }
  */

  for (i=0; i<N; i++){
    for (j=0; j<N; j++){
      openmx_solver_real_matrix_row(ia,i)[j] = 0.0;
    }
  }

  for (i=0; i<N; i++){
    for (j=0; j<N; j++){
      sum = 0.0;
      for (k=0; k<N; k++){
	sum += A[k*N+i]*B[k*N+j];
      }
      openmx_solver_real_matrix_row(ia,i)[j] = sum;
    }
  }

  /*	
    printf("ia\n");
    for (i=0; i<N; i++){
    for (j=0; j<N; j++){
    printf("%10.5f ",ia[i][j]);
    }
    printf("\n");
    }

    MPI_Finalize();
    exit(0);
  */





}





void Complex_Inverse(OpenMXSolverInvocation *scratch, int n, const OpenMXSolverRealTensor *a, const OpenMXSolverRealTensor *ia, const OpenMXSolverRealTensor *b, const OpenMXSolverRealTensor *ib)
{
  const int order=(int)a->extent[0];
  /****************************************************
                  LU decomposition
                      0 to n
   NOTE:
   This routine does not consider the reduction of rank
  ****************************************************/

  int i,j,k;
  double w2,re,im;
  dcomplex w;
  dcomplex *x,*y;
  OpenMXSolverComplexTensor da;

  /***************************************************
    allocation of arrays: 

     x[order]
     y[order]
     da[order][order]
  ***************************************************/

  x = OpenMX_Solver_OverwriteComplex(scratch,"rhok-Complex_Inverse-x",order);
  y = OpenMX_Solver_OverwriteComplex(scratch,"rhok-Complex_Inverse-y",order);

  da = OpenMX_Solver_OverwriteComplexView(scratch,"rhok-Complex_Inverse-da",order,order);


  /* start calc. */

  if (n==-1){
    for (i=0; i<order; i++){
      for (j=0; j<order; j++){
         openmx_solver_real_matrix_row(a,i)[j] = 0.0;
        openmx_solver_real_matrix_row(ia,i)[j] = 0.0;
      }
    }
  }

  else {

    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
        openmx_solver_complex_matrix_row(&da,i)[j].r =  openmx_solver_real_matrix_row(a,i)[j];
        openmx_solver_complex_matrix_row(&da,i)[j].i = openmx_solver_real_matrix_row(ia,i)[j];
      }
    }

    /****************************************************
                     LU factorization
    ****************************************************/

    for (k=0; k<=n-1; k++){

      w.r =  openmx_solver_real_matrix_row(a,k)[k];
      w.i = openmx_solver_real_matrix_row(ia,k)[k];
      w2 = 1.0/(w.r*w.r + w.i*w.i); 

      for (i=k+1; i<=n; i++){

        re = w2*(w.r* openmx_solver_real_matrix_row(a,i)[k] + w.i*openmx_solver_real_matrix_row(ia,i)[k]);
        im = w2*(w.r*openmx_solver_real_matrix_row(ia,i)[k] - w.i* openmx_solver_real_matrix_row(a,i)[k]);
        openmx_solver_real_matrix_row(a,i)[k] = re;
       openmx_solver_real_matrix_row(ia,i)[k] = im;

	for (j=k+1; j<=n; j++){
           re =  openmx_solver_real_matrix_row(a,i)[j] - (openmx_solver_real_matrix_row(a,i)[k]* openmx_solver_real_matrix_row(a,k)[j] - openmx_solver_real_matrix_row(ia,i)[k]*openmx_solver_real_matrix_row(ia,k)[j]);
           im = openmx_solver_real_matrix_row(ia,i)[j] - (openmx_solver_real_matrix_row(a,i)[k]*openmx_solver_real_matrix_row(ia,k)[j] + openmx_solver_real_matrix_row(ia,i)[k]* openmx_solver_real_matrix_row(a,k)[j]);
           openmx_solver_real_matrix_row(a,i)[j] = re;
          openmx_solver_real_matrix_row(ia,i)[j] = im;
	}
      }
    }

    for (k=0; k<=n; k++){

      /****************************************************
                             Ly = b
      ****************************************************/

      for (i=0; i<=n; i++){
	if (i==k){
	  y[i].r = 1.0;
	  y[i].i = 0.0;
	}
	else{
	  y[i].r = 0.0;
	  y[i].i = 0.0;
	}

	for (j=0; j<=i-1; j++){
          y[i].r = y[i].r - (openmx_solver_real_matrix_row(a,i)[j]*y[j].r - openmx_solver_real_matrix_row(ia,i)[j]*y[j].i);
          y[i].i = y[i].i - (openmx_solver_real_matrix_row(a,i)[j]*y[j].i + openmx_solver_real_matrix_row(ia,i)[j]*y[j].r);
	}
      }

      /****************************************************
                             Ux = y 
      ****************************************************/

      for (i=n; 0<=i; i--){
	x[i] = y[i];
	for (j=n; (i+1)<=j; j--){
          x[i].r = x[i].r - (openmx_solver_real_matrix_row(a,i)[j]*x[j].r - openmx_solver_real_matrix_row(ia,i)[j]*x[j].i);
          x[i].i = x[i].i - (openmx_solver_real_matrix_row(a,i)[j]*x[j].i + openmx_solver_real_matrix_row(ia,i)[j]*x[j].r);
	}

        w.r =  openmx_solver_real_matrix_row(a,i)[i];
        w.i = openmx_solver_real_matrix_row(ia,i)[i];
        w2 = 1.0/(w.r*w.r + w.i*w.i); 

	re = w2*(w.r*x[i].r + w.i*x[i].i);
        im = w2*(w.r*x[i].i - w.i*x[i].r);
	x[i].r = re;
	x[i].i = im;

         openmx_solver_real_matrix_row(b,i)[k] = x[i].r;
        openmx_solver_real_matrix_row(ib,i)[k] = x[i].i;
      }
    }

    for (i=0; i<=n; i++){
      for (j=0; j<=n; j++){
         openmx_solver_real_matrix_row(a,i)[j] = openmx_solver_complex_matrix_row(&da,i)[j].r;
        openmx_solver_real_matrix_row(ia,i)[j] = openmx_solver_complex_matrix_row(&da,i)[j].i;
      }
    }
  }

  /***************************************************
    freeing of arrays: 

     x[order]
     y[order]
     da[order][order]
  ***************************************************/





}

static void MixRhok_Reset(OpenMXNativeResources *owner, void *metadata)
{
  MixingRhokState *state=(MixingRhokState*)metadata;
  (void)owner;
  /* The group releases every registered allocation after this callback. */
  memset(state,0,sizeof(*state));
}

OpenMXMixingRhokState *Mixing_Rhok_Bind_Resources(OpenMXCoreContext *core)
{
  OpenMXNativeResources *owner=NULL;
  void *metadata=NULL;
  char error[256];
  if (!openmx_core_native_resources_state(core,"Mixing_Rhok",sizeof(MixingRhokState),
      MixRhok_Reset,&owner,&metadata,error,sizeof(error))) {
    fprintf(stderr,"OpenMX density mixing state: %s\n",error);
    abort();
  }
  MixingRhokState *state=(MixingRhokState*)metadata;
  state->memory_log=openmx_core_memory_log(core);
  state->adaptive=openmx_core_adaptive_scf(core);
  if (!state->initialized) {
    if(!openmx_core_mixing_history(core,&state->history,error,sizeof(error))) {
      fprintf(stderr,"OpenMX mixing history: %s\n",error);
      abort();
    }
    state->diis_first_normal=state->diis_first_negf=1;
    state->kerker_first_normal=state->kerker_first_negf=1;
    if(!openmx_core_band_energies(core,&state->energies,error,sizeof(error))) {
      fprintf(stderr,"OpenMX band energies: %s\n",error);
      abort();
    }
    state->initialized=1;
  }
  return state;
}
