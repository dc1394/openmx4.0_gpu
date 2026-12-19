#include "openmx_gpu_backend.h"
#include "openmx_gpu_blas.h"
#include "openmx_gpu_complex.h"
#include "openmx_gpu_device.h"
#include "openmx_gpu_runtime.h"
#include "openmx_gpu_solver.h"
#include "openmx_gpu_error.h"
/**********************************************************************
  Band_DFT_Col_CWF.c:

     Band_DFT_Col_CWF.c is a subroutine to calculate closest Wannier 
     functions to a given set of orbials in the band calculation 
     based on the collinear DFT.

  Log of Band_DFT_Col_CWF.c:

     29/May/2023  Released by T. Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <limits.h>   
#include <complex.h>
#include <sys/stat.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_gpusolver_dense_utils.h"
#include "lapack_prototypes.h"
#include "tran_variables.h"
#include "openmx_cwf_workspace.h"


#include <omp.h>
#if OPENMX_GPU_HIP
#include <omp.h>
#else
#include <openacc.h>
#endif

#define  measure_time  0



void solve_evp_complex_( int *n1, int *n2, dcomplex *Cs, int *na_rows1, double *ko, dcomplex *Ss, 
                         int *na_rows2, int *nblk, int *mpi_comm_rows_int, int *mpi_comm_cols_int );

void elpa_solve_evp_complex_2stage_double_impl_
      ( int *n, int *MaxN, dcomplex *Hs, int *na_rows1, double *ko, dcomplex *Cs, 
        int *na_rows2, int *nblk, int *na_cols1,
        int *mpi_comm_rows_int, int *mpi_comm_cols_int, int *mpiworld );

void Save_EVec_CWF2W90( char *mode, char *fname, 
                        double *RealEVec, dcomplex *CompEVec, 
                        dcomplex *Full_EVec, 
                        int n, int MinN, int MaxN, int myid2, int numprocs2, 
                        int *is2, int *ie2, MPI_Comm comm );

void Save_EIGENVAL_CWF2W90( char *fname, double *EIGEN, int MinN, int MaxN, int myid2);

void Save_Projection_Matrix(char *mode,
			    char *fn,
			    double *RealA,
			    dcomplex *CompA,
			    dcomplex *Full_EVec, 
			    int MinN, int MaxN, 
			    int TNum_CWFs,
			    int nblk_CWF3, 
			    int na_rows_CWF3, int na_cols_CWF3,
			    int np_rows_CWF3, int np_cols_CWF3,
			    int my_prow_CWF3, int my_pcol_CWF3,
			    MPI_Comm comm);


void AllocateArrays_Col_QAO();
void FreeArrays_Col_QAO();
double Calc_Hybrid_AO_Col( double ****OLP0, double *****Hks, double *****CDM );
double Calc_MO_in_Bulk_Col(const OpenMXChemicalPotentials *chemical,  double ****OLP0, double *****Hks, double *****CDM );

/* Borrowed views: one enclosing C++ invocation owns every numeric buffer. */
typedef struct {
  dcomplex *Cs,*Hs,*Vs,*Ws,*EVs_PAO;
  OpenMXSolverComplexTensor WFs;
  OpenMXCWFBlocks Hop;
} OpenMXBandColCWFWorkspace;

static void Band_Dispersion_Col_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,  int nkpath, int *n_perk, double ***kpath, char ***kname,
				     int TNum_CWFs, const OpenMXCWFBlocks *TB_Hopping,
				     int knum_i, int knum_j, int knum_k, MPI_Comm mpi_comm_level5 ); 

static void Allocate_Free_Band_Col_CWF(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, OpenMXBandColCWFWorkspace *workspace,  int todo_flag,
					int myworld2, 
					MPI_Comm *MPI_CommWD2,
					int n,
					int MaxN,
                                        int TNum_CWFs,
                                        int knum_i, int knum_j, int knum_k);


static double Calc_CWF_Band_Col(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, OpenMXBandColCWFWorkspace *workspace, const OpenMXChemicalPotentials *chemical,
				char *mode,
                                int own_calc_flag,
                                int sp,
				int kloop,
                                int knum_i, int knum_j, int knum_k,
				double *T_KGrids1,
				double *T_KGrids2,
				double *T_KGrids3,
                                double sum_weights,
				double weight_kpoint,
				int myid0,
				int numprocs0,
				int myid1,
				int numprocs1,
				int myid2,
				int numprocs2,
				int myworld1,
				int myworld2,
				int *is2,
				int *ie2,
				int *MP,
				int n,
                                int MinN, 
				int MaxN,
                                int TNum_CWFs,
				MPI_Comm *MPI_CommWD1,
				int *Comm_World_StartID1,
				MPI_Comm *MPI_CommWD2,
				int *Comm_World_StartID2,
				double ****OLP0,
				double ***EIGEN,
				dcomplex **EVec1,
				dcomplex *Full_EVec,
				int nkpath, int *n_perk, double ***kpath, char ***kname,
                                double *S1,
                                int *order_GA);


typedef struct {
  OpenMXMemoryLog *memory_log;
  OpenMXCWFGrids *grids;
  OpenMXCWFObservables *cwf_values;
  const OpenMXChemicalPotentials *chemical;
  int SCF_iter;
  int knum_i;
  int knum_j;
  int knum_k;
  int SpinP_switch;
  double *****nh;
  double *****ImNL;
  double ****CntOLP;
  double *****CDM;
  double *****EDM;
  double *Eele0;
  double *Eele1;
  int *MP;
  int *order_GA;
  double *ko;
  double *koS;
  double ***EIGEN;
  double *H1;
  double *S1;
  double *CDM1;
  double *EDM1;
  dcomplex **EVec1;
  dcomplex *Ss;
  dcomplex *Cs;
  dcomplex *Hs;
  int ***k_op;
  int *T_k_op;
  int **T_k_ID;
  double *T_KGrids1;
  double *T_KGrids2;
  double *T_KGrids3;
  int myworld1;
  int *NPROCS_ID1;
  int *Comm_World1;
  int *NPROCS_WD1;
  int *Comm_World_StartID1;
  MPI_Comm *MPI_CommWD1;
  int myworld2;
  int *NPROCS_ID2;
  int *NPROCS_WD2;
  int *Comm_World2;
  int *Comm_World_StartID2;
  MPI_Comm *MPI_CommWD2;
  int nkpath;
  int *n_perk;
  double ***kpath;
  char ***kname;
  const OpenMXElectronicViews *electronic;
} BandColCWFArguments;

static double Band_DFT_Col_CWF_owned(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,
                    int SCF_iter,
                    int knum_i, int knum_j, int knum_k,
		    int SpinP_switch,
		    double *****nh,
		    double *****ImNL,
		    double ****CntOLP,
		    double *****CDM,
		    double *****EDM,
		    double Eele0[2], double Eele1[2],
		    int *MP,
		    int *order_GA,
		    double *ko,
		    double *koS,
		    double ***EIGEN,
		    double *H1,
		    double *S1,
		    double *CDM1,
		    double *EDM1,
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    int ***k_op,
                    int *T_k_op,
                    int **T_k_ID,
		    double *T_KGrids1,
                    double *T_KGrids2,
                    double *T_KGrids3,
                    int myworld1,
		    int *NPROCS_ID1,
		    int *Comm_World1,
		    int *NPROCS_WD1,
		    int *Comm_World_StartID1,
		    MPI_Comm *MPI_CommWD1,
                    int myworld2,
		    int *NPROCS_ID2,
		    int *NPROCS_WD2,
		    int *Comm_World2,
		    int *Comm_World_StartID2,
		    MPI_Comm *MPI_CommWD2,
                    int nkpath, int *n_perk,
                    double ***kpath, char ***kname, const OpenMXElectronicViews *electronic);

static int BandColCWFOperation(OpenMXSolverInvocation *scratch,void *opaque,double *result)
{
  const BandColCWFArguments *a=(const BandColCWFArguments*)opaque;
  *result=Band_DFT_Col_CWF_owned(a->memory_log, a->grids, a->cwf_values, scratch, a->chemical, a->SCF_iter, a->knum_i, a->knum_j, a->knum_k, a->SpinP_switch, a->nh, a->ImNL, a->CntOLP, a->CDM, a->EDM, a->Eele0, a->Eele1, a->MP, a->order_GA, a->ko, a->koS, a->EIGEN, a->H1, a->S1, a->CDM1, a->EDM1, a->EVec1, a->Ss, a->Cs, a->Hs, a->k_op, a->T_k_op, a->T_k_ID, a->T_KGrids1, a->T_KGrids2, a->T_KGrids3, a->myworld1, a->NPROCS_ID1, a->Comm_World1, a->NPROCS_WD1, a->Comm_World_StartID1, a->MPI_CommWD1, a->myworld2, a->NPROCS_ID2, a->NPROCS_WD2, a->Comm_World2, a->Comm_World_StartID2, a->MPI_CommWD2, a->nkpath, a->n_perk, a->kpath, a->kname, a->electronic);
  return 1;
}

double Band_DFT_Col_CWF(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, const OpenMXChemicalPotentials *chemical,
                    int SCF_iter,
                    int knum_i, int knum_j, int knum_k,
		    int SpinP_switch,
		    double *****nh,
		    double *****ImNL,
		    double ****CntOLP,
		    double *****CDM,
		    double *****EDM,
		    double Eele0[2], double Eele1[2], 
		    int *MP,
		    int *order_GA,
		    double *ko,
		    double *koS,
		    double ***EIGEN,
		    double *H1,   
		    double *S1,   
		    double *CDM1,  
		    double *EDM1,
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    int ***k_op, 
                    int *T_k_op, 
                    int **T_k_ID,
		    double *T_KGrids1, 
                    double *T_KGrids2, 
                    double *T_KGrids3,
                    int myworld1,
		    int *NPROCS_ID1,
		    int *Comm_World1,
		    int *NPROCS_WD1,
		    int *Comm_World_StartID1,
		    MPI_Comm *MPI_CommWD1,
                    int myworld2,
		    int *NPROCS_ID2,
		    int *NPROCS_WD2,
		    int *Comm_World2,
		    int *Comm_World_StartID2,
		    MPI_Comm *MPI_CommWD2,
                    int nkpath, int *n_perk, 
                    double ***kpath, char ***kname, const OpenMXElectronicViews *electronic)
{
  BandColCWFArguments arguments={memory_log, grids, cwf_values, chemical, SCF_iter, knum_i, knum_j, knum_k, SpinP_switch, nh, ImNL, CntOLP, CDM, EDM, Eele0, Eele1, MP, order_GA, ko, koS, EIGEN, H1, S1, CDM1, EDM1, EVec1, Ss, Cs, Hs, k_op, T_k_op, T_k_ID, T_KGrids1, T_KGrids2, T_KGrids3, myworld1, NPROCS_ID1, Comm_World1, NPROCS_WD1, Comm_World_StartID1, MPI_CommWD1, myworld2, NPROCS_ID2, NPROCS_WD2, Comm_World2, Comm_World_StartID2, MPI_CommWD2, nkpath, n_perk, kpath, kname, electronic};
  return OpenMX_Solver_Run(BandColCWFOperation,&arguments);
}

static double Band_DFT_Col_CWF_owned(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,
                    int SCF_iter,
                    int knum_i, int knum_j, int knum_k,
		    int SpinP_switch,
		    double *****nh,
		    double *****ImNL,
		    double ****CntOLP,
		    double *****CDM,
		    double *****EDM,
		    double Eele0[2], double Eele1[2],
		    int *MP,
		    int *order_GA,
		    double *ko,
		    double *koS,
		    double ***EIGEN,
		    double *H1,
		    double *S1,
		    double *CDM1,
		    double *EDM1,
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    int ***k_op,
                    int *T_k_op,
                    int **T_k_ID,
		    double *T_KGrids1,
                    double *T_KGrids2,
                    double *T_KGrids3,
                    int myworld1,
		    int *NPROCS_ID1,
		    int *Comm_World1,
		    int *NPROCS_WD1,
		    int *Comm_World_StartID1,
		    MPI_Comm *MPI_CommWD1,
                    int myworld2,
		    int *NPROCS_ID2,
		    int *NPROCS_WD2,
		    int *Comm_World2,
		    int *Comm_World_StartID2,
		    MPI_Comm *MPI_CommWD2,
                    int nkpath, int *n_perk,
                    double ***kpath, char ***kname, const OpenMXElectronicViews *electronic)
{
  OpenMXBandColCWFWorkspace workspace={0};
  double *****ParDM=electronic->ParDM;

  int i,j,k,l,m,n,p,wan,MaxN,MinN,i0,ks;
  int i1,i1s,j1,ia,jb,lmax,kmin,kmax,po,po1,spin;
  int num2,RnB,l1,l2,l3,loop_num,ns,ne;
  int ct_AN,h_AN,wanA,tnoA,wanB,tnoB;
  int MA_AN,GA_AN,Anum,num_kloop0,max_num_kloop0;
  int T_knum,S_knum,E_knum,kloop,kloop0;
  double av_num;
  double time0;
  int LB_AN,GB_AN,Bnum;
  double k1,k2,k3,Fkw;
  double sum,sumi,sum_weights;
  double e,b0,b1,e0,e1,weight;
  double Num_State;
  double My_Num_State;
  double FermiF,tmp1;
  double tmp,eig,kw,EV_cut0;
  double x,Dnum,Dnum2,AcP,ChemP_MAX,ChemP_MIN;
  int *is1,*ie1;
  int *is2,*ie2;
  int *My_NZeros;
  int *SP_NZeros;
  int *SP_Atoms;
  int all_knum; 
  dcomplex Ctmp1,Ctmp2;
  int ii,ij,ik;
  int BM,BN,BK;
  double u2,v2,uv,vu,out0,out1;
  double d1,d2,d3,d4,ReA,ImA;
  double My_Eele1[2]; 
  double TZ,dum,sumE,kRn,si,co;
  double Resum,ResumE,Redum,Redum2;
  double Imsum,ImsumE,Imdum,Imdum2;
  double TStime,TEtime,SiloopTime,EiloopTime;
  double Stime,Etime,Stime0,Etime0;
  double Stime1,Etime1;
  double FermiEps=1.0e-13;
  double x_cut=60.0;
  double My_Eele0[2];

  char file_EV[YOUSO10];
  char buf[fp_bsize];          /* setvbuf */
  int AN,Rn,size_H1;
  int parallel_mode;
  int numprocs0,myid0;
  int ID,ID0,ID1;
  int numprocs1,myid1;
  int numprocs2,myid2;
  int Num_Comm_World1;
  int Num_Comm_World2;

  int tag=999,IDS,IDR;
  MPI_Status stat;
  MPI_Request request;

  double time1,time2,time3;
  double time4,time5,time6;
  double time7,time8,time9;
  double time10,time11,time12;
  double time81,time82,time83;
  double time84,time85;
  double time51,time11A,time11B;

  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  int info,ig,jg,il,jl,prow,pcol,brow,bcol;
  int ZERO=0, ONE=1;
  dcomplex alpha = {1.0,0.0}; dcomplex beta = {0.0,0.0};

  int LOCr, LOCc, node, irow, icol;
  double mC_spin_i1,C_spin_i1;

  int Max_Num_Snd_EV,Max_Num_Rcv_EV;
  int *Num_Snd_EV,*Num_Rcv_EV;
  int *index_Snd_i,*index_Snd_j,*index_Rcv_i,*index_Rcv_j;
  double *EVec_Snd,*EVec_Rcv;
  dcomplex *Full_EVec;

  /* initialize DM_func, CWF_Charge, and CWF_Energy */
 
  cwf_values->distance = 0.0;

  for (spin=0; spin<2; spin++){
    for (i=0; i<TNum_CWFs; i++){
      openmx_cwf_charge_row(cwf_values,spin)[i] = 0.0;
      openmx_cwf_energy_row(cwf_values,spin)[i] = 0.0;
    }
  }

  /* for time */
  dtime(&TStime);

  time1 = 0.0;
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
  time81 = 0.0;
  time82 = 0.0;
  time83 = 0.0;
  time84 = 0.0;
  time85 = 0.0;
  time51 = 0.0;

  if (measure_time) dtime(&Stime);

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);
  MPI_Barrier(mpi_comm_level1);

  Num_Comm_World1 = SpinP_switch + 1; 

  /* show the message */

  if (myid0==0){
    printf("\n<Calculation of Closest Wannier Functions>\n");   
  }

  /*********************************************** 
       for pallalel calculations in myworld1
  ***********************************************/

  MPI_Comm_size(MPI_CommWD1[myworld1],&numprocs1);
  MPI_Comm_rank(MPI_CommWD1[myworld1],&myid1);

  /*********************************************** 
   call AllocateArrays_Col and Calc_Hybrid_AO_Col
  ***********************************************/

  /* calculation of atomic, hybrid, or molecular orbitals */

  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){

    AllocateArrays_Col_QAO();
    time1 = Calc_Hybrid_AO_Col(CntOLP, nh, CDM);
  }

  else if (CWF_Guiding_Orbital==3){

    time1 = Calc_MO_in_Bulk_Col(chemical, CntOLP, nh, ParDM);
  }

  /****************************************************
   find the number of basis functions "n"
  ****************************************************/

  n = 0;
  for (i=1; i<=atomnum; i++){
    wanA  = WhatSpecies[i];
    n += Spe_Total_CNO[wanA];
  }

  /* GPU dispatch (added by H.Kawai): assign CUDA/OpenACC device when GPUSOLVER is requested */
  if (scf_eigen_lib_flag == GPUSOLVER && n >= GPU_CPU_SWITCH_NUM) {
      OpenMXGpuBindRank();
      OpenMXOffloadBindRank();
  }

  /****************************************************
   find TZ
  ****************************************************/

  TZ = 0.0;
  for (i=1; i<=atomnum; i++){
    wan = WhatSpecies[i];
    TZ += Spe_Core_Charge[wan];
  }

  /***********************************************
     find the number of states to be solved 
  ***********************************************/

  if (CWF_WindowF_switch==0){ // Poly

    /* find MaxN */
    for (i=n; 1<=i; i--){
      e = EIGEN[0][0][i] - chemical->chemical_potential;
      out1 = CWF_disentangling_Erange[3];
      if (e<out1) break;
    }
    MaxN = i; 

    /* find MinN */
    for (i=1; i<=n; i++){
      e = EIGEN[0][0][i] - chemical->chemical_potential;
      out0 = CWF_disentangling_Erange[0];
      if (out0<e) break;
    }
    MinN = i;

    TNum_PAOs = n;
    Num_KS_states_CWF = MaxN - MinN + 1;

    if (myid0==Host_ID){
      printf("  MinN=%2d MaxN=%2d (MaxN-MinN+1)=%2d TNum_CWFs=%2d\n",
	     MinN,MaxN,MaxN-MinN+1,TNum_CWFs);
    }

    if (MaxN<MinN){
      if (myid0==Host_ID){
	printf("Could not find any state to be included.\n"); 
	printf("Parameters for CWF disentangling must be improper.\n"); 
      }
      MPI_Finalize();
      exit(0);    
    }

    if (Num_KS_states_CWF<TNum_CWFs){
      if (myid0==Host_ID){
	printf("(MaxN-MinN+1) should be larger than TNum_CWFs.\n"); 
	printf("Parameters for CWF disentangling must be improper.\n"); 
      }
      MPI_Finalize();
      exit(0);    
    }

  }

  else if (CWF_WindowF_switch==1){ // Fermi

    TNum_PAOs = n;
    MinN = 1;
    MaxN = n;
    Num_KS_states_CWF = MaxN;
  }

  /***********************************************
     allocation of arrays
  ***********************************************/

  My_NZeros = OpenMX_Solver_Int(scratch,"band-cwf:public:My_NZeros",(size_t)numprocs0);
  SP_NZeros = OpenMX_Solver_Int(scratch,"band-cwf:public:SP_NZeros",(size_t)numprocs0);
  SP_Atoms = OpenMX_Solver_Int(scratch,"band-cwf:public:SP_Atoms",(size_t)numprocs0);


  for (i=0;i<knum_i; i++) {
    for (j=0;j<knum_j; j++) {
      for (k=0; k<knum_k; k++) {
        k_op[i][j][k] = -999;
      }
    }
  }

  for (i=0; i<knum_i; i++) {
    for (j=0; j<knum_j; j++) {
      for (k=0; k<knum_k; k++) {

	if ( k_op[i][j][k]==-999 ) {

	  k_inversion(i,j,k,knum_i,knum_j,knum_k,&ii,&ij,&ik);

	  if ( i==ii && j==ij && k==ik ) {
	    k_op[i][j][k]    = 1;
	  }
	  else {
	    k_op[i][j][k]    = 2;
	    k_op[ii][ij][ik] = 0;
	  }
	}
      } /* k */
    } /* j */
  } /* i */

  /* find T_knum */

  T_knum = 0;
  for (i=0; i<knum_i; i++) {
    for (j=0; j<knum_j; j++) {
      for (k=0; k<knum_k; k++) {
	if (0<k_op[i][j][k]){
	  T_knum++;
	}
      }
    }
  }

  /***********************************************
   way_of_kpoint==1:  k-points by regular mesh 
   way_of_kpoint==2:  Monkhorst-Pack k-points 
   way_of_kpoint==3:  Gamma-centered mesh
  ***********************************************/

  if (way_of_kpoint==1){

    /**************************************************************
     k_op[i][j][k]: weight of DOS 
                 =0   no calc.
                 =1   G-point
                 =2   which has k<->-k point
        Now, only the relation, E(k)=E(-k), is used. 

    Future release: k_op will be used for symmetry operation 
    *************************************************************/

    for (i=0;i<knum_i;i++) {
      for (j=0;j<knum_j;j++) {
	for (k=0;k<knum_k;k++) {
	  k_op[i][j][k]=-999;
	}
      }
    }

    for (i=0;i<knum_i;i++) {
      for (j=0;j<knum_j;j++) {
	for (k=0;k<knum_k;k++) {
	  if ( k_op[i][j][k]==-999 ) {
	    k_inversion(i,j,k,knum_i,knum_j,knum_k,&ii,&ij,&ik);
	    if ( i==ii && j==ij && k==ik ) {
	      k_op[i][j][k]    = 1;
	    }

	    else {
	      k_op[i][j][k]    = 2;
	      k_op[ii][ij][ik] = 0;
	    }
	  }
	} /* k */
      } /* j */
    } /* i */

    /***********************************
       one-dimentionalize for MPI
    ************************************/

    T_knum = 0;
    for (i=0; i<knum_i; i++){
      for (j=0; j<knum_j; j++){
	for (k=0; k<knum_k; k++){
	  if (0<k_op[i][j][k]){
	    T_knum++;
	  }
	}
      }
    }

    /* set T_KGrids1,2,3 and T_k_op */

    T_knum = 0;
    for (i=0; i<knum_i; i++){

      if (knum_i==1)  k1 = 0.0;
      else            k1 = -0.5 + (2.0*(double)i+1.0)/(2.0*(double)knum_i);

      for (j=0; j<knum_j; j++){

	if (knum_j==1)  k2 = 0.0;
	else            k2 = -0.5 + (2.0*(double)j+1.0)/(2.0*(double)knum_j);

	for (k=0; k<knum_k; k++){

	  if (knum_k==1)  k3 = 0.0;
	  else            k3 = -0.5 + (2.0*(double)k+1.0)/(2.0*(double)knum_k);

	  if (0<k_op[i][j][k]){

	    T_KGrids1[T_knum] = k1;
	    T_KGrids2[T_knum] = k2;
	    T_KGrids3[T_knum] = k3;
	    T_k_op[T_knum]    = k_op[i][j][k];

	    T_knum++;
	  }
	}
      }
    }

    if (myid0==Host_ID && 0<level_stdout){

      printf(" KGrids1: ");fflush(stdout);
      for (i=0;i<=knum_i-1;i++){
	if (knum_i==1)  k1 = 0.0;
	else            k1 = -0.5 + (2.0*(double)i+1.0)/(2.0*(double)knum_i);
	printf("%9.5f ",k1);fflush(stdout);
      }
      printf("\n");fflush(stdout);

      printf(" KGrids2: ");fflush(stdout);

      for (i=0;i<=knum_j-1;i++){
	if (knum_j==1)  k2 = 0.0;
	else            k2 = -0.5 + (2.0*(double)i+1.0)/(2.0*(double)knum_j);
	printf("%9.5f ",k2);fflush(stdout);
      }
      printf("\n");fflush(stdout);

      printf(" KGrids3: ");fflush(stdout);
      for (i=0;i<=knum_k-1;i++){
	if (knum_k==1)  k3 = 0.0;
	else            k3 = -0.5 + (2.0*(double)i+1.0)/(2.0*(double)knum_k);
	printf("%9.5f ",k3);fflush(stdout);
      }
      printf("\n");fflush(stdout);
    }
  }

  /***********************************************
                Monkhorst-Pack k-points 
  ***********************************************/

  else if (way_of_kpoint==2){

    T_knum = num_non_eq_kpt; 
   
    for (k=0; k<num_non_eq_kpt; k++){
      T_KGrids1[k] = NE_KGrids1[k];
      T_KGrids2[k] = NE_KGrids2[k];
      T_KGrids3[k] = NE_KGrids3[k];
      T_k_op[k]    = NE_T_k_op[k];
    }
  }

  /***********************************************
         k-points by a Gamma-centered mesh
  ***********************************************/
  
  else if (way_of_kpoint==3){

    for (i=0;i<knum_i;i++) {
      for (j=0;j<knum_j;j++) {
	for (k=0;k<knum_k;k++) {
	  k_op[i][j][k]=-999;
	}
      }
    }

    for (i=0;i<knum_i;i++) {
      for (j=0;j<knum_j;j++) {
	for (k=0;k<knum_k;k++) {
	  if ( k_op[i][j][k]==-999 ) {

	    if (i==0 || 2*i==knum_i){
              ii=i;
            } else {
              ii=knum_i-i;
	    }

	    if (j==0 || 2*j==knum_j){
              ij=j;
            } else {
              ij=knum_j-j;
            }

	    if (k==0 || 2*k==knum_k){
              ik=k;
            } else {
              ik=knum_k-k;
            }

	    if ((i==0 || 2*i==knum_i) && (j==0 || 2*j==knum_j) && (k==0 || 2*k==knum_k)){
	      k_op[i][j][k]    = 1;
	    } else {
	      k_op[i][j][k]    = 2;
	      k_op[ii][ij][ik] = 0;
	    }
	  }

	} /* k */
      } /* j */
    } /* i */

    /***********************************
       one-dimentionalize for MPI
    ************************************/

    T_knum = 0;
    for (i=0; i<knum_i; i++){
      for (j=0; j<knum_j; j++){
	for (k=0; k<knum_k; k++){
	  if (0<k_op[i][j][k]){
	    T_knum++;
	  }
	}
      }
    }

    /* set T_KGrids1,2,3 and T_k_op */

    T_knum = 0;
    for (i=0; i<knum_i; i++){
      if (knum_i==1)  k1 = 0.0;
      else            k1 = ((double)i)/((double)knum_i);

      for (j=0; j<knum_j; j++){

	if (knum_j==1)  k2 = 0.0;
	else            k2 = ((double)j)/((double)knum_j);

	for (k=0; k<knum_k; k++){
	  if (knum_k==1)  k3 = 0.0;
	  else            k3 = ((double)k)/((double)knum_k);

	  if (0<k_op[i][j][k]){
	    T_KGrids1[T_knum] = k1;
	    T_KGrids2[T_knum] = k2;
	    T_KGrids3[T_knum] = k3;
	    T_k_op[T_knum]    = k_op[i][j][k];

	    T_knum++;
	  }
	}
      }
    }

    if (myid0==Host_ID && 0<level_stdout){

      printf(" KGrids1: ");fflush(stdout);
      for (i=0;i<=knum_i-1;i++){
	if (knum_i==1)  k1 = 0.0;
	else            k1 = ((double)i)/((double)knum_i);
	printf("%9.5f ",k1);fflush(stdout);
      }

      printf("\n");fflush(stdout);
      printf(" KGrids2: ");fflush(stdout);
      for (i=0;i<=knum_j-1;i++){
	if (knum_j==1)  k2 = 0.0;
	else            k2 = ((double)i)/((double)knum_j);
	printf("%9.5f ",k2);fflush(stdout);
      }

      printf("\n");fflush(stdout);
      printf(" KGrids3: ");fflush(stdout);

      for (i=0;i<=knum_k-1;i++){
	if (knum_k==1)  k3 = 0.0;
	else            k3 = ((double)i)/((double)knum_k);
	printf("%9.5f ",k3);fflush(stdout);
      }
      printf("\n");fflush(stdout);
    }
  }
    
  /***********************************************
            calculate the sum of weights
  ***********************************************/

  sum_weights = 0.0;
  for (k=0; k<T_knum; k++){
    sum_weights += (double)T_k_op[k];
  }

  /***********************************************
         allocate k-points into processors 
  ***********************************************/

  if ( numprocs1<T_knum ){

    /* set parallel_mode */
    parallel_mode = 0;

    /* allocation of kloop to ID */     

    for (ID=0; ID<numprocs1; ID++){
      tmp = (double)T_knum/(double)numprocs1;
      S_knum = (int)((double)ID*(tmp+1.0e-12)); 
      E_knum = (int)((double)(ID+1)*(tmp+1.0e-12)) - 1;
      if (ID==(numprocs1-1)) E_knum = T_knum - 1;
      if (E_knum<0)          E_knum = 0;

      for (k=S_knum; k<=E_knum; k++){
        /* ID in the first level world */
        T_k_ID[myworld1][k] = ID;
      }
    }

    /* find own informations */

    tmp = (double)T_knum/(double)numprocs1; 
    S_knum = (int)((double)myid1*(tmp+1.0e-12)); 
    E_knum = (int)((double)(myid1+1)*(tmp+1.0e-12)) - 1;
    if (myid1==(numprocs1-1)) E_knum = T_knum - 1;
    if (E_knum<0)             E_knum = 0;

    num_kloop0 = E_knum - S_knum + 1;

    MPI_Comm_size(MPI_CommWD2[myworld2],&numprocs2);
    MPI_Comm_rank(MPI_CommWD2[myworld2],&myid2);
  }

  else {

    /* set parallel_mode */
    parallel_mode = 1;
    num_kloop0 = 1;

    Num_Comm_World2 = T_knum;
    MPI_Comm_size(MPI_CommWD2[myworld2],&numprocs2);
    MPI_Comm_rank(MPI_CommWD2[myworld2],&myid2);

    S_knum = myworld2;

    /* allocate k-points into processors */
    
    for (k=0; k<T_knum; k++){
      /* ID in the first level world */
      T_k_ID[myworld1][k] = Comm_World_StartID2[k];
    }
  }

  MPI_Allreduce( &num_kloop0, &max_num_kloop0, 1, MPI_INT, MPI_MAX, mpi_comm_level1);

  /****************************************************
     make is1, ie1, is2, ie2
  ****************************************************/

  /* allocation */

  is1 = OpenMX_Solver_Int(scratch,"band-cwf:public:is1",(size_t)numprocs2);
  ie1 = OpenMX_Solver_Int(scratch,"band-cwf:public:ie1",(size_t)numprocs2);

  is2 = OpenMX_Solver_Int(scratch,"band-cwf:public:is2",(size_t)numprocs2);
  ie2 = OpenMX_Solver_Int(scratch,"band-cwf:public:ie2",(size_t)numprocs2);

  Num_Snd_EV = OpenMX_Solver_Int(scratch,"band-cwf:public:Num_Snd_EV",(size_t)numprocs2);
  Num_Rcv_EV = OpenMX_Solver_Int(scratch,"band-cwf:public:Num_Rcv_EV",(size_t)numprocs2);

  /* make is1 and ie1 */ 

  if ( numprocs2<=n ){

    av_num = (double)n/(double)numprocs2;

    for (ID=0; ID<numprocs2; ID++){
      is1[ID] = (int)(av_num*(double)ID) + 1; 
      ie1[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is1[0] = 1;
    ie1[numprocs2-1] = n; 

  }

  else{

    for (ID=0; ID<n; ID++){
      is1[ID] = ID + 1; 
      ie1[ID] = ID + 1;
    }
    for (ID=n; ID<numprocs2; ID++){
      is1[ID] =  1;
      ie1[ID] =  0;
    }
  }

  /* make is2 and ie2 */ 

  if ( numprocs2<=MaxN ){

    av_num = (double)MaxN/(double)numprocs2;

    for (ID=0; ID<numprocs2; ID++){
      is2[ID] = (int)(av_num*(double)ID) + 1; 
      ie2[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is2[0] = 1;
    ie2[numprocs2-1] = MaxN; 
  }

  else{
    for (ID=0; ID<MaxN; ID++){
      is2[ID] = ID + 1; 
      ie2[ID] = ID + 1;
    }
    for (ID=MaxN; ID<numprocs2; ID++){
      is2[ID] = 1;
      ie2[ID] = 0;
    }
  }

  /****************************************************************
    making data structure of MPI communicaition for eigenvectors 
  ****************************************************************/

  for (ID=0; ID<numprocs2; ID++){
    Num_Snd_EV[ID] = 0;
    Num_Rcv_EV[ID] = 0;
  }

  for(i=0; i<na_rows; i++){

    ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;

    po = 0;
    for (ID=0; ID<numprocs2; ID++){
      if (is2[ID]<=ig && ig <=ie2[ID]){
	po = 1;
	ID0 = ID;
	break;
      }
    }

    if (po==1) Num_Snd_EV[ID0] += na_cols;
  }

  for (ID=0; ID<numprocs2; ID++){
    IDS = (myid2 + ID) % numprocs2;
    IDR = (myid2 - ID + numprocs2) % numprocs2;
    if (ID!=0){
      MPI_Isend(&Num_Snd_EV[IDS], 1, MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
      MPI_Recv(&Num_Rcv_EV[IDR],  1, MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
      MPI_Wait(&request,&stat);
    }
    else{
      Num_Rcv_EV[IDR] = Num_Snd_EV[IDS];
    }
  }

  Max_Num_Snd_EV = 0;
  Max_Num_Rcv_EV = 0;
  for (ID=0; ID<numprocs2; ID++){
    if (Max_Num_Snd_EV<Num_Snd_EV[ID]) Max_Num_Snd_EV = Num_Snd_EV[ID];
    if (Max_Num_Rcv_EV<Num_Rcv_EV[ID]) Max_Num_Rcv_EV = Num_Rcv_EV[ID];
  }  

  Max_Num_Snd_EV++;
  Max_Num_Rcv_EV++;

  index_Snd_i = OpenMX_Solver_Int(scratch,"band-cwf:public:index_Snd_i",(size_t)Max_Num_Snd_EV);
  index_Snd_j = OpenMX_Solver_Int(scratch,"band-cwf:public:index_Snd_j",(size_t)Max_Num_Snd_EV);
  EVec_Snd = OpenMX_Solver_OverwriteReal(scratch,"band-cwf:public:EVec_Snd",(size_t)Max_Num_Snd_EV*2);
  index_Rcv_i = OpenMX_Solver_Int(scratch,"band-cwf:public:index_Rcv_i",(size_t)Max_Num_Rcv_EV);
  index_Rcv_j = OpenMX_Solver_Int(scratch,"band-cwf:public:index_Rcv_j",(size_t)Max_Num_Rcv_EV);
  EVec_Rcv = OpenMX_Solver_OverwriteReal(scratch,"band-cwf:public:EVec_Rcv",(size_t)Max_Num_Rcv_EV*2);

  if (cwf2w90_output_flag){
    Full_EVec = OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:public:Full_EVec",(size_t)MaxN*n);
  }  
  else {
    Full_EVec = OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:public:Full_EVec",(size_t)1);
  }

  /****************************************************
     PrintMemory
  ****************************************************/

  if (openmx_memory_first(memory_log, __func__)) {
    openmx_memory_record(memory_log, "Band_DFT_Col: My_NZeros", sizeof(int)*numprocs0);
    openmx_memory_record(memory_log, "Band_DFT_Col: SP_NZeros", sizeof(int)*numprocs0);
    openmx_memory_record(memory_log, "Band_DFT_Col: SP_Atoms", sizeof(int)*numprocs0);
    openmx_memory_record(memory_log, "Band_DFT_Col: is1", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: ie1", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: is2", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: ie2", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: Num_Snd_EV", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: Num_Rcv_EV", sizeof(int)*numprocs2);
    openmx_memory_record(memory_log, "Band_DFT_Col: index_Snd_i", sizeof(int)*Max_Num_Snd_EV);
    openmx_memory_record(memory_log, "Band_DFT_Col: index_Snd_j", sizeof(int)*Max_Num_Snd_EV);
    openmx_memory_record(memory_log, "Band_DFT_Col: EVec_Snd", sizeof(double)*Max_Num_Snd_EV*2);
    openmx_memory_record(memory_log, "Band_DFT_Col: index_Rcv_i", sizeof(int)*Max_Num_Rcv_EV);
    openmx_memory_record(memory_log, "Band_DFT_Col: index_Rcv_j", sizeof(int)*Max_Num_Rcv_EV);
    openmx_memory_record(memory_log, "Band_DFT_Col: EVec_Rcv", sizeof(double)*Max_Num_Rcv_EV*2);
   }

  /****************************************************
     communicate T_k_ID
  ****************************************************/

  if (numprocs0==1 && SpinP_switch==1){
    for (k=0; k<T_knum; k++){
      T_k_ID[1][k] = T_k_ID[0][k];
    }
  }
  else{
    for (spin=0; spin<=SpinP_switch; spin++){
      ID = Comm_World_StartID1[spin];
      MPI_Bcast(&T_k_ID[spin][0], T_knum, MPI_INT, ID, mpi_comm_level1);
    }
  }

  if (measure_time){ 
    dtime(&Etime);
    time1 += Etime - Stime;
  }

  /*********************************************** 
       create a director to save EVec1 files
  ***********************************************/

  if (cwf2w90_output_flag){
    char operate[1000];
    sprintf(operate,"%s%s_evec",filepath,filename);
    mkdir(operate,0775); 
  }

  /****************************************************
     store in each processor all the matrix elements
        for overlap and Hamiltonian matrices
  ****************************************************/

  if (measure_time) dtime(&Stime);

  /* spin=myworld1 */

  spin = myworld1;

  /****************************************************
      allocation of arrays for Calc_CWF_Band_Col
  ****************************************************/

  Calc_CWF_Band_Col(memory_log, grids, cwf_values, scratch, &workspace, chemical,  "allocate", 0,spin,kloop,knum_i,knum_j,knum_k,
		     T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
		     myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
		     is2,ie2,MP,n,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                     Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
		     CntOLP,EIGEN,EVec1,Full_EVec,nkpath, n_perk, kpath, kname, S1, order_GA);

  /* set S1 */

  size_H1 = Get_OneD_HS_Col(1, CntOLP, S1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

diagonalize1:

  /* set H1 */

  if (SpinP_switch==0){ 
    size_H1 = Get_OneD_HS_Col(1, nh[0], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  }
  else if (1<numprocs0){

    size_H1 = Get_OneD_HS_Col(1, nh[0], H1,   MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    size_H1 = Get_OneD_HS_Col(1, nh[1], CDM1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

    if (myworld1){
      for (i=0; i<size_H1; i++){
        H1[i] = CDM1[i];
      }
    }
  }
  else{
    size_H1 = Get_OneD_HS_Col(1, nh[spin], H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  }

  if (measure_time){ 
    dtime(&Etime);
    time2 += Etime - Stime;
  }

  /****************************************************
                       start kloop
  ****************************************************/

  kloop0 = 0;

  do {

    if ( kloop0<num_kloop0 ){

      if (measure_time) dtime(&Stime);

      kloop = S_knum + kloop0;

      k1 = T_KGrids1[kloop];
      k2 = T_KGrids2[kloop];
      k3 = T_KGrids3[kloop];

      /* make S and H */

      for(i=0;i<na_rows;i++){
	for(j=0;j<na_cols;j++){
	  Cs[j*na_rows+i].r = 0.0;
	  Cs[j*na_rows+i].i = 0.0;
	}
      }

      for(i=0;i<na_rows;i++){
	for(j=0;j<na_cols;j++){
	  Hs[j*na_rows+i].r = 0.0;
	  Hs[j*na_rows+i].i = 0.0;
	}
      }

      k = 0;
      for (AN=1; AN<=atomnum; AN++){

	GA_AN = order_GA[AN];
	wanA = WhatSpecies[GA_AN];
	tnoA = Spe_Total_CNO[wanA];
	Anum = MP[GA_AN];

	for (LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){

	  GB_AN = natn[GA_AN][LB_AN];
	  Rn = ncn[GA_AN][LB_AN];
	  wanB = WhatSpecies[GB_AN];
	  tnoB = Spe_Total_CNO[wanB];
	  Bnum = MP[GB_AN];

	  l1 = atv_ijk[Rn][1];
	  l2 = atv_ijk[Rn][2];
	  l3 = atv_ijk[Rn][3];
	  kRn = k1*(double)l1 + k2*(double)l2 + k3*(double)l3;

	  si = sin(2.0*PI*kRn);
	  co = cos(2.0*PI*kRn);

	  for (i=0; i<tnoA; i++){

	    ig = Anum + i;
	    brow = (ig-1)/nblk;
	    prow = brow%np_rows;

	    for (j=0; j<tnoB; j++){

	      jg = Bnum + j;
	      bcol = (jg-1)/nblk;
	      pcol = bcol%np_cols;

	      if (my_prow==prow && my_pcol==pcol){

		il = (brow/np_rows+1)*nblk+1;
		jl = (bcol/np_cols+1)*nblk+1;

		if (((my_prow+np_rows)%np_rows) >= (brow%np_rows)){
		  if(my_prow==prow){
		    il = il+(ig-1)%nblk;
		  }
		  il = il-nblk;
		}

		if (((my_pcol+np_cols)%np_cols) >= (bcol%np_cols)){
		  if(my_pcol==pcol){
		    jl = jl+(jg-1)%nblk;
		  }
		  jl = jl-nblk;
		}

		Cs[(jl-1)*na_rows+il-1].r += S1[k]*co;
		Cs[(jl-1)*na_rows+il-1].i += S1[k]*si;

		Hs[(jl-1)*na_rows+il-1].r += H1[k]*co;
		Hs[(jl-1)*na_rows+il-1].i += H1[k]*si;
	      }

	      k++;

	    } // j 
	  } // i
	} // LB_AN
      } // AN

      /* diagonalize S */

      MPI_Comm_split(MPI_CommWD2[myworld2],my_pcol,my_prow,&mpi_comm_rows);
      MPI_Comm_split(MPI_CommWD2[myworld2],my_prow,my_pcol,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

      if (scf_eigen_lib_flag==1){

	F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	  ( &n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int );
      }

      else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=n && na_rows==n && na_cols==n){
#if OPENMX_GPU_HIP
        OpenMX_GpuSolver_DenseZheevx_1based(Cs,Ss,ko,n,n,"Band_DFT_Col_CWF overlap GPU solver");
#else
        OpenMX_GpuSolver_DenseZheevx_1based(Cs,Ss,ko,n,n,"Band_DFT_Col_CWF overlap GPUSOLVER");
#endif
      }

      else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){

#ifndef kcomp
	int mpiworld;
	mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
	F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	  ( &n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &na_cols, 
	    &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#endif
      }

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);

      if (measure_time){
	dtime(&Etime);
	time3 += Etime - Stime;
      }

      if (3<=level_stdout){
	printf(" myid0=%2d spin=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,spin,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n; i1++){
	  printf("  Eigenvalues of OLP  %2d  %15.12f\n",i1,ko[i1]);
	}
      }

      if (measure_time) dtime(&Stime);

      /* minus eigenvalues to 1.0e-10 */

      for (l=1; l<=n; l++){
	if (ko[l]<0.0) ko[l] = 1.0e-10;
	koS[l] = ko[l];
      }

      /* calculate S*1/sqrt(ko) */

      for (l=1; l<=n; l++) ko[l] = 1.0/sqrt(ko[l]);

      /* S * 1.0/sqrt(ko[l]) */

      for(i=0; i<na_rows; i++){
	for(j=0; j<na_cols; j++){
	  jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
	  Ss[j*na_rows+i].r = Ss[j*na_rows+i].r*ko[jg];
	  Ss[j*na_rows+i].i = Ss[j*na_rows+i].i*ko[jg];
	}
      }

      /****************************************************
        1.0/sqrt(ko[l]) * U^t * H * U * 1.0/sqrt(ko[l])
      ****************************************************/

      /* pzgemm */

      /* H * U * 1.0/sqrt(ko[l]) */

      for(i=0;i<na_rows_max*na_cols_max;i++){
	Cs[i].r = 0.0;
	Cs[i].i = 0.0;
      }

      Cblacs_barrier(ictxt2,"A");
      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs,&ONE,&ONE,descH,Ss,
			      &ONE,&ONE,descS,&beta,Cs,&ONE,&ONE,descC);

      /* 1.0/sqrt(ko[l]) * U^+ H * U * 1.0/sqrt(ko[l]) */

      for(i=0;i<na_rows*na_cols;i++){
	Hs[i].r = 0.0;
	Hs[i].i = 0.0;
      }

      Cblacs_barrier(ictxt2,"C");
      F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descS,Cs,
			      &ONE,&ONE,descC,&beta,Hs,&ONE,&ONE,descH);

      if (measure_time){
	dtime(&Etime);
	time3 += Etime - Stime;
      }

      /* diagonalize H' */

      if (measure_time) dtime(&Stime);

      MPI_Comm_split(MPI_CommWD2[myworld2],my_pcol,my_prow,&mpi_comm_rows);
      MPI_Comm_split(MPI_CommWD2[myworld2],my_prow,my_pcol,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);
	
      if (scf_eigen_lib_flag==1){

	F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	  ( &n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk,
	    &mpi_comm_rows_int, &mpi_comm_cols_int );
      }
      else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=n && na_rows==n && na_cols==n){
#if OPENMX_GPU_HIP
        OpenMX_GpuSolver_DenseZheevx_1based(Hs,Cs,ko,n,MaxN,"Band_DFT_Col_CWF Hamiltonian GPU solver");
#else
        OpenMX_GpuSolver_DenseZheevx_1based(Hs,Cs,ko,n,MaxN,"Band_DFT_Col_CWF Hamiltonian GPUSOLVER");
#endif
      }

      else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){

#ifndef kcomp
	int mpiworld;
	mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
	F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	  ( &n, &MaxN, Hs, &na_rows, &ko[1], Cs, &na_rows, &nblk, &na_cols,
	    &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#endif
      }

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);

      if (measure_time){
	dtime(&Etime);
	time4 += Etime - Stime;
      }

      for (l=1; l<=MaxN; l++){
	EIGEN[spin][kloop][l] = ko[l];
      }

      if (3<=level_stdout && 0<=kloop){
	printf(" myid0=%2d spin=%2d kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,spin,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n; i1++){
	  if (SpinP_switch==0)
	    printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
		   i1,EIGEN[0][kloop][i1],EIGEN[0][kloop][i1]);
	  else 
	    printf("  Eigenvalues of Kohn-Sham %2d %15.12f %15.12f\n",
		   i1,EIGEN[0][kloop][i1],EIGEN[1][kloop][i1]);
	}
      }

      /**************************************************
            calculations of KS wave functions. 
      **************************************************/

      if (measure_time) dtime(&Stime);

      for(i=0; i<na_rows*na_cols; i++){
	Hs[i].r = 0.0;
	Hs[i].i = 0.0;
      }

      F77_NAME(pzgemm,PZGEMM)( "T","T",&n,&n,&n,&alpha,Cs,&ONE,&ONE,descS,Ss,
                               &ONE,&ONE,descC,&beta,Hs,&ONE,&ONE,descH );

      Cblacs_barrier(ictxt2,"A");

      /* MPI communications of Hs and store them to EVec1 */

      for (ID=0; ID<numprocs2; ID++){

	IDS = (myid2 + ID) % numprocs2;
	IDR = (myid2 - ID + numprocs2) % numprocs2;

	k = 0;
	for(i=0; i<na_rows; i++){

	  ig = np_rows*nblk*((i)/nblk) + (i)%nblk + ((np_rows+my_prow)%np_rows)*nblk + 1;
	  if (is2[IDS]<=ig && ig <=ie2[IDS]){

	    for (j=0; j<na_cols; j++){
	      jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;

	      index_Snd_i[k] = ig;
	      index_Snd_j[k] = jg;
	      EVec_Snd[2*k  ] = Hs[j*na_rows+i].r;
	      EVec_Snd[2*k+1] = Hs[j*na_rows+i].i;

	      k++;
	    }
	  }
	}

	if (ID!=0){

	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Isend(index_Snd_i, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
	  }
	  if (Num_Rcv_EV[IDR]!=0){
	    MPI_Recv(index_Rcv_i, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
	  }
	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Wait(&request,&stat);
	  }

	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Isend(index_Snd_j, Num_Snd_EV[IDS], MPI_INT, IDS, 999, MPI_CommWD2[myworld2], &request);
	  }
	  if (Num_Rcv_EV[IDR]!=0){
	    MPI_Recv(index_Rcv_j, Num_Rcv_EV[IDR], MPI_INT, IDR, 999, MPI_CommWD2[myworld2], &stat);
	  }
	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Wait(&request,&stat);
	  }

	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Isend(EVec_Snd, Num_Snd_EV[IDS]*2, MPI_DOUBLE, IDS, 999, MPI_CommWD2[myworld2], &request);
	  }
	  if (Num_Rcv_EV[IDR]!=0){
	    MPI_Recv(EVec_Rcv, Num_Rcv_EV[IDR]*2, MPI_DOUBLE, IDR, 999, MPI_CommWD2[myworld2], &stat);
	  }
	  if (Num_Snd_EV[IDS]!=0){
	    MPI_Wait(&request,&stat);
	  }

	}
	else{
	  for(k=0; k<Num_Snd_EV[IDS]; k++){
	    index_Rcv_i[k] = index_Snd_i[k];
	    index_Rcv_j[k] = index_Snd_j[k];
	    EVec_Rcv[2*k  ] = EVec_Snd[2*k  ];
	    EVec_Rcv[2*k+1] = EVec_Snd[2*k+1];
	  }
	}

	for(k=0; k<Num_Rcv_EV[IDR]; k++){
	  ig = index_Rcv_i[k];
	  jg = index_Rcv_j[k];

          m = (ig-is2[myid2])*n+(jg-1);
	  EVec1[spin][m].r = EVec_Rcv[2*k  ];
	  EVec1[spin][m].i = EVec_Rcv[2*k+1];
	}

        /* measuring elapsed time */

	if (measure_time){ 
	  dtime(&Etime);
	  time5 += Etime - Stime;
	}

      } /* ID */

      /***********************************
          if cwf2w90_output_flag==1,  
          save EVec1 in binary format 
      ***********************************/

      if (cwf2w90_output_flag){

        char fname_EVec[YOUSO10];
        double tmp; 

	sprintf(fname_EVec,"%s%s_evec/evec_%d_%d",filepath,filename,spin,kloop);
        Save_EVec_CWF2W90( "comp", fname_EVec, &tmp, EVec1[spin], Full_EVec, n, MinN, MaxN, 
                           myid2, numprocs2, is2, ie2, MPI_CommWD2[myworld2] ); 

        char fname_EVal[YOUSO10];

	sprintf(fname_EVal,"%s%s_evec/eval_%d_%d",filepath,filename,spin,kloop);
        Save_EIGENVAL_CWF2W90(fname_EVal, EIGEN[spin][kloop], MinN, MaxN, myid2);

      }  

    } /* if ( kloop0<num_kloop0 ) */

    /************************************************************
     calculation of closest Wannier functions.
     In Calc_CWF_Band_Col, MPI communication will be performed 
     in mpi_comm_level1. Thus, kloop0 should be the same among
     all the processes.  
    ************************************************************/

    if (measure_time) dtime(&Stime);

    Calc_CWF_Band_Col(memory_log, grids, cwf_values, scratch, &workspace, chemical,  "calc",(kloop0<num_kloop0),spin,kloop,knum_i,knum_j,knum_k,
                       T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,(double)T_k_op[kloop],
                       myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
		       is2,ie2,MP,n,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                       Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
		       CntOLP,EIGEN,EVec1,Full_EVec,nkpath,n_perk,kpath,kname,S1,order_GA );
                  
    if (measure_time){
      dtime(&Etime);
      time6 += Etime - Stime;
    }

    /* increment of kloop0 */

    kloop0++;

  } while ( kloop0<max_num_kloop0 );

  /* goto diagonalize1 if necessary. */

  if (SpinP_switch==1 && numprocs0==1 && spin==0){
    spin++;  
    goto diagonalize1; 
  }

  /****************************************************
      freeing of arrays for Calc_CWF_Band_Col
  ****************************************************/

  if (measure_time) dtime(&Stime);

  Calc_CWF_Band_Col(memory_log, grids, cwf_values, scratch, &workspace, chemical,  "free",0,spin,kloop,knum_i,knum_j,knum_k,
		     T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
		     myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
		     is2,ie2,MP,n,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                     Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
		     CntOLP,EIGEN,EVec1,Full_EVec,nkpath, n_perk, kpath, kname, S1, order_GA );

  if (measure_time){ 
    dtime(&Etime);
    time7 += Etime - Stime;
  }

  /*********************************************** 
                call FreeArrays_Col
  ***********************************************/

  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){
    FreeArrays_Col_QAO();
  }

  /****************************************************
                       free arrays
  ****************************************************/


  /* for PrintMemory and allocation */

  /* for elapsed time */

  if (measure_time){
    printf("myid0=%2d time1 =%9.4f\n",myid0,time1);fflush(stdout);
    printf("myid0=%2d time2 =%9.4f\n",myid0,time2);fflush(stdout);
    printf("myid0=%2d time3 =%9.4f\n",myid0,time3);fflush(stdout);
    printf("myid0=%2d time4 =%9.4f\n",myid0,time4);fflush(stdout);
    printf("myid0=%2d time5 =%9.4f\n",myid0,time5);fflush(stdout);
    printf("myid0=%2d time6 =%9.4f\n",myid0,time6);fflush(stdout);
    printf("myid0=%2d time7 =%9.4f\n",myid0,time7);fflush(stdout);
  }

  MPI_Barrier(mpi_comm_level1);
  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
}


static double Calc_CWF_Band_Col(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, OpenMXBandColCWFWorkspace *workspace, const OpenMXChemicalPotentials *chemical,
    char *mode,
    int own_calc_flag,
    int spin0,
    int kloop,
    int knum_i, int knum_j, int knum_k,
    double *T_KGrids1,
    double *T_KGrids2,
    double *T_KGrids3,
    double sum_weights,
    double weight_kpoint,
    int myid0,
    int numprocs0,
    int myid1,
    int numprocs1,
    int myid2,
    int numprocs2,
    int myworld1,
    int myworld2,
    int *is2,
    int *ie2,
    int *MP,
    int n,
    int MinN, 
    int MaxN,
    int TNum_CWFs,
    MPI_Comm *MPI_CommWD1,
    int *Comm_World_StartID1,
    MPI_Comm *MPI_CommWD2,
    int *Comm_World_StartID2,
    double ****OLP0,
    double ***EIGEN,
    dcomplex **EVec1,
    dcomplex *Full_EVec,
    int nkpath, int *n_perk, double ***kpath, char ***kname,
    double *S1,
    int *order_GA)
{
  OpenMXCWFGrid *cwf_hopping=&grids->matrix[OPENMX_CWF_HOPPING_GRID];
  OpenMXCWFGrid *cwf_orbitals=&grids->matrix[OPENMX_CWF_ORBITALS_GRID];
  OpenMXCWFGrid *cwf_projection=&grids->matrix[OPENMX_CWF_PROJECTION_GRID];
  OpenMXCWFGrid *cwf_eigenvectors=&grids->matrix[OPENMX_CWF_EIGENVECTORS_GRID];
  OpenMXCWFGrid *cwf_band=&grids->matrix[OPENMX_CWF_BAND_GRID];

  int Gc_AN,GB_AN,Mc_AN,h_AN,Gh_AN,Rnh,wanB,wan1,tno1,wan2,tno2;
  int i,i1,j,l,l1,l2,l3,ll1,ll2,ll3,k,ig,jg,m1,mm,NumCWFs;
  int spin,num,p,q,ID,ID2,mmin,mmax,m,AN;
  int current_myworld1,current_myworld2,current_kloop,loopN,iter,po;
  int EVec1_size,Max_EVec1_size,sp,gidx,Lidx,dim,GA_AN,i0,pnum;
  int *MP2,*MP3,mpi_info[8],non_zero_sv_okay;
  double mu,min_mu,max_mu,dif;
  double Stime,Etime,Stime0,Etime0;
  double time61=0.0,time62=0.0,time62a=0.0,time62b=0.0,time62c=0.0,time62d=0.0;
  double time63=0.0,time64=0.0,time65=0.0,time66=0.0,time67=0.0,time68=0.0;
  double sum0,sum1,sum,max_x=60.0,x,FermiF,kRn,tmp,rtmp,itmp,w1=1.0e-10;
  double *sv,*rwork,k1,k2,k3,co,si;
  double complex *csum_orb,*TmpEVec1,*InProd,*InProd_BasisFunc,*C2;
  double complex csum;
  dcomplex ctmp,*work;
  OpenMXCWFBlocks Hop=workspace->Hop;
  dcomplex *Cs=workspace->Cs,*Hs=workspace->Hs,*Vs=workspace->Vs;
  dcomplex *Ws=workspace->Ws,*EVs_PAO=workspace->EVs_PAO;
  OpenMXSolverComplexTensor WFs=workspace->WFs;
  double complex phase; 
  int num_zero_sv=0,rank,lwork,info;
  double Sum_Charges[2],Sum_Energies[2];
  double stime,etime;
  int ZERO=0,ONE=1;
  dcomplex alpha = {1.0,0.0}; dcomplex beta = {0.0,0.0};
  MPI_Status stat;
  MPI_Request request;
  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  double *SumHop;
  OpenMXCWFBlocks TB_Hopping={0};
  int nblk_m;
  FILE *fp_Hop,*fp_Dis_vs_H;
  char fname[YOUSO10];
  char fDis_vs_H[YOUSO10];
  int fp_Hop_ok = 0;
  int fp_Dis_vs_H_ok = 0;
  int *int_data;

  dtime(&stime);

  /*********************************************************************************  
  **********************************************************************************
   mode: allocate
   allocation of arrays for SCALAPCK
  **********************************************************************************
  *********************************************************************************/

  if (strcasecmp(mode,"allocate")==0){

    Allocate_Free_Band_Col_CWF(memory_log, grids, scratch, workspace, 1, myworld2, MPI_CommWD2, n, MaxN, TNum_CWFs, knum_i, knum_j, knum_k);

    return 0.0;
  }

  /*********************************************************************************  
  **********************************************************************************
   mode: free
   freeing of arrays for SCALAPCK
  **********************************************************************************
  *********************************************************************************/

  if (strcasecmp(mode,"free")==0){

    /* DM_func */

    MPI_Allreduce( MPI_IN_PLACE, &cwf_values->distance, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

    if      (SpinP_switch==0) cwf_values->distance = 2.0*cwf_values->distance/sum_weights;
    else if (SpinP_switch==1) cwf_values->distance = 1.0*cwf_values->distance/sum_weights;

    if (myid0==0) printf("DM_func=%15.12f  %15.12f per (CWF*spin)\n",
                          cwf_values->distance,cwf_values->distance/(double)(2*TNum_CWFs));

    /* MPI_Allreduce of CWF_Charge and CWF_Energy */

    for (spin=0; spin<=SpinP_switch; spin++){
      MPI_Allreduce( MPI_IN_PLACE, &openmx_cwf_charge_row(cwf_values,spin)[0], TNum_CWFs, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
      MPI_Allreduce( MPI_IN_PLACE, &openmx_cwf_energy_row(cwf_values,spin)[0], TNum_CWFs, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
    }

    tmp = 1.0/sum_weights; 

    if (SpinP_switch==0){
      for (i=0; i<TNum_CWFs; i++){
	openmx_cwf_charge_row(cwf_values,0)[i] *= tmp;
	openmx_cwf_energy_row(cwf_values,0)[i] *= tmp;
	openmx_cwf_charge_row(cwf_values,1)[i] = openmx_cwf_charge_row(cwf_values,0)[i];
	openmx_cwf_energy_row(cwf_values,1)[i] = openmx_cwf_energy_row(cwf_values,0)[i];
      }
    }
    else if (SpinP_switch==1){
      for (i=0; i<TNum_CWFs; i++){
	openmx_cwf_charge_row(cwf_values,0)[i] *= tmp;
	openmx_cwf_charge_row(cwf_values,1)[i] *= tmp;
	openmx_cwf_energy_row(cwf_values,0)[i] *= tmp;
	openmx_cwf_energy_row(cwf_values,1)[i] *= tmp;
      }
    }

    Sum_Charges[0] = 0.0;
    Sum_Charges[1] = 0.0;
    Sum_Energies[0] = 0.0;;
    Sum_Energies[1] = 0.0;;

    for (spin=0; spin<=SpinP_switch; spin++){
      for (i=0; i<TNum_CWFs; i++){
	Sum_Charges[spin]  += openmx_cwf_charge_row(cwf_values,spin)[i];
	Sum_Energies[spin] += openmx_cwf_energy_row(cwf_values,spin)[i];
      }
    }

    if (SpinP_switch==0){
      Sum_Charges[1]  = Sum_Charges[0];
      Sum_Energies[1] = Sum_Energies[0];
    }

    /*
    if (myid0==0){
      sum0 = 0.0;
      sum1 = 0.0;
      for (i=0; i<TNum_CWFs; i++){
        printf("GGG1 i=%2d CWF_Charge %15.12f %15.12f CWF_Energy %15.12f %15.12f\n",
	       i,CWF_Charge[0][i],CWF_Charge[1][i],CWF_Energy[0][i],CWF_Energy[1][i]);fflush(stdout);
        sum0 += CWF_Charge[0][i];
        sum1 += CWF_Charge[1][i];
      }
      printf("Pop of CWF %15.12f %15.12f  %15.12f\n",sum0,sum1,sum0+sum1);fflush(stdout);
    }
    */

    /*
    if (myid0==0){
      sum0 = 0.0;
      sum1 = 0.0;
      for (i=0; i<TNum_CWFs; i++){
        printf("GGG1 i=%2d CWF_Charge %15.12f %15.12f CWF_Energy %15.12f %15.12f\n",
	       i,CWF_Charge[0][i],CWF_Charge[1][i],CWF_Energy[0][i],CWF_Energy[1][i]);fflush(stdout);
        sum0 += CWF_Energy[0][i];
        sum1 += CWF_Energy[1][i];
      }
      printf("Pop of CWF %15.12f %15.12f  %15.12f\n",sum0,sum1,sum0+sum1);fflush(stdout);
    }
    */

    /**********************************************************
      save the effective charges and local energies to a file
    ***********************************************************/

    if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

      if ( myid0==Host_ID ){
  
	int i0;
	char file_CWF_Charge[YOUSO10];
	FILE *fp_CWF_Charge;
	char buf[fp_bsize];          /* setvbuf */
	double sumP[2],sumE[2],TZ;

	MP2 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP2",(size_t)(atomnum+1));

	/* calculate TZ and TNum_CWFs */

	TZ = 0.0;
        TNum_CWFs = 0;
	for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
	  MP2[Gc_AN] = TNum_CWFs;
	  wan1 = WhatSpecies[Gc_AN];
	  TZ += Spe_Core_Charge[wan1];
          TNum_CWFs += CWF_Num_predefined[wan1];
	}

	sprintf(file_CWF_Charge,"%s%s.CWF_Charge",filepath,filename);

	if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL){

	  setvbuf(fp_CWF_Charge,buf,_IOFBF,fp_bsize);  /* setvbuf */

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"              Populations evaluated by CWF                 \n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n\n");

          fprintf(fp_CWF_Charge,"  DM_func. %15.12f  %15.12f per (CWF*spin)\n\n",
		  cwf_values->distance,cwf_values->distance/(double)(2*TNum_CWFs));

	  fprintf(fp_CWF_Charge,"  Total spin moment (muB)  %12.9f\n\n",(Sum_Charges[0]-Sum_Charges[1]));
	  fprintf(fp_CWF_Charge,"                    Up spin      Down spin     Sum           Diff\n");

	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[Gc_AN];
	    sumP[0] = 0.0; sumP[1] = 0.0;

	    for (spin=0; spin<=SpinP_switch; spin++){
	      for (i=0; i<CWF_Num_predefined[wan1]; i++){
		sumP[spin] += openmx_cwf_charge_row(cwf_values,spin)[i0+i];
	      }
	    }
       
	    if (SpinP_switch==0){
	      sumP[1] = sumP[0];
	    }             

	    fprintf(fp_CWF_Charge,"   %4d %4s     %12.9f %12.9f  %12.9f  %12.9f\n",
		    Gc_AN, SpeName[wan1], sumP[0], sumP[1], sumP[0]+sumP[1], sumP[0]-sumP[1]);

	  } // Gc_AN

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge," Sum of populations evaluated by CWF\n");
	  fprintf(fp_CWF_Charge,"     up   =%12.5f  down          =%12.5f\n",
		  Sum_Charges[0],Sum_Charges[1]);
	  fprintf(fp_CWF_Charge,"     total=%12.5f  ideal(neutral)=%12.5f\n",
		  Sum_Charges[0]+Sum_Charges[1],TZ);     

	  /* decomposed populations */

	  fprintf(fp_CWF_Charge,"\n\n  Orbitally decomposed populations evaluated by CWF\n");

	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[Gc_AN];

	    fprintf(fp_CWF_Charge,"\n %4d %4s          Up spin      Down spin     Sum           Diff\n",
		    Gc_AN,SpeName[wan1]);
	    fprintf(fp_CWF_Charge,"  orbital index\n");

	    wan1 = WhatSpecies[Gc_AN];
	    sumP[0] = 0.0; sumP[1] = 0.0;

	    if (SpinP_switch==0){
	      for (i=0; i<CWF_Num_predefined[wan1]; i++){
		fprintf(fp_CWF_Charge,"      %2d         %12.9f %12.9f  %12.9f  %12.9f\n",
			i,openmx_cwf_charge_row(cwf_values,0)[i0+i],openmx_cwf_charge_row(cwf_values,0)[i0+i],2.0*openmx_cwf_charge_row(cwf_values,0)[i0+i],0.0);
	      }
	    }
	    else if (SpinP_switch==1){
	      for (i=0; i<CWF_Num_predefined[wan1]; i++){
		fprintf(fp_CWF_Charge,"      %2d         %12.9f %12.9f  %12.9f  %12.9f\n",
			i,openmx_cwf_charge_row(cwf_values,0)[i0+i],openmx_cwf_charge_row(cwf_values,1)[i0+i],
			openmx_cwf_charge_row(cwf_values,0)[i0+i]+openmx_cwf_charge_row(cwf_values,1)[i0+i],
			openmx_cwf_charge_row(cwf_values,0)[i0+i]-openmx_cwf_charge_row(cwf_values,1)[i0+i]);
	      }
	    } 

	  } // Gc_AN

	  /* fclose fp_CWF_Charge */

	  fclose(fp_CWF_Charge);

	  /* free MP2 */


	} // if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL)

	else{
	  printf("Failure of saving the CWF_Charge file.\n");
	}

      } // if ( myid0==Host_ID )

    } // end of if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

    else if (CWF_Guiding_Orbital==3){

      if ( myid0==Host_ID ){
        
	int i0;
	char file_CWF_Charge[YOUSO10];
	FILE *fp_CWF_Charge;
	char buf[fp_bsize];          /* setvbuf */
	double sumP[2],sumE[2],TZ;

	MP2 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP2",(size_t)(atomnum+1));

	/* calculate TZ */

	TZ = 0.0;
	for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
	  wan1 = WhatSpecies[Gc_AN];
	  TZ += Spe_Core_Charge[wan1];
	}

	TNum_CWFs = 0;
	for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){
	  MP2[gidx] = TNum_CWFs;
	  TNum_CWFs += Num_CWF_MOs_Group[gidx];
	}

	sprintf(file_CWF_Charge,"%s%s.CWF_Charge",filepath,filename);

	if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL){

	  setvbuf(fp_CWF_Charge,buf,_IOFBF,fp_bsize);  /* setvbuf */

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"              Populations evaluated by CWF                 \n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n");
	  fprintf(fp_CWF_Charge,"***********************************************************\n\n");

          fprintf(fp_CWF_Charge,"  DM_func. %15.12f  %15.12f per (CWF*spin)\n\n",
		  cwf_values->distance,cwf_values->distance/(double)(2*TNum_CWFs));

	  fprintf(fp_CWF_Charge,"  Total spin moment (muB)  %12.9f\n\n",(Sum_Charges[0]-Sum_Charges[1]));
	  fprintf(fp_CWF_Charge,"   Group            Up spin      Down spin     Sum           Diff\n");

	  for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){

	    i0 = MP2[gidx];
	    sumP[0] = 0.0; sumP[1] = 0.0;

	    for (spin=0; spin<=SpinP_switch; spin++){
	      for (Lidx=0; Lidx<Num_CWF_MOs_Group[gidx]; Lidx++){
		sumP[spin] += openmx_cwf_charge_row(cwf_values,spin)[i0+Lidx];
	      }
	    }

	    if (SpinP_switch==0){
	      sumP[1] = sumP[0];
	    }             

	    fprintf(fp_CWF_Charge,"   %4d          %12.9f %12.9f  %12.9f  %12.9f\n",
		    gidx+1, sumP[0], sumP[1], sumP[0]+sumP[1], sumP[0]-sumP[1]);

	  } // gidx                 

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge," Sum of populations evaluated by CWF\n");
	  fprintf(fp_CWF_Charge,"     up   =%12.5f  down          =%12.5f\n",
		  Sum_Charges[0],Sum_Charges[1]);
	  fprintf(fp_CWF_Charge,"     total=%12.5f  ideal(neutral)=%12.5f\n",
		  Sum_Charges[0]+Sum_Charges[1],TZ);     

	  /* decomposed populations */

	  fprintf(fp_CWF_Charge,"\n\n  Decomposed populations evaluated by CWF\n");

	  for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[gidx];

	    fprintf(fp_CWF_Charge,"\n  Group %4d      Up spin      Down spin     Sum           Diff\n",gidx+1);
	    fprintf(fp_CWF_Charge,"  orbital index\n");

	    wan1 = WhatSpecies[Gc_AN];
	    sumP[0] = 0.0; sumP[1] = 0.0;

	    if (SpinP_switch==0){
	      for (i=0; i<Num_CWF_MOs_Group[gidx]; i++){
		fprintf(fp_CWF_Charge,"      %2d         %12.9f %12.9f  %12.9f  %12.9f\n",
			i+1,openmx_cwf_charge_row(cwf_values,0)[i0+i],openmx_cwf_charge_row(cwf_values,0)[i0+i],2.0*openmx_cwf_charge_row(cwf_values,0)[i0+i],0.0);
	      }
	    }
	    else if (SpinP_switch==1){
	      for (i=0; i<Num_CWF_MOs_Group[gidx]; i++){
		fprintf(fp_CWF_Charge,"      %2d         %12.9f %12.9f  %12.9f  %12.9f\n",
			i+1,openmx_cwf_charge_row(cwf_values,0)[i0+i],openmx_cwf_charge_row(cwf_values,1)[i0+i],
			openmx_cwf_charge_row(cwf_values,0)[i0+i]+openmx_cwf_charge_row(cwf_values,1)[i0+i],
			openmx_cwf_charge_row(cwf_values,0)[i0+i]-openmx_cwf_charge_row(cwf_values,1)[i0+i]);
	      }
	    } 

	  } // gidx

	  /* fclose fp_CWF_Charge */

	  fclose(fp_CWF_Charge);

	  /* free MP2 */


	} // if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL)

	else{
	  printf("Failure of saving the CWF_Charge file.\n");
	}

      } // if ( myid0==Host_ID )

    } // end of else if (CWF_Guiding_Orbital==3) 

    /* free CWF_Charge and CWF_Energy */

    MPI_Barrier(mpi_comm_level1);

    /*************************************************************
      CWFs coefficients w.r.t PAOs are stored for calculating 
      values on CWFs on grids 
    **************************************************************/

    if (CWF_fileout_flag==1){

      for (sp=0; sp<=SpinP_switch; sp++){
	for (k=0; k<CWF_fileout_Num; k++){

	  /* AO or HO case */ 
	  if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){
	    Gc_AN = CWF_file_Atoms[k];
	    wan1 = WhatSpecies[Gc_AN];
	    pnum = CWF_Num_predefined[wan1];
	  }
	  /* MO case */
	  else if (CWF_Guiding_Orbital==3){
	    gidx = CWF_file_MOs[k];
	    pnum = Num_CWF_MOs_Group[gidx]; 
	  }

	  for (p=0; p<pnum; p++){

	    for (l1=-CWF_Plot_SuperCells[0]; l1<=CWF_Plot_SuperCells[0]; l1++){

	      ll1 = l1 + CWF_Plot_SuperCells[0]; 

	      for (l2=-CWF_Plot_SuperCells[1]; l2<=CWF_Plot_SuperCells[1]; l2++){

		ll2 = l2 + CWF_Plot_SuperCells[1]; 

		for (l3=-CWF_Plot_SuperCells[2]; l3<=CWF_Plot_SuperCells[2]; l3++){

		  ll3 = l3 + CWF_Plot_SuperCells[2]; 
      	         
                  MPI_Allreduce( MPI_IN_PLACE, &CWF_Coef[sp][k][p][ll1][ll2][ll3][0], 
                                 n, MPI_DOUBLE, MPI_SUM, mpi_comm_level1 );
		}
	      }
	    }
	  }
	}
      }

    } // if (CWF_fileout_flag==1)

    /*************************************************************
          summation of Hop and store them into TB_Hopping
    **************************************************************/

    /* A prefix preserves parent ranks. Only a strict subset needs a new
       communicator, which must outlive the BLACS grid and band calculation. */
    const int hop_count = OpenMX_CWF_HoppingCount(TNum_CWFs);
    const int numprocs5 = hop_count < numprocs0 ? hop_count : numprocs0;
    MPI_Comm mpi_comm_level5 = mpi_comm_level1;
    if (numprocs5 < numprocs0)
      Make_Comm_Worlds3(mpi_comm_level1, myid0, numprocs0, numprocs5, &mpi_comm_level5);

    if (myid0<numprocs5){ 

      /* CWF5: setting of BLACS for matrices in size of TNum_CWFs x TNum_CWFs */

      cwf_band->process_columns = (int)(sqrt((float)numprocs5));
      do{
	if((numprocs5%cwf_band->process_columns)==0) break;
	cwf_band->process_columns--;
      } while (cwf_band->process_columns>=2);
      cwf_band->process_rows = numprocs5/cwf_band->process_columns;

      nblk_m = NBLK;
      while((nblk_m*cwf_band->process_rows>TNum_CWFs || nblk_m*cwf_band->process_columns>TNum_CWFs) && (nblk_m > 1)){
	nblk_m /= 2;
      }
      if(nblk_m<1) nblk_m = 1;

      MPI_Allreduce(&nblk_m,&cwf_band->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level5);

      cwf_band->process_row = myid0/cwf_band->process_columns;
      cwf_band->process_column = myid0%cwf_band->process_columns;

      cwf_band->local_rows = numroc_(&TNum_CWFs, &cwf_band->block_size, &cwf_band->process_row, &ZERO, &cwf_band->process_rows );
      cwf_band->local_columns = numroc_(&TNum_CWFs, &cwf_band->block_size, &cwf_band->process_column, &ZERO, &cwf_band->process_columns );

      cwf_band->system_handle = Csys2blacs_handle(mpi_comm_level5);
      cwf_band->context = cwf_band->system_handle;

      Cblacs_gridinit(&cwf_band->context, "Row", cwf_band->process_rows, cwf_band->process_columns);

      MPI_Allreduce(&cwf_band->local_rows,&cwf_band->maximum_rows,1,MPI_INT,MPI_MAX,mpi_comm_level5);
      MPI_Allreduce(&cwf_band->local_columns,&cwf_band->maximum_columns,1,MPI_INT,MPI_MAX,mpi_comm_level5);

      descinit_( cwf_band->descriptor, &TNum_CWFs, &TNum_CWFs, &cwf_band->block_size, &cwf_band->block_size,
		 &ZERO, &ZERO, &cwf_band->context, &cwf_band->local_rows,  &info);

      /* allocation of TB_Hopping
         l3,l2,l1: adjusted for the hr format 
      */   

      if ( Band_disp_switch && Band_Nkpath>0 ){
      OpenMX_CWF_Blocks(scratch,"band-cwf:output:TB_Hopping",2,knum_i,knum_j,knum_k,
          (size_t)cwf_band->local_rows*cwf_band->local_columns+1,sizeof(double),&TB_Hopping);
      }

    } /* end of if (myid0<numprocs5) */

    /* allocation of SumHop */

    SumHop = OpenMX_Solver_OverwriteReal(scratch,"band-cwf:calc:SumHop",hop_count);

    /* fopen fp_Hop and save information into filename.CWF.Hop */

    if (myid0==Host_ID){

      int_data = OpenMX_Solver_Int(scratch,"band-cwf:calc:int_data",(size_t)(atomnum+6));

      sprintf(fname,"%s%s.CWF.Hop",filepath,filename);
      if ((fp_Hop = fopen(fname,"wb")) != NULL) fp_Hop_ok = 1;

      if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){
	int_data[0] = atomnum;
      }
      else if (CWF_Guiding_Orbital==3){
	int_data[0] = Num_CWF_Grouped_Atoms;
      }    

      int_data[1] = SpinP_switch;
      int_data[2] = knum_i;
      int_data[3] = knum_j;
      int_data[4] = knum_k;
      int_data[5] = TNum_CWFs;

      if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){
	for (i=1; i<=atomnum; i++){
	  wan1 = WhatSpecies[i];
	  int_data[5+i] = CWF_Num_predefined[wan1];
	}
      }
      else if (CWF_Guiding_Orbital==3){
	for (i=0; i<Num_CWF_Grouped_Atoms; i++){
	  int_data[6+i] = Num_CWF_MOs_Group[i];
	}
      } 

      if (fp_Hop_ok==1) fwrite(int_data,sizeof(int),(int_data[0]+6),fp_Hop);

      /* save other info into a file of *.CWF.Hop */

      if (fp_Hop_ok==1){

        int Rn,ct_AN,TNO1;

	double tvecs[9];
	tvecs[0] = tv[1][1]; tvecs[1] = tv[1][2]; tvecs[2] = tv[1][3];               
	tvecs[3] = tv[2][1]; tvecs[4] = tv[2][2]; tvecs[5] = tv[2][3];               
	tvecs[6] = tv[3][1]; tvecs[7] = tv[3][2]; tvecs[8] = tv[3][3]; 

	fwrite(tvecs,sizeof(double),9,fp_Hop);
      }
    }

    /* fopen fp_Dis_vs_H */
    
    if (myid0==0 && CWF_Dis_vs_H==1){
      sprintf(fDis_vs_H,"%s%s.CWF.Dis_vs_H",filepath,filename);
      if ((fp_Dis_vs_H = fopen(fDis_vs_H,"w")) != NULL) fp_Dis_vs_H_ok = 1;

      if (fp_Dis_vs_H_ok==1){
        fprintf(fp_Dis_vs_H,"#\n"); 
        fprintf(fp_Dis_vs_H,"# spin, GA, GB, l1, l2, l3, i, j, distance (Ang.), Hopping integral (eV)\n"); 
        fprintf(fp_Dis_vs_H,"#\n"); 
      }
    }

    /* sum Hop up */

    for (spin=0; spin<(SpinP_switch+1); spin++){ 
      for ( ll1=0; ll1<knum_i; ll1++ ){
	for ( ll2=0; ll2<knum_j; ll2++ ){
	  for ( ll3=0; ll3<knum_k; ll3++ ){
                        
	    for (p=0; p<hop_count; p++){ SumHop[p] = 0.0; }

            /* SumHop */

	    for (i=0; i<cwf_hopping->local_rows; i++){

	      ig = cwf_hopping->process_rows*cwf_hopping->block_size*((i)/cwf_hopping->block_size) + (i)%cwf_hopping->block_size
		+ ((cwf_hopping->process_rows+cwf_hopping->process_row)%cwf_hopping->process_rows)*cwf_hopping->block_size;

	      if (ig<TNum_CWFs){

		for (j=0; j<cwf_hopping->local_columns; j++){

		  jg = cwf_hopping->process_columns*cwf_hopping->block_size*((j)/cwf_hopping->block_size) + (j)%cwf_hopping->block_size
		    + ((cwf_hopping->process_columns+cwf_hopping->process_column)%cwf_hopping->process_columns)*cwf_hopping->block_size;

		  if (jg<TNum_CWFs){
		    SumHop[jg*TNum_CWFs+ig] += ((double*)openmx_cwf_block_cell(&Hop,spin,ll1,ll2,ll3))[j*cwf_hopping->local_rows+i];
		  }
		}
	      }
	    }

	    MPI_Allreduce( MPI_IN_PLACE, SumHop, hop_count,
                           MPI_DOUBLE, MPI_SUM, mpi_comm_level1 );

	    /* save SumHop into a file of *.CWF.Hop */

	    if (myid0==Host_ID && fp_Hop_ok==1){
              fwrite(SumHop,sizeof(double),hop_count,fp_Hop);
	    }

	    /* save Hop with the distance between two sites. */

	    if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1){

              int GA,GB,wanA,wanB,p1,p2,l1,l2,l3,gidx1,gidx2,Lidx1,Lidx2;
              double dx,dy,dz,dis,xA,yA,zA,xB,yB,zB; 

              l1 = ll1 - (knum_i-1)/2;
              l2 = ll2 - (knum_j-1)/2;
              l3 = ll3 - (knum_k-1)/2;

              if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

		p1 = 0;
		for (GA=1; GA<=atomnum; GA++){

		  wanA = WhatSpecies[GA];

		  p2 = 0;
		  for (GB=1; GB<=atomnum; GB++){

		    wanB = WhatSpecies[GB];

		    dx = Gxyz[GB][1] + (double)l1*tv[1][1] + (double)l2*tv[2][1] + (double)l3*tv[3][1] - Gxyz[GA][1]; 
		    dy = Gxyz[GB][2] + (double)l1*tv[1][2] + (double)l2*tv[2][2] + (double)l3*tv[3][2] - Gxyz[GA][2]; 
		    dz = Gxyz[GB][3] + (double)l1*tv[1][3] + (double)l2*tv[2][3] + (double)l3*tv[3][3] - Gxyz[GA][3]; 
		    dis = sqrt(dx*dx+dy*dy+dz*dz);

		    for (i=0; i<CWF_Num_predefined[wanA]; i++){
		      for (j=0; j<CWF_Num_predefined[wanB]; j++){
			fprintf(fp_Dis_vs_H,"%2d %2d %2d %2d %2d %2d %2d %2d  %18.15f %18.15f\n",
				spin,GA,GB,l1,l2,l3,i,j,dis*BohrR,SumHop[(p2+j)*TNum_CWFs+(p1+i)]*eV2Hartree); 
		      } 
		    }

		    p2 += CWF_Num_predefined[wanB]; 

		  } // GB 

		  p1 += CWF_Num_predefined[wanA]; 

		} // GA
	      } // end of if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1)

              else if (CWF_Guiding_Orbital==3){

                p1 = 0;

		for (gidx1=0; gidx1<Num_CWF_Grouped_Atoms; gidx1++){
 
                  xA = 0.0; yA = 0.0; zA = 0.0; 

                  for (Lidx1=0; Lidx1<CWF_Grouped_Atoms_EachNum[gidx1]; Lidx1++){
                    GA = CWF_Grouped_Atoms[gidx1][Lidx1];
                    xA += Gxyz[GA][1];
                    yA += Gxyz[GA][2];
                    zA += Gxyz[GA][3];
		  }
                  xA /= (double)CWF_Grouped_Atoms_EachNum[gidx1];
                  yA /= (double)CWF_Grouped_Atoms_EachNum[gidx1];
                  zA /= (double)CWF_Grouped_Atoms_EachNum[gidx1];

		  p2 = 0;

		  for (gidx2=0; gidx2<Num_CWF_Grouped_Atoms; gidx2++){

		    xB = 0.0; yB = 0.0; zB = 0.0; 

		    for (Lidx2=0; Lidx2<CWF_Grouped_Atoms_EachNum[gidx2]; Lidx2++){
		      GB = CWF_Grouped_Atoms[gidx2][Lidx2];
		      xB += Gxyz[GB][1];
		      yB += Gxyz[GB][2];
		      zB += Gxyz[GB][3];
		    }
		    xB /= (double)CWF_Grouped_Atoms_EachNum[gidx2];
		    yB /= (double)CWF_Grouped_Atoms_EachNum[gidx2];
		    zB /= (double)CWF_Grouped_Atoms_EachNum[gidx2];

                    dx = xB + (double)l1*tv[1][1] + (double)l2*tv[2][1] + (double)l3*tv[3][1] - xA;
                    dy = yB + (double)l1*tv[1][2] + (double)l2*tv[2][2] + (double)l3*tv[3][2] - yA;
                    dz = zB + (double)l1*tv[1][3] + (double)l2*tv[2][3] + (double)l3*tv[3][3] - zA;
		    dis = sqrt(dx*dx+dy*dy+dz*dz);

                    for (i=0; i<Num_CWF_MOs_Group[gidx1]; i++){
		      for (j=0; j<Num_CWF_MOs_Group[gidx2]; j++){
			fprintf(fp_Dis_vs_H,"%2d %2d %2d %2d %2d %2d %2d %2d  %18.15f %18.15f\n",
				spin,gidx1+1,gidx2+1,l1,l2,l3,i,j,dis*BohrR,SumHop[(p2+j)*TNum_CWFs+(p1+i)]*eV2Hartree); 
		      }
		    }

		    p2 += Num_CWF_MOs_Group[gidx2];

		  } // gidx2

		  p1 += Num_CWF_MOs_Group[gidx1];
                 
		} // gidx1

	      } // end of else if (CWF_Guiding_Orbital==3)

	    } // end of if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1)

	    /* store SumHop into TB_Hopping */

	    if ( Band_disp_switch && Band_Nkpath>0 && myid0<numprocs5 ){

	      for (i=0; i<cwf_band->local_rows; i++){

		ig = cwf_band->process_rows*cwf_band->block_size*((i)/cwf_band->block_size) + (i)%cwf_band->block_size
		  + ((cwf_band->process_rows+cwf_band->process_row)%cwf_band->process_rows)*cwf_band->block_size;

		for (j=0; j<cwf_band->local_columns; j++){

		  jg = cwf_band->process_columns*cwf_band->block_size*((j)/cwf_band->block_size) + (j)%cwf_band->block_size
		    + ((cwf_band->process_columns+cwf_band->process_column)%cwf_band->process_columns)*cwf_band->block_size;

		  ((double*)openmx_cwf_block_cell(&TB_Hopping,spin,ll1,ll2,ll3))[j*cwf_band->local_rows+i] = SumHop[jg*TNum_CWFs+ig];
		}
	      }
	    }

	  } // ll3
	} // ll2 
      } // ll1
    } // spin

    /* fclose fp_Dis_vs_H */
    
    if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1){
      fclose(fp_Dis_vs_H);
    }

    /* fclose fp_Hop */

    if (myid0==Host_ID){
      if (fp_Hop_ok==1) fclose(fp_Hop);
    }

   /*************************************************************
                calculation of the band dispersion 
   **************************************************************/

    if ( Band_disp_switch==1 && Band_Nkpath>0 && myid0<numprocs5 ){
      Band_Dispersion_Col_CWF(grids, scratch, chemical,  nkpath, n_perk, kpath, kname, TNum_CWFs, &TB_Hopping, knum_i, knum_j, knum_k, mpi_comm_level5 );
    } 

    /* freeing of arrays */   


    if (myid0<numprocs5){ 
      Cfree_blacs_system_handle(cwf_band->system_handle);
      Cblacs_gridexit(cwf_band->context);
      if (numprocs5 < numprocs0) MPI_Comm_free(&mpi_comm_level5);
    }


    /*************************************************************
                           free arrays and return
    **************************************************************/

    Allocate_Free_Band_Col_CWF(memory_log, grids, scratch, workspace, 2, myworld2, MPI_CommWD2, n, MaxN, TNum_CWFs, knum_i, knum_j, knum_k);

    return 0.0;
  }

  /*********************************************************************************  
  **********************************************************************************
   mode: calc
  **********************************************************************************
  *********************************************************************************/

  if (measure_time) dtime(&Stime);

  /* find the total number of CWFs */

  MP2 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP2",(size_t)(atomnum+1));

  if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

    TNum_CWFs = 0;
    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
      MP2[Gc_AN] = TNum_CWFs;
      wan1 = WhatSpecies[Gc_AN];
      TNum_CWFs += CWF_Num_predefined[wan1];
    }
  }

  else if (CWF_Guiding_Orbital==3){

    TNum_CWFs = 0;
    for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){
      MP2[gidx] = TNum_CWFs;
      TNum_CWFs += Num_CWF_MOs_Group[gidx];
    }
  }

  /* find the maximum size of EVec1 */

  EVec1_size = 0;
  for (ID=0; ID<numprocs2; ID++){
    if ( EVec1_size < (n*(ie2[ID]-is2[ID]+1)) ) EVec1_size = n*(ie2[ID]-is2[ID]+1);
  }

  MPI_Allreduce(&EVec1_size,&Max_EVec1_size,1,MPI_INT,MPI_MAX,mpi_comm_level1);

  /* allocation of arrays */

  csum_orb = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:csum_orb",(size_t)List_YOUSO[7],sizeof(double complex));
  TmpEVec1 = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:TmpEVec1",(size_t)Max_EVec1_size,sizeof(double complex));
  InProd = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:InProd",(size_t)Max_EVec1_size,sizeof(double complex));
  InProd_BasisFunc = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:InProd_BasisFunc",(size_t)Max_EVec1_size,sizeof(double complex));
  C2 = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:C2",(size_t)List_YOUSO[7],sizeof(double complex));
  sv = OpenMX_Solver_OverwriteReal(scratch,"band-cwf:calc:sv",(size_t)(MaxN+1));
  rwork = OpenMX_Solver_OverwriteReal(scratch,"band-cwf:calc:rwork",(size_t)(1+4*MaxN));

  /* get size of work and allocate work */

  lwork = -1;
  F77_NAME(pzgesvd,PZGESVD)( "V", "V",
			     &MaxN, &TNum_CWFs,
			     Cs, &ONE, &ONE, cwf_projection->descriptor,
			     sv,
			     Ws, &ONE, &ONE, cwf_projection->descriptor,
			     Vs, &ONE, &ONE, cwf_hopping->descriptor,
			     &ctmp, 
			     &lwork,
                             rwork,
			     &info);
  OpenMX_CWF_SVDStatus("band Col CWF SVD workspace query",info);

  lwork = OpenMX_CWF_SVDWorkSize(ctmp.r);
  work = OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:calc:work",(size_t)lwork);

  if (measure_time){
    dtime(&Etime);
    time61 += Etime - Stime;
  }

  /***************************************************
   calculation of <Bloch function|localized orbital>
  ***************************************************/

  /* set spin and non_zero_sv_okay */

  spin = spin0;

  /* initialize Cs and Hs */

  for (i=0; i<cwf_eigenvectors->local_rows*cwf_eigenvectors->local_columns; i++){
    Cs[i] = Complex(0.0,0.0);
    Hs[i] = Complex(0.0,0.0);
    Ws[i] = Complex(0.0,0.0);
    Vs[i] = Complex(0.0,0.0);
  }

  /* In the loop of ID, the index of spin will be changed regardless of myworld1. */

  for (ID=0; ID<numprocs2; ID++){

    if (ID==myid2){
      if (numprocs0!=1) spin = myworld1;
      ID2 = myid2;
      num = n*(ie2[ID2]-is2[ID2]+1);
      mpi_info[0] = spin;
      mpi_info[1] = ID2;
      mpi_info[2] = num;
      mpi_info[3] = is2[ID2];
      mpi_info[4] = ie2[ID2];
      mpi_info[5] = myworld1;
      mpi_info[6] = myworld2;
      mpi_info[7] = kloop;
    }

    /* MPI_Bcast of mpi_info */

    MPI_Bcast( &mpi_info[0], 8, MPI_INT, ID, MPI_CommWD2[myworld2] );

    /* set parameters */

    spin             = mpi_info[0];
    ID2              = mpi_info[1];
    num              = mpi_info[2];
    mmin             = mpi_info[3];
    mmax             = mpi_info[4];
    current_myworld1 = mpi_info[5];
    current_myworld2 = mpi_info[6];
    current_kloop    = mpi_info[7];
    k1 = T_KGrids1[current_kloop]; 
    k2 = T_KGrids2[current_kloop]; 
    k3 = T_KGrids3[current_kloop]; 

    /* initialize InProd and InProd_BasisFunc */

    for (p=0; p<Max_EVec1_size; p++){
      InProd[p] = 0.0 + I*0.0;
      InProd_BasisFunc[p] = 0.0 + I*0.0;
    }

    if ( num!=0 ){

      if (measure_time) dtime(&Stime);

      /* MPI_Bcast of EVec1 */

      if ( ID==myid2 ){
	for (i=0; i<num; i++){
	  TmpEVec1[i] = EVec1[spin][i].r + I*EVec1[spin][i].i;
	}
      }

      MPI_Bcast( &TmpEVec1[0], num, MPI_C_DOUBLE_COMPLEX, ID, MPI_CommWD2[myworld2] );

      /* store TmpEVec1 into EVs_PAO in the block cyclic form with n x MaxN.  */

      if ( myworld1==current_myworld1 && myworld2==current_myworld2 ){

	for (j=0; j<cwf_eigenvectors->local_columns; j++){

	  m1 = cwf_eigenvectors->process_columns*cwf_eigenvectors->block_size*((j)/cwf_eigenvectors->block_size) + (j)%cwf_eigenvectors->block_size
	    + ((cwf_eigenvectors->process_columns+cwf_eigenvectors->process_column)%cwf_eigenvectors->process_columns)*cwf_eigenvectors->block_size;

	  if ((mmin-1)<=m1 && m1<=(mmax-1)){ 

	    for (i=0; i<cwf_eigenvectors->local_rows; i++){

	      ig = cwf_eigenvectors->process_rows*cwf_eigenvectors->block_size*((i)/cwf_eigenvectors->block_size) + (i)%cwf_eigenvectors->block_size
		+ ((cwf_eigenvectors->process_rows+cwf_eigenvectors->process_row)%cwf_eigenvectors->process_rows)*cwf_eigenvectors->block_size;

	      EVs_PAO[j*cwf_eigenvectors->local_rows+i].r =creal(TmpEVec1[ (m1-mmin+1)*n+ig ]);
	      EVs_PAO[j*cwf_eigenvectors->local_rows+i].i =cimag(TmpEVec1[ (m1-mmin+1)*n+ig ]);

	    } // i

	  } // if ((mmin-1)<=m1 && m1<=(mmax-1))
	} // j
      } // if ( myworld1==current_myworld1 && myworld2==current_myworld2 )

      /* calculate <Bloch functions|basis functions> */

      if (measure_time) dtime(&Stime0);

      for (m=0; m<=(mmax-mmin); m++){  // loop for KS index 

        k = 0;
        for (AN=1; AN<=atomnum; AN++){

  	  Gc_AN = order_GA[AN];
	  wan1 = WhatSpecies[Gc_AN];
	  tno1 = Spe_Total_CNO[wan1];

	  for (i=0; i<tno1; i++){ csum_orb[i] = 0.0 + I*0.0; }

          for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){

	    Gh_AN = natn[Gc_AN][h_AN];
	    Rnh = ncn[Gc_AN][h_AN];
	    wan2 = WhatSpecies[Gh_AN];
	    tno2 = Spe_Total_CNO[wan2];

	    l1 = atv_ijk[Rnh][1];
	    l2 = atv_ijk[Rnh][2];
	    l3 = atv_ijk[Rnh][3];
	    kRn = k1*(double)l1 + k2*(double)l2 + k3*(double)l3;
	    phase = cos(2.0*PI*kRn) + I*sin(2.0*PI*kRn);

  	    for (i=0; i<tno1; i++){

	      for (j=0; j<tno2; j++){
                m1 = m*n + (MP[Gh_AN]-1+j);
		C2[j] = phase*TmpEVec1[m1];
	      }      

	      for (j=0; j<tno2; j++){

		csum_orb[i] += (S1[k]+I*0.0)*C2[j];
  	        k++;

	      } // j 
	    } // i
	  } // h_AN

          /* store <Bloch functions|basis functions> */

          for (i=0; i<tno1; i++){

	    p = m*n + MP[Gc_AN] - 1 + i;

	    // take conjugate complex by considering <Bloch functions|basis functions>
	    InProd_BasisFunc[p] = creal(csum_orb[i]) - I*cimag(csum_orb[i]);  
	  }

	} // AN
      } // m

      if (measure_time){
	dtime(&Etime0);
	time62a += Etime0 - Stime0;
      }

      if (measure_time) dtime(&Stime0);

      /* AO and HO case: calculate <Bloch functions|guiding functions> */

      if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

	for (m=0; m<=(mmax-mmin); m++){  // loop for KS index 
	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    tno1 = Spe_Total_CNO[wan1];
	    NumCWFs = CWF_Num_predefined[wan1];

	    for (i=0; i<NumCWFs; i++){

	      csum = 0.0 + I*0.0;

     	      for (l=0; l<tno1; l++){

		p = m*n + MP[Gc_AN] - 1 + l;  
		csum += InProd_BasisFunc[p]*(QAO_coes[spin][Gc_AN][tno1*i+l]+0.0*I);

	      } // l

   	      q = m*TNum_CWFs + MP2[Gc_AN] + i;
 	      InProd[q] = csum;

	    } // i
	  } // Gc_AN 
	} // m

      } // end of if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2)

      /* MO case: calculate <Bloch functions|guiding functions> */

      else if (CWF_Guiding_Orbital==3){

        for (m=0; m<=(mmax-mmin); m++){  // loop for KS index 
          
          for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){

	    /* set MP3 */

            MP3 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP3",(size_t)CWF_Grouped_Atoms_EachNum[gidx]);

	    k = 0;
	    for (Lidx=0; Lidx<CWF_Grouped_Atoms_EachNum[gidx]; Lidx++){

	      MP3[Lidx] = k;

	      GA_AN = CWF_Grouped_Atoms[gidx][Lidx];
	      wan1 = WhatSpecies[GA_AN];
	      tno1 = Spe_Total_CNO[wan1];
	      k += tno1; 
	    }
 	    dim = k;

            for (k=0; k<Num_CWF_MOs_Group[gidx]; k++){

   	      csum = 0.0 + I*0.0;

              for (Lidx=0; Lidx<CWF_Grouped_Atoms_EachNum[gidx]; Lidx++){

                i0 = MP3[Lidx];
                GA_AN = CWF_Grouped_Atoms[gidx][Lidx];
      	        wan1 = WhatSpecies[GA_AN];
	        tno1 = Spe_Total_CNO[wan1];
                
                for (i=0; i<tno1; i++){

  		  p = m*n + MP[GA_AN] - 1 + i;  
                  csum += InProd_BasisFunc[p]*(CWF_Guiding_MOs[gidx][k][i0+i]+0.0*I);

		} // i
	      } // Lidx

   	      q = m*TNum_CWFs + MP2[gidx] + k;
 	      InProd[q] = csum;

	    } // k

            /* freeing of MP3 */
 

	  } // gidx
	} // m

      } /* end of else if (CWF_Guiding_Orbital==3) */

      /* measuring elapsed time */

      if (measure_time){
	dtime(&Etime0);
	time62c += Etime0 - Stime0;

	dtime(&Etime);
	time62 += Etime - Stime;
      }

      /* store InProd into an array: Cs in the SCALAPACK form */       

      if (measure_time) dtime(&Stime);

      if ( myworld1==current_myworld1 && myworld2==current_myworld2 ){

	for (i=0; i<cwf_projection->local_rows; i++){

	  m1 = cwf_projection->process_rows*cwf_projection->block_size*((i)/cwf_projection->block_size) + (i)%cwf_projection->block_size
	    + ((cwf_projection->process_rows+cwf_projection->process_row)%cwf_projection->process_rows)*cwf_projection->block_size + 1;

	  if ( mmin<=m1 && m1<=mmax ){ // the base is 1 for mmin and mmax.

	    m = m1 - mmin;  // local index

	    for (j=0; j<cwf_projection->local_columns; j++){

	      jg = cwf_projection->process_columns*cwf_projection->block_size*((j)/cwf_projection->block_size) + (j)%cwf_projection->block_size
		+ ((cwf_projection->process_columns+cwf_projection->process_column)%cwf_projection->process_columns)*cwf_projection->block_size;

	      p = m*TNum_CWFs + jg;

	      Cs[j*cwf_projection->local_rows+i].r = creal(InProd[p]);
	      Cs[j*cwf_projection->local_rows+i].i = cimag(InProd[p]);

	    } // j
	  } // if ( mmin<=m1 && m1<=mmax ) 
	} // i

      } // if ( myworld1==current_myworld1 && myworld2==current_myworld2 )

      if (measure_time){
	dtime(&Etime);
	time63 += Etime - Stime;
      }

    } // if ( num!=0 )
  } // ID

  /* set the index of sp */

  if (numprocs0==1) sp = spin;
  else              sp = myworld1; 

  /*********************************************************************
    Disentanling procedure:
    apply weighting based on the KS eigenvalue, 
    where the energy range is specified by CWF.disentangling.Erange. 
  *********************************************************************/

  if (own_calc_flag){

    double b0,b1,e,e0,e1,x;
    double weight,in0,in1,out0,out1; 

    out0 = CWF_disentangling_Erange[0];
    in0 = CWF_disentangling_Erange[1];
    in1 = CWF_disentangling_Erange[2];
    out1 = CWF_disentangling_Erange[3];
    b0 = 1.0/CWF_disentangling_smearing_kBT0;
    b1 = 1.0/CWF_disentangling_smearing_kBT1;
    e0 = CWF_disentangling_Erange[0] + chemical->chemical_potential;
    e1 = CWF_disentangling_Erange[1] + chemical->chemical_potential;

    for (i=0; i<cwf_projection->local_rows; i++){

      m1 = cwf_projection->process_rows*cwf_projection->block_size*((i)/cwf_projection->block_size) + (i)%cwf_projection->block_size
	+ ((cwf_projection->process_rows+cwf_projection->process_row)%cwf_projection->process_rows)*cwf_projection->block_size + 1;

      e = EIGEN[sp][kloop][m1];  

      if (CWF_WindowF_switch==0){ // Poly
	weight = weight_CWF2(e,chemical->chemical_potential,in0,in1,out0,out1);
      }

      else if (CWF_WindowF_switch==1){ // Fermi
	weight = (1.0/(exp(b0*(e0-e))+1.0))*(1.0/(exp(b1*(e-e1))+1.0)) + CWF_disentangling_smearing_bound;
      }

      for (j=0; j<cwf_projection->local_columns; j++){
	Cs[j*cwf_projection->local_rows+i].r *= weight;
	Cs[j*cwf_projection->local_rows+i].i *= weight;
      }
    }
  }

  /********************************************************
    if cwf2w90_output_flag==1,  
    save <Bloch functions|guiding functions>
    using MPI_File_write_at
  ********************************************************/

  if (own_calc_flag && cwf2w90_output_flag){

    char fname_ProM[YOUSO10];
    FILE *fp_ProM;
    double tmp;

    sprintf(fname_ProM,"%s%s_evec/pm_%d_%d",filepath,filename,sp,kloop);

    Save_Projection_Matrix("comp", fname_ProM,
			   &tmp, Cs, Full_EVec, 
			   MinN, MaxN, TNum_CWFs,
			   cwf_projection->block_size,
			   cwf_projection->local_rows, cwf_projection->local_columns,
			   cwf_projection->process_rows, cwf_projection->process_columns,
			   cwf_projection->process_row, cwf_projection->process_column,
			   MPI_CommWD2[myworld2]);
  }

  /********************************************************
      Singular Value Decomposition (SVD) of Cs.
      As for how to set desc_CWF1, see also the comment 
      in Allocate_Free_Band_Col_CWF
  ********************************************************/

  /* As for the size of Cs, Ws, and Vs, 
     see https://manpages.ubuntu.com/manpages/focal/man3/pdgesvd.3.html */

  if (own_calc_flag){

    if (measure_time) dtime(&Stime);

    F77_NAME(pzgesvd,PZGESVD)( "V", "V",
			       &MaxN, &TNum_CWFs,
			       Cs, &ONE, &ONE, cwf_projection->descriptor,
			       sv,
			       Ws, &ONE, &ONE, cwf_projection->descriptor,
			       Vs, &ONE, &ONE, cwf_hopping->descriptor,
			       work,
			       &lwork,
			       rwork,
			       &info);
  OpenMX_CWF_SVDStatus("band Col CWF SVD decomposition",info);

    /*
    if (myid0==0){
      for (i=0; i<TNum_CWFs; i++){
        printf("ZZZ1 of Cs myworld1=%2d myid0=%2d sp=%2d i=%2d sv=%18.15f\n",
                myworld1,myid0,sp,i,sv[i]);fflush(stdout);
      }
    }
    */

    for (i=0; i<TNum_CWFs; i++){
      dif = sv[i] - 1.0;
      cwf_values->distance += weight_kpoint*dif*dif/(double)numprocs2;
    }

    if (measure_time){
      dtime(&Etime);
      time64 += Etime - Stime;
    }

  } // if (own_calc_flag)

  /**************************************************************
   if (own_calc_flag), the following calculations are performed:
   1. Polar Decomposition (PD) of Cs
   2. Calculate CWF w.r.t PAOs
   3. Store WFs with phase factors in CWF_Coef
   4. calculations of effective charges and local band energies
  ***************************************************************/

  if (own_calc_flag){

    /* set the index of sp */

    if (numprocs0==1) sp = spin;
    else              sp = myworld1; 

    /*******************************************
        Polar Decomposition (PD) of Cs
    *******************************************/

    if (measure_time) dtime(&Stime);

    Cblacs_barrier(cwf_hopping->context,"A");
    F77_NAME(pzgemm,PZGEMM)( "N","N",
			     &MaxN, &TNum_CWFs, &TNum_CWFs, 
			     &alpha,
			     Ws,&ONE,&ONE,cwf_projection->descriptor,
			     Vs,&ONE,&ONE,cwf_hopping->descriptor,
			     &beta,
			     Hs,&ONE,&ONE,cwf_projection->descriptor );

    if (measure_time){
      dtime(&Etime);
      time65 += Etime - Stime;
    }

    /**********************************************************
     calculate CWF w.r.t PAOs: 
                    EVs_PAO * Hs -> WFs
           (n x MaxN) * (MaxN x TNum_CWFs) -> (n x TNum_CWFs) 
             WF4               WF3               WF2

     Note that WFs is Fk.
    ***********************************************************/

    if (measure_time) dtime(&Stime);

    Cblacs_barrier(cwf_eigenvectors->context,"A");
    F77_NAME(pzgemm,PZGEMM)( "N","N",
			     &n, &TNum_CWFs, &MaxN, 
			     &alpha,
			     EVs_PAO,   &ONE, &ONE, cwf_eigenvectors->descriptor,
			     Hs,        &ONE, &ONE, cwf_projection->descriptor,
			     &beta,
			     openmx_solver_complex_matrix_row(&WFs,sp),   &ONE, &ONE, cwf_orbitals->descriptor );

    if (measure_time){
      dtime(&Etime);
      time66 += Etime - Stime;
    }

    /***********************************************************
             store WFs with phase factors in CWF_Coef
    ***********************************************************/

    if (measure_time) dtime(&Stime);

    if (CWF_fileout_flag==1){
     
      int idx;

      k1 = T_KGrids1[kloop]; 
      k2 = T_KGrids2[kloop]; 
      k3 = T_KGrids3[kloop]; 
      tmp = weight_kpoint/sum_weights; 

      for (k=0; k<CWF_fileout_Num; k++){

	/* AO or HO case */
	if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){
	  Gc_AN = CWF_file_Atoms[k];
	  wan1 = WhatSpecies[Gc_AN];
  	  pnum = CWF_Num_predefined[wan1];
	  idx = Gc_AN;
	}

	/* MO case */
	else if (CWF_Guiding_Orbital==3){
	  gidx = CWF_file_MOs[k];
	  pnum = Num_CWF_MOs_Group[gidx]; 
	  idx = gidx;
	}

	for (p=0; p<pnum; p++){

	  q = MP2[idx] + p;

	  for (j=0; j<cwf_orbitals->local_columns; j++){

	    jg = cwf_orbitals->process_columns*cwf_orbitals->block_size*((j)/cwf_orbitals->block_size) + (j)%cwf_orbitals->block_size
	      + ((cwf_orbitals->process_columns+cwf_orbitals->process_column)%cwf_orbitals->process_columns)*cwf_orbitals->block_size;

	    if (q==jg){

	      for (l1=-CWF_Plot_SuperCells[0]; l1<=CWF_Plot_SuperCells[0]; l1++){

		ll1 = l1 + CWF_Plot_SuperCells[0]; 

		for (l2=-CWF_Plot_SuperCells[1]; l2<=CWF_Plot_SuperCells[1]; l2++){

		  ll2 = l2 + CWF_Plot_SuperCells[1]; 

		  for (l3=-CWF_Plot_SuperCells[2]; l3<=CWF_Plot_SuperCells[2]; l3++){

		    ll3 = l3 + CWF_Plot_SuperCells[2]; 

		    kRn = k1*(double)l1 + k2*(double)l2 + k3*(double)l3;
		    si = sin(2.0*PI*kRn);
		    co = cos(2.0*PI*kRn);

		    for (i=0; i<cwf_orbitals->local_rows; i++){

		      ig = cwf_orbitals->process_rows*cwf_orbitals->block_size*((i)/cwf_orbitals->block_size) + (i)%cwf_orbitals->block_size
			+ ((cwf_orbitals->process_rows+cwf_orbitals->process_row)%cwf_orbitals->process_rows)*cwf_orbitals->block_size;

		      CWF_Coef[sp][k][p][ll1][ll2][ll3][ig] += tmp*(openmx_solver_complex_matrix_row(&WFs,sp)[j*cwf_orbitals->local_rows+i].r*co
								  - openmx_solver_complex_matrix_row(&WFs,sp)[j*cwf_orbitals->local_rows+i].i*si);

		    } // i
		  } // l3
		} // l2
	      } // l1
	    } // if (q==jg)
	  } // j
	} // p
      } // k 

    } // end of if (CWF_fileout_flag==1)

    if (measure_time){
      dtime(&Etime);
      time67 += Etime - Stime;
    }

    /***********************************************************
     calculations of effective charges and local band energies
    ***********************************************************/

    if (measure_time) dtime(&Stime);

    for (i=0; i<cwf_projection->local_rows; i++){

      ig = cwf_projection->process_rows*cwf_projection->block_size*((i)/cwf_projection->block_size) + (i)%cwf_projection->block_size
	+ ((cwf_projection->process_rows+cwf_projection->process_row)%cwf_projection->process_rows)*cwf_projection->block_size + 1;

      for (j=0; j<cwf_projection->local_columns; j++){

	jg = cwf_projection->process_columns*cwf_projection->block_size*((j)/cwf_projection->block_size) + (j)%cwf_projection->block_size
	  + ((cwf_projection->process_columns+cwf_projection->process_column)%cwf_projection->process_columns)*cwf_projection->block_size;

	x = (EIGEN[sp][kloop][ig] - chemical->chemical_potential)*Beta;
	if (x<=-max_x) x = -max_x;
	if (max_x<=x)  x = max_x;
	FermiF = 1.0/(1.0 + exp(x));

	rtmp = Hs[j*cwf_projection->local_rows+i].r;
	itmp = Hs[j*cwf_projection->local_rows+i].i;
	tmp = weight_kpoint*FermiF*(rtmp*rtmp+itmp*itmp);

	openmx_cwf_charge_row(cwf_values,sp)[jg] += tmp;
	openmx_cwf_energy_row(cwf_values,sp)[jg] += tmp*EIGEN[sp][kloop][ig];
      }
    }

    /***********************************************************
                 calculation of <W_{i0}|H|W_{jRn}>
    ***********************************************************/

    /* E x Hs -> Cs */

    for (i=0; i<cwf_projection->local_rows; i++){

      ig = cwf_projection->process_rows*cwf_projection->block_size*((i)/cwf_projection->block_size) + (i)%cwf_projection->block_size
	+ ((cwf_projection->process_rows+cwf_projection->process_row)%cwf_projection->process_rows)*cwf_projection->block_size + 1;

      for (j=0; j<cwf_projection->local_columns; j++){

	x = EIGEN[sp][kloop][ig];
        Cs[j*cwf_projection->local_rows+i].r = x*Hs[j*cwf_projection->local_rows+i].r;
        Cs[j*cwf_projection->local_rows+i].i = x*Hs[j*cwf_projection->local_rows+i].i;
      }
    }

    /* Hs^dag x Cs -> Ws */

    Cblacs_barrier(cwf_hopping->context,"A");
    F77_NAME(pzgemm,PZGEMM)( "C","N",
			     &TNum_CWFs, &TNum_CWFs, &MaxN,
			     &alpha,
			     Hs,&ONE,&ONE,cwf_projection->descriptor,
			     Cs,&ONE,&ONE,cwf_projection->descriptor,
			     &beta,
			     Ws,&ONE,&ONE,cwf_hopping->descriptor );

    /* Hop += Ws*exp(-ikRn) */

    k1 = T_KGrids1[kloop]; 
    k2 = T_KGrids2[kloop]; 
    k3 = T_KGrids3[kloop]; 

    tmp = weight_kpoint/sum_weights; 

    for ( l1=-(knum_i-1)/2; l1<=(knum_i-1)/2; l1++ ){

      ll1 = l1 + (knum_i-1)/2;

      for ( l2=-(knum_j-1)/2; l2<=(knum_j-1)/2; l2++ ){

        ll2 = l2 + (knum_j-1)/2;

	for ( l3=-(knum_k-1)/2; l3<=(knum_k-1)/2; l3++ ){

          ll3 = l3 + (knum_k-1)/2;

          kRn = k1*(double)l1 + k2*(double)l2 + k3*(double)l3;
	  si = tmp*sin(-2.0*PI*kRn);
	  co = tmp*cos(-2.0*PI*kRn);
 
	  for (i=0; i<cwf_hopping->local_rows; i++){
	    for (j=0; j<cwf_hopping->local_columns; j++){
	      ((double*)openmx_cwf_block_cell(&Hop,sp,ll1,ll2,ll3))[j*cwf_hopping->local_rows+i] += co*Ws[j*cwf_hopping->local_rows+i].r - si*Ws[j*cwf_hopping->local_rows+i].i;
	    }
	  }

	}      
      }      
    }      

    if (measure_time){
      dtime(&Etime);
      time68 += Etime - Stime;
    }

  } // if (own_calc_flag)

  /* freeing of arrays */


  /* mearuring elapsed time */

  if (measure_time){
    printf("myid0=%2d time61 =%15.12f\n",myid0,time61); 
    printf("myid0=%2d time62a=%15.12f\n",myid0,time62a); 
    printf("myid0=%2d time62b=%15.12f\n",myid0,time62b); 
    printf("myid0=%2d time62c=%15.12f\n",myid0,time62c); 
    printf("myid0=%2d time62d=%15.12f\n",myid0,time62d); 
    printf("myid0=%2d time62 =%15.12f\n",myid0,time62); 
    printf("myid0=%2d time63 =%15.12f\n",myid0,time63); 
    printf("myid0=%2d time64 =%15.12f\n",myid0,time64); 
    printf("myid0=%2d time65 =%15.12f\n",myid0,time65); 
    printf("myid0=%2d time66 =%15.12f\n",myid0,time66); 
    printf("myid0=%2d time67 =%15.12f\n",myid0,time67); 
    printf("myid0=%2d time68 =%15.12f\n",myid0,time68); 
  }

  dtime(&etime);
  return (etime-stime);

}


void Allocate_Free_Band_Col_CWF(OpenMXMemoryLog *memory_log, OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, OpenMXBandColCWFWorkspace *workspace,  int todo_flag,
				 int myworld2, 
				 MPI_Comm *MPI_CommWD2,
				 int n,
				 int MaxN,
                                 int TNum_CWFs,
                                 int knum_i, int knum_j, int knum_k)
{
  OpenMXCWFGrid *cwf_hopping=&grids->matrix[OPENMX_CWF_HOPPING_GRID];
  OpenMXCWFGrid *cwf_orbitals=&grids->matrix[OPENMX_CWF_ORBITALS_GRID];
  OpenMXCWFGrid *cwf_projection=&grids->matrix[OPENMX_CWF_PROJECTION_GRID];
  OpenMXCWFGrid *cwf_eigenvectors=&grids->matrix[OPENMX_CWF_EIGENVECTORS_GRID];

  int ZERO=0, ONE=1,info,myid2,numprocs2;
  int i,j,k,p,nblk_m,nblk_m2,wanA,spin,size_EVec1;
  double tmp,tmp1;

  /********************************************
   allocation of arrays 
   
   CWF1: TNum_CWFs x TNum_CWFs
   CWF2: n x TNum_CWFs
   CWF3: MaxN x TNum_CWFs 
   CWF4: n x MaxN
  ********************************************/

  if (todo_flag==1){

    /* get numprocs2 and myid2 */

    MPI_Comm_size(MPI_CommWD2[myworld2],&numprocs2);
    MPI_Comm_rank(MPI_CommWD2[myworld2],&myid2);

    /* CWF1: setting of BLACS for matrices in size of TNum_CWFs x TNum_CWFs */

    cwf_hopping->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_hopping->process_columns)==0) break;
      cwf_hopping->process_columns--;
    } while (cwf_hopping->process_columns>=2);
    cwf_hopping->process_rows = numprocs2/cwf_hopping->process_columns;

    /*
     For pzgesvd, it was noticed that the same 'nb' has to be used for Cs, Ws, and Vs.
     Otherwise, I encounterd an error. This is the reason why I used the same Nb as shown below.  
    */

    nblk_m = NBLK;
    while((nblk_m*cwf_hopping->process_rows>MaxN || nblk_m*cwf_hopping->process_columns>TNum_CWFs) && (nblk_m > 1)){ // the same as for CWF3
    //while((nblk_m*np_rows_CWF1>TNum_CWFs || nblk_m*np_cols_CWF1>TNum_CWFs) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_hopping->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_hopping->process_row = myid2/cwf_hopping->process_columns;
    cwf_hopping->process_column = myid2%cwf_hopping->process_columns;

    //na_rows_CWF1 = numroc_(&TNum_CWFs, &nblk_CWF1, &my_prow_CWF1, &ZERO, &np_rows_CWF1 ); 
    cwf_hopping->local_rows = numroc_(&MaxN, &cwf_hopping->block_size, &cwf_hopping->process_row, &ZERO, &cwf_hopping->process_rows );  // the same as for CWF3
    cwf_hopping->local_columns = numroc_(&TNum_CWFs, &cwf_hopping->block_size, &cwf_hopping->process_column, &ZERO, &cwf_hopping->process_columns );

    cwf_hopping->system_handle = Csys2blacs_handle(MPI_CommWD2[myworld2]);
    cwf_hopping->context = cwf_hopping->system_handle;

    Cblacs_gridinit(&cwf_hopping->context, "Row", cwf_hopping->process_rows, cwf_hopping->process_columns);

    MPI_Allreduce(&cwf_hopping->local_rows,&cwf_hopping->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_hopping->local_columns,&cwf_hopping->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_hopping->descriptor, &TNum_CWFs, &TNum_CWFs, &cwf_hopping->block_size, &cwf_hopping->block_size,
               &ZERO, &ZERO, &cwf_hopping->context, &cwf_hopping->local_rows,  &info);

    /* CWF2: setting of BLACS for matrices in size of n x TNum_CWFs */

    cwf_orbitals->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_orbitals->process_columns)==0) break;
      cwf_orbitals->process_columns--;
    } while (cwf_orbitals->process_columns>=2);
    cwf_orbitals->process_rows = numprocs2/cwf_orbitals->process_columns;

    nblk_m = NBLK;
    while((nblk_m*cwf_orbitals->process_rows>n || nblk_m*cwf_orbitals->process_columns>TNum_CWFs) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_orbitals->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_orbitals->context = cwf_hopping->system_handle;

    cwf_orbitals->process_row = myid2/cwf_orbitals->process_columns;
    cwf_orbitals->process_column = myid2%cwf_orbitals->process_columns;

    Cblacs_gridinit(&cwf_orbitals->context, "Row", cwf_orbitals->process_rows, cwf_orbitals->process_columns);

    cwf_orbitals->local_rows = numroc_(&n,         &cwf_orbitals->block_size, &cwf_orbitals->process_row, &ZERO, &cwf_orbitals->process_rows );
    cwf_orbitals->local_columns = numroc_(&TNum_CWFs, &cwf_orbitals->block_size, &cwf_orbitals->process_column, &ZERO, &cwf_orbitals->process_columns );

    MPI_Allreduce(&cwf_orbitals->local_rows, &cwf_orbitals->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_orbitals->local_columns, &cwf_orbitals->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_orbitals->descriptor, &n, &TNum_CWFs, &cwf_orbitals->block_size, &cwf_orbitals->block_size,
               &ZERO, &ZERO, &cwf_orbitals->context, &cwf_orbitals->local_rows,  &info);

    cwf_orbitals->descriptor[1] = cwf_hopping->descriptor[1];

    /* CWF3: setting of BLACS for matrices in size of MaxN x TNum_CWFs */

    cwf_projection->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_projection->process_columns)==0) break;
      cwf_projection->process_columns--;
    } while (cwf_projection->process_columns>=2);
    cwf_projection->process_rows = numprocs2/cwf_projection->process_columns;

    nblk_m = NBLK;
    while((nblk_m*cwf_projection->process_rows>MaxN || nblk_m*cwf_projection->process_columns>TNum_CWFs) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_projection->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_projection->context = cwf_hopping->system_handle;

    cwf_projection->process_row = myid2/cwf_projection->process_columns;
    cwf_projection->process_column = myid2%cwf_projection->process_columns;

    Cblacs_gridinit(&cwf_projection->context, "Row", cwf_projection->process_rows, cwf_projection->process_columns);

    cwf_projection->local_rows = numroc_(&MaxN,      &cwf_projection->block_size, &cwf_projection->process_row, &ZERO, &cwf_projection->process_rows );
    cwf_projection->local_columns = numroc_(&TNum_CWFs, &cwf_projection->block_size, &cwf_projection->process_column, &ZERO, &cwf_projection->process_columns );

    MPI_Allreduce(&cwf_projection->local_rows, &cwf_projection->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_projection->local_columns, &cwf_projection->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_projection->descriptor, &MaxN, &TNum_CWFs, &cwf_projection->block_size, &cwf_projection->block_size,
               &ZERO, &ZERO, &cwf_projection->context, &cwf_projection->local_rows,  &info);

    cwf_projection->descriptor[1] = cwf_hopping->descriptor[1];

    /*
    printf("GGG1 myid2=%2d MaxN=%2d TNum_CWFs=%2d nblk_CWF3=%2d na_rows_CWF3=%2d\n",
	   myid2,MaxN,TNum_CWFs,nblk_CWF3,na_rows_CWF3);
    */

    /* CWF4: setting of BLACS for matrices in size of n x MaxN */

    cwf_eigenvectors->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_eigenvectors->process_columns)==0) break;
      cwf_eigenvectors->process_columns--;
    } while (cwf_eigenvectors->process_columns>=2);
    cwf_eigenvectors->process_rows = numprocs2/cwf_eigenvectors->process_columns;

    nblk_m = NBLK;
    while((nblk_m*cwf_eigenvectors->process_rows>n || nblk_m*cwf_eigenvectors->process_columns>MaxN) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_eigenvectors->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_eigenvectors->context = cwf_hopping->system_handle;

    cwf_eigenvectors->process_row = myid2/cwf_eigenvectors->process_columns;
    cwf_eigenvectors->process_column = myid2%cwf_eigenvectors->process_columns;

    Cblacs_gridinit(&cwf_eigenvectors->context, "Row", cwf_eigenvectors->process_rows, cwf_eigenvectors->process_columns);

    cwf_eigenvectors->local_rows = numroc_(&n,    &cwf_eigenvectors->block_size, &cwf_eigenvectors->process_row, &ZERO, &cwf_eigenvectors->process_rows );
    cwf_eigenvectors->local_columns = numroc_(&MaxN, &cwf_eigenvectors->block_size, &cwf_eigenvectors->process_column, &ZERO, &cwf_eigenvectors->process_columns );

    MPI_Allreduce(&cwf_eigenvectors->local_rows, &cwf_eigenvectors->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_eigenvectors->local_columns, &cwf_eigenvectors->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_eigenvectors->descriptor, &n, &MaxN, &cwf_eigenvectors->block_size, &cwf_eigenvectors->block_size,
               &ZERO, &ZERO, &cwf_eigenvectors->context, &cwf_eigenvectors->local_rows, &info);

    cwf_eigenvectors->descriptor[1] = cwf_hopping->descriptor[1];

    /* C++ owns contiguous numeric storage; BLACS handles remain native. */
    workspace->WFs=OpenMX_Solver_ComplexView(scratch,"band-cwf:persistent:WFs",(size_t)SpinP_switch+1,(size_t)cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns+1);
    for (spin=0; spin<(SpinP_switch+1); spin++){
      for (i=0; i<(cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns+1); i++){
        openmx_solver_complex_matrix_row(&workspace->WFs,spin)[i]=Complex(0.0,0.0);
      }
    }
    workspace->Cs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Cs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Hs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Hs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Vs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Vs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Ws=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Ws",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->EVs_PAO=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:EVs_PAO",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    OpenMX_CWF_Blocks(scratch,"band-cwf:persistent:Hop",(size_t)SpinP_switch+1,knum_i,knum_j,knum_k,
        (size_t)cwf_hopping->maximum_rows*cwf_hopping->maximum_columns+1,sizeof(double),&workspace->Hop);
    for (spin=0; spin<(SpinP_switch+1); spin++)
    for (i=0; i<knum_i; i++)for (j=0; j<knum_j; j++)for (k=0; k<knum_k; k++){
      double *cell=(double*)openmx_cwf_block_cell(&workspace->Hop,spin,i,j,k);
      for (p=0; p<(cwf_hopping->maximum_rows*cwf_hopping->maximum_columns+1); p++)cell[p]=0.0;
    }

    /* save information of the memory usage */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: Cs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: Hs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: Vs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: Ws  ",sizeof(dcomplex)*cwf_projection->maximum_rows*cwf_projection->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: WFs ",sizeof(dcomplex)*cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: EVs_PAO",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col_CWF: Hop",sizeof(double)*(SpinP_switch+1)*knum_i*knum_j*knum_k*cwf_hopping->maximum_rows*cwf_hopping->maximum_columns);
    }

  }

  /********************************************
               freeing of arrays 
  ********************************************/

  if (todo_flag==2){

    /* freeing for BLACS */

    /* Numeric buffers drain on return from the enclosing invocation. */

    Cfree_blacs_system_handle(cwf_hopping->system_handle);
    Cblacs_gridexit(cwf_hopping->context);

    Cfree_blacs_system_handle(cwf_orbitals->system_handle);
    Cblacs_gridexit(cwf_orbitals->context);

    Cfree_blacs_system_handle(cwf_projection->system_handle);
    Cblacs_gridexit(cwf_projection->context);

    Cfree_blacs_system_handle(cwf_eigenvectors->system_handle);
    Cblacs_gridexit(cwf_eigenvectors->context);
  }

}


void Band_Dispersion_Col_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,  int nkpath, int *n_perk, double ***kpath, char ***kname,
                              int TNum_CWFs, const OpenMXCWFBlocks *TB_Hopping,
                              int knum_i, int knum_j, int knum_k, MPI_Comm mpi_comm_level5 ) 
{
  OpenMXCWFGrid *cwf_band=&grids->matrix[OPENMX_CWF_BAND_GRID];

  int i,j,k,ik,l,l1,l2,l3,ll1,ll2,ll3;
  int spin,spinsize,i_perk,id;
  double time0,k1,k2,k3;
  dcomplex *Hs,*Cs;
  OpenMXCWFBlocks *EigenVal;
  double kRn,si,co;
  double TStime,TEtime, SiloopTime,EiloopTime;
  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  int numprocs,myid;

  char file_Band[YOUSO10];
  FILE *fp_Band;
  char buf[fp_bsize];          /* setvbuf */

  /* MPI */
  MPI_Comm_size(mpi_comm_level5,&numprocs);
  MPI_Comm_rank(mpi_comm_level5,&myid);
  MPI_Barrier(mpi_comm_level5);
  
  /* d */
  if (myid==Host_ID && 0<level_stdout){
    printf("Band_Dispersion_Col_CWF starts.\n");fflush(stdout);
  }  
  
  dtime(&TStime);
  
  /****************************************************
                 allocation of arrays
  ****************************************************/

  if      (SpinP_switch==0){ spinsize=1; }
  else if (SpinP_switch==1){ spinsize=2; }
  else if (SpinP_switch==3){ spinsize=1; } 

  EigenVal=OpenMX_CWF_PathValues(scratch,nkpath,n_perk,spinsize,TNum_CWFs);
  Hs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:dispersion:Hs",
      (size_t)cwf_band->maximum_rows*cwf_band->maximum_columns+1);
  Cs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:dispersion:Cs",
      (size_t)cwf_band->maximum_rows*cwf_band->maximum_columns+1);

  /* show the kpaths */

  if (myid==Host_ID && 0<level_stdout){
    printf("kpath\n");
    for (ik=1;ik<=nkpath; ik++) {
      printf("%d (%18.15f %18.15f %18.15f)->(%18.15f %18.15f %18.15f)\n", ik,
              kpath[ik][1][1],kpath[ik][1][2],kpath[ik][1][3],
              kpath[ik][2][1],kpath[ik][2][2],kpath[ik][2][3]);fflush(stdout);
    }
  }

  /****************************************************
       start the calculation of band dispersion
  ****************************************************/

  dtime(&SiloopTime);

  /* setting for ELPA */

  MPI_Comm_split(mpi_comm_level5,cwf_band->process_column,cwf_band->process_row,&mpi_comm_rows);
  MPI_Comm_split(mpi_comm_level5,cwf_band->process_row,cwf_band->process_column,&mpi_comm_cols);
        
  mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
  mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

  /* start of the loops of ik and i_perk */

  for (ik=1; ik<=nkpath; ik++) {
    for (i_perk=1; i_perk<=n_perk[ik]; i_perk++) {

      id=1;
      k1 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);
      id=2;
      k2 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);
      id=3;
      k3 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);

      for (spin=0; spin<spinsize; spin++){

        /* initialize Hs */

        for (i=0; i<cwf_band->local_rows*cwf_band->local_columns; i++){ Hs[i].r = 0.0; Hs[i].i = 0.0; }

        /* make the Hamiltonian */

	for ( l1=-(knum_i-1)/2; l1<=(knum_i-1)/2; l1++ ){
	  ll1 = l1 + (knum_i-1)/2;

	  for ( l2=-(knum_j-1)/2; l2<=(knum_j-1)/2; l2++ ){
	    ll2 = l2 + (knum_j-1)/2;

	    for ( l3=-(knum_k-1)/2; l3<=(knum_k-1)/2; l3++ ){
	      ll3 = l3 + (knum_k-1)/2;

	      kRn = k1*(double)l1 + k2*(double)l2 + k3*(double)l3;
	      si = sin(2.0*PI*kRn);
	      co = cos(2.0*PI*kRn);

              for (i=0; i<cwf_band->local_rows; i++){
		for (j=0; j<cwf_band->local_columns; j++){

                  Hs[j*cwf_band->local_rows+i].r += co*((double*)openmx_cwf_block_cell(TB_Hopping,spin,ll1,ll2,ll3))[j*cwf_band->local_rows+i];
                  Hs[j*cwf_band->local_rows+i].i += si*((double*)openmx_cwf_block_cell(TB_Hopping,spin,ll1,ll2,ll3))[j*cwf_band->local_rows+i];

		} // j
	      } // i

	    } // l3
	  } // l2
	} // l1

        /* diagonalize the Hamiltonian */

        if (scf_eigen_lib_flag==1){
  
          F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
          ( &TNum_CWFs, &TNum_CWFs, Hs, &cwf_band->local_rows, &OpenMX_CWF_PathRow(EigenVal,ik,i_perk,spin)[0],
            Cs, &cwf_band->local_rows, &cwf_band->block_size, &mpi_comm_rows_int, &mpi_comm_cols_int );
	}   

        else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=TNum_CWFs
                 && cwf_band->local_rows==TNum_CWFs && cwf_band->local_columns==TNum_CWFs){
          OpenMX_GpuSolver_DenseZheevx_0based(Hs,Cs,&OpenMX_CWF_PathRow(EigenVal,ik,i_perk,spin)[0],
                                             TNum_CWFs,TNum_CWFs,
#if OPENMX_GPU_HIP
                                             "Band_DFT_Col_CWF CWF-band Hamiltonian GPU solver");
#else
                                             "Band_DFT_Col_CWF CWF-band Hamiltonian GPUSOLVER");
#endif
        }

        else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){
  
#ifndef kcomp
	  int mpiworld;
	  mpiworld = MPI_Comm_c2f(mpi_comm_level5);
	  F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	    ( &TNum_CWFs, &TNum_CWFs, Hs, &cwf_band->local_rows, &OpenMX_CWF_PathRow(EigenVal,ik,i_perk,spin)[0], Cs,
              &cwf_band->local_rows, &cwf_band->block_size, &cwf_band->local_columns,
	      &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#endif

	} 

      } // spin
    } // i_perk
  } // ik

  /* freeing of the setting for ELPA */

  MPI_Comm_free(&mpi_comm_rows);
  MPI_Comm_free(&mpi_comm_cols);

  /****************************************************
                    write a file 
  ****************************************************/

  if (myid==Host_ID) {

    strcpy(file_Band,".CWF.Band");
    fnjoint(filepath,filename,file_Band);  

    if ((fp_Band = fopen(file_Band,"w"))==NULL) {

#ifdef xt3
      setvbuf(fp_Band,buf,_IOFBF,fp_bsize);  /* setvbuf */
#endif

      printf("<Band_DFT_kpath> can not open a file (%s)\n",file_Band);
      return;
    }

    fprintf(fp_Band," %d  %d  %18.15f\n",TNum_CWFs,SpinP_switch,chemical->chemical_potential);
    for (i=1;i<=3;i++) 
      for (j=1;j<=3;j++) {
	fprintf(fp_Band,"%18.15f ", rtv[i][j]);
      }
    fprintf(fp_Band,"\n");
    fprintf(fp_Band,"%d\n",nkpath);
    for (i=1;i<=nkpath;i++) {
      fprintf(fp_Band,"%d %18.15f %18.15f %18.15f  %18.15f %18.15f %18.15f  %s %s\n",
	      n_perk[i],
	      kpath[i][1][1], kpath[i][1][2], kpath[i][1][3],
	      kpath[i][2][1], kpath[i][2][2], kpath[i][2][3],
	      kname[i][1],kname[i][2]);
    }

    for (ik=1; ik<=nkpath; ik++) {
      for (i_perk=1; i_perk<=n_perk[ik]; i_perk++) {

        id=1;
        k1 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);
        id=2;
        k2 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);
        id=3;
        k3 = OpenMX_CWF_PathCoordinate(kpath[ik][1][id],kpath[ik][2][id],i_perk,n_perk[ik]);

        for (spin=0; spin<=SpinP_switch; spin++){

	  fprintf(fp_Band,"%d %18.15f %18.15f %18.15f\n", TNum_CWFs,k1,k2,k3);

	  for (l=0; l<TNum_CWFs; l++) {
	    fprintf(fp_Band,"%18.15f ",OpenMX_CWF_PathRow(EigenVal,ik,i_perk,spin)[l]);
	  }
	  fprintf(fp_Band  ,"\n");
	}
      }
    }

    fclose(fp_Band);

  } /* if (myid==Host_ID) */
  
  /* elapsed time */
  dtime(&TEtime);
}


void Save_EVec_CWF2W90( char *mode, char *fname, 
                        double *RealEVec, dcomplex *CompEVec, 
                        dcomplex *Full_EVec, 
                        int n, int MinN, int MaxN, int myid2, int numprocs2, 
                        int *is2, int *ie2, MPI_Comm comm )
{
  int i,j,is,ie,NN,NS;
  FILE *fp;

  NN = MaxN - MinN + 1;
  NS = (MinN-1)*n;

  /* initialize Full_EVec */

  for (i=0; i<n*MaxN; i++){
    Full_EVec[i] = Complex(0.0,0.0); 
  } 

  /* set parameters */

  is = is2[myid2] - 1;
  ie = ie2[myid2] - 1;

  /* store data in Full_EVec */

  if (strcasecmp(mode,"comp")==0){

    for (i=is; i<=ie; i++){
      for (j=0; j<n; j++){
	Full_EVec[i*n+j] = CompEVec[(i-is)*n+j];
      }
    }
  }

  else if (strcasecmp(mode,"real")==0){

    for (i=is; i<=ie; i++){
      for (j=0; j<n; j++){
	Full_EVec[i*n+j].r = RealEVec[(i-is)*n+j];
	Full_EVec[i*n+j].i = 0.0;
      }
    }
  }

  /* Allreduce Full_EVec, which is n x MaxN in size. */

  MPI_Allreduce( MPI_IN_PLACE, &Full_EVec[NS], 2*NN*n, MPI_DOUBLE, MPI_SUM, comm );

  /* save Full_EVec */

  if (myid2==0){ 

    if ((fp = fopen(fname,"wb")) != NULL){

      fwrite(&Full_EVec[NS],sizeof(dcomplex),NN*n,fp);

      /* fclose(fp) */
      fclose(fp);
    }
    else{
      printf("Failure of saving %s\n",fname);fflush(stdout);
    }
  }
}


void Save_EIGENVAL_CWF2W90( char *fname, double *EIGEN, int MinN, int MaxN, int myid2)
{
  int i,j,is,ie,NN;
  FILE *fp;

  NN = MaxN - MinN + 1;

  if (myid2==0){ 
    if ((fp = fopen(fname,"wb")) != NULL){

      fwrite(&EIGEN[MinN],sizeof(dcomplex),NN,fp);

      /* fclose(fp) */
      fclose(fp);
    }
    else{
      printf("Failure of saving %s\n",fname);fflush(stdout);
    }
  }
}


void Save_Projection_Matrix(char *mode,
			    char *fn,
			    double *RealA,
			    dcomplex *CompA,
			    dcomplex *Full_EVec, 
			    int MinN, int MaxN, 
			    int TNum_CWFs,
			    int nblk_CWF3, 
			    int na_rows_CWF3, int na_cols_CWF3,
			    int np_rows_CWF3, int np_cols_CWF3,
			    int my_prow_CWF3, int my_pcol_CWF3,
			    MPI_Comm comm)
{
  FILE *fp;
  int i,j,ig,jg,myid;
  int NN = MaxN - MinN + 1;
  int NS = (MinN-1)*TNum_CWFs;

  /* MPI */
 
  MPI_Comm_rank(comm, &myid);

  /* initialize Full_EVec */

  for (i=0; i<MaxN*TNum_CWFs; i++){
    Full_EVec[i] = Complex(0.0,0.0);  
  }

  /* set Full_EVec */

  for (i=0; i<na_rows_CWF3; i++){  // state

    ig = np_rows_CWF3*nblk_CWF3*((i)/nblk_CWF3) + (i)%nblk_CWF3
      + ((np_rows_CWF3+my_prow_CWF3)%np_rows_CWF3)*nblk_CWF3;

    for (j=0; j<na_cols_CWF3; j++){ // CWF

      jg = np_cols_CWF3*nblk_CWF3*((j)/nblk_CWF3) + (j)%nblk_CWF3 
	+ ((np_cols_CWF3+my_pcol_CWF3)%np_cols_CWF3)*nblk_CWF3;

      if (strcasecmp(mode,"comp")==0){
        Full_EVec[ig*TNum_CWFs+jg] = CompA[j*na_rows_CWF3+i];
      }
      else if (strcasecmp(mode,"real")==0){
        Full_EVec[ig*TNum_CWFs+jg].r = RealA[j*na_rows_CWF3+i];
        Full_EVec[ig*TNum_CWFs+jg].i = 0.0;
      }
    }
  }

  /* MPI_Allreduce of Full_EVec */

  MPI_Allreduce( MPI_IN_PLACE, &Full_EVec[NS], 2*NN*TNum_CWFs, MPI_DOUBLE, MPI_SUM, comm );

  /* saving Full_EVec
     Full_EVec is TNum_CWFs x MaxN in size.
  */

  if (myid==0){
  
    if ((fp = fopen(fn,"wb")) != NULL){

      fwrite(&Full_EVec[NS],sizeof(dcomplex),NN*TNum_CWFs,fp);

      /* fclose(fp) */
      fclose(fp);
    }
    else{
      printf("Failure of saving %s\n",fn);fflush(stdout);
    }
  }
}

