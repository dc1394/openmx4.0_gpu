#include "openmx_gpu_backend.h"
#include "openmx_gpu_blas.h"
#include "openmx_gpu_complex.h"
#include "openmx_gpu_device.h"
#include "openmx_gpu_runtime.h"
#include "openmx_gpu_solver.h"
#include "openmx_gpu_error.h"
/**********************************************************************
  Band_DFT_NonCol_CWF.c:

     Band_DFT_NonCol_CWF.c is a subroutine to calculate closest Wannier 
     functions to a given set of orbials in the band calculation 
     based on the non-collinear DFT.

  Log of Band_DFT_NonCol_CWF.c:

     09/June/2023  Released by T. Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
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


extern double complex ***CWF_Guiding_MOs_NC;
extern double complex ******CWF_Coef_NC;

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


void Save_EVec_CWF2W90( char *mode, char *fname, 
                        double *RealEVec, dcomplex *CompEVec, 
                        dcomplex *Full_EVec, 
                        int n, int MinN, int MaxN, int myid2, int numprocs2, 
                        int *is2, int *ie2, MPI_Comm comm );

void Save_EIGENVAL_CWF2W90( char *fname, double *EIGEN, int MinN, int MaxN, int myid2);

void solve_evp_complex_( int *n2, int *MaxN, dcomplex *Hs2, int *na_rows2_1, double *a, dcomplex *Cs2, int *na_rows2_2, 
                         int *nblk2, int *mpi_comm_rows_int, int *mpi_comm_cols_int );

void elpa_solve_evp_complex_2stage_double_impl_( int *n2, int *MaxN, dcomplex *Hs2, int *na_rows2_1, double *a, dcomplex *Cs2, 
                                                 int *na_rows2_2, int *nblk2, int *na_cols2, 
                                                 int *mpi_comm_rows_int, int *mpi_comm_cols_int, int *mpiworld );


static void Construct_Band_Ms(OpenMXSolverInvocation *scratch, int cpx_flag, double ****Mat, double *M1, dcomplex *Ms,
                               int *MP, double k1, double k2, double k3);


void AllocateArrays_NonCol_QAO2();
void FreeArrays_NonCol_QAO2();
double Calc_Hybrid_AO_NonCol( double ****OLP0, double *****Hks, double *****CDM , const OpenMXElectronicViews *electronic);
double Calc_MO_in_Bulk_NonCol(const OpenMXChemicalPotentials *chemical,  double *****CDM, double *****iCDM , const OpenMXElectronicViews *electronic);

/* Borrowed views: one enclosing C++ invocation owns every numeric buffer. */
typedef struct {
  dcomplex *Cs,*Hs,*Vs,*Ws,*EVs_PAO;
  dcomplex *WFs;
  OpenMXCWFBlocks Hop;
} OpenMXBandNonColCWFWorkspace;

static void Band_Dispersion_NonCol_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,  int nkpath, int *n_perk, double ***kpath, char ***kname,
					int TNum_CWFs, const OpenMXCWFBlocks *TB_Hopping,
					int knum_i, int knum_j, int knum_k, MPI_Comm mpi_comm_level5 );

static double Calc_CWF_Band_NonCol(OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, OpenMXBandNonColCWFWorkspace *workspace, const OpenMXChemicalPotentials *chemical,
				   char *mode,
				   int own_calc_flag,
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
				   int n2,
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
				   int *order_GA );


static void Allocate_Free_Band_NonCol_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, OpenMXBandNonColCWFWorkspace *workspace,  int todo_flag,
					   int myworld2, 
					   MPI_Comm *MPI_CommWD2,
					   int n2,
					   int MaxN,
					   int TNum_CWFs,
					   int knum_i, int knum_j, int knum_k);


#pragma GCC optimize("O2")
typedef struct {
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
  dcomplex *Hs11;
  dcomplex *Hs22;
  dcomplex *Hs12;
  dcomplex **EVec1;
  dcomplex *Ss;
  dcomplex *Cs;
  dcomplex *Hs;
  dcomplex *Ss2;
  dcomplex *Cs2;
  dcomplex *Hs2;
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
} BandNonColCWFArguments;

static double Band_DFT_NonCol_CWF_owned(OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,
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
		    dcomplex *Hs11,
		    dcomplex *Hs22,
		    dcomplex *Hs12,
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    dcomplex *Ss2,
		    dcomplex *Cs2,
                    dcomplex *Hs2,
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

static int BandNonColCWFOperation(OpenMXSolverInvocation *scratch,void *opaque,double *result)
{
  const BandNonColCWFArguments *a=(const BandNonColCWFArguments*)opaque;
  *result=Band_DFT_NonCol_CWF_owned(a->grids, a->cwf_values, scratch, a->chemical, a->SCF_iter, a->knum_i, a->knum_j, a->knum_k, a->SpinP_switch, a->nh, a->ImNL, a->CntOLP, a->CDM, a->EDM, a->Eele0, a->Eele1, a->MP, a->order_GA, a->ko, a->koS, a->EIGEN, a->H1, a->Hs11, a->Hs22, a->Hs12, a->EVec1, a->Ss, a->Cs, a->Hs, a->Ss2, a->Cs2, a->Hs2, a->k_op, a->T_k_op, a->T_k_ID, a->T_KGrids1, a->T_KGrids2, a->T_KGrids3, a->myworld1, a->NPROCS_ID1, a->Comm_World1, a->NPROCS_WD1, a->Comm_World_StartID1, a->MPI_CommWD1, a->myworld2, a->NPROCS_ID2, a->NPROCS_WD2, a->Comm_World2, a->Comm_World_StartID2, a->MPI_CommWD2, a->nkpath, a->n_perk, a->kpath, a->kname, a->electronic);
  return 1;
}

double Band_DFT_NonCol_CWF(OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, const OpenMXChemicalPotentials *chemical,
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
		    dcomplex *Hs11,   
		    dcomplex *Hs22,   
		    dcomplex *Hs12,   
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    dcomplex *Ss2,
		    dcomplex *Cs2,
                    dcomplex *Hs2,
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
  BandNonColCWFArguments arguments={grids, cwf_values, chemical, SCF_iter, knum_i, knum_j, knum_k, SpinP_switch, nh, ImNL, CntOLP, CDM, EDM, Eele0, Eele1, MP, order_GA, ko, koS, EIGEN, H1, Hs11, Hs22, Hs12, EVec1, Ss, Cs, Hs, Ss2, Cs2, Hs2, k_op, T_k_op, T_k_ID, T_KGrids1, T_KGrids2, T_KGrids3, myworld1, NPROCS_ID1, Comm_World1, NPROCS_WD1, Comm_World_StartID1, MPI_CommWD1, myworld2, NPROCS_ID2, NPROCS_WD2, Comm_World2, Comm_World_StartID2, MPI_CommWD2, nkpath, n_perk, kpath, kname, electronic};
  return OpenMX_Solver_Run(BandNonColCWFOperation,&arguments);
}

static double Band_DFT_NonCol_CWF_owned(OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,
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
		    dcomplex *Hs11,
		    dcomplex *Hs22,
		    dcomplex *Hs12,
		    dcomplex **EVec1,
		    dcomplex *Ss,
		    dcomplex *Cs,
                    dcomplex *Hs,
		    dcomplex *Ss2,
		    dcomplex *Cs2,
                    dcomplex *Hs2,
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
  OpenMXBandNonColCWFWorkspace workspace={0};
  double *****ParDM=electronic->ParDM;
  double *****iParDM=electronic->iParDM;

  static int firsttime=1;
  int i,j,k,l,m,n,n2,p,wan,MaxN,MinN,i0,ks;
  int i1,i1s,j1,ia,jb,lmax,po,po1,spin;
  int num2,RnB,l1,l2,l3,loop_num,ns,ne;
  int ct_AN,h_AN,wanA,tnoA,wanB,tnoB;
  int MA_AN,GA_AN,Anum,num_kloop0,max_num_kloop0;
  int T_knum,S_knum,E_knum,kloop,kloop0;
  double av_num,lumos;
  double time0;
  int LB_AN,GB_AN,Bnum;
  double k1,k2,k3,Fkw;
  double sum,sumi,sum_weights;
  double Num_State;
  double My_Num_State;
  double FermiF;
  double tmp,tmp1,eig,kw,EV_cut0;
  double e,b0,b1,e0,e1,weight;
  double x,Dnum,Dnum2,AcP,ChemP_MAX,ChemP_MIN;
  int *is1,*ie1;
  int *is2,*ie2;
  int *My_NZeros;
  int *SP_NZeros;
  int *SP_Atoms;
  int size_H1;

  int all_knum; 
  dcomplex Ctmp1,Ctmp2;
  int ii,ij,ik;
  int BM,BN,BK;
  double u2,v2,uv,vu;
  double d1,d2;
  double My_Eele1[2]; 
  double TZ,dum,sumE,kRn,si,co;
  double Resum,ResumE,Redum,Redum2;
  double Imsum,ImsumE,Imdum,Imdum2;
  double TStime,TEtime,SiloopTime,EiloopTime;
  double Stime,Etime,Stime0,Etime0;
  double x_cut=60.0,in0,in1,out0,out1;
  double My_Eele0[2];

  char file_EV[YOUSO10];
  FILE *fp_EV;
  char buf[fp_bsize];          /* setvbuf */

  int AN,Rn;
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
  double time10,time11,time12,time13;

  /* for OpenMP */
  int OMPID,Nthrds,Nprocs;

  FILE* file;
  char* BUF[1000];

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

  for (spin=0; spin<1; spin++){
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
  time13 = 0.0;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);
  MPI_Barrier(mpi_comm_level1);

  Num_Comm_World1 = 1;

  /* show the message */

  if (myid0==0){
    printf("\n<Calculation of Closest Wannier Functions>\n");   
  }

  /*********************************************** 
       for pallalel calculations in myworld1
  ***********************************************/

  MPI_Comm_size(MPI_CommWD1[myworld1],&numprocs1);
  MPI_Comm_rank(MPI_CommWD1[myworld1],&myid1);

  /*******************************************************
    calculation of atomic, hybrid, or molecular orbitals
  *******************************************************/

  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){
    AllocateArrays_NonCol_QAO2();
    time1 = Calc_Hybrid_AO_NonCol(CntOLP, nh, CDM, electronic);
  }

  else if (CWF_Guiding_Orbital==3){
    time1 = Calc_MO_in_Bulk_NonCol(chemical, ParDM,iParDM, electronic);
  }

  /****************************************************
         find the number of basis functions, n
  ****************************************************/

  n = 0;
  for (i=1; i<=atomnum; i++){
    wanA  = WhatSpecies[i];
    n += Spe_Total_CNO[wanA];
  }
  n2 = n*2;

  /* GPU dispatch (added by H.Kawai): assign CUDA/OpenACC device when GPUSOLVER is requested */
  if (scf_eigen_lib_flag == GPUSOLVER && n2 >= GPU_CPU_SWITCH_NUM) {
      OpenMXGpuBindRank();
      OpenMXOffloadBindRank();
  }

  /****************************************************
            calculate the total core charge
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
    for (i=n2; 1<=i; i--){
      e = EIGEN[0][0][i] - chemical->chemical_potential;
      out1 = CWF_disentangling_Erange[3];
      if (e<out1) break;
    }
    MaxN = i; 

    /* find MinN */
    for (i=1; i<=n2; i++){
      e = EIGEN[0][0][i] - chemical->chemical_potential;
      out0 = CWF_disentangling_Erange[0];
      if (out0<e) break;
    }
    MinN = i;

    TNum_PAOs = n;
    TNum_PAOs2 = n2;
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
    TNum_PAOs2 = n2;
    MinN = 1;
    MaxN = n2;
    Num_KS_states_CWF = MaxN;
  }

  /***********************************************
     allocation of arrays
  ***********************************************/

  My_NZeros = OpenMX_Solver_Int(scratch,"band-cwf:public:My_NZeros",(size_t)numprocs0);
  SP_NZeros = OpenMX_Solver_Int(scratch,"band-cwf:public:SP_NZeros",(size_t)numprocs0);
  SP_Atoms = OpenMX_Solver_Int(scratch,"band-cwf:public:SP_Atoms",(size_t)numprocs0);

  if (way_of_kpoint==1){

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
  } // end of if (way_of_kpoint==1)

  /***********************************************
         k-points by a Gamma-centered mesh
  ***********************************************/
  
  else if (way_of_kpoint==3){
    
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
  } // end of else if (way_of_kpoint==3)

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

  if (numprocs1<T_knum){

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

  /****************************************************
   find all_knum
   if (all_knum==1), all the calculation will be made 
   by the first diagonalization loop, and the second 
   diagonalization will be skipped. 
  ****************************************************/

  MPI_Allreduce(&num_kloop0, &all_knum, 1, MPI_INT, MPI_PROD, mpi_comm_level1);
  MPI_Allreduce(&num_kloop0, &max_num_kloop0, 1, MPI_INT, MPI_MAX, mpi_comm_level1);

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

  for(i=0; i<na_rows2; i++){

    ig = np_rows2*nblk2*((i)/nblk2) + (i)%nblk2 + ((np_rows2+my_prow2)%np_rows2)*nblk2 + 1;

    po = 0;
    for (ID=0; ID<numprocs2; ID++){
      if (is2[ID]<=ig && ig <=ie2[ID]){
	po = 1;
	ID0 = ID;
	break;
      }
    }

    if (po==1) Num_Snd_EV[ID0] += na_cols2;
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
    Full_EVec = OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:public:Full_EVec",(size_t)MaxN*n2);
  }  

  /****************************************************
                      PrintMemory
  ****************************************************/

  if (firsttime && memoryusage_fileout) {
  PrintMemory("Band_DFT_NonCol: My_NZeros", sizeof(int)*numprocs0,NULL);
  PrintMemory("Band_DFT_NonCol: SP_NZeros", sizeof(int)*numprocs0,NULL);
  PrintMemory("Band_DFT_NonCol: SP_Atoms", sizeof(int)*numprocs0,NULL);
  PrintMemory("Band_DFT_NonCol: is1", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: ie1", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: is2", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: ie2", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: Num_Snd_EV", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: Num_Rcv_EV", sizeof(int)*numprocs2,NULL);
  PrintMemory("Band_DFT_NonCol: index_Snd_i", sizeof(int)*Max_Num_Snd_EV,NULL);
  PrintMemory("Band_DFT_NonCol: index_Snd_j", sizeof(int)*Max_Num_Snd_EV,NULL);
  PrintMemory("Band_DFT_NonCol: EVec_Snd", sizeof(double)*Max_Num_Snd_EV*2,NULL);
  PrintMemory("Band_DFT_NonCol: index_Rcv_i", sizeof(int)*Max_Num_Rcv_EV,NULL);
  PrintMemory("Band_DFT_NonCol: index_Rcv_j", sizeof(int)*Max_Num_Rcv_EV,NULL);
  PrintMemory("Band_DFT_NonCol: EVec_Rcv", sizeof(double)*Max_Num_Rcv_EV*2,NULL);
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
     allocation of arrays for Calc_CWF_Band_NonCol
  ****************************************************/

  Calc_CWF_Band_NonCol(grids, cwf_values, scratch, &workspace, chemical,  "allocate", 0, kloop,knum_i,knum_j,knum_k,
			T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
			myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
			is2,ie2,MP,n2,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                        Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
			CntOLP,EIGEN,EVec1,Full_EVec,nkpath, n_perk, kpath, kname,
                        H1, order_GA );

  /****************************************************
                      start kloop
  ****************************************************/

  for (kloop0=0; kloop0<max_num_kloop0; kloop0++){

    /* get k1, k2, and k3 */

    if (kloop0<num_kloop0){

      kloop = S_knum + kloop0;
      k1 = T_KGrids1[kloop];
      k2 = T_KGrids2[kloop];
      k3 = T_KGrids3[kloop];
    }

    if (measure_time) dtime(&Stime);

    /* make Cs */

    for(i=0; i<na_rows*na_cols; i++){ Cs[i] = Complex(0.0,0.0);}
    Construct_Band_Ms(scratch,0,CntOLP,H1,Cs,MP,k1,k2,k3);

    /* diagonalize Cs */

    MPI_Comm_split(MPI_CommWD2[myworld2],my_pcol,my_prow,&mpi_comm_rows);
    MPI_Comm_split(MPI_CommWD2[myworld2],my_prow,my_pcol,&mpi_comm_cols);

    mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
    mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

    if (scf_eigen_lib_flag==1 || (numprocs2<5 && scf_eigen_lib_flag!=GPUSOLVER)){
      F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	( &n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int );
    }

    else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=n2 && na_rows==n && na_cols==n){
#if OPENMX_GPU_HIP
      OpenMX_GpuSolver_DenseZheevx_1based(Cs,Ss,ko,n,n,"Band_DFT_NonCol_CWF overlap GPU solver");
#else
      OpenMX_GpuSolver_DenseZheevx_1based(Cs,Ss,ko,n,n,"Band_DFT_NonCol_CWF overlap GPUSOLVER");
#endif
    }

    else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){

#ifndef kcomp
      int mpiworld;
      mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
      F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	( &n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &na_cols, 
	  &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#else
      F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	( &n, &n, Cs, &na_rows, &ko[1], Ss, &na_rows, &nblk, &mpi_comm_rows_int, &mpi_comm_cols_int );
#endif
	  
    }

    MPI_Comm_free(&mpi_comm_rows);
    MPI_Comm_free(&mpi_comm_cols);

    /* print to the standard output */

    if (3<=level_stdout){
      printf(" myid0=%2d kloop %2d  k1 k2 k3 %10.6f %10.6f %10.6f\n",
	     myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
      for (i=1; i<=n; i++){
	printf("  Eigenvalues of OLP  %2d  %15.12f\n",i,ko[i]);
      }
    }

    /* minus eigenvalues to 1.0e-10 */

    for (l=1; l<=n; l++){
      if (ko[l]<1.0e-10) ko[l] = 1.0e-10;
      ko[l] = 1.0/sqrt(ko[l]);
    }

    /* calculate S*1/sqrt(ko) */

    for(i=0; i<na_rows; i++){
      for(j=0; j<na_cols; j++){
	jg = np_cols*nblk*((j)/nblk) + (j)%nblk + ((np_cols+my_pcol)%np_cols)*nblk + 1;
	Ss[j*na_rows+i].r = Ss[j*na_rows+i].r*ko[jg];
	Ss[j*na_rows+i].i = Ss[j*na_rows+i].i*ko[jg];
      }
    }

    /* make Ss2 */

    Overlap_Band_NC_Ss2( Ss, Ss2, MPI_CommWD2[myworld2] );

    /******************************************************************************
        transformation of H with Ss

        in case of SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0 
                 && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0
 
        H[i    ][j    ].r = RH[0];
        H[i    ][j    ].i = 0.0;
        H[i+NUM][j+NUM].r = RH[1];
        H[i+NUM][j+NUM].i = 0.0;
        H[i    ][j+NUM].r = RH[2];
        H[i    ][j+NUM].i = RH[3];

        in case of SO_switch==1 or Hub_U_switch==1 or 1<=Constraint_NCS_switch 
                 or Zeeman_NCS_switch==1 or Zeeman_NCO_switch==1 

        H[i    ][j    ].r = RH[0];  
        H[i    ][j    ].i = IH[0];
        H[i+NUM][j+NUM].r = RH[1];
        H[i+NUM][j+NUM].i = IH[1];
        H[i    ][j+NUM].r = RH[2];
        H[i    ][j+NUM].i = RH[3] + IH[2];
    ******************************************************************************/

    /* set Hs */

    for(i=0; i<na_rows*na_cols; i++){
      Hs11[i] = Complex(0.0,0.0);
      Hs22[i] = Complex(0.0,0.0);
      Hs12[i] = Complex(0.0,0.0);
    }

    Construct_Band_Ms(scratch,0,nh[0],  H1, Hs11,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,0,nh[1],  H1, Hs22,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,0,nh[2],  H1, Hs12,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,1,nh[3],  H1, Hs12,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,1,ImNL[0],H1, Hs11,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,1,ImNL[1],H1, Hs22,MP,k1,k2,k3);
    Construct_Band_Ms(scratch,1,ImNL[2],H1, Hs12,MP,k1,k2,k3);

    Hamiltonian_Band_NC_Hs2( Hs11, Hs22, Hs12, Hs2, MPI_CommWD2[myworld2] );

    /* set H1 and order_GA */

    size_H1 = Get_OneD_HS_Col(1, CntOLP, H1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

    /* if (kloop0<num_kloop0) perform the calculation */

    if (kloop0<num_kloop0){

      /* S^t x Hs11 x S */

      for (i=0; i<na_rows*na_cols; i++) Cs[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"A");
      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs11,&ONE,&ONE,descH,Ss,&ONE,&ONE,descS,&beta,Cs,&ONE,&ONE,descC);

      for (i=0; i<na_rows*na_cols; i++) Hs11[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"C");
      F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descS,Cs,&ONE,&ONE,descC,&beta,Hs11,&ONE,&ONE,descH);

      /* S^t x Hs12 x S */

      for (i=0; i<na_rows*na_cols; i++) Cs[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"A");
      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs12,&ONE,&ONE,descH,Ss,&ONE,&ONE,descS,&beta,Cs,&ONE,&ONE,descC);

      for (i=0; i<na_rows*na_cols; i++) Hs12[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"C");
      F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descS,Cs,&ONE,&ONE,descC,&beta,Hs12,&ONE,&ONE,descH);

      /* S^t x Hs22 x S */

      for (i=0; i<na_rows*na_cols; i++) Cs[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"A");
      F77_NAME(pzgemm,PZGEMM)("N","N",&n,&n,&n,&alpha,Hs22,&ONE,&ONE,descH,Ss,&ONE,&ONE,descS,&beta,Cs,&ONE,&ONE,descC);

      for (i=0; i<na_rows*na_cols; i++) Hs22[i] = Complex(0.0,0.0);

      Cblacs_barrier(ictxt1,"C");
      F77_NAME(pzgemm,PZGEMM)("C","N",&n,&n,&n,&alpha,Ss,&ONE,&ONE,descS,Cs,&ONE,&ONE,descC,&beta,Hs22,&ONE,&ONE,descH);

      /****************************************************
	 diagonalize the transformed H
      ****************************************************/

      Hamiltonian_Band_NC_Hs2( Hs11, Hs22, Hs12, Hs2, MPI_CommWD2[myworld2] );

      MPI_Comm_split(MPI_CommWD2[myworld2],my_pcol2,my_prow2,&mpi_comm_rows);
      MPI_Comm_split(MPI_CommWD2[myworld2],my_prow2,my_pcol2,&mpi_comm_cols);

      mpi_comm_rows_int = MPI_Comm_c2f(mpi_comm_rows);
      mpi_comm_cols_int = MPI_Comm_c2f(mpi_comm_cols);

      if (scf_eigen_lib_flag==1 || (numprocs2<5 && scf_eigen_lib_flag!=GPUSOLVER)){
	F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	  ( &n2, &MaxN, Hs2, &na_rows2, &ko[1], Cs2, &na_rows2, &nblk2, &mpi_comm_rows_int, &mpi_comm_cols_int );
      }
      else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=n2 && na_rows2==n2 && na_cols2==n2){
#if OPENMX_GPU_HIP
	OpenMX_GpuSolver_DenseZheevx_1based(Hs2,Cs2,ko,n2,MaxN,"Band_DFT_NonCol_CWF Hamiltonian GPU solver");
#else
	OpenMX_GpuSolver_DenseZheevx_1based(Hs2,Cs2,ko,n2,MaxN,"Band_DFT_NonCol_CWF Hamiltonian GPUSOLVER");
#endif
      }
      else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){

#ifndef kcomp
	int mpiworld;
	mpiworld = MPI_Comm_c2f(MPI_CommWD2[myworld2]);
	F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	  ( &n2, &MaxN, Hs2, &na_rows2, &ko[1], Cs2, &na_rows2, &nblk2, &na_cols2, 
	    &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#else
	F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
	  ( &n2, &MaxN, Hs2, &na_rows2, &ko[1], Cs2, &na_rows2, &nblk2, &mpi_comm_rows_int, &mpi_comm_cols_int );
#endif

      }

      MPI_Comm_free(&mpi_comm_rows);
      MPI_Comm_free(&mpi_comm_cols);

      if (2<=level_stdout){
	for (i1=1; i1<=MaxN; i1++){
	  printf("  Eigenvalues of Kohn-Sham %2d  %15.12f\n", i1,ko[i1]);
	}
      }

      for (l=1; l<=MaxN; l++){
	EIGEN[0][kloop][l] = ko[l];
      }

      if (3<=level_stdout && 0<=kloop){
	printf(" myid0=%2d  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",
	       myid0,kloop,T_KGrids1[kloop],T_KGrids2[kloop],T_KGrids3[kloop]);
	for (i1=1; i1<=n2; i1++){
	  printf("  Eigenvalues of Kohn-Sham %2d  %15.12f\n", i1, ko[i1]);
	}
      }

      /**************************************************
            calculations of KS wave functions. 
      **************************************************/

      for(k=0; k<na_rows2*na_cols2; k++){
	Hs2[k].r = 0.0;
	Hs2[k].i = 0.0;
      }

      Cblacs_barrier(ictxt1_2,"A");
      F77_NAME(pzgemm,PZGEMM)( "T","T",&n2,&n2,&n2,&alpha,Cs2,&ONE,&ONE,descC2,Ss2,
			       &ONE,&ONE,descS2,&beta,Hs2,&ONE,&ONE,descH2);

      /* MPI communications of Hs2 */

      for (ID=0; ID<numprocs2; ID++){
    
	IDS = (myid2 + ID) % numprocs2;
	IDR = (myid2 - ID + numprocs2) % numprocs2;

	k = 0;
	for(i=0; i<na_rows2; i++){
	  ig = np_rows2*nblk2*((i)/nblk2) + (i)%nblk2 + ((np_rows2+my_prow2)%np_rows2)*nblk2 + 1;

	  if (is2[IDS]<=ig && ig <=ie2[IDS]){

	    for (j=0; j<na_cols2; j++){
	      jg = np_cols2*nblk2*((j)/nblk2) + (j)%nblk2 + ((np_cols2+my_pcol2)%np_cols2)*nblk2 + 1;
 
	      index_Snd_i[k] = ig;
	      index_Snd_j[k] = jg;
	      EVec_Snd[2*k  ] = Hs2[j*na_rows2+i].r;
	      EVec_Snd[2*k+1] = Hs2[j*na_rows2+i].i;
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

          m = (ig-is2[myid2])*n2+(jg-1);
	  EVec1[0][m].r = EVec_Rcv[2*k  ];
	  EVec1[0][m].i = EVec_Rcv[2*k+1];

	}
      } // ID

      /***********************************
          if cwf2w90_output_flag==1,  
          save EVec1 in binary format 
      ***********************************/

      if (cwf2w90_output_flag){

        char fname_EVec[YOUSO10];
        double tmp;

	sprintf(fname_EVec,"%s%s_evec/evec_%d",filepath,filename,kloop);
        Save_EVec_CWF2W90( "comp", fname_EVec, &tmp, EVec1[0], Full_EVec, n2, MinN, MaxN, 
                           myid2, numprocs2, is2, ie2, MPI_CommWD2[myworld2] ); 

        char fname_EVal[YOUSO10];

	sprintf(fname_EVal,"%s%s_evec/eval_%d",filepath,filename,kloop);
        Save_EIGENVAL_CWF2W90(fname_EVal, EIGEN[0][kloop], MinN, MaxN, myid2);
      }  

    } /* end of if (kloop0<num_kloop0) */

    /************************************************************
     calculation of closest Wannier functions.
     In Calc_CWF_Band_Col, MPI communication will be performed 
     in mpi_comm_level1. Thus, kloop0 should be the same among
     all the processes.  
    ************************************************************/

    if (measure_time) dtime(&Stime);

    Calc_CWF_Band_NonCol(grids, cwf_values, scratch, &workspace, chemical,  "calc",(kloop0<num_kloop0),kloop,knum_i,knum_j,knum_k,
			  T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,(double)T_k_op[kloop],
			  myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
			  is2,ie2,MP,n2,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                          Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
			  CntOLP,EIGEN,EVec1,Full_EVec,nkpath, n_perk, kpath, kname,
                          H1, order_GA );
                  
    if (measure_time){
      dtime(&Etime);
      time6 += Etime - Stime;
    }

  } /* kloop0 */

  /****************************************************
     MPI:

     EIGEN
  ****************************************************/

  for (kloop=0; kloop<T_knum; kloop++){
    /* get ID in the zeroth world */
    ID = Comm_World_StartID1[0] + T_k_ID[myworld1][kloop];
    MPI_Bcast(&EIGEN[0][kloop][0], MaxN+1, MPI_DOUBLE, ID, mpi_comm_level1);
  } 

  /****************************************************
      freeing of arrays for Calc_CWF_Band_NonCol
  ****************************************************/

  Calc_CWF_Band_NonCol(grids, cwf_values, scratch, &workspace, chemical,  "free", 0, kloop,knum_i,knum_j,knum_k,
			T_KGrids1,T_KGrids2,T_KGrids3,sum_weights,0.0,
			myid0,numprocs0,myid1,numprocs1,myid2,numprocs2,myworld1,myworld2,
			is2,ie2,MP,n2,MinN,MaxN,TNum_CWFs,MPI_CommWD1,
                        Comm_World_StartID1,MPI_CommWD2,Comm_World_StartID2, 
			CntOLP,EIGEN,EVec1,Full_EVec,nkpath, n_perk, kpath, kname,
                        H1, order_GA );

  /****************************************************
                       free arrays
  ****************************************************/




  /* for PrintMemory and allocation */
  firsttime=0;

  /* for elapsed time */

  if (measure_time){
    printf("myid0=%2d time1 =%9.4f\n",myid0,time1);fflush(stdout);
    printf("myid0=%2d time2 =%9.4f\n",myid0,time2);fflush(stdout);
    printf("myid0=%2d time3 =%9.4f\n",myid0,time3);fflush(stdout);
    printf("myid0=%2d time4 =%9.4f\n",myid0,time4);fflush(stdout);
    printf("myid0=%2d time5 =%9.4f\n",myid0,time5);fflush(stdout);
    printf("myid0=%2d time6 =%9.4f\n",myid0,time6);fflush(stdout);
    printf("myid0=%2d time7 =%9.4f\n",myid0,time7);fflush(stdout);
    printf("myid0=%2d time8 =%9.4f\n",myid0,time8);fflush(stdout);
    printf("myid0=%2d time9 =%9.4f\n",myid0,time9);fflush(stdout);
    printf("myid0=%2d time10=%9.4f\n",myid0,time10);fflush(stdout);
    printf("myid0=%2d time11=%9.4f\n",myid0,time11);fflush(stdout);
    printf("myid0=%2d time12=%9.4f\n",myid0,time12);fflush(stdout);
    printf("myid0=%2d time13=%9.4f\n",myid0,time12);fflush(stdout);
  }

  /* freeing of arrays */

  if ( CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2 ){
    FreeArrays_NonCol_QAO2();
  }

  MPI_Barrier(mpi_comm_level1);
  dtime(&TEtime);
  time0 = TEtime - TStime;
  return time0;
}

static double Calc_CWF_Band_NonCol(OpenMXCWFGrids *grids, OpenMXCWFObservables *cwf_values, OpenMXSolverInvocation *scratch, OpenMXBandNonColCWFWorkspace *workspace, const OpenMXChemicalPotentials *chemical,
    char *mode,
    int own_calc_flag,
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
    int n2,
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
    int *order_GA )
{
  OpenMXCWFGrid *cwf_hopping=&grids->matrix[OPENMX_CWF_HOPPING_GRID];
  OpenMXCWFGrid *cwf_orbitals=&grids->matrix[OPENMX_CWF_ORBITALS_GRID];
  OpenMXCWFGrid *cwf_projection=&grids->matrix[OPENMX_CWF_PROJECTION_GRID];
  OpenMXCWFGrid *cwf_eigenvectors=&grids->matrix[OPENMX_CWF_EIGENVECTORS_GRID];
  OpenMXCWFGrid *cwf_band=&grids->matrix[OPENMX_CWF_BAND_GRID];

  int AN,Gc_AN,GB_AN,Mc_AN,h_AN,Gh_AN,Rnh,wanB,wan1,tno1,wan2,tno2;
  int i,i1,j,l,l1,l2,l3,ll1,ll2,ll3,k,ig,jg,m1,mm,NumCWFs,num,p,q,ID,ID2,mmin,mmax,m;
  int current_myworld1,current_myworld2,current_kloop,loopN,iter,po;
  int EVec1_size,Max_EVec1_size,gidx,Lidx,dim,GA_AN,i0,pnum;
  int *MP2,*MP3,mpi_info[8],non_zero_sv_okay;
  double mu,min_mu,max_mu,dif;
  double Stime,Etime,time61=0.0,time62=0.0,time63=0.0,time64=0.0;
  double time65=0.0,time66=0.0,time67=0.0,time68=0.0;;
  double sum0,sum1,sum,max_x=60.0,x,FermiF,kRn,tmp,rtmp,itmp,w1=1.0e-10;
  double *sv,*rwork,k1,k2,k3,co,si;
  dcomplex *work,ctmp0;
  double complex *TmpEVec1,*InProd,*InProd_BasisFunc,*C2;
  double complex csum1,csum2,*csum1_orb,*csum2_orb,ctmp;
  OpenMXCWFBlocks Hop=workspace->Hop;
  dcomplex *Cs=workspace->Cs,*Hs=workspace->Hs,*Vs=workspace->Vs;
  dcomplex *Ws=workspace->Ws,*EVs_PAO=workspace->EVs_PAO;
  dcomplex *WFs=workspace->WFs;
  double complex phase; 
  int num_zero_sv=0,rank,lwork,info;
  double Sum_Charges,Sum_Energies;
  double stime,etime;
  int ZERO=0,ONE=1;
  dcomplex alpha = {1.0,0.0}; dcomplex beta = {0.0,0.0};
  MPI_Status stat;
  MPI_Request request;
  MPI_Comm mpi_comm_rows, mpi_comm_cols;
  int mpi_comm_rows_int,mpi_comm_cols_int;
  double complex *SumHop;
  OpenMXCWFBlocks TB_Hopping={0};
  int nblk_m,numprocs5,myid5;
  MPI_Comm mpi_comm_level5;
  FILE *fp_Hop,*fp_Dis_vs_H;
  char fname[YOUSO10];
  char fDis_vs_H[YOUSO10];
  int fp_Hop_ok = 0;
  int fp_Dis_vs_H_ok = 0;
  int *int_data;

  /*********************************************************************************  
  **********************************************************************************
   mode: allocate
   allocation of arrays for SCALAPCK
  **********************************************************************************
  *********************************************************************************/

  if (strcasecmp(mode,"allocate")==0){

    Allocate_Free_Band_NonCol_CWF(grids, scratch, workspace, 1, myworld2, MPI_CommWD2, n2, MaxN, TNum_CWFs, knum_i, knum_j, knum_k);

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
    cwf_values->distance = cwf_values->distance/sum_weights;

    if (myid0==0) printf("DM_func=%15.12f  %15.12f per CWF\n",cwf_values->distance,cwf_values->distance/(double)TNum_CWFs);

    /* MPI_Allreduce of CWF_Charge and CWF_Energy */

    MPI_Allreduce( MPI_IN_PLACE, &openmx_cwf_charge_row(cwf_values,0)[0], TNum_CWFs, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);
    MPI_Allreduce( MPI_IN_PLACE, &openmx_cwf_energy_row(cwf_values,0)[0], TNum_CWFs, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

    tmp = 1.0/sum_weights; 

    for (i=0; i<TNum_CWFs; i++){
      openmx_cwf_charge_row(cwf_values,0)[i] *= tmp;
      openmx_cwf_energy_row(cwf_values,0)[i] *= tmp;
    }
   
    Sum_Charges = 0.0;
    Sum_Energies = 0.0;;
    for (i=0; i<TNum_CWFs; i++){
      Sum_Charges  += openmx_cwf_charge_row(cwf_values,0)[i];
      Sum_Energies += openmx_cwf_energy_row(cwf_values,0)[i];
    }

    //printf("ABC5 TNum_CWFs=%2d myworld1=%2d myworld2=%2d %15.12f %15.12f\n",TNum_CWFs,myworld1,myworld2,Sum_Charges,Sum_Energies);

    /**********************************************************
      save the effective charges and local energies to a file
    ***********************************************************/
    
    if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

      if ( myid0==Host_ID ){
        
	int i0;
	char file_CWF_Charge[YOUSO10];
	FILE *fp_CWF_Charge;
	char buf[fp_bsize];          /* setvbuf */
	double sumP,sumE,TZ;

	MP2 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP2",(size_t)(atomnum+1));

	/* calculate TZ */

	TZ = 0.0;
        TNum_CWFs = 0;
	for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
	  MP2[Gc_AN] = TNum_CWFs;
	  wan1 = WhatSpecies[Gc_AN];
	  TZ += Spe_Core_Charge[wan1];
          TNum_CWFs += 2*CWF_Num_predefined[wan1];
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

          fprintf(fp_CWF_Charge,"  DM_func. %15.12f  %15.12f per CWF\n\n",
                                   cwf_values->distance,cwf_values->distance/(double)TNum_CWFs);

	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[Gc_AN];
	    sumP = 0.0; 

	    for (i=0; i<2*CWF_Num_predefined[wan1]; i++){
	      sumP += openmx_cwf_charge_row(cwf_values,0)[i0+i];
	    }
       
	    fprintf(fp_CWF_Charge,"   %4d %4s     %12.9f\n",Gc_AN, SpeName[wan1], sumP);

	  } // Gc_AN

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge,"    total=       %12.9f    ideal(neutral)=%12.9f\n",Sum_Charges,TZ);     

	  /* decomposed populations */

	  fprintf(fp_CWF_Charge,"\n\n  Orbitally decomposed populations evaluated by CWF\n");

	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[Gc_AN];

	    fprintf(fp_CWF_Charge,"\n %4d %4s\n",Gc_AN,SpeName[wan1]);
	    fprintf(fp_CWF_Charge,"  orbital index\n");

	    wan1 = WhatSpecies[Gc_AN];
	    sumP = 0.0; 

	    for (i=0; i<2*CWF_Num_predefined[wan1]; i++){
	      fprintf(fp_CWF_Charge,"      %2d         %12.9f\n", i,openmx_cwf_charge_row(cwf_values,0)[i0+i]);
	    } 

	  } // Gc_AN

	  /* fclose fp_CWF_Charge */

	  fclose(fp_CWF_Charge);

	} // if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL)

	else{
	  printf("Failure of saving the CWF_Charge file.\n");
	}

      } // if ( myid0==Host_ID )

    } /* end of if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2) */

    else if (CWF_Guiding_Orbital==3){

      if ( myid0==Host_ID ){
        
	int i0,gidx;
	char file_CWF_Charge[YOUSO10];
	FILE *fp_CWF_Charge;
	char buf[fp_bsize];          /* setvbuf */
	double sumP,sumE,TZ;

	MP2 = OpenMX_Solver_Int(scratch,"band-cwf:calc:MP2",(size_t)Num_CWF_Grouped_Atoms);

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

          fprintf(fp_CWF_Charge,"  DM_func. %15.12f  %15.12f per CWF\n\n",
                                   cwf_values->distance,cwf_values->distance/(double)TNum_CWFs);

	  fprintf(fp_CWF_Charge,"   Group\n");

	  for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){

	    i0 = MP2[gidx];
	    sumP = 0.0; 

	    for (Lidx=0; Lidx<Num_CWF_MOs_Group[gidx]; Lidx++){
	      sumP += openmx_cwf_charge_row(cwf_values,0)[i0+Lidx];
	    }

	    fprintf(fp_CWF_Charge,"   %4d          %12.9f\n", gidx+1, sumP);

	  } // gidx                 

	  fprintf(fp_CWF_Charge,"\n");
	  fprintf(fp_CWF_Charge,"    total=       %12.9f    ideal(neutral)=%12.9f\n",Sum_Charges,TZ);     

	  /* decomposed populations */

	  fprintf(fp_CWF_Charge,"\n\n  Decomposed populations evaluated by CWF\n");

	  for (gidx=0; gidx<Num_CWF_Grouped_Atoms; gidx++){

	    wan1 = WhatSpecies[Gc_AN];
	    i0 = MP2[gidx];

	    fprintf(fp_CWF_Charge,"\n  Group %4d\n",gidx+1);
	    fprintf(fp_CWF_Charge,"  orbital index\n");

	    wan1 = WhatSpecies[Gc_AN];
	    sumP = 0.0; 

	    for (i=0; i<Num_CWF_MOs_Group[gidx]; i++){
	      fprintf(fp_CWF_Charge,"      %2d         %12.9f\n", i+1,openmx_cwf_charge_row(cwf_values,0)[i0+i]);
	    }

	  } // gidx

	  /* fclose fp_CWF_Charge */

	  fclose(fp_CWF_Charge);

	} // if ((fp_CWF_Charge = fopen(file_CWF_Charge,"w")) != NULL)

	else{
	  printf("Failure of saving the CWF_Charge file.\n");
	}

      } // if ( myid0==Host_ID )
    }

    /* free CWF_Charge and CWF_Energy */

    MPI_Barrier(mpi_comm_level1);

    /*************************************************************
      CWFs coefficients w.r.t PAOs are stored for calculating 
      values on CWFs on grids 
    **************************************************************/

    if (CWF_fileout_flag==1){

      for (k=0; k<CWF_fileout_Num; k++){

	/* AO or HO case */ 
	if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){
	  Gc_AN = CWF_file_Atoms[k];
	  wan1 = WhatSpecies[Gc_AN];
	  pnum = 2*CWF_Num_predefined[wan1];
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
      	         
		MPI_Allreduce( MPI_IN_PLACE, &CWF_Coef_NC[k][p][ll1][ll2][ll3][0], n2, MPI_C_DOUBLE_COMPLEX, MPI_SUM, mpi_comm_level1);
	      }
	    }
	  }
	}
      }

    } // if (CWF_fileout_flag==1)

    /*************************************************************
          summation of Hop and store them into TB_Hopping
    **************************************************************/

    /****************************************************************************************
      if ( (TNum_CWFs*TNum_CWFs)<numprocs0 ), make a new MPI world, called mpi_comm_level5, 
      which includes MPI processes of TNum_CWFs*TNum_CWFs (=numprocs5), and perform 
      the band structure calculation in the world of mpi_comm_level5.
    ****************************************************************************************/

    if ( (TNum_CWFs*TNum_CWFs)<numprocs0 ){

      numprocs5 = TNum_CWFs*TNum_CWFs;
      Make_Comm_Worlds3(mpi_comm_level1,myid0,numprocs0,numprocs5,&mpi_comm_level5);
      if (myid0<numprocs5) MPI_Comm_rank(mpi_comm_level5,&myid5);
    }

    else{
      numprocs5 = numprocs0;
      myid5 = myid0;
      mpi_comm_level5 = mpi_comm_level1;
    }

    /* if (myid0<numprocs5), set up variables related to CWF5  */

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

      cwf_band->process_row = myid5/cwf_band->process_columns;
      cwf_band->process_column = myid5%cwf_band->process_columns;

      cwf_band->local_rows = numroc_(&TNum_CWFs, &cwf_band->block_size, &cwf_band->process_row, &ZERO, &cwf_band->process_rows );
      cwf_band->local_columns = numroc_(&TNum_CWFs, &cwf_band->block_size, &cwf_band->process_column, &ZERO, &cwf_band->process_columns );

      cwf_band->system_handle = Csys2blacs_handle(mpi_comm_level5);
      cwf_band->context = cwf_band->system_handle;

      Cblacs_gridinit(&cwf_band->context, "Row", cwf_band->process_rows, cwf_band->process_columns);

      MPI_Allreduce(&cwf_band->local_rows,&cwf_band->maximum_rows,1,MPI_INT,MPI_MAX,mpi_comm_level5);
      MPI_Allreduce(&cwf_band->local_columns,&cwf_band->maximum_columns,1,MPI_INT,MPI_MAX,mpi_comm_level5);

      descinit_( cwf_band->descriptor, &TNum_CWFs, &TNum_CWFs, &cwf_band->block_size, &cwf_band->block_size,
		 &ZERO, &ZERO, &cwf_band->context, &cwf_band->local_rows,  &info);

      /* allocation of TB_Hopping */   

      if ( Band_disp_switch==1 && Band_Nkpath>0 ){
      OpenMX_CWF_Blocks(scratch,"band-cwf:output:TB_Hopping",1,knum_i,knum_j,knum_k,
          (size_t)cwf_band->local_rows*cwf_band->local_columns+1,sizeof(double complex),&TB_Hopping);
      }

    } /* end of if (myid0<numprocs5) */

    /* allocation of SumHop */

    SumHop = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:SumHop",(size_t)TNum_CWFs*TNum_CWFs,sizeof(double complex));

    /* fopen fp_Hop and save information into filename.CWF.Hop */

    if (myid0==Host_ID){

      int_data = OpenMX_Solver_Int(scratch,"band-cwf:calc:int_data",(size_t)(atomnum+6));

      sprintf(fname,"%s%s.CWF.Hop",filepath,filename);
      if ((fp_Hop = fopen(fname,"w")) != NULL) fp_Hop_ok = 1;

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
	  int_data[5+i] = 2*CWF_Num_predefined[wan1];
	}
      }
      else if (CWF_Guiding_Orbital==3){
	for (i=0; i<Num_CWF_Grouped_Atoms; i++){
	  int_data[6+i] = Num_CWF_MOs_Group[i];
	}
      } 

      if (fp_Hop_ok==1) fwrite(int_data,sizeof(int),(int_data[0]+6),fp_Hop);

      /* save tv into a file of *.CWF.Hop */

      if (fp_Hop_ok==1){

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
        fprintf(fp_Dis_vs_H,"# GA, GB, l1, l2, l3, i, j, distance (Ang.), Hopping integral (eV)\n"); 
        fprintf(fp_Dis_vs_H,"#\n"); 
      }
    }

    /* sum Hop */

    for ( ll1=0; ll1<knum_i; ll1++ ){
      for ( ll2=0; ll2<knum_j; ll2++ ){
	for ( ll3=0; ll3<knum_k; ll3++ ){
                        
	  for (p=0; p<(TNum_CWFs*TNum_CWFs); p++){
            SumHop[p] = 0.0;
	  }

	  for (i=0; i<cwf_hopping->local_rows; i++){

	    ig = cwf_hopping->process_rows*cwf_hopping->block_size*((i)/cwf_hopping->block_size) + (i)%cwf_hopping->block_size
	      + ((cwf_hopping->process_rows+cwf_hopping->process_row)%cwf_hopping->process_rows)*cwf_hopping->block_size;

	    if (ig<TNum_CWFs){

	      for (j=0; j<cwf_hopping->local_columns; j++){

		jg = cwf_hopping->process_columns*cwf_hopping->block_size*((j)/cwf_hopping->block_size) + (j)%cwf_hopping->block_size
		  + ((cwf_hopping->process_columns+cwf_hopping->process_column)%cwf_hopping->process_columns)*cwf_hopping->block_size;

		if (jg<TNum_CWFs){
		  SumHop[jg*TNum_CWFs+ig] += ((double complex*)openmx_cwf_block_cell(&Hop,0,ll1,ll2,ll3))[j*cwf_hopping->local_rows+i];
		}
	      }
	    }
	  }

	  MPI_Allreduce( MPI_IN_PLACE, SumHop, TNum_CWFs*TNum_CWFs, MPI_C_DOUBLE_COMPLEX, MPI_SUM, mpi_comm_level1 );

	  /* save SumHop into a file of *.CWF.Hop */

	  if (myid0==Host_ID && fp_Hop_ok==1){
	    fwrite(SumHop,sizeof(double complex),(TNum_CWFs*TNum_CWFs),fp_Hop);
	  }

          /* save Hop with the distance between two sites. */

	  if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1){

            int GA,GB,wanA,wanB,p1,p2,l1,l2,l3,gidx1,gidx2,Lidx1,Lidx2;
            double dx,dy,dz,dis,xA,yA,zA,xB,yB,zB,t,re,im; 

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

		  for (i=0; i<2*CWF_Num_predefined[wanA]; i++){
		    for (j=0; j<2*CWF_Num_predefined[wanB]; j++){

		      re = creal(SumHop[(p2+j)*TNum_CWFs+(p1+i)]);                    
		      im = cimag(SumHop[(p2+j)*TNum_CWFs+(p1+i)]);
		      t = sqrt(re*re+im*im)*eV2Hartree;

		      fprintf(fp_Dis_vs_H,"%2d %2d %2d %2d %2d %2d %2d  %18.15f %18.15f\n",
			      GA,GB,l1,l2,l3,i,j,dis*BohrR,t); 

		    } 
		  }

		  p2 += 2*CWF_Num_predefined[wanB]; 

		} // GB

		p1 += 2*CWF_Num_predefined[wanA]; 

	      } // GA 

	    } // end of if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2)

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

		      re = creal(SumHop[(p2+j)*TNum_CWFs+(p1+i)]);                    
		      im = cimag(SumHop[(p2+j)*TNum_CWFs+(p1+i)]);
		      t = sqrt(re*re+im*im)*eV2Hartree;

		      fprintf(fp_Dis_vs_H,"%2d %2d %2d %2d %2d %2d %2d  %18.15f %18.15f\n",
			      gidx1+1,gidx2+1,l1,l2,l3,i,j,dis*BohrR,t); 
		    }
		  }

		  p2 += Num_CWF_MOs_Group[gidx2];

		} // gidx2

		p1 += Num_CWF_MOs_Group[gidx1];
                 
	      } // gidx1

	    } // end of else if (CWF_Guiding_Orbital==3)

	  } // end of if (myid0==0 && CWF_Dis_vs_H==1 && fp_Dis_vs_H_ok==1)

	  /* store SumHop into TB_Hopping */

	  if ( Band_disp_switch==1 && Band_Nkpath>0 && myid0<numprocs5 ){

	    for (i=0; i<cwf_band->local_rows; i++){

	      ig = cwf_band->process_rows*cwf_band->block_size*((i)/cwf_band->block_size) + (i)%cwf_band->block_size
		+ ((cwf_band->process_rows+cwf_band->process_row)%cwf_band->process_rows)*cwf_band->block_size;

	      for (j=0; j<cwf_band->local_columns; j++){

		jg = cwf_band->process_columns*cwf_band->block_size*((j)/cwf_band->block_size) + (j)%cwf_band->block_size
		  + ((cwf_band->process_columns+cwf_band->process_column)%cwf_band->process_columns)*cwf_band->block_size;

		((double complex*)openmx_cwf_block_cell(&TB_Hopping,0,ll1,ll2,ll3))[j*cwf_band->local_rows+i] = SumHop[jg*TNum_CWFs+ig];
	      }
	    }
	  }

	} // ll1
      } // ll2 
    } // ll1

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
      Band_Dispersion_NonCol_CWF(grids, scratch, chemical,  nkpath, n_perk, kpath, kname, TNum_CWFs,
                                  &TB_Hopping, knum_i, knum_j, knum_k, mpi_comm_level5 );
    } 

    /* freeing of arrays */   


    if (myid0<numprocs5){ 
      Cfree_blacs_system_handle(cwf_band->system_handle);
      Cblacs_gridexit(cwf_band->context);
    }


    /*************************************************************
                        free arrays and return
    **************************************************************/

    Allocate_Free_Band_NonCol_CWF(grids, scratch, workspace, 2, myworld2, MPI_CommWD2, n2, MaxN, TNum_CWFs, knum_i, knum_j, knum_k);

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
      TNum_CWFs += 2*CWF_Num_predefined[wan1];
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
    if ( EVec1_size < (n2*(ie2[ID]-is2[ID]+1)) ) EVec1_size = n2*(ie2[ID]-is2[ID]+1);
  }

  MPI_Allreduce(&EVec1_size,&Max_EVec1_size,1,MPI_INT,MPI_MAX,mpi_comm_level1);

  /* allocation of arrays */

  csum1_orb = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:csum1_orb",(size_t)List_YOUSO[7],sizeof(double complex));
  csum2_orb = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:csum2_orb",(size_t)List_YOUSO[7],sizeof(double complex));
  TmpEVec1 = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:TmpEVec1",(size_t)Max_EVec1_size,sizeof(double complex));
  InProd = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:InProd",(size_t)Max_EVec1_size,sizeof(double complex));
  InProd_BasisFunc = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:InProd_BasisFunc",(size_t)Max_EVec1_size,sizeof(double complex));
  C2 = (double complex*)OpenMX_Solver_Bytes(scratch,"band-cwf:calc:C2",(size_t)2*List_YOUSO[7],sizeof(double complex));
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
			     &ctmp0, 
			     &lwork,
                             rwork,
			     &info);
  OpenMX_CWF_SVDStatus("band NonCol CWF SVD workspace query",info);

  lwork = OpenMX_CWF_SVDWorkSize(ctmp0.r);
  work = OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:calc:work",(size_t)lwork);

  if (measure_time){
    dtime(&Etime);
    time61 += Etime - Stime;
  }

  /***************************************************
   calculation of <Bloch function|localized orbital>
  ***************************************************/

  /* initialize Cs and Hs */

  for (i=0; i<cwf_eigenvectors->local_rows*cwf_eigenvectors->local_columns; i++){
    Cs[i] = Complex(0.0,0.0);
    Hs[i] = Complex(0.0,0.0);
    Ws[i] = Complex(0.0,0.0);
    Vs[i] = Complex(0.0,0.0);
  }

  for (ID=0; ID<numprocs2; ID++){

    if (ID==myid2){
      ID2 = myid2;
      num = n2*(ie2[ID2]-is2[ID2]+1);
      mpi_info[0] = ID2;
      mpi_info[1] = num;
      mpi_info[2] = is2[ID2];
      mpi_info[3] = ie2[ID2];
      mpi_info[4] = myworld1;
      mpi_info[5] = myworld2;
      mpi_info[6] = kloop;
    }

    /* MPI_Bcast of mpi_info */

    MPI_Bcast( &mpi_info[0], 7, MPI_INT, ID, MPI_CommWD2[myworld2] );

    /* set parameters */

    ID2              = mpi_info[0];
    num              = mpi_info[1];
    mmin             = mpi_info[2];
    mmax             = mpi_info[3];
    current_myworld1 = mpi_info[4];
    current_myworld2 = mpi_info[5];
    current_kloop    = mpi_info[6];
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
	  TmpEVec1[i] = EVec1[0][i].r + I*EVec1[0][i].i;
	}
      }

      MPI_Bcast( &TmpEVec1[0], num, MPI_C_DOUBLE_COMPLEX, ID, MPI_CommWD2[myworld2] );

      /* store TmpEVec1 into EVs_PAO in the block cyclic form with n2 x MaxN.  */

      if ( myworld1==current_myworld1 && myworld2==current_myworld2 ){

	for (j=0; j<cwf_eigenvectors->local_columns; j++){

	  m1 = cwf_eigenvectors->process_columns*cwf_eigenvectors->block_size*((j)/cwf_eigenvectors->block_size) + (j)%cwf_eigenvectors->block_size
	    + ((cwf_eigenvectors->process_columns+cwf_eigenvectors->process_column)%cwf_eigenvectors->process_columns)*cwf_eigenvectors->block_size;

	  if ((mmin-1)<=m1 && m1<=(mmax-1)){ 

	    for (i=0; i<cwf_eigenvectors->local_rows; i++){

	      ig = cwf_eigenvectors->process_rows*cwf_eigenvectors->block_size*((i)/cwf_eigenvectors->block_size) + (i)%cwf_eigenvectors->block_size
		+ ((cwf_eigenvectors->process_rows+cwf_eigenvectors->process_row)%cwf_eigenvectors->process_rows)*cwf_eigenvectors->block_size;

	      EVs_PAO[j*cwf_eigenvectors->local_rows+i].r =creal(TmpEVec1[ (m1-mmin+1)*n2+ig ]);
	      EVs_PAO[j*cwf_eigenvectors->local_rows+i].i =cimag(TmpEVec1[ (m1-mmin+1)*n2+ig ]);

	    } // i

	  } // if ((mmin-1)<=m1 && m1<=(mmax-1))
	} // j
      } // if ( myworld1==current_myworld1 && myworld2==current_myworld2 )

      /* calculate <Bloch functions|basis functions> */

      for (m=0; m<=(mmax-mmin); m++){  // loop for KS index 

        k = 0;
        for (AN=1; AN<=atomnum; AN++){

  	  Gc_AN = order_GA[AN];
	  wan1 = WhatSpecies[Gc_AN];
	  tno1 = Spe_Total_CNO[wan1];

	  for (i=0; i<tno1; i++){
            csum1_orb[i] = 0.0 + I*0.0;
            csum2_orb[i] = 0.0 + I*0.0;
          }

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

                m1 = m*n2 + (MP[Gh_AN]-1+j);
		C2[j] = phase*TmpEVec1[m1];

		m1 = m*n2 + (MP[Gh_AN]-1+j+n2/2);
		C2[tno2+j] = phase*TmpEVec1[m1];
	      }      

	      for (j=0; j<tno2; j++){

		csum1_orb[i] += (S1[k]+I*0.0)*C2[j];
		csum2_orb[i] += (S1[k]+I*0.0)*C2[tno2+j];

                k++;

	      } // j
	    } // i
	  } // h_AN

          /* store <Bloch functions|basis functions> */
          // take a conjugate complex by considering <Bloch functions|basis functions>

          for (i=0; i<tno1; i++){

	    p = m*n2 + MP[Gc_AN] - 1 + i;
	    InProd_BasisFunc[p] = creal(csum1_orb[i]) - I*cimag(csum1_orb[i]);  

	    p = m*n2 + MP[Gc_AN] - 1 + i + n2/2;
	    InProd_BasisFunc[p] = creal(csum2_orb[i]) - I*cimag(csum2_orb[i]);  

	  } // i

	} // AN
      } // m

      /* AO and HO case: calculate <Bloch functions|guiding functions> */

      if (CWF_Guiding_Orbital==1 || CWF_Guiding_Orbital==2){

	for (m=0; m<=(mmax-mmin); m++){  // loop for KS index 
	  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

	    wan1 = WhatSpecies[Gc_AN];
	    tno1 = Spe_Total_CNO[wan1];
	    NumCWFs = CWF_Num_predefined[wan1];

	    for (i=0; i<2*NumCWFs; i++){

              csum1 = 0.0 + I*0.0;
              csum2 = 0.0 + I*0.0;

     	      for (l=0; l<tno1; l++){

		p = m*n2 + MP[Gc_AN] - 1 + l;  
                ctmp = QAO2_coes[Gc_AN][2*tno1*i+l].r + I*QAO2_coes[Gc_AN][2*tno1*i+l].i;
		csum1 += InProd_BasisFunc[p]*ctmp;

		p = m*n2 + MP[Gc_AN] - 1 + l + n2/2;
                ctmp = QAO2_coes[Gc_AN][2*tno1*i+l+tno1].r + I*QAO2_coes[Gc_AN][2*tno1*i+l+tno1].i;
		csum2 += InProd_BasisFunc[p]*ctmp;

	      } // l

   	      q = m*TNum_CWFs + MP2[Gc_AN] + i;
 	      InProd[q] = csum1 + csum2;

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

  	      csum1 = 0.0 + I*0.0;
	      csum2 = 0.0 + I*0.0;

              for (Lidx=0; Lidx<CWF_Grouped_Atoms_EachNum[gidx]; Lidx++){

                i0 = MP3[Lidx];
                GA_AN = CWF_Grouped_Atoms[gidx][Lidx];
      	        wan1 = WhatSpecies[GA_AN];
	        tno1 = Spe_Total_CNO[wan1];
                
                for (i=0; i<tno1; i++){

  		  p = m*n2 + MP[GA_AN] - 1 + i;  
                  csum1 += InProd_BasisFunc[p]*CWF_Guiding_MOs_NC[gidx][k][i0+i];

  		  p = m*n2 + MP[GA_AN] - 1 + i + n2/2;
                  csum2 += InProd_BasisFunc[p]*CWF_Guiding_MOs_NC[gidx][k][i0+i+dim];

		} // i
	      } // Lidx

   	      q = m*TNum_CWFs + MP2[gidx] + k;
 	      InProd[q] = csum1 + csum2;

	    } // k

            /* freeing of MP3 */
 

	  } // gidx
	} // m

      } /* end of else if (CWF_Guiding_Orbital==3) */

      if (measure_time){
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

      e = EIGEN[0][kloop][m1];  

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

    sprintf(fname_ProM,"%s%s_evec/pm_%d",filepath,filename,kloop);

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

  /* As for the size of Cs, Ws, and Vs, see https://manpages.ubuntu.com/manpages/focal/man3/pdgesvd.3.html */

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
  OpenMX_CWF_SVDStatus("band NonCol CWF SVD decomposition",info);

    /*
    if (myid0==0){
      for (i=0; i<TNum_CWFs; i++){
        printf("ZZZ1 of Cs myworld1=%2d myid0=%2d i=%2d sv=%18.15f\n",myworld1,myid0,i,sv[i]);fflush(stdout);
      }
    }
    */

    if (myid2==0){
      for (i=0; i<TNum_CWFs; i++){
        dif = sv[i] - 1.0;
        cwf_values->distance += weight_kpoint*dif*dif;
      }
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
           (n2 x MaxN) * (MaxN x TNum_CWFs) -> (n2 x TNum_CWFs) 
             WF4               WF3               WF2
      WFs is Fk.
    ***********************************************************/

    if (measure_time) dtime(&Stime);

    Cblacs_barrier(cwf_eigenvectors->context,"A");
    F77_NAME(pzgemm,PZGEMM)( "N","N",
			     &n2, &TNum_CWFs, &MaxN, 
			     &alpha,
			     EVs_PAO,   &ONE, &ONE, cwf_eigenvectors->descriptor,
			     Hs,        &ONE, &ONE, cwf_projection->descriptor,
			     &beta,
			     WFs,       &ONE, &ONE, cwf_orbitals->descriptor );

    if (measure_time){
      dtime(&Etime);
      time66 += Etime - Stime;
    }

    /***********************************************************
           store WFs with phase factors in CWF_Coef_NC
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
  	  pnum = 2*CWF_Num_predefined[wan1];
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

		      CWF_Coef_NC[k][p][ll1][ll2][ll3][ig] += tmp*(WFs[j*cwf_orbitals->local_rows+i].r*co - WFs[j*cwf_orbitals->local_rows+i].i*si)
                                                          + I*tmp*(WFs[j*cwf_orbitals->local_rows+i].r*si + WFs[j*cwf_orbitals->local_rows+i].i*co);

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

	x = (EIGEN[0][kloop][ig] - chemical->chemical_potential)*Beta;
	if (x<=-max_x) x = -max_x;
	if (max_x<=x)  x = max_x;
	FermiF = 1.0/(1.0 + exp(x));

	rtmp = Hs[j*cwf_projection->local_rows+i].r;
	itmp = Hs[j*cwf_projection->local_rows+i].i;
	tmp = weight_kpoint*FermiF*(rtmp*rtmp+itmp*itmp);

	openmx_cwf_charge_row(cwf_values,0)[jg] += tmp;
	openmx_cwf_energy_row(cwf_values,0)[jg] += tmp*EIGEN[0][kloop][ig];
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

	x = EIGEN[0][kloop][ig];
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

    /*
       Hop += Ws*exp(-ikRn)
    */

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
	      ((double complex*)openmx_cwf_block_cell(&Hop,0,ll1,ll2,ll3))[j*cwf_hopping->local_rows+i] += (co*Ws[j*cwf_hopping->local_rows+i].r - si*Ws[j*cwf_hopping->local_rows+i].i)
                                                  + I*(si*Ws[j*cwf_hopping->local_rows+i].r + co*Ws[j*cwf_hopping->local_rows+i].i);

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
    printf("myid0=%2d time61=%15.12f\n",myid0,time61); 
    printf("myid0=%2d time62=%15.12f\n",myid0,time62); 
    printf("myid0=%2d time63=%15.12f\n",myid0,time63); 
    printf("myid0=%2d time64=%15.12f\n",myid0,time64); 
    printf("myid0=%2d time65=%15.12f\n",myid0,time65); 
    printf("myid0=%2d time66=%15.12f\n",myid0,time66); 
    printf("myid0=%2d time67=%15.12f\n",myid0,time67); 
    printf("myid0=%2d time68=%15.12f\n",myid0,time68); 
  }

  dtime(&etime);
  return (etime-stime);
}

void Allocate_Free_Band_NonCol_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, OpenMXBandNonColCWFWorkspace *workspace,  int todo_flag,
				    int myworld2, 
				    MPI_Comm *MPI_CommWD2,
				    int n2,
				    int MaxN,
				    int TNum_CWFs,
				    int knum_i, int knum_j, int knum_k)
{
  OpenMXCWFGrid *cwf_hopping=&grids->matrix[OPENMX_CWF_HOPPING_GRID];
  OpenMXCWFGrid *cwf_orbitals=&grids->matrix[OPENMX_CWF_ORBITALS_GRID];
  OpenMXCWFGrid *cwf_projection=&grids->matrix[OPENMX_CWF_PROJECTION_GRID];
  OpenMXCWFGrid *cwf_eigenvectors=&grids->matrix[OPENMX_CWF_EIGENVECTORS_GRID];

  static int firsttime=1;
  int ZERO=0, ONE=1,info,myid2,numprocs2;
  int i,j,k,p,nblk_m,nblk_m2,wanA,size_EVec1;
  double tmp,tmp1;

  /********************************************
   allocation of arrays 
   
   CWF1: TNum_CWFs x TNum_CWFs
   CWF2: n2 x TNum_CWFs
   CWF3: MaxN x TNum_CWFs 
   CWF4: n2 x MaxN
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

    /* CWF2: setting of BLACS for matrices in size of n2 x TNum_CWFs */

    cwf_orbitals->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_orbitals->process_columns)==0) break;
      cwf_orbitals->process_columns--;
    } while (cwf_orbitals->process_columns>=2);
    cwf_orbitals->process_rows = numprocs2/cwf_orbitals->process_columns;

    nblk_m = NBLK;
    while((nblk_m*cwf_orbitals->process_rows>n2 || nblk_m*cwf_orbitals->process_columns>TNum_CWFs) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_orbitals->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_orbitals->context = cwf_hopping->system_handle;

    cwf_orbitals->process_row = myid2/cwf_orbitals->process_columns;
    cwf_orbitals->process_column = myid2%cwf_orbitals->process_columns;

    Cblacs_gridinit(&cwf_orbitals->context, "Row", cwf_orbitals->process_rows, cwf_orbitals->process_columns);

    cwf_orbitals->local_rows = numroc_(&n2,        &cwf_orbitals->block_size, &cwf_orbitals->process_row, &ZERO, &cwf_orbitals->process_rows );
    cwf_orbitals->local_columns = numroc_(&TNum_CWFs, &cwf_orbitals->block_size, &cwf_orbitals->process_column, &ZERO, &cwf_orbitals->process_columns );

    MPI_Allreduce(&cwf_orbitals->local_rows, &cwf_orbitals->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_orbitals->local_columns, &cwf_orbitals->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_orbitals->descriptor, &n2, &TNum_CWFs, &cwf_orbitals->block_size, &cwf_orbitals->block_size,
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

    /* CWF4: setting of BLACS for matrices in size of n2 x MaxN */

    cwf_eigenvectors->process_columns = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%cwf_eigenvectors->process_columns)==0) break;
      cwf_eigenvectors->process_columns--;
    } while (cwf_eigenvectors->process_columns>=2);
    cwf_eigenvectors->process_rows = numprocs2/cwf_eigenvectors->process_columns;

    nblk_m = NBLK;
    while((nblk_m*cwf_eigenvectors->process_rows>n2 || nblk_m*cwf_eigenvectors->process_columns>MaxN) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&cwf_eigenvectors->block_size,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    cwf_eigenvectors->context = cwf_hopping->system_handle;

    cwf_eigenvectors->process_row = myid2/cwf_eigenvectors->process_columns;
    cwf_eigenvectors->process_column = myid2%cwf_eigenvectors->process_columns;

    Cblacs_gridinit(&cwf_eigenvectors->context, "Row", cwf_eigenvectors->process_rows, cwf_eigenvectors->process_columns);

    cwf_eigenvectors->local_rows = numroc_(&n2,   &cwf_eigenvectors->block_size, &cwf_eigenvectors->process_row, &ZERO, &cwf_eigenvectors->process_rows );
    cwf_eigenvectors->local_columns = numroc_(&MaxN, &cwf_eigenvectors->block_size, &cwf_eigenvectors->process_column, &ZERO, &cwf_eigenvectors->process_columns );

    MPI_Allreduce(&cwf_eigenvectors->local_rows, &cwf_eigenvectors->maximum_rows,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);
    MPI_Allreduce(&cwf_eigenvectors->local_columns, &cwf_eigenvectors->maximum_columns,1,MPI_INT,MPI_MAX,MPI_CommWD2[myworld2]);

    descinit_( cwf_eigenvectors->descriptor, &n2, &MaxN, &cwf_eigenvectors->block_size, &cwf_eigenvectors->block_size,
               &ZERO, &ZERO, &cwf_eigenvectors->context, &cwf_eigenvectors->local_rows, &info);

    cwf_eigenvectors->descriptor[1] = cwf_hopping->descriptor[1];

    /* C++ owns contiguous numeric storage; BLACS handles remain native. */
    workspace->WFs=OpenMX_Solver_Complex(scratch,"band-cwf:persistent:WFs",(size_t)cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns+1);
    for (i=0; i<(cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns+1); i++){
      workspace->WFs[i]=Complex(0.0,0.0);
    }
    workspace->Cs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Cs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Hs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Hs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Vs=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Vs",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->Ws=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:Ws",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    workspace->EVs_PAO=OpenMX_Solver_OverwriteComplex(scratch,"band-cwf:persistent:EVs_PAO",(size_t)cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns+1);
    OpenMX_CWF_Blocks(scratch,"band-cwf:persistent:Hop",1,knum_i,knum_j,knum_k,
        (size_t)cwf_hopping->maximum_rows*cwf_hopping->maximum_columns+1,sizeof(double complex),&workspace->Hop);
    for (i=0; i<knum_i; i++)for (j=0; j<knum_j; j++)for (k=0; k<knum_k; k++){
      double complex *cell=(double complex*)openmx_cwf_block_cell(&workspace->Hop,0,i,j,k);
      for (p=0; p<(cwf_hopping->maximum_rows*cwf_hopping->maximum_columns+1); p++)cell[p]=0.0+0.0*I;
    }

    /* save information of the memory usage */

    if (firsttime && memoryusage_fileout) {
      PrintMemory("Allocate_Free_Band_NonCol_CWF: Cs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: Hs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: Vs  ",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: Ws  ",sizeof(dcomplex)*cwf_projection->maximum_rows*cwf_projection->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: WFs ",sizeof(dcomplex)*cwf_orbitals->maximum_rows*cwf_orbitals->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: EVs_PAO",sizeof(dcomplex)*cwf_eigenvectors->maximum_rows*cwf_eigenvectors->maximum_columns,NULL);
      PrintMemory("Allocate_Free_Band_NonCol_CWF: Hop",sizeof(double)*knum_i*knum_j*knum_k*cwf_hopping->maximum_rows*cwf_hopping->maximum_columns,NULL);
    }

    firsttime = 0;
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

void Construct_Band_Ms(OpenMXSolverInvocation *scratch, int cpx_flag, double ****Mat, double *M1, dcomplex *Ms,
                        int *MP, double k1, double k2, double k3)
{
  static int firsttime=1;
  int i,j,k;
  int MA_AN,GA_AN,LB_AN,GB_AN,AN,Rn,l1,l2,l3;
  int wanA,wanB,tnoA,tnoB,Anum,Bnum,NUM;
  int num,tnum,num_orbitals;
  int ID,myid,numprocs,tag=999;
  int *My_NZeros;
  int *is1,*ie1,*is2;
  int *My_Matomnum,*order_GA;
  double sum,kRn,si,co;
  double Stime,Etime;
  double AStime,AEtime;
  MPI_Status stat;
  MPI_Request request;
  int ig,jg,il,jl,prow,pcol,brow,bcol;

  if (measure_time){
    dtime(&AStime);
    dtime(&Stime);
  }

  /* MPI */

  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);
  MPI_Barrier(mpi_comm_level1);

  /* allocation of arrays */

  My_NZeros=OpenMX_Solver_Int(scratch,"band-cwf:construct:My_NZeros",(size_t)numprocs);
  My_Matomnum=OpenMX_Solver_Int(scratch,"band-cwf:construct:My_Matomnum",(size_t)numprocs);
  is1=OpenMX_Solver_Int(scratch,"band-cwf:construct:is1",(size_t)numprocs);
  ie1=OpenMX_Solver_Int(scratch,"band-cwf:construct:ie1",(size_t)numprocs);
  is2=OpenMX_Solver_Int(scratch,"band-cwf:construct:is2",(size_t)numprocs);
  order_GA=OpenMX_Solver_Int(scratch,"band-cwf:construct:order_GA",(size_t)(atomnum+2));

  if (firsttime && memoryusage_fileout) {
  PrintMemory("Construct_Band_Ms: My_NZeros", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: SP_NZeros", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: SP_Atoms", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: is1", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: ie1", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: is2", sizeof(int)*numprocs,NULL);
  PrintMemory("Band_DFT_NonCol: order_GA", sizeof(int)*(atomnum+2),NULL);
  }
  firsttime = 1;

  /* find my total number of non-zero elements in myid */

  My_NZeros[myid] = 0;
  for (MA_AN=1; MA_AN<=Matomnum; MA_AN++){
    GA_AN = M2G[MA_AN];
    wanA = WhatSpecies[GA_AN];
    tnoA = Spe_Total_CNO[wanA];

    num = 0;      
    for (LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){
      GB_AN = natn[GA_AN][LB_AN];
      wanB = WhatSpecies[GB_AN];
      tnoB = Spe_Total_CNO[wanB];
      num += tnoB;
    }

    My_NZeros[myid] += tnoA*num;
  }

  for (ID=0; ID<numprocs; ID++){
    MPI_Bcast(&My_NZeros[ID],1,MPI_INT,ID,mpi_comm_level1);
  }

  tnum = 0;
  for (ID=0; ID<numprocs; ID++){
    tnum += My_NZeros[ID];
  }  

  is1[0] = 0;
  ie1[0] = My_NZeros[0] - 1;

  for (ID=1; ID<numprocs; ID++){
    is1[ID] = ie1[ID-1] + 1;
    ie1[ID] = is1[ID] + My_NZeros[ID] - 1;
  }  

  /* set is2 and order_GA */

  My_Matomnum[myid] = Matomnum;
  for (ID=0; ID<numprocs; ID++){
    MPI_Bcast(&My_Matomnum[ID],1,MPI_INT,ID,mpi_comm_level1);
  }

  is2[0] = 1;
  for (ID=1; ID<numprocs; ID++){
    is2[ID] = is2[ID-1] + My_Matomnum[ID-1];
  }
  
  for (MA_AN=1; MA_AN<=Matomnum; MA_AN++){
    order_GA[is2[myid]+MA_AN-1] = M2G[MA_AN];
  }

  for (ID=0; ID<numprocs; ID++){
    MPI_Bcast(&order_GA[is2[ID]],My_Matomnum[ID],MPI_INT,ID,mpi_comm_level1);
  }

  /* set MP */

  Anum = 1;
  for (i=1; i<=atomnum; i++){
    MP[i] = Anum;
    wanA = WhatSpecies[i];
    Anum += Spe_Total_CNO[wanA];
  }
  NUM = Anum - 1;

  /* set M1 */

  for (i=0; i<tnum; i++) M1[i] = 0.0;

  k = is1[myid];
  for (MA_AN=1; MA_AN<=Matomnum; MA_AN++){
    GA_AN = M2G[MA_AN];
    wanA = WhatSpecies[GA_AN];
    tnoA = Spe_Total_CNO[wanA];
    for (i=0; i<tnoA; i++){
      for (LB_AN=0; LB_AN<=FNAN[GA_AN]; LB_AN++){
        GB_AN = natn[GA_AN][LB_AN];
        wanB = WhatSpecies[GB_AN];
        tnoB = Spe_Total_CNO[wanB];
        for (j=0; j<tnoB; j++){
          M1[k] = Mat[MA_AN][LB_AN][i][j]; 
          k++;
	}
      }
    }
  }

  if (measure_time){
    dtime(&Etime);
    printf("timeB1 myid=%2d %15.12f\n",myid,Etime-Stime);
  }

  if (measure_time){
    dtime(&Stime);
  }

  /* MPI M1 */

  MPI_Allreduce(MPI_IN_PLACE, &M1[0], tnum, MPI_DOUBLE, MPI_SUM, mpi_comm_level1);

  if (measure_time){
    dtime(&Etime);
    printf("timeB2 myid=%2d %15.12f\n",myid,Etime-Stime);
  }

  if (measure_time){
    dtime(&Stime);
  }

  /* M1 -> Ms */
  
  k = 0;
  for (AN=1; AN<=atomnum; AN++){
    GA_AN = order_GA[AN];
    wanA = WhatSpecies[GA_AN];
    tnoA = Spe_Total_CNO[wanA];
    Anum = MP[GA_AN];

    for (i=0; i<tnoA; i++){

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

	for (j=0; j<tnoB; j++){
	  ig = Anum+i;
	  jg = Bnum+j;
	    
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

            if (cpx_flag==0){
	      Ms[(jl-1)*na_rows+il-1].r += M1[k]*co;
	      Ms[(jl-1)*na_rows+il-1].i += M1[k]*si;
	    }
            else if (cpx_flag==1){
	      Ms[(jl-1)*na_rows+il-1].r -= M1[k]*si;
	      Ms[(jl-1)*na_rows+il-1].i += M1[k]*co;
	    }
	  }
	    
	  k++;
	}
      }
    }
  }

  if (measure_time){
    dtime(&Etime);
    printf("timeB3 myid=%2d %15.12f\n",myid,Etime-Stime);
  }

  /* freeing of arrays */







  if (measure_time){
    dtime(&AEtime);
    printf("timeB_all myid=%2d %15.12f\n",myid,AEtime-AStime);
  }
}

void Band_Dispersion_NonCol_CWF(OpenMXCWFGrids *grids, OpenMXSolverInvocation *scratch, const OpenMXChemicalPotentials *chemical,  int nkpath, int *n_perk, double ***kpath, char ***kname,
				 int TNum_CWFs, const OpenMXCWFBlocks *TB_Hopping,
				 int knum_i, int knum_j, int knum_k, MPI_Comm mpi_comm_level5 ) 
{
  OpenMXCWFGrid *cwf_band=&grids->matrix[OPENMX_CWF_BAND_GRID];

  int i,j,k,ik,l,l1,l2,l3,ll1,ll2,ll3;
  int i_perk,id;
  double time0,k1,k2,k3;
  dcomplex *Hs,*Cs;
  OpenMXCWFBlocks *EigenVal;
  double kRn,si,co;
  double complex ctmp;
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

  EigenVal=OpenMX_CWF_PathValues(scratch,nkpath,n_perk,1,TNum_CWFs);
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

		ctmp = (co+I*si)*((double complex*)openmx_cwf_block_cell(TB_Hopping,0,ll1,ll2,ll3))[j*cwf_band->local_rows+i];;

		Hs[j*cwf_band->local_rows+i].r += creal(ctmp);
		Hs[j*cwf_band->local_rows+i].i += cimag(ctmp);

	      } // j
	    } // i

	  } // l3
	} // l2
      } // l1

      /* diagonalize the Hamiltonian */

      if (scf_eigen_lib_flag==1){
  
	F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)
          ( &TNum_CWFs, &TNum_CWFs, Hs, &cwf_band->local_rows, &OpenMX_CWF_PathRow(EigenVal,ik,i_perk,0)[0],
            Cs, &cwf_band->local_rows, &cwf_band->block_size, &mpi_comm_rows_int, &mpi_comm_cols_int );
      }   

      else if (scf_eigen_lib_flag==GPUSOLVER && GPU_CPU_SWITCH_NUM<=TNum_CWFs
               && cwf_band->local_rows==TNum_CWFs && cwf_band->local_columns==TNum_CWFs){
	OpenMX_GpuSolver_DenseZheevx_0based(Hs,Cs,&OpenMX_CWF_PathRow(EigenVal,ik,i_perk,0)[0],
	                                   TNum_CWFs,TNum_CWFs,
#if OPENMX_GPU_HIP
	                                   "Band_DFT_NonCol_CWF CWF-band Hamiltonian GPU solver");
#else
	                                   "Band_DFT_NonCol_CWF CWF-band Hamiltonian GPUSOLVER");
#endif
      }

      else if (scf_eigen_lib_flag==2 || scf_eigen_lib_flag==GPUSOLVER){
  
#ifndef kcomp
	int mpiworld;
	mpiworld = MPI_Comm_c2f(mpi_comm_level5);
	F77_NAME(elpa_solve_evp_complex_2stage_double_impl,ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)
	  ( &TNum_CWFs, &TNum_CWFs, Hs, &cwf_band->local_rows, &OpenMX_CWF_PathRow(EigenVal,ik,i_perk,0)[0], Cs,
	    &cwf_band->local_rows, &cwf_band->block_size, &cwf_band->local_columns,
	    &mpi_comm_rows_int, &mpi_comm_cols_int, &mpiworld );
#endif

      } 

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

    fprintf(fp_Band," %d  %d  %18.15f\n",TNum_CWFs,0,chemical->chemical_potential);  /* set SpinP_switch==0 */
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

	fprintf(fp_Band,"%d %18.15f %18.15f %18.15f\n", TNum_CWFs,k1,k2,k3);

	for (l=0; l<TNum_CWFs; l++) {
	  fprintf(fp_Band,"%18.15f ",OpenMX_CWF_PathRow(EigenVal,ik,i_perk,0)[l]);
	}
	fprintf(fp_Band  ,"\n");
      }
    }

    fclose(fp_Band);

  } /* if (myid==Host_ID) */
  
  /* elapsed time */
  dtime(&TEtime);
}
