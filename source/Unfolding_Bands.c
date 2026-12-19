/**********************************************************************
  Unfolding_Bands.c

     Unfolding_Bands.c is a subroutine to calculate unfolded weight
     at given k-points for the file output.

  Log of Band_Unfolding.c:

      6/Jan/2016  Released by Chi-Cheng Lee
      23/Dec/2023  Modified by M. FUKUDA
          - Added update_mapN2n
          - Reconstruct the algorithm for calculating weight.
          - MPI parallelization.


***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include "openmx_common.h"
#include "openmx_core_unfolding_plan.h"
#include "openmx_solver_workspace.h"
#include "openmx_unfolding_weights.h"
#include "mpi.h"
#include <omp.h>

static void Merge_unfolding_output(const char* file_EV, int digit, int numprocs);
static void generate_gnuplot_example(const OpenMXIoUnfolding *settings,
                                     const OpenMXUnfoldingPlanView *plan, int SpinP_switch);

static double dot(const double* v1,const double* v2) {
  double dotsum=0.;
  int i;
  for (i=0; i<3; i++) dotsum+=v1[i]*v2[i];
  return dotsum;
}

/* Both matrices are replicated on entry. For n < 100 use LAPACK directly,
   as Eigen_PHH already does below 20. Its intermediate Householder path
   can lose accuracy in a nearly degenerate overlap matrix and split the
   spectrum of the transformed Hamiltonian (e.g. bcc Fe at P). The caller
   can consume its local columns from the replicated eigenvectors. */
static void diagonalize_unfolding(MPI_Comm comm, dcomplex **matrix, double *values,
                                   int n, int states, int broadcast)
{
  if (n < 100)
    EigenBand_lapack(matrix, values, n, n, 1);
  else
    Eigen_PHH(comm, matrix, values, n, states, broadcast);
}

/* Get_OneD_HS_Col supplies one-based atom numbers and orbital offsets.
   The reference-cell maps use zero-based atom numbers. */
typedef struct {
  int atoms;
  const int *orbitals, *first_orbital, *order, *last_neighbor;
  int *const *neighbor, *const *cell;
  const int *overlap_start;
  const double *overlap;
  const OpenMXUnfoldingPlanView *plan;
} UnfoldingProjection;

/* Project the full eigenspace before taking absolute values or clipping.
   spin_offset is zero for a scalar state and n for the second spinor block. */
static void project_unfolded_group(const UnfoldingProjection *p, const double K[3],
                                    dcomplex *const *vectors, int spin_offset,
                                    OpenMXUnfoldRows group, int threads, dcomplex ***weights)
{
  for (int t = 0; t < threads; ++t)
    for (int a = 0; a < p->atoms; ++a)
      memset(weights[t][a], 0, p->orbitals[a] * sizeof(dcomplex));

#pragma omp parallel for
  for (int ma = 0; ma < p->atoms; ++ma) {
    dcomplex **local = weights[omp_get_thread_num()];
    const int a = p->order[ma+1];
    const int na = p->orbitals[a-1];
    const int start_a = p->first_orbital[a];
    int offset = p->overlap_start[ma];
    for (int h = 0; h <= p->last_neighbor[a]; ++h) {
      const int b = p->neighbor[a][h] - 1;
      const int nb = p->orbitals[b];
      const OpenMXUnfoldingPlanView *plan = p->plan;
      const size_t rn = plan->translation_ids[b * plan->cell_count + p->cell[a][h]];
      const dcomplex phase = Cexp(Complex(0., dot(K, plan->translations[rn].v)));
      const int ref = plan->groups[b];
      for (int image = plan->offsets[ref]; image < plan->offsets[ref+1]; ++image) {
        const int mb = plan->images[image];
        const int start_b = p->first_orbital[mb+1];
        /* Map only orbitals present on both sites, retaining the overlap stride. */
        const int common = nb < p->orbitals[mb] ? nb : p->orbitals[mb];
        const size_t r0 = plan->translation_ids[mb * plan->cell_count];
        const dcomplex factor = Cmul(phase, Cexp(Complex(0., -dot(K, plan->translations[r0].v))));
        for (int i = group.first; i <= group.last; ++i) {
          const dcomplex *left = vectors[i] + start_a;
          const dcomplex *right = vectors[i] + start_b;
          for (int m = 0; m < na; ++m) {
            int k = offset + m * nb;
            for (int l = 0; l < common; ++l) {
              dcomplex pair = Cmul(Conjg(left[m]), right[l]);
              if (spin_offset)
                pair = Cadd(pair, Cmul(Conjg(left[m+spin_offset]), right[l+spin_offset]));
              const dcomplex term = Cmul(factor, RCmul(p->overlap[k++], pair));
              local[mb][l] = Cadd(local[mb][l], term);
            }
          }
        }
      }
      offset += na * nb;
    }
  }
}

/* Keep the energy, multiplicity and MPI file order of the selected bands. */
static void write_unfolded_group(FILE *total_file, FILE *orbital_file, double distance,
                                 const double *e, double mu, OpenMXUnfoldRows rows,
                                 OpenMXUnfoldRows group, double total, int atoms,
                                 const int *orbitals, dcomplex **weights)
{
  const int first = group.first > rows.first ? group.first : rows.first;
  const int last = group.last < rows.last ? group.last : rows.last;
  for (int i = first; i <= last; ++i) {
    const double energy = (e[i] - mu) * eV2Hartree;
    fprintf(total_file, "%f %f %10.7f\n", distance, energy, total);
    fprintf(orbital_file, "%f %f ", distance, energy);
    for (int j = 0; j < atoms; ++j)
      for (int k = 0; k < orbitals[j]; ++k)
        fprintf(orbital_file, "%e ", weights[j][k].r);
    fprintf(orbital_file, "\n");
  }
}

static void Unfolding_Bands_Col(const OpenMXUnfoldingInput *input,
                                const OpenMXUnfoldingPlanView *plan,
                                const OpenMXChemicalPotentials *chemical,
                                int SpinP_switch, 
                                double *****nh,
                                double ****CntOLP)
{

  const double unfold_lbound = input->settings.lower_bound;
  const double unfold_ubound = input->settings.upper_bound;
  const double *unfold_origin = plan->origin;
  const double coe = plan->volume_ratio;
  const int *Norbperatom = plan->orbitals;
  const int totnkpts = plan->point_count;
  dcomplex*** tmp_weight;

  int i,j,k,l,n;
  int *MP,*order_GA,*My_NZeros,*SP_NZeros,*SP_Atoms;
  int i1,j1,spin,size_H1;
  int l1,l2,l3,kloop;
  int h_AN,wanA,tnoA,wanB,tnoB;
  int GA_AN,Anum;
  int Rn,AN;
  int mul,m,wan1,TNO1,Gc_AN;
  int Gh_AN, wan2, TNO2;
  int LB_AN,GB_AN,Bnum;

  double tmp,av_num;
  double k1,k2,k3,sum,sumi;
  double EV_cut0;
  double **ko,*M1,**EIGEN;
  double *koS;
  double *S1,**H1;
  dcomplex ***H,**S,***C;
  dcomplex Ctmp1,Ctmp2;
  double kRn,si,co;
  char *Name_Angular[Supported_MaxL+1][2*(Supported_MaxL+1)+1];
  char file_EV[YOUSO10];
  FILE *fp_EV;
  FILE *fp_EV1;
  FILE *fp_EV2;
  FILE *fp_EV3;
  //char buf[fp_bsize];          /* setvbuf */
  //char buf1[fp_bsize];          /* setvbuf */
  //char buf2[fp_bsize];          /* setvbuf */
  //char buf3[fp_bsize];          /* setvbuf */
  int numprocs,myid,ID,digit,fd;
  int Nthrds;

  int *is1,*ie1;
  int* count_k4S;


  int MA;

  MPI_Status *stat_send;
  MPI_Request *request_send;
  MPI_Request *request_recv;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);
  digit = (int)log10(numprocs) + 1;
  /*****************************************************
        allocation of arrays for eigenvalue problem 
  *****************************************************/

  MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
  order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
  My_NZeros = (int*)malloc(sizeof(int)*numprocs);
  SP_NZeros = (int*)malloc(sizeof(int)*numprocs);
  SP_Atoms = (int*)malloc(sizeof(int)*numprocs);

  n = plan->orbital_count;

  ko = (double**)malloc(sizeof(double*)*List_YOUSO[23]);
  for (i=0; i<List_YOUSO[23]; i++){
    ko[i] = (double*)malloc(sizeof(double)*(n+1));
  }

  koS = (double*)malloc(sizeof(double)*(n+1));

  EIGEN = (double**)malloc(sizeof(double*)*List_YOUSO[23]);
  for (j=0; j<List_YOUSO[23]; j++){
    EIGEN[j] = (double*)malloc(sizeof(double)*(n+1));
  }

  H = (dcomplex***)malloc(sizeof(dcomplex**)*List_YOUSO[23]);
  for (i=0; i<List_YOUSO[23]; i++){
    H[i] = (dcomplex**)malloc(sizeof(dcomplex*)*(n+1));
    for (j=0; j<n+1; j++){
      H[i][j] = (dcomplex*)malloc(sizeof(dcomplex)*(n+1));
    }
  }

  S = (dcomplex**)malloc(sizeof(dcomplex*)*(n+1));
  for (i=0; i<n+1; i++){
    S[i] = (dcomplex*)malloc(sizeof(dcomplex)*(n+1));
  }

  M1 = (double*)malloc(sizeof(double)*(n+1));

  C = (dcomplex***)malloc(sizeof(dcomplex**)*List_YOUSO[23]);
  for (i=0; i<List_YOUSO[23]; i++){
    C[i] = (dcomplex**)malloc(sizeof(dcomplex*)*(n+1));
    for (j=0; j<n+1; j++){
      C[i][j] = (dcomplex*)malloc(sizeof(dcomplex)*(n+1));
    }
  }

  /*****************************************************
        allocation of arrays for parallelization 
  *****************************************************/

  stat_send = malloc(sizeof(MPI_Status)*numprocs);
  request_send = malloc(sizeof(MPI_Request)*numprocs);
  request_recv = malloc(sizeof(MPI_Request)*numprocs);

  is1 = (int*)malloc(sizeof(int)*numprocs);
  ie1 = (int*)malloc(sizeof(int)*numprocs);

  if ( numprocs<=n ){

    av_num = (double)n/(double)numprocs;

    for (ID=0; ID<numprocs; ID++){
      is1[ID] = (int)(av_num*(double)ID) + 1; 
      ie1[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is1[0] = 1;
    ie1[numprocs-1] = n; 

  }

  else{

    for (ID=0; ID<n; ID++){
      is1[ID] = ID + 1; 
      ie1[ID] = ID + 1;
    }
    for (ID=n; ID<numprocs; ID++){
      is1[ID] =  1;
      ie1[ID] = -2;
    }
  }

  /* find size_H1 */
  size_H1 = Get_OneD_HS_Col(0, CntOLP, &tmp, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

  /* allocation of S1 and H1 */
  S1 = (double*)malloc(sizeof(double)*size_H1);
  H1 = (double**)malloc(sizeof(double*)*(SpinP_switch+1));
  for (spin=0; spin<(SpinP_switch+1); spin++){
    H1[spin] = (double*)malloc(sizeof(double)*size_H1);
  }

  /* Get S1 */
  size_H1 = Get_OneD_HS_Col(1, CntOLP, S1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

  if (SpinP_switch==0){ 
    size_H1 = Get_OneD_HS_Col(1, nh[0], H1[0], MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  }
  else {
    size_H1 = Get_OneD_HS_Col(1, nh[0], H1[0], MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    size_H1 = Get_OneD_HS_Col(1, nh[1], H1[1], MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  }

  count_k4S = (int*)malloc(sizeof(int)*atomnum);

  k=0;
  for (MA=0; MA<atomnum; MA++) {
    count_k4S[MA] = k;
    GA_AN = order_GA[MA+1];
    wan1 = WhatSpecies[GA_AN];
    TNO1 = Spe_Total_CNO[wan1];
    for (h_AN=0; h_AN<=FNAN[GA_AN]; h_AN++) {
      Gh_AN = natn[GA_AN][h_AN];
      wan2 = WhatSpecies[Gh_AN];
      TNO2 = Spe_Total_CNO[wan2];

      k = k + TNO1*TNO2;
    }
  }



  /*****************************************************
         Solve eigenvalue problem at each k-point
  *****************************************************/

  const UnfoldingProjection projection = {
    atomnum, Norbperatom, MP, order_GA, FNAN, natn, ncn, count_k4S, S1,
    plan
  };
  Nthrds = omp_get_max_threads();
  tmp_weight=(dcomplex***)malloc(sizeof(dcomplex**)*Nthrds);
  for (i=0; i<Nthrds; i++){
    tmp_weight[i]=(dcomplex**)malloc(sizeof(dcomplex*)*atomnum);
    for (j=0; j<atomnum; j++){
      tmp_weight[i][j]=(dcomplex*)malloc(sizeof(dcomplex)*Norbperatom[j]);
    }
  }


  Name_Angular[0][0] = "s          ";
  Name_Angular[1][0] = "px         ";
  Name_Angular[1][1] = "py         ";
  Name_Angular[1][2] = "pz         ";
  Name_Angular[2][0] = "d3z^2-r^2  ";
  Name_Angular[2][1] = "dx^2-y^2   ";
  Name_Angular[2][2] = "dxy        ";
  Name_Angular[2][3] = "dxz        ";
  Name_Angular[2][4] = "dyz        ";
  Name_Angular[3][0] = "f5z^2-3r^2 ";
  Name_Angular[3][1] = "f5xz^2-xr^2";
  Name_Angular[3][2] = "f5yz^2-yr^2";
  Name_Angular[3][3] = "fzx^2-zy^2 ";
  Name_Angular[3][4] = "fxyz       ";
  Name_Angular[3][5] = "fx^3-3*xy^2";
  Name_Angular[3][6] = "f3yx^2-y^3 ";
  Name_Angular[4][0] = "g1         ";
  Name_Angular[4][1] = "g2         ";
  Name_Angular[4][2] = "g3         ";
  Name_Angular[4][3] = "g4         ";
  Name_Angular[4][4] = "g5         ";
  Name_Angular[4][5] = "g6         ";
  Name_Angular[4][6] = "g7         ";
  Name_Angular[4][7] = "g8         ";
  Name_Angular[4][8] = "g9         ";

  if (myid==Host_ID){
    strcpy(file_EV,".EV");
    fnjoint(filepath,filename,file_EV);
    if ((fp_EV = fopen(file_EV,"a")) != NULL){
      fprintf(fp_EV,"\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"          Unfolding calculation for band structure         \n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"                                                                          \n");
      fprintf(fp_EV," Origin of the Reference cell is set to (%f %f %f) (Bohr).\n\n",
              unfold_origin[0],unfold_origin[1],unfold_origin[2]);
      fprintf(fp_EV," Unfolded weights at specified k points are stored in System.Name.unfold_totup(dn).\n");
      fprintf(fp_EV," Individual orbital weights are stored in System.Name.unfold_orbup(dn).\n");
      fprintf(fp_EV," The format is: k_dis(Bohr^{-1})  energy(eV)  weight.\n\n");
      fprintf(fp_EV," The sequence for the orbital weights in System.Name.unfold_orbup(dn) is given below.\n\n");

      i1 = 1;

      for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
        wan1 = WhatSpecies[Gc_AN];
        for (l=0; l<=Supported_MaxL; l++){
          for (mul=0; mul<Spe_Num_CBasis[wan1][l]; mul++){
            for (m=0; m<(2*l+1); m++){
              fprintf(fp_EV,"  %4d ",i1);
              if (l==0 && mul==0 && m==0)
                fprintf(fp_EV,"%4d %3s %d %s",
                        Gc_AN,SpeName[wan1],mul,Name_Angular[l][m]);
              else
                fprintf(fp_EV,"         %d %s",
                        mul,Name_Angular[l][m]);
              fprintf(fp_EV,"\n");
              i1++;
            }
          }
        }
      }

      fprintf(fp_EV,"\n"); 
      fprintf(fp_EV,"\n  The total number of calculated k points is %i.\n",totnkpts);
      fprintf(fp_EV,"  The number of calculated k points on each path is \n");
 
      fprintf(fp_EV,"  For each path: ("); 
      for (i=0; i<plan->segment_count; ++i){
        fprintf(fp_EV," %i",plan->segments[i].count);
      }
      fprintf(fp_EV," )\n\n");

      fprintf(fp_EV,"                 ka         kb         kc\n");
      fflush(stdout);

      for (kloop=0; kloop<totnkpts; ++kloop){
        const OpenMXUnfoldingPoint *point = &plan->points[kloop];
        fprintf(fp_EV,"  %3d/%3d   %10.6f %10.6f %10.6f\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);
      }

      fprintf(fp_EV,"\n");
      fclose(fp_EV);

    }
    else{
      printf("Failure of saving the EV file.\n");
      fclose(fp_EV);
    }
  }

  if (SpinP_switch==0) {

    //strcpy(file_EV,".unfold_totup");
    sprintf(file_EV,".unfold_totup_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);

    fp_EV = fopen(file_EV,"w");
    if (fp_EV == NULL) {
      printf("Failure of saving the System.Name.unfold_totup file.\n");
      fclose(fp_EV);
    }

    //strcpy(file_EV,".unfold_orbup");
    sprintf(file_EV,".unfold_orbup_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);
    fp_EV1 = fopen(file_EV,"w");

    if (fp_EV1 == NULL) {
      printf("Failure of saving the System.Name.unfold_orbup file.\n");
      fclose(fp_EV1);
    }

  } 
  else if (SpinP_switch==1) {
    //strcpy(file_EV,".unfold_totup");
    sprintf(file_EV,".unfold_totup_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);
    fp_EV = fopen(file_EV,"w");
    if (fp_EV == NULL) {
      printf("Failure of saving the System.Name.unfold_totup file.\n");
      fclose(fp_EV);
    }
    //strcpy(file_EV,".unfold_orbup");
    sprintf(file_EV,".unfold_orbup_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);
    fp_EV1 = fopen(file_EV,"w");
    if (fp_EV1 == NULL) {
      printf("Failure of saving the System.Name.unfold_orbup file.\n");
      fclose(fp_EV1);
    }
    //strcpy(file_EV,".unfold_totdn");
    sprintf(file_EV,".unfold_totdn_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);
    fp_EV2 = fopen(file_EV,"w");
    if (fp_EV2 == NULL) {
      printf("Failure of saving the System.Name.unfold_totdn file.\n");
      fclose(fp_EV2);
    }
    //strcpy(file_EV,".unfold_orbdn");
    sprintf(file_EV,".unfold_orbdn_%0*i",digit,myid);
    fnjoint(filepath,filename,file_EV);
    fp_EV3 = fopen(file_EV,"w");
    if (fp_EV3 == NULL) {
      printf("Failure of saving the System.Name.unfold_orbdn file.\n");
      fclose(fp_EV3);
    }
  }

  /* for gnuplot example */
  if (myid==Host_ID){
    generate_gnuplot_example(&input->settings,plan,SpinP_switch);
  }
  /* end gnuplot example */

  /* for standard output */

  if (myid==Host_ID && 0<level_stdout) {
    printf(" The number of selected k points is %i.\n",totnkpts);

    printf(" For each path: (");
    for (i=0; i<plan->segment_count; ++i){
      printf(" %i",plan->segments[i].count);
    }
    printf(" )\n\n");
    printf("                 ka         kb         kc\n");
  }

  MPI_Barrier(mpi_comm_level1);

  for (kloop=0; kloop<totnkpts; ++kloop) {
      const OpenMXUnfoldingPoint *point = &plan->points[kloop];
      /* for standard output */
     
      if (myid==Host_ID && 0<level_stdout) {

        if (kloop+1==totnkpts)
          printf("  %3d/%3d   %10.6f %10.6f %10.6f\n\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);
        else 
          printf("  %3d/%3d   %10.6f %10.6f %10.6f\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);

        fflush(stdout);
      }

      k1 = point->supercell[0];
      k2 = point->supercell[1];
      k3 = point->supercell[2];

      /* make S */

      for (i1=1; i1<=n; i1++){
        for (j1=1; j1<=n; j1++){
          S[i1][j1] = Complex(0.0,0.0);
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
            for (j=0; j<tnoB; j++){

              S[Anum+i][Bnum+j].r += S1[k]*co;
              S[Anum+i][Bnum+j].i += S1[k]*si;

              k++;
            }
          }
        }
      }

      /* diagonalization of S */
      diagonalize_unfolding(mpi_comm_level1,S,koS,n,n,1);

      if (3<=level_stdout){
        printf("  kloop %i, k1 k2 k3 %10.6f %10.6f %10.6f\n",kloop+1,k1,k2,k3);
        for (i1=1; i1<=n; i1++){
          printf("  Eigenvalues of OLP  %2d  %15.12f\n",i1,koS[i1]);
        }
      }

      /* minus eigenvalues to 1.0e-14 */

      for (l=1; l<=n; l++){
        if (koS[l]<0.0) koS[l] = 1.0e-14;
      }

      /* calculate S*1/sqrt(koS) */

      for (l=1; l<=n; l++) M1[l] = 1.0/sqrt(koS[l]);

      /* S * M1  */

      for (i1=1; i1<=n; i1++){
        for (j1=1; j1<=n; j1++){
          S[i1][j1].r = S[i1][j1].r*M1[j1];
          S[i1][j1].i = S[i1][j1].i*M1[j1];
        } 
      } 

      /* loop for spin */

      for (spin=0; spin<=SpinP_switch; spin++){

        /* make H */

        for (i1=1; i1<=n; i1++){
          for (j1=1; j1<=n; j1++){
            H[spin][i1][j1] = Complex(0.0,0.0);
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

              for (j=0; j<tnoB; j++){

                H[spin][Anum+i][Bnum+j].r += H1[spin][k]*co;
                H[spin][Anum+i][Bnum+j].i += H1[spin][k]*si;

                k++;

              }
            }
          }
        }

        /* first transpose of S */

        for (i1=1; i1<=n; i1++){
          for (j1=i1+1; j1<=n; j1++){
            Ctmp1 = S[i1][j1];
            Ctmp2 = S[j1][i1];
            S[i1][j1] = Ctmp2;
            S[j1][i1] = Ctmp1;
          }
        }

        /****************************************************
                      M1 * U^t * H * U * M1
        ****************************************************/

        /* H * U * M1 */

#pragma omp parallel for shared(spin,n,myid,is1,ie1,S,H,C) private(i1,j1,l) 

        for (j1=is1[myid]; j1<=ie1[myid]; j1++){

          for (i1=1; i1<=(n-1); i1+=2){

            double sum0  = 0.0, sum1  = 0.0;
            double sumi0 = 0.0, sumi1 = 0.0;

            for (l=1; l<=n; l++){
              sum0  += H[spin][i1+0][l].r*S[j1][l].r - H[spin][i1+0][l].i*S[j1][l].i;
              sum1  += H[spin][i1+1][l].r*S[j1][l].r - H[spin][i1+1][l].i*S[j1][l].i;

              sumi0 += H[spin][i1+0][l].r*S[j1][l].i + H[spin][i1+0][l].i*S[j1][l].r;
              sumi1 += H[spin][i1+1][l].r*S[j1][l].i + H[spin][i1+1][l].i*S[j1][l].r;
            }

            C[spin][j1][i1+0].r = sum0;
            C[spin][j1][i1+1].r = sum1;

            C[spin][j1][i1+0].i = sumi0;
            C[spin][j1][i1+1].i = sumi1;
          }

          for (; i1<=n; i1++){

            double sum  = 0.0;
            double sumi = 0.0;

            for (l=1; l<=n; l++){
              sum  += H[spin][i1][l].r*S[j1][l].r - H[spin][i1][l].i*S[j1][l].i;
              sumi += H[spin][i1][l].r*S[j1][l].i + H[spin][i1][l].i*S[j1][l].r;
            }

            C[spin][j1][i1].r = sum;
            C[spin][j1][i1].i = sumi;
          }

        } /* i1 */ 

        /* M1 * U^+ H * U * M1 */

#pragma omp parallel for shared(spin,n,is1,ie1,myid,S,H,C) private(i1,j1,l)  

        for (i1=1; i1<=n; i1++){
          for (j1=is1[myid]; j1<=ie1[myid]; j1++){
  
            double sum  = 0.0;
            double sumi = 0.0;

            for (l=1; l<=n; l++){
              sum  +=  S[i1][l].r*C[spin][j1][l].r + S[i1][l].i*C[spin][j1][l].i;
              sumi +=  S[i1][l].r*C[spin][j1][l].i - S[i1][l].i*C[spin][j1][l].r;
            }

            H[spin][j1][i1].r = sum;
            H[spin][j1][i1].i = sumi;

          }
        } 

        /* broadcast H */

        BroadCast_ComplexMatrix(mpi_comm_level1,H[spin],n,is1,ie1,myid,numprocs,
                                stat_send,request_send,request_recv);

        /* H to C */

        for (i1=1; i1<=n; i1++){
          for (j1=1; j1<=n; j1++){
            C[spin][j1][i1] = H[spin][i1][j1];
          }
        }

        /* penalty for ill-conditioning states */

        EV_cut0 = 1.0e-9;

        for (i1=1; i1<=n; i1++){

          if (koS[i1]<EV_cut0){
            C[spin][i1][i1].r += pow((koS[i1]/EV_cut0),-2.0) - 1.0;
          }
 
          /* cutoff the interaction between the ill-conditioned state */
 
          if (1.0e+3<C[spin][i1][i1].r){
            for (j1=1; j1<=n; j1++){
              C[spin][i1][j1] = Complex(0.0,0.0);
              C[spin][j1][i1] = Complex(0.0,0.0);
            }
            C[spin][i1][i1].r = 1.0e+4;
          }
        }

        /* diagonalization of C */
        diagonalize_unfolding(mpi_comm_level1,C[spin],ko[spin],n,n,0);

        for (i1=1; i1<=n; i1++){
          EIGEN[spin][i1] = ko[spin][i1];
        }

        /****************************************************
          transformation to the original eigenvectors.
                 NOTE JRCAT-244p and JAIST-2122p 
        ****************************************************/

        /*  The H matrix is distributed by row */

        for (i1=1; i1<=n; i1++){
          for (j1=is1[myid]; j1<=ie1[myid]; j1++){
            H[spin][j1][i1] = C[spin][i1][j1];
          }
        }

        /* second transpose of S */

        for (i1=1; i1<=n; i1++){
          for (j1=i1+1; j1<=n; j1++){
            Ctmp1 = S[i1][j1];
            Ctmp2 = S[j1][i1];
            S[i1][j1] = Ctmp2;
            S[j1][i1] = Ctmp1;
          }
        }

        /* C is distributed by row in each processor */

#pragma omp parallel for shared(spin,n,is1,ie1,myid,S,H,C) private(i1,j1,l,sum,sumi)  

        for (j1=is1[myid]; j1<=ie1[myid]; j1++){
          for (i1=1; i1<=n; i1++){

            sum  = 0.0;
            sumi = 0.0;
            for (l=1; l<=n; l++){
              sum  += S[i1][l].r*H[spin][j1][l].r - S[i1][l].i*H[spin][j1][l].i;
              sumi += S[i1][l].r*H[spin][j1][l].i + S[i1][l].i*H[spin][j1][l].r;
            }

            C[spin][j1][i1].r = sum;
            C[spin][j1][i1].i = sumi;
          }
        }

        /* broadcast C:
           C is distributed by row in each processor
        */

        BroadCast_ComplexMatrix(mpi_comm_level1,C[spin],n,is1,ie1,myid,numprocs,
                                stat_send,request_send,request_recv);

      } /* spin */

      MPI_Barrier(mpi_comm_level1);

      /****************************************************
                          Output
      ****************************************************/


      const double *K = point->cartesian;

      const double mu = chemical->chemical_potential;
      OpenMXUnfoldRows windows[2];
      for (spin = 0; spin <= SpinP_switch; ++spin)
        windows[spin] = openmx_unfold_window(EIGEN[spin], n, mu, unfold_lbound, unfold_ubound);
      openmx_unfold_distribute(windows, SpinP_switch + 1, numprocs, myid);

      for (spin = 0; spin <= SpinP_switch; ++spin) {
        const OpenMXUnfoldRows rows = windows[spin];
        OpenMXUnfoldRows group = {0, 0};
        while (openmx_unfold_next_group(EIGEN[spin], n, rows, &group)) {
          project_unfolded_group(&projection, K, C[spin], 0, group, Nthrds, tmp_weight);
          const double total = openmx_unfold_reduce(tmp_weight, Nthrds, atomnum, Norbperatom,
                                                    group.last - group.first + 1, coe);
          write_unfolded_group(spin == 0 ? fp_EV : fp_EV2, spin == 0 ? fp_EV1 : fp_EV3,
                               point->distance, EIGEN[spin], mu, rows, group, total,
                               atomnum, Norbperatom, tmp_weight[0]);
        }
      }

  }  /* kloop */

  if (fp_EV != NULL) {
    fd = fileno(fp_EV); 
    fsync(fd);
    fclose(fp_EV);
  }
  if (fp_EV1 != NULL){
    fd = fileno(fp_EV1); 
    fsync(fd);
    fclose(fp_EV1);
  }
  if ((SpinP_switch==1)&&(fp_EV2 != NULL)) {
    fd = fileno(fp_EV2); 
    fsync(fd);
    fclose(fp_EV2);
  }
  if ((SpinP_switch==1)&&(fp_EV3 != NULL)) {
    fd = fileno(fp_EV3); 
    fsync(fd);
    fclose(fp_EV3);
  }

  MPI_Barrier(mpi_comm_level1);

  /* Merge output files */

  if (myid==Host_ID){
    if (SpinP_switch==0) {

      sprintf(file_EV,".unfold_totup");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);

      sprintf(file_EV,".unfold_orbup");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);

    } 
    else if (SpinP_switch==1) {
      sprintf(file_EV,".unfold_totup");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);

      sprintf(file_EV,".unfold_orbup");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);

      sprintf(file_EV,".unfold_totdn");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);

      sprintf(file_EV,".unfold_orbdn");
      fnjoint(filepath,filename,file_EV);
      Merge_unfolding_output(file_EV, digit, numprocs);
    }
  }



  /****************************************************
                       free arrays
  ****************************************************/

  free(count_k4S);
  for (i=0; i<Nthrds; i++) for (j=0; j<atomnum; j++) free(tmp_weight[i][j]);
  for (i=0; i<Nthrds; i++) free(tmp_weight[i]); free(tmp_weight);

  free(stat_send);
  free(request_send);
  free(request_recv);

  free(is1);
  free(ie1);

  free(MP);
  free(order_GA);
  free(My_NZeros);
  free(SP_NZeros);
  free(SP_Atoms);

  for (i=0; i<List_YOUSO[23]; i++){
    free(ko[i]);
  }
  free(ko);

  free(koS);

  for (j=0; j<List_YOUSO[23]; j++){
    free(EIGEN[j]);
  }
  free(EIGEN);

  for (i=0; i<List_YOUSO[23]; i++){
    for (j=0; j<n+1; j++){
      free(H[i][j]);
    }
    free(H[i]);
  }
  free(H);  

  for (i=0; i<n+1; i++){
    free(S[i]);
  }
  free(S);

  free(M1);

  for (i=0; i<List_YOUSO[23]; i++){
    for (j=0; j<n+1; j++){
      free(C[i][j]);
    }
    free(C[i]);
  }
  free(C);

  free(S1);

  for (spin=0; spin<(SpinP_switch+1); spin++){
    free(H1[spin]);
  }
  free(H1);

}




static void Unfolding_Bands_NonCol(const OpenMXUnfoldingInput *input,
                                   const OpenMXUnfoldingPlanView *plan,
                                   const OpenMXChemicalPotentials *chemical,
                                   int SpinP_switch, 
                                   double *****nh,
                                   double *****ImNL,
                                   double ****CntOLP)
{

  const double unfold_lbound = input->settings.lower_bound;
  const double unfold_ubound = input->settings.upper_bound;
  const double *unfold_origin = plan->origin;
  const double coe = plan->volume_ratio;
  const int *Norbperatom = plan->orbitals;
  const int totnkpts = plan->point_count;
  dcomplex*** tmp_weight;

  int i,j,k,l,n,m,jj1,jj2,n2;
  int *MP;
  int *order_GA;
  int *My_NZeros;
  int *SP_NZeros;
  int *SP_Atoms;
  int i1,j1,size_H1;
  int l1,l2,l3,kloop,AN,Rn;
  int h_AN,wanA,tnoA,wanB,tnoB;
  int GA_AN, wan1, TNO1, Anum;
  int Gh_AN, wan2, TNO2;
  int MaxN;
  int mul,Gc_AN;
  int LB_AN,GB_AN,Bnum;

  double tmp,av_num;
  double k1,k2,k3;
  double *S1;
  double *RH0;
  double *RH1;
  double *RH2;
  double *RH3;
  double *IH0;
  double *IH1;
  double *IH2;
  double *ko,*M1,*EIGEN;
  double *koS;
  dcomplex **H,**S,**C;
  dcomplex Ctmp1,Ctmp2;
  double **Ctmp;
  double kRn,si,co;

  char *Name_Angular[Supported_MaxL+1][2*(Supported_MaxL+1)+1];
  char file_EV[YOUSO10];
  FILE *fp_EV;
  FILE *fp_EV1;
  int numprocs,myid,ID,digit;
  int OMPID,Nthrds;
  int *is1,*ie1;
  int *is2,*ie2;
  int *is12,*ie12;
  MPI_Status *stat_send;
  MPI_Request *request_send;
  MPI_Request *request_recv;

  int* count_k4S;

  int MA;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);
  digit = (int)log10(numprocs) + 1;
  n = plan->orbital_count;
  n2 = 2*n + 2;

  MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
  order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));

  My_NZeros = (int*)malloc(sizeof(int)*numprocs);
  SP_NZeros = (int*)malloc(sizeof(int)*numprocs);
  SP_Atoms = (int*)malloc(sizeof(int)*numprocs);

  ko = (double*)malloc(sizeof(double)*n2);
  koS = (double*)malloc(sizeof(double)*(n+1));

  EIGEN = (double*)malloc(sizeof(double)*n2);

  H = (dcomplex**)malloc(sizeof(dcomplex*)*n2);
  for (j=0; j<n2; j++){
    H[j] = (dcomplex*)malloc(sizeof(dcomplex)*n2);
  }

  S = (dcomplex**)malloc(sizeof(dcomplex*)*n2);
  for (i=0; i<n2; i++){
    S[i] = (dcomplex*)malloc(sizeof(dcomplex)*n2);
  }

  M1 = (double*)malloc(sizeof(double)*n2);

  C = (dcomplex**)malloc(sizeof(dcomplex*)*n2);
  for (j=0; j<n2; j++){
    C[j] = (dcomplex*)malloc(sizeof(dcomplex)*n2);
  }

  Ctmp = (double**)malloc(sizeof(double*)*n2);
  for (j=0; j<n2; j++){
    Ctmp[j] = (double*)malloc(sizeof(double)*n2);
  }

  /*****************************************************
        allocation of arrays for parallelization 
  *****************************************************/

  stat_send = malloc(sizeof(MPI_Status)*numprocs);
  request_send = malloc(sizeof(MPI_Request)*numprocs);
  request_recv = malloc(sizeof(MPI_Request)*numprocs);

  is1 = (int*)malloc(sizeof(int)*numprocs);
  ie1 = (int*)malloc(sizeof(int)*numprocs);

  is12 = (int*)malloc(sizeof(int)*numprocs);
  ie12 = (int*)malloc(sizeof(int)*numprocs);

  is2 = (int*)malloc(sizeof(int)*numprocs);
  ie2 = (int*)malloc(sizeof(int)*numprocs);

  if ( numprocs<=n ){

    av_num = (double)n/(double)numprocs;

    for (ID=0; ID<numprocs; ID++){
      is1[ID] = (int)(av_num*(double)ID) + 1; 
      ie1[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is1[0] = 1;
    ie1[numprocs-1] = n; 

  }

  else{

    for (ID=0; ID<n; ID++){
      is1[ID] = ID + 1; 
      ie1[ID] = ID + 1;
    }
    for (ID=n; ID<numprocs; ID++){
      is1[ID] =  1;
      ie1[ID] = -2;
    }
  }

  for (ID=0; ID<numprocs; ID++){
    is12[ID] = 2*is1[ID] - 1;
    ie12[ID] = 2*ie1[ID];
  }

  /* make is2 and ie2 */ 

  MaxN = 2*n;

  if ( numprocs<=MaxN ){

    av_num = (double)MaxN/(double)numprocs;

    for (ID=0; ID<numprocs; ID++){
      is2[ID] = (int)(av_num*(double)ID) + 1; 
      ie2[ID] = (int)(av_num*(double)(ID+1)); 
    }

    is2[0] = 1;
    ie2[numprocs-1] = MaxN; 
  }

  else{
    for (ID=0; ID<MaxN; ID++){
      is2[ID] = ID + 1; 
      ie2[ID] = ID + 1;
    }
    for (ID=MaxN; ID<numprocs; ID++){
      is2[ID] =  1;
      ie2[ID] = -2;
    }
  }

  /* find size_H1 */
  size_H1 = Get_OneD_HS_Col(0, CntOLP, &tmp, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

  /* allocation of arrays */
  S1  = (double*)malloc(sizeof(double)*size_H1);
  RH0 = (double*)malloc(sizeof(double)*size_H1);
  RH1 = (double*)malloc(sizeof(double)*size_H1);
  RH2 = (double*)malloc(sizeof(double)*size_H1);
  RH3 = (double*)malloc(sizeof(double)*size_H1);
  IH0 = (double*)malloc(sizeof(double)*size_H1);
  IH1 = (double*)malloc(sizeof(double)*size_H1);
  IH2 = (double*)malloc(sizeof(double)*size_H1);

  /* set S1, RH0, RH1, RH2, RH3, IH0, IH1, IH2 */

  size_H1 = Get_OneD_HS_Col(1, CntOLP, S1,  MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  size_H1 = Get_OneD_HS_Col(1, nh[0],  RH0, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  size_H1 = Get_OneD_HS_Col(1, nh[1],  RH1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  size_H1 = Get_OneD_HS_Col(1, nh[2],  RH2, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  size_H1 = Get_OneD_HS_Col(1, nh[3],  RH3, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);

  if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0 
      && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){  
    
    /* nothing is done. */
  }
  else {
    size_H1 = Get_OneD_HS_Col(1, ImNL[0], IH0, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    size_H1 = Get_OneD_HS_Col(1, ImNL[1], IH1, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
    size_H1 = Get_OneD_HS_Col(1, ImNL[2], IH2, MP, order_GA, My_NZeros, SP_NZeros, SP_Atoms);
  }

  count_k4S = (int*)malloc(sizeof(int)*atomnum);
  k=0;
  for (MA=0; MA<atomnum; MA++) {
    count_k4S[MA] = k;
    GA_AN = order_GA[MA+1];
    wan1 = WhatSpecies[GA_AN];
    TNO1 = Spe_Total_CNO[wan1];
    for (h_AN=0; h_AN<=FNAN[GA_AN]; h_AN++) {
      Gh_AN = natn[GA_AN][h_AN];
      wan2 = WhatSpecies[Gh_AN];
      TNO2 = Spe_Total_CNO[wan2];

      k = k + TNO1*TNO2;
    }
  }



  /*****************************************************
         Solve eigenvalue problem at each k-point
  *****************************************************/

  const UnfoldingProjection projection = {
    atomnum, Norbperatom, MP, order_GA, FNAN, natn, ncn, count_k4S, S1,
    plan
  };
  Nthrds = omp_get_max_threads();
  tmp_weight=(dcomplex***)malloc(sizeof(dcomplex**)*Nthrds);
  for (i=0; i<Nthrds; i++){
    tmp_weight[i]=(dcomplex**)malloc(sizeof(dcomplex*)*atomnum);
    for (j=0; j<atomnum; j++){
      tmp_weight[i][j]=(dcomplex*)malloc(sizeof(dcomplex)*Norbperatom[j]);
    }
  }

  Name_Angular[0][0] = "s          ";
  Name_Angular[1][0] = "px         ";
  Name_Angular[1][1] = "py         ";
  Name_Angular[1][2] = "pz         ";
  Name_Angular[2][0] = "d3z^2-r^2  ";
  Name_Angular[2][1] = "dx^2-y^2   ";
  Name_Angular[2][2] = "dxy        ";
  Name_Angular[2][3] = "dxz        ";
  Name_Angular[2][4] = "dyz        ";
  Name_Angular[3][0] = "f5z^2-3r^2 ";
  Name_Angular[3][1] = "f5xz^2-xr^2";
  Name_Angular[3][2] = "f5yz^2-yr^2";
  Name_Angular[3][3] = "fzx^2-zy^2 ";
  Name_Angular[3][4] = "fxyz       ";
  Name_Angular[3][5] = "fx^3-3*xy^2";
  Name_Angular[3][6] = "f3yx^2-y^3 ";
  Name_Angular[4][0] = "g1         ";
  Name_Angular[4][1] = "g2         ";
  Name_Angular[4][2] = "g3         ";
  Name_Angular[4][3] = "g4         ";
  Name_Angular[4][4] = "g5         ";
  Name_Angular[4][5] = "g6         ";
  Name_Angular[4][6] = "g7         ";
  Name_Angular[4][7] = "g8         ";
  Name_Angular[4][8] = "g9         ";

  if (myid==Host_ID){
    strcpy(file_EV,".EV");
    fnjoint(filepath,filename,file_EV);
    if ((fp_EV = fopen(file_EV,"a")) != NULL){
      fprintf(fp_EV,"\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"          Unfolding calculation for band structure         \n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"***********************************************************\n");
      fprintf(fp_EV,"                                                                          \n");
      fprintf(fp_EV," Origin of the Reference cell is set to (%f %f %f) (Bohr).\n\n",
              unfold_origin[0],unfold_origin[1],unfold_origin[2]);
      fprintf(fp_EV," Unfolded weights at specified k points are stored in System.Name.unfold_totup(dn).\n");
      fprintf(fp_EV," Individual orbital weights are stored in System.Name.unfold_orbup(dn).\n");
      fprintf(fp_EV," The format is: k_dis(Bohr^{-1})  energy(eV)  weight.\n\n");
      fprintf(fp_EV," The sequence for the orbital weights in System.Name.unfold_orbup(dn) is given below.\n\n");
      fflush(stdout);

      i1 = 1;

      for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
        wan1 = WhatSpecies[Gc_AN];
        for (l=0; l<=Supported_MaxL; l++){
          for (mul=0; mul<Spe_Num_CBasis[wan1][l]; mul++){
            for (m=0; m<(2*l+1); m++){
              fprintf(fp_EV,"  %4d ",i1);
              if (l==0 && mul==0 && m==0)
                fprintf(fp_EV,"%4d %3s %d %s",
                        Gc_AN,SpeName[wan1],mul,Name_Angular[l][m]);
              else
                fprintf(fp_EV,"         %d %s",
                        mul,Name_Angular[l][m]);
              fprintf(fp_EV,"\n");
              i1++;
            }
          }
        }
      }
      fflush(stdout);
  
      fprintf(fp_EV,"\n"); 
      fprintf(fp_EV,"\n  The total number of calculated k points is %i.\n",totnkpts);
      fprintf(fp_EV,"  The number of calculated k points on each path is \n");

      fprintf(fp_EV,"  For each path: ("); 
      for (i=0; i<plan->segment_count; ++i){
        fprintf(fp_EV," %i",plan->segments[i].count);
      }
      fprintf(fp_EV," )\n\n");

      fprintf(fp_EV,"                 ka         kb         kc\n");
      fflush(stdout);

      for (kloop=0; kloop<totnkpts; ++kloop){
        const OpenMXUnfoldingPoint *point = &plan->points[kloop];
        fprintf(fp_EV,"  %3d/%3d   %10.6f %10.6f %10.6f\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);
      }

      fprintf(fp_EV,"\n");
      fclose(fp_EV);
    }
    else{
      printf("Failure of saving the EV file.\n");
      fclose(fp_EV);
    }
  }

  //strcpy(file_EV,".unfold_tot");
  sprintf(file_EV,".unfold_tot_%0*i",digit,myid);
  fnjoint(filepath,filename,file_EV);
  fp_EV = fopen(file_EV,"w");
  if (fp_EV == NULL) {
    printf("Failure of saving the System.Name.unfold_totup file.\n");
    fclose(fp_EV);
  }
  //strcpy(file_EV,".unfold_orb");
  sprintf(file_EV,".unfold_orb_%0*i",digit,myid);
  fnjoint(filepath,filename,file_EV);
  fp_EV1 = fopen(file_EV,"w");
  if (fp_EV1 == NULL) {
    printf("Failure of saving the System.Name.unfold_orbup file.\n");
    fclose(fp_EV1);
  }

  /* for gnuplot example */
  if (myid==Host_ID){
    generate_gnuplot_example(&input->settings,plan,SpinP_switch);
  }
  /* end gnuplot example */

  /* for standard output */

  if (myid==Host_ID && 0<level_stdout) {
    printf(" The number of selected k points is %i.\n",totnkpts);

    printf(" For each path: (");
    for (i=0; i<plan->segment_count; ++i){
      printf(" %i",plan->segments[i].count);
    }
    printf(" )\n\n");
    printf("                 ka         kb         kc\n"); fflush(stdout);
  }

  for (kloop=0; kloop<totnkpts; ++kloop) {
      const OpenMXUnfoldingPoint *point = &plan->points[kloop];
      /* for standard output */
     
      if (myid==Host_ID && 0<level_stdout) {

        if (kloop+1==totnkpts)
          printf("  %3d/%3d   %10.6f %10.6f %10.6f\n\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);
        else 
          printf("  %3d/%3d   %10.6f %10.6f %10.6f\n",kloop+1,totnkpts,point->reference[0],point->reference[1],point->reference[2]);

        fflush(stdout);
      }

      k1 = point->supercell[0];
      k2 = point->supercell[1];
      k3 = point->supercell[2];

      /* make S and H */

      for (i=1; i<=n; i++){
        for (j=1; j<=n; j++){
          S[i][j] = Complex(0.0,0.0);
        } 
      } 

      for (i=1; i<=2*n; i++){
        for (j=1; j<=2*n; j++){
          H[i][j] = Complex(0.0,0.0);
        } 
      } 

      /* non-spin-orbit coupling and non-LDA+U */
      if (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0 
          && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0){  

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
              for (j=0; j<tnoB; j++){

                H[Anum+i  ][Bnum+j  ].r += co*RH0[k];
                H[Anum+i  ][Bnum+j  ].i += si*RH0[k];

                H[Anum+i+n][Bnum+j+n].r += co*RH1[k];
                H[Anum+i+n][Bnum+j+n].i += si*RH1[k];
            
                H[Anum+i  ][Bnum+j+n].r += co*RH2[k] - si*RH3[k];
                H[Anum+i  ][Bnum+j+n].i += si*RH2[k] + co*RH3[k];

                S[Anum+i  ][Bnum+j  ].r += co*S1[k];
                S[Anum+i  ][Bnum+j  ].i += si*S1[k];

                k++;
              }
            }
          }
        }
      }

      /* spin-orbit coupling or LDA+U */
      else {  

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
              for (j=0; j<tnoB; j++){

                H[Anum+i  ][Bnum+j  ].r += co*RH0[k] - si*IH0[k];
                H[Anum+i  ][Bnum+j  ].i += si*RH0[k] + co*IH0[k];

                H[Anum+i+n][Bnum+j+n].r += co*RH1[k] - si*IH1[k];
                H[Anum+i+n][Bnum+j+n].i += si*RH1[k] + co*IH1[k];
            
                H[Anum+i  ][Bnum+j+n].r += co*RH2[k] - si*(RH3[k]+IH2[k]);
                H[Anum+i  ][Bnum+j+n].i += si*RH2[k] + co*(RH3[k]+IH2[k]);

                S[Anum+i  ][Bnum+j  ].r += co*S1[k];
                S[Anum+i  ][Bnum+j  ].i += si*S1[k];

                k++;
              }
            }
          }
        }
      }

      /* set off-diagonal part */

      for (i=1; i<=n; i++){
        for (j=1; j<=n; j++){
          H[j+n][i].r = H[i][j+n].r;
          H[j+n][i].i =-H[i][j+n].i;
        } 
      } 

      /* diagonalization of S */
      diagonalize_unfolding(mpi_comm_level1,S,koS,n,n,1);

      /* minus eigenvalues to 1.0e-10 */

      for (l=1; l<=n; l++){
        if (koS[l]<1.0e-10) koS[l] = 1.0e-10;
      }

      /* calculate S*1/sqrt(koS) */

      for (l=1; l<=n; l++) koS[l] = 1.0/sqrt(koS[l]);

      /* S * 1.0/sqrt(koS[l]) */

#pragma omp parallel for shared(n,S,koS) private(i1,j1) 

      for (i1=1; i1<=n; i1++){
        for (j1=1; j1<=n; j1++){
          S[i1][j1].r = S[i1][j1].r*koS[j1];
          S[i1][j1].i = S[i1][j1].i*koS[j1];
        } 
      } 

      /****************************************************
                  set H' and diagonalize it
      ****************************************************/

      /* U'^+ * H * U * M1 */

      /* transpose S */

      for (i1=1; i1<=n; i1++){
        for (j1=i1+1; j1<=n; j1++){
          Ctmp1 = S[i1][j1];
          Ctmp2 = S[j1][i1];
          S[i1][j1] = Ctmp2;
          S[j1][i1] = Ctmp1;
        }
      }

      /* H * U' */
      /* C is distributed by row in each processor */

#pragma omp parallel shared(C,S,H,n,is1,ie1,myid) private(OMPID,Nthrds,i1,j1,l)
      { 

        /* get info. on OpenMP */ 

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();

        for (i1=1+OMPID; i1<=2*n; i1+=Nthrds){
          for (j1=is1[myid]; j1<=ie1[myid]; j1++){

            double sum_r0 = 0.0;
            double sum_i0 = 0.0;

            double sum_r1 = 0.0;
            double sum_i1 = 0.0;

            for (l=1; l<=n; l++){
              sum_r0 += H[i1][l  ].r*S[j1][l].r - H[i1][l  ].i*S[j1][l].i;
              sum_i0 += H[i1][l  ].r*S[j1][l].i + H[i1][l  ].i*S[j1][l].r;

              sum_r1 += H[i1][n+l].r*S[j1][l].r - H[i1][n+l].i*S[j1][l].i;
              sum_i1 += H[i1][n+l].r*S[j1][l].i + H[i1][n+l].i*S[j1][l].r;
            }

            C[2*j1-1][i1].r = sum_r0;
            C[2*j1-1][i1].i = sum_i0;

            C[2*j1  ][i1].r = sum_r1;
            C[2*j1  ][i1].i = sum_i1;
          }
        } 

      } /* #pragma omp parallel */

      /* U'^+ H * U' */
      /* H is distributed by row in each processor */

#pragma omp parallel shared(C,S,H,n,is1,ie1,myid) private(OMPID,Nthrds,i1,j1,l,jj1,jj2)
      { 

        /* get info. on OpenMP */ 

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();

        for (j1=is1[myid]+OMPID; j1<=ie1[myid]; j1+=Nthrds){
          for (i1=1; i1<=n; i1++){

            double sum_r00 = 0.0;
            double sum_i00 = 0.0;

            double sum_r01 = 0.0;
            double sum_i01 = 0.0;

            double sum_r10 = 0.0;
            double sum_i10 = 0.0;

            double sum_r11 = 0.0;
            double sum_i11 = 0.0;

            jj1 = 2*j1 - 1;
            jj2 = 2*j1;

            for (l=1; l<=n; l++){

              sum_r00 += S[i1][l].r*C[jj1][l  ].r + S[i1][l].i*C[jj1][l  ].i;
              sum_i00 += S[i1][l].r*C[jj1][l  ].i - S[i1][l].i*C[jj1][l  ].r;

              sum_r01 += S[i1][l].r*C[jj1][l+n].r + S[i1][l].i*C[jj1][l+n].i;
              sum_i01 += S[i1][l].r*C[jj1][l+n].i - S[i1][l].i*C[jj1][l+n].r;

              sum_r10 += S[i1][l].r*C[jj2][l  ].r + S[i1][l].i*C[jj2][l  ].i;
              sum_i10 += S[i1][l].r*C[jj2][l  ].i - S[i1][l].i*C[jj2][l  ].r;

              sum_r11 += S[i1][l].r*C[jj2][l+n].r + S[i1][l].i*C[jj2][l+n].i;
              sum_i11 += S[i1][l].r*C[jj2][l+n].i - S[i1][l].i*C[jj2][l+n].r;
            }

            H[jj1][2*i1-1].r = sum_r00;
            H[jj1][2*i1-1].i = sum_i00;

            H[jj1][2*i1  ].r = sum_r01;
            H[jj1][2*i1  ].i = sum_i01;

            H[jj2][2*i1-1].r = sum_r10;
            H[jj2][2*i1-1].i = sum_i10;

            H[jj2][2*i1  ].r = sum_r11;
            H[jj2][2*i1  ].i = sum_i11;

          }
        }

      } /* #pragma omp parallel */

      /* broadcast H */

      BroadCast_ComplexMatrix(mpi_comm_level1,H,2*n,is12,ie12,myid,numprocs,
                              stat_send,request_send,request_recv);

      /* H to C (transposition) */

#pragma omp parallel for shared(n,C,H) private(j1)

      for (i1=1; i1<=2*n; i1++){
        for (j1=1; j1<=2*n; j1++){
          C[j1][i1].r = H[i1][j1].r;
          C[j1][i1].i = H[i1][j1].i;
        }
      }

      /* solve the standard eigenvalue problem */
      /*  The output C matrix is distributed by column. */

      diagonalize_unfolding(mpi_comm_level1,C,ko,2*n,MaxN,0);

      for (i1=1; i1<=MaxN; i1++){
        EIGEN[i1] = ko[i1];
      }

      /* calculation of wave functions */

      /*  The H matrix is distributed by row */

      for (i1=1; i1<=2*n; i1++){
        for (j1=is2[myid]; j1<=ie2[myid]; j1++){
          H[j1][i1] = C[i1][j1];
        }
      }

      /* transpose */

      for (i1=1; i1<=n; i1++){
        for (j1=i1+1; j1<=n; j1++){
          Ctmp1 = S[i1][j1];
          Ctmp2 = S[j1][i1];
          S[i1][j1] = Ctmp2;
          S[j1][i1] = Ctmp1;
        }
      }

      /* C is distributed by row in each processor */

#pragma omp parallel shared(C,S,H,n,is2,ie2,myid) private(OMPID,Nthrds,i1,j1,l,l1)
      { 

        /* get info. on OpenMP */ 

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();

        for (j1=is2[myid]+OMPID; j1<=ie2[myid]; j1+=Nthrds){
          for (i1=1; i1<=n; i1++){

            double sum_r0 = 0.0; 
            double sum_i0 = 0.0;

            double sum_r1 = 0.0; 
            double sum_i1 = 0.0;

            l1 = 0; 

            for (l=1; l<=n; l++){

              l1++; 

              sum_r0 +=  S[i1][l].r*H[j1][l1].r - S[i1][l].i*H[j1][l1].i;
              sum_i0 +=  S[i1][l].r*H[j1][l1].i + S[i1][l].i*H[j1][l1].r;

              l1++; 

              sum_r1 +=  S[i1][l].r*H[j1][l1].r - S[i1][l].i*H[j1][l1].i;
              sum_i1 +=  S[i1][l].r*H[j1][l1].i + S[i1][l].i*H[j1][l1].r;
            } 

            C[j1][i1  ].r = sum_r0;
            C[j1][i1  ].i = sum_i0;

            C[j1][i1+n].r = sum_r1;
            C[j1][i1+n].i = sum_i1;

          }
        }

      } /* #pragma omp parallel */

      /* broadcast C: C is distributed by row in each processor */

      BroadCast_ComplexMatrix(mpi_comm_level1,C,2*n,is2,ie2,myid,numprocs,
                              stat_send,request_send,request_recv);

      /* C to H (transposition)
         H consists of column vectors
      */ 

      //for (i1=1; i1<=MaxN; i1++){
      //  for (j1=1; j1<=2*n; j1++){
      //    H[j1][i1] = C[i1][j1];
      //  }
      //}

      MPI_Barrier(mpi_comm_level1);

      /****************************************************
                        Output
      ****************************************************/

      const double *K = point->cartesian;

      const double mu = chemical->chemical_potential;
      OpenMXUnfoldRows rows = openmx_unfold_window(EIGEN, MaxN, mu, unfold_lbound, unfold_ubound);
      openmx_unfold_distribute(&rows, 1, numprocs, myid);
      OpenMXUnfoldRows group = {0, 0};
      while (openmx_unfold_next_group(EIGEN, MaxN, rows, &group)) {
        project_unfolded_group(&projection, K, C, n, group, Nthrds, tmp_weight);
        const double total = openmx_unfold_reduce(tmp_weight, Nthrds, atomnum, Norbperatom,
                                                  group.last - group.first + 1, coe);
        write_unfolded_group(fp_EV, fp_EV1, point->distance, EIGEN, mu, rows,
                             group, total, atomnum, Norbperatom, tmp_weight[0]);
      }

      MPI_Barrier(mpi_comm_level1);

  }  /* kloop */


  if (fp_EV != NULL) fclose(fp_EV);
  if (fp_EV1 != NULL) fclose(fp_EV1);

  MPI_Barrier(mpi_comm_level1);

  /* Merge output files */

  if (myid==Host_ID){
    sprintf(file_EV,".unfold_tot");
    fnjoint(filepath,filename,file_EV);
    Merge_unfolding_output(file_EV, digit, numprocs);

    sprintf(file_EV,".unfold_orb");
    fnjoint(filepath,filename,file_EV);
    Merge_unfolding_output(file_EV, digit, numprocs);
  }


  /****************************************************
                       free arrays
  ****************************************************/

  free(count_k4S);
  for (i=0; i<Nthrds; i++) for (j=0; j<atomnum; j++) free(tmp_weight[i][j]);
  for (i=0; i<Nthrds; i++) free(tmp_weight[i]); free(tmp_weight);


  free(stat_send);
  free(request_send);
  free(request_recv);

  free(is1);
  free(ie1);
  free(is2);
  free(ie2);
  free(is12);
  free(ie12);

  free(MP);
  free(order_GA);

  free(My_NZeros);
  free(SP_NZeros);
  free(SP_Atoms);

  free(ko);
  free(koS);

  free(S1);
  free(RH0);
  free(RH1);
  free(RH2);
  free(RH3);
  free(IH0);
  free(IH1);
  free(IH2);

  free(EIGEN);

  for (j=0; j<n2; j++){
    free(H[j]);
  }
  free(H);

  for (i=0; i<n2; i++){
    free(S[i]);
  }
  free(S);

  free(M1);

  for (j=0; j<n2; j++){
    free(C[j]);
  }
  free(C);

  for (j=0; j<n2; j++){
    free(Ctmp[j]);
  }
  free(Ctmp);

}


typedef struct {
  const OpenMXUnfoldingInput *input;
  const OpenMXChemicalPotentials *chemical;
  int spin;
  double *****nh, *****ImNL, ****CntOLP;
} UnfoldingArguments;

static int run_unfolding(OpenMXSolverInvocation *owner, void *opaque, double *result)
{
  const UnfoldingArguments *args = opaque;
  int rank, ranks;
  double start, end;
  MPI_Comm_size(mpi_comm_level1, &ranks);
  MPI_Comm_rank(mpi_comm_level1, &rank);
  *result = 0.0;
  if (rank == Host_ID && level_stdout > 0) {
    printf("\n*******************************************************\n");
    printf("                 Unfolding of Bands \n");
    printf("*******************************************************\n\n");
    fflush(stdout);
  }
  dtime(&start);

  OpenMXUnfoldingCrystal crystal = {0};
  crystal.atom_count = atomnum;
  crystal.cell_count = (size_t)TCpyCell + 1;
  crystal.volume = Cell_Volume;
  OpenMXUnfoldingSite *sites = OpenMX_Solver_Bytes(owner, "unfold:sites", atomnum, sizeof(*sites));
  OpenMXUnfoldingCell *cells = OpenMX_Solver_Bytes(owner, "unfold:cells", crystal.cell_count, sizeof(*cells));
  crystal.sites = sites;
  crystal.cells = cells;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      crystal.lattice[i][j] = tv[i+1][j+1];
      crystal.reciprocal[i][j] = rtv[i+1][j+1];
    }
  }
  for (int a = 0; a < atomnum; ++a) {
    sites[a].orbitals = Spe_Total_CNO[WhatSpecies[a+1]];
    for (int j = 0; j < 3; ++j) sites[a].position[j] = Gxyz[a+1][j+1];
  }
  for (size_t c = 0; c < crystal.cell_count; ++c)
    for (int j = 0; j < 3; ++j) cells[c].index[j] = atv_ijk[c][j+1];

  OpenMXUnfoldingPlanView plan;
  char error[256] = {0};
  const int ok = openmx_core_unfolding_prepare(owner, args->input, &crystal, &plan, error, sizeof(error));
  /* No rank can enter the eigensolver if another rank skipped the unfolding.
     Relay one diagnostic, including a failure local to a non-host rank. */
  const int failure = ok ? ranks : rank;
  int first_failure;
  MPI_Allreduce(&failure, &first_failure, 1, MPI_INT, MPI_MIN, mpi_comm_level1);
  if (first_failure != ranks) {
    MPI_Bcast(error, sizeof(error), MPI_CHAR, first_failure, mpi_comm_level1);
    if (rank == Host_ID) fprintf(stderr, "Unfolding skipped: %s\n", error);
    return 1;
  }
  if (rank == Host_ID && plan.near_boundary) {
    printf("Unfolding: atom near a reference-cell boundary at origin (%f %f %f). "
           "Check Unfolding.Referenceorigin.\n", plan.origin[0], plan.origin[1], plan.origin[2]);
  }

  if (args->spin == 3)
    Unfolding_Bands_NonCol(args->input, &plan, args->chemical, args->spin, args->nh, args->ImNL, args->CntOLP);
  else
    Unfolding_Bands_Col(args->input, &plan, args->chemical, args->spin, args->nh, args->CntOLP);
  dtime(&end);
  if (rank == Host_ID) {
    printf("<Unfolding calculations end, time=%7.5f (s)>\n", end-start);
    fflush(stdout);
  }
  return 1;
}

void Unfolding_Bands(const OpenMXUnfoldingInput *input,
                      const OpenMXChemicalPotentials *chemical,
                      int SpinP_switch,
                      double *****nh,
                      double *****ImNL,
                      double ****CntOLP)
{
  if (SpinP_switch != 0 && SpinP_switch != 1 && SpinP_switch != 3) return;
  UnfoldingArguments args = {input, chemical, SpinP_switch, nh, ImNL, CntOLP};
  OpenMX_Solver_Run(run_unfolding, &args);
}

static void Merge_unfolding_output(const char* file_EV, const int digit, const int numprocs) {

  char operate[500],operate1[500],operate2[500];
  int ID,c;
  FILE *fp1,*fp2;

  /* check whether the file exists, and if it exists, remove it. */

  sprintf(operate1,"%s",file_EV);
  fp1 = fopen(operate1, "r");   

  if (fp1!=NULL){
    fclose(fp1); 
    remove(operate1);
  }

  /* merge all the fraction files */

  for (ID=0; ID<numprocs; ID++){

    sprintf(operate1,"%s",file_EV);
    fp1 = fopen(operate1, "a");   
    fseek(fp1,0,SEEK_END);

    sprintf(operate2,"%s_%0*i",file_EV,digit,ID);
    fp2 = fopen(operate2,"r");

    if (fp2!=NULL){
      for (c=getc(fp2); c!=EOF; c=getc(fp2))  putc(c,fp1); 
      fclose(fp2); 
    }

    fclose(fp1); 
  }

   /* remove all the fraction files */
  for (ID=0; ID<numprocs; ID++){
    sprintf(operate,"%s_%0*i",file_EV,digit,ID);
    remove(operate);
  }

}

static void generate_gnuplot_example(const OpenMXIoUnfolding *settings,
                                     const OpenMXUnfoldingPlanView *plan, int SpinP_switch)
{

  char file_EV[YOUSO10];
  FILE *fp_EV0;
  const OpenMXUnfoldingSegment *segments = plan->segments;
  const int last = plan->segment_count-1;

  /* for gnuplot example */

  strcpy(file_EV,".unfold_plotexample");
  fnjoint(filepath,filename,file_EV);
  fp_EV0 = fopen(file_EV,"w");
  if (fp_EV0 == NULL) {
    printf("Failure of saving the System.Name.unfold_plotexample file.\n");
    return;
  }

  fprintf(fp_EV0,"set yrange [%f:%f]\n",settings->lower_bound*eV2Hartree,settings->upper_bound*eV2Hartree);
  fprintf(fp_EV0,"set ylabel 'Energy (eV)'\n");

  //printf("UnfoldBand_path_flag = %d\n",UnfoldBand_path_flag);fflush(stdout);

  fprintf(fp_EV0,"set xtics('%s' %f", segments[0].first, segments[0].start);
  for (int i = 0; i < last; ++i) {
    if (strcmp(segments[i+1].first, segments[i].last) == 0)
      fprintf(fp_EV0,",'%s' %f", segments[i].last, segments[i].end);
    else
      fprintf(fp_EV0,",'%s/%s' %f", segments[i+1].first, segments[i].last, segments[i].end);
  }
  if (plan->point_count > 1)
    fprintf(fp_EV0,",'%s' %f", segments[last].last, segments[last].end);
  fprintf(fp_EV0,")\n");
  if (segments[last].end > 0.0)
    fprintf(fp_EV0,"set xrange [0:%f]\n", segments[last].end);
  else
    fprintf(fp_EV0,"set xrange [-0.5:0.5]\n");
  fprintf(fp_EV0,"set arrow nohead from 0,0 to %f,0\n", segments[last].end);
  for (int i = 0; i < last; ++i) {
    fprintf(fp_EV0,"set arrow nohead from ");
    fprintf(fp_EV0,"%f,%f to %f,%f\n",segments[i].end,settings->lower_bound*eV2Hartree,
            segments[i].end,settings->upper_bound*eV2Hartree);
  }

  fprintf(fp_EV0,"set style circle radius 0\n");
  if (SpinP_switch==0 || SpinP_switch==1){
    fprintf(fp_EV0,"plot '%s.unfold_totup' using 1:2:($3)*0.05 notitle with circles lc rgb 'red'\n",filename);
  }
  else if(SpinP_switch==3){
    fprintf(fp_EV0,"plot '%s.unfold_tot' using 1:2:($3)*0.05 notitle with circles lc rgb 'red'\n",filename);
  }

  fclose(fp_EV0);

}

