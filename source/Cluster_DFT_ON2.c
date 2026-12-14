/**********************************************************************
  Cluster_DFT_ON2.c:

     Cluster_DFT_ON2.c is a subroutine to perform cluster calculations
     with an O(N^2~) method.

  Log of Cluster_DFT_ON2.c:

     11/Sep./2009  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "openmx_core_cluster2.h"
#include <time.h>
#include <complex.h>
#include "mpi.h"
#include "openmx_common.h"
#include "openmx_core_poles.h"
#include "lapack_prototypes.h"
#include <omp.h>

#define  measure_time       0

int Lapack_LU_Zinverse(int , dcomplex *);

/* Borrow the application's atom tables once, at the native boundary. */
typedef struct {
  int local_count;
  const int *global, *species, *orbitals, *neighbor_count;
  int *const *neighbors, *const *cells, *const *translations;
  double *const *positions;
  const double *cutoff;
} Cluster2Atoms;

static int Bisection_System(int Latomnum, const Cluster2Atoms *atoms, OpenMXCluster2Partition *part,
                             int *num0, int *numb, int *num1);

typedef struct {
  const OpenMXCorePoleView *poles;
  OpenMXChemicalPotentials *chemical;
  const OpenMXElectronicViews *electronic;
  int force, contracted, iteration, rank;
  MPI_Comm comm;
  Cluster2Atoms atoms;
  double beta, charge, core_charge;
  char error[192];
} Cluster2Calculation;

static int solve_cluster2(OpenMXCluster2View *work, void *args);
static void cluster2_abort(MPI_Comm comm, const char *message)
{
  fprintf(stderr, "Cluster2 failed: %s\n", message);
  MPI_Abort(comm,1);
}

double Cluster_DFT_ON2(const OpenMXCorePoleView *poles, OpenMXChemicalPotentials *chemical,
                       char *mode, int SCF_iter, int SpinP_switch, int contracted,
                       const OpenMXElectronicViews *electronic)
{
  const MPI_Comm comm=mpi_comm_level1;
  int ranks,rank;
  const int force = strcasecmp(mode,"force")==0;
  if (!force && strcasecmp(mode,"scf")!=0) return 0.0;
  if ((SpinP_switch!=0 && SpinP_switch!=1) || SO_switch!=0) {
    cluster2_abort(comm,"only collinear calculations without spin-orbit coupling are supported");
    return 0.0;
  }
  MPI_Comm_size(comm,&ranks);
  MPI_Comm_rank(comm,&rank);
  const int points = force ? poles->tables.energy.count : poles->tables.density.count;
  OpenMXCluster2Shape shape = {atomnum,0,0,SpinP_switch+1,points,ranks};
  Cluster2Calculation job = {
    .poles=poles, .chemical=chemical, .electronic=electronic,
    .force=force, .contracted=contracted, .iteration=SCF_iter, .rank=rank, .comm=comm,
    .atoms={Matomnum,M2G,WhatSpecies,Spe_Total_CNO,FNAN,natn,ncn,atv_ijk,Cell_Gxyz,Spe_Atom_Cut1},
    .beta=Beta, .charge=system_charge
  };
  /* Count exactly the contracted orbital pairs that will be packed below.
     The compressed indices and MPI counts must all fit in an int. */
  for (int a=1; a<=atomnum; ++a) {
    const int species = WhatSpecies[a], rows = Spe_Total_CNO[species];
    if (rows<=0 || rows>=INT_MAX-shape.order || FNAN[a]<0 || FNAN[a]==INT_MAX) {
      cluster2_abort(comm,"invalid matrix order");
      return 0.0;
    }
    shape.order += rows;
    job.core_charge += Spe_Core_Charge[species];
    for (int h=0; h<=FNAN[a]; ++h) {
      const int cols = Spe_Total_CNO[WhatSpecies[natn[a][h]]];
      if (cols<=0 || cols>(INT_MAX-shape.entries)/rows) {
        cluster2_abort(comm,"invalid packed matrix size");
        return 0.0;
      }
      shape.entries += rows*cols;
    }
  }
  char error[192];
  double start,stop;
  MPI_Barrier(comm);
  dtime(&start);
  if (!openmx_core_cluster2_run(shape,solve_cluster2,&job,error,sizeof(error))) {
    cluster2_abort(comm,job.error[0] ? job.error : error);
    return 0.0;
  }
  MPI_Barrier(comm);
  dtime(&stop);
  return stop-start;
}

static int Nested_Dissection(OpenMXCluster2View *work, OpenMXCluster2Partition *part, void *args)
{
  const Cluster2Atoms *atoms=args;
  int i,j,k,n,m,mp,i0,GA,Gc_AN,Anum,wanA,Latomnum,num0,numb,num1;
  const int nl=work->depth, mpmax=work->divisions, Nmat=work->shape.order;
  int (*Index_BC)[Nmat] = (int (*)[Nmat])work->permutation;
  int (*SindB)[mpmax] = (int (*)[mpmax])work->first_b;
  int (*EindB)[mpmax] = (int (*)[mpmax])work->last_b;
  int (*SindC)[mpmax] = (int (*)[mpmax])work->first_c;
  int (*EindC)[mpmax] = (int (*)[mpmax])work->last_c;
  const int *MP=work->atom_offset;
  const int stride=part->stride, width=part->width;
  double (*Cell_Gxyz2)[stride]=(double (*)[stride])part->coordinates;
  int (*OG2G)[stride]=(int (*)[stride])part->forward;
  int (*G2OG)[stride]=(int (*)[stride])part->reverse;
  int (*NN_natn)[width]=(int (*)[width])part->neighbors;
  int (*NN_ncn)[width]=(int (*)[width])part->cells;
  int *NN_FNAN=part->degree;
  int (*Atom_Index_BC)[stride]=(int (*)[stride])part->order;
  int (*Atom_SindB)[mpmax]=(int (*)[mpmax])part->first_b;
  int (*Atom_EindB)[mpmax]=(int (*)[mpmax])part->last_b;
  int (*Atom_SindC)[mpmax]=(int (*)[mpmax])part->first_c;
  int (*Atom_EindC)[mpmax]=(int (*)[mpmax])part->last_c;
  int *MP2=part->orbital;

  /**********************************************
      perform a nested dissection by bisection
  **********************************************/

  Atom_SindB[nl][0] = 1;
  Atom_EindB[nl][0] = work->shape.atoms;

  mp = 1;

  /* n: level of hierarchy */

  for (n=(nl-1); 0<=n; n--){

    /* m: child number */

    for (m=0; m<mp; m++){
      /* Map each atom to its one-based position in this block. Reset
         just these entries before traversing the next block. */
      const int first=Atom_SindB[n+1][m], last=Atom_EindB[n+1][m];
      for (i=first; i<=last; ++i) part->local[Atom_Index_BC[n+1][i]]=i-first+1;
      for (i=first; i<=last; ++i) {
        GA=Atom_Index_BC[n+1][i];
        int local=i-first+1;
        i0=0;
        for (j=0; j<=atoms->neighbor_count[GA]; ++j) {
          const int neighbor=part->local[atoms->neighbors[GA][j]];
          if (neighbor) {
            NN_natn[local][i0]=neighbor;
            NN_ncn[local][i0]=atoms->cells[GA][j];
            ++i0;
          }
        }
        NN_FNAN[local]=i0-1;
        for (k=1; k<=3; ++k) {
          Cell_Gxyz2[k][local]=atoms->positions[GA][k];
          OG2G[k][local]=GA;
          G2OG[k][local]=local;
        }
      }
      for (i=first; i<=last; ++i) part->local[Atom_Index_BC[n+1][i]]=0;
      Latomnum=last-first+1;
      if (Latomnum>0) {
        if (!Bisection_System(Latomnum,atoms,part,&num0,&numb,&num1)) return 0;
      }
      else {
        num0 = 0;
        numb = 0;
        num1 = 0;  
      }

      /* construct Atom_Index_BC for the C part */

      Atom_EindC[n][m] = Atom_EindB[n+1][m]; 
      Atom_SindC[n][m] = Atom_EindC[n][m] + 1 - numb;

      for (i=Atom_SindC[n][m]; i<=Atom_EindC[n][m]; i++){
        Atom_Index_BC[n][i] = OG2G[0][num0+i-Atom_SindC[n][m]+1];
      }

      /* construct Index_BC for the B parts */

      Atom_SindB[n][2*m] = Atom_SindB[n+1][m];
      Atom_EindB[n][2*m] = Atom_SindB[n][2*m] + num0 - 1;

      Atom_SindB[n][2*m+1] = Atom_EindB[n][2*m] + 1;
      Atom_EindB[n][2*m+1] = Atom_SindB[n][2*m+1] + num1 - 1;

      for (i=Atom_SindB[n][2*m]; i<=Atom_EindB[n][2*m]; i++){
        Atom_Index_BC[n][i] = OG2G[0][i-Atom_SindB[n][2*m]+1];
      }

      for (i=Atom_SindB[n][2*m+1]; i<=Atom_EindB[n][2*m+1]; i++){
        Atom_Index_BC[n][i] = OG2G[0][num0+numb+i-Atom_SindB[n][2*m+1]+1];
      }

    } /* m */

    mp *= 2; 

  } /* n */

  /*************************************************************
   reorder Atom_Index_BC so that the order of the global index 
   can be equivalent in all the Atom_Index_BCs 
  *************************************************************/

  mp = mpmax;

  for (n=0; n<nl; n++){

    for (m=0; m<mp; m++){
      for (i=Atom_SindB[n][m]; i<=Atom_EindB[n][m]; i++){
	Atom_Index_BC[n+1][i] = Atom_Index_BC[n][i];
      }
    }

    for (m=0; m<(mp/2); m++){
      for (i=Atom_SindC[n][m]; i<=Atom_EindC[n][m]; i++){
	Atom_Index_BC[n+1][i] = Atom_Index_BC[n][i];
      }
    }

    mp /= 2;
  }  

  /*************************************************************
             construct Index_BC using Atom_Index_BC 
  *************************************************************/

  /* set up MP2 where MP2[i=ordered index for atom] 
     gives an ordered index for orbital. */

  Anum = 1;
  for (i=1; i<=work->shape.atoms; i++){
    Gc_AN = Atom_Index_BC[nl][i];
    MP2[i] = Anum;
    wanA = atoms->species[Gc_AN];
    Anum += atoms->orbitals[wanA];
  }

  /* Index_BC for B */

  mp = mpmax;
  for (n=0; n<(nl+1); n++){
    for (m=0; m<mp; m++){

      i = Atom_SindB[n][m]; 
      SindB[n][m] = MP2[i]-1;

      i = Atom_EindB[n][m]; 
      Gc_AN = Atom_Index_BC[n][i];
      wanA = atoms->species[Gc_AN];
      EindB[n][m] = MP2[i] + atoms->orbitals[wanA]-2;

      for (i=Atom_SindB[n][m]; i<=Atom_EindB[n][m]; i++){

        Gc_AN = Atom_Index_BC[n][i];
        wanA = atoms->species[Gc_AN];
        i0 = MP2[i];

        for (j=MP[Gc_AN]; j<(MP[Gc_AN]+atoms->orbitals[wanA]); j++){
          Index_BC[n][i0-1] = j-1; 
          i0++;
	}
      }
    }

    mp /= 2;
  }

  /* Index_BC for C */

  mp = mpmax/2;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){

      i = Atom_SindC[n][m]; 
      SindC[n][m] = MP2[i]-1;

      i = Atom_EindC[n][m]; 
      Gc_AN = Atom_Index_BC[n][i];
      wanA = atoms->species[Gc_AN];
      EindC[n][m] = MP2[i] + atoms->orbitals[wanA]-2;

      for (i=Atom_SindC[n][m]; i<=Atom_EindC[n][m]; i++){

        Gc_AN = Atom_Index_BC[n][i];
        wanA = atoms->species[Gc_AN];
        i0 = MP2[i];

        for (j=MP[Gc_AN]; j<(MP[Gc_AN]+atoms->orbitals[wanA]); j++){
          Index_BC[n][i0-1] = j-1; 
          i0++;
	}
      }
    }

    mp /= 2;
  }
  return 1;
}

static int Bisection_System(int Latomnum, const Cluster2Atoms *atoms, OpenMXCluster2Partition *part,
                             int *num0, int *numb, int *num1)
{
  const int stride=part->stride, width=part->width;
  double (*Cell_Gxyz2)[stride]=(double (*)[stride])part->coordinates;
  int (*OG2G)[stride]=(int (*)[stride])part->forward;
  int (*G2OG)[stride]=(int (*)[stride])part->reverse;
  int (*NN_natn)[width]=(int (*)[width])part->neighbors;
  int (*NN_ncn)[width]=(int (*)[width])part->cells;
  int *NN_FNAN=part->degree;
  int *OGmin=part->minimum, *OGmax=part->maximum, *longtail_flag=part->long_tail;
  int i,k,AN0,AN1,AN2,h_AN;
  int nmin,nmax,l,n,Rn;
  int FNAN_min,OG_max,OG_min,po;
  int OG_min0,diff_n,nmin0,nmax0;
  int abc_n0[4],abc_nb[4],abc_n1[4];
  int abc_OG_min[4];
  int abc_nmax[4],abc_nmin[4],abc_mag[4];
  int n0,n1,nb,n00,nb0,n10,k0,wanA;
  double rcut,max_rcut,min_rcut;

  /***************************************************************
       eliminate atoms which have longer cutoff of basis set, 
       where we let the eliminated atoms be in the C region.
  ***************************************************************/

  for (i=0; i<(Latomnum+1); i++) longtail_flag[i] = 0;

  max_rcut = -100000.0;
  min_rcut =  100000.0;

  for (AN0=1; AN0<=Latomnum; AN0++){

    AN1 = OG2G[1][AN0];
    wanA = atoms->species[AN1];
    rcut = atoms->cutoff[wanA];

    if (max_rcut<rcut) max_rcut = rcut;
    if (rcut<min_rcut) min_rcut = rcut;
  }

  if (  1.5<=(max_rcut/min_rcut) ){

    for (AN0=1; AN0<=Latomnum; AN0++){

      AN1 = OG2G[1][AN0];
      wanA = atoms->species[AN1];
      rcut = atoms->cutoff[wanA];

      if ( 1.5<=(rcut/min_rcut) ){
        longtail_flag[AN0] = 1;                 
      } 
    }
  }

  /***************************************************************
                      bisection of the system 
  ***************************************************************/

  for (k=1; k<=3; k++){

    /*
    for (i=1; i<=Latomnum; i++){
      printf("A1 k=%2d i=%2d Cell_Gxyz2=%15.12f OG2G=%2d G2OG=%2d\n",
              k,i,Cell_Gxyz2[k][i],OG2G[k][i],G2OG[k][i]);
    }
    */

    /* order atoms based on Cell_Gxyz2 */

    qsort_double3((long)Latomnum,Cell_Gxyz2[k],OG2G[k],G2OG[k]); 

    /*
    for (i=1; i<=Latomnum; i++){
      printf("A2 k=%2d i=%2d Cell_Gxyz2=%15.12f OG2G=%2d G2OG=%2d\n",
              k,i,Cell_Gxyz2[k][i],OG2G[k][i],G2OG[k][i]);
    }
    */

    for (i=1; i<=Latomnum; i++){
      AN0 = G2OG[k][i];
      G2OG[0][AN0] = i;
    }

    /* find the reachable range of each atom */

    for (AN0=1; AN0<=Latomnum; AN0++){

      AN1 = G2OG[k][AN0]; 

      if (longtail_flag[AN1]==0){  /* eliminate atoms with "longtail_flag[AN1]==0" */

	nmin = 1000000;
	nmax =-1000000;

	for (h_AN=0; h_AN<=NN_FNAN[AN1]; h_AN++){

	  AN2 = NN_natn[AN1][h_AN];
	  Rn = NN_ncn[AN1][h_AN];
	  l = atoms->translations[Rn][k];

	  n = (G2OG[0][AN2]-1) + Latomnum*l;

	  if (longtail_flag[AN2]==0){ /* eliminate atoms with "longtail_flag[AN2]==0" */
	    if (nmax<n) nmax = n;
	    if (n<nmin) nmin = n;
	  }
	}
      }

      else {
        nmin = AN0-1;
        nmax = AN0-1;
      }

      OGmin[AN0] = nmin; 
      OGmax[AN0] = nmax;

    } /* AN0 */

    /* find the starting atom which has the lowest NN_FNAN. */

    FNAN_min = 1000000;
    for (AN0=1; AN0<=Latomnum; AN0++){

      AN1 = G2OG[k][AN0]; 

      if (longtail_flag[AN1]==0){  /* eliminate atoms with "longtail_flag[AN1]==0" */
	if (NN_FNAN[AN1]<FNAN_min){

	  FNAN_min = NN_FNAN[AN1];
	  OG_min = AN0;
	}
      }
    }

    /********************************************************** 
          extend the size of the part n0 step by step
    **********************************************************/
    
    po = 0;
    OG_max = OG_min;
    nmin = OGmin[OG_min];
    nmax = OGmax[OG_min];
    diff_n = 1000000;
    OG_min0 = OG_min;

    nmin0 = nmin;
    nmax0 = nmax;

    do {

      if (OGmin[OG_max]<nmin) nmin = OGmin[OG_max];
      if (nmax<OGmax[OG_max]) nmax = OGmax[OG_max];

      if (OGmin[OG_min]<nmin) nmin = OGmin[OG_min];
      if (nmax<OGmax[OG_min]) nmax = OGmax[OG_min];
  
      n0 = OG_max - OG_min + 1;
      nb = (nmax - nmin + 1) - n0;
      n1 = Latomnum - (n0 + nb); 

      /********************************************************** 
           set up flag into OG2G[0][AN],
           where AN is the local index when the routine was called.
      **********************************************************/

      for (AN0=0; AN0<=Latomnum; AN0++) OG2G[0][AN0] = 0;

      for (AN0=OG_min; AN0<=OG_max; AN0++){ 
	AN1 = G2OG[k][AN0]; 
	OG2G[0][AN1] = 10;  /* flag in the n0 part */
      }

      for (AN0=nmin; AN0<=nmax; AN0++){

	if (0<=AN0){
	  AN1 = AN0%Latomnum + 1;    
	}
	else {

	  AN1 = AN0; 
	  do {
	    AN1 += Latomnum;
	  } while (AN1<0);
	  AN1 = AN1 + 1;
	}
         
	AN2 = G2OG[k][AN1]; 

	if (OG2G[0][AN2]==0)  OG2G[0][AN2] = 20;  /* flag in the nb part */
      }

      for (AN0=1; AN0<=Latomnum; AN0++){
	if (OG2G[0][AN0]==0) OG2G[0][AN0] = 30; /* flag in the n1 part */
      }

      /********************************************************** 
             update n0, nb, n1 using OG2G[0] and longtail_flag
      **********************************************************/

      for (AN0=1; AN0<=Latomnum; AN0++){

	if (longtail_flag[AN0]==1 && OG2G[0][AN0]==10){
	  n0--;
	  nb++;
	}          
          
	if (longtail_flag[AN0]==1 && OG2G[0][AN0]==30){
	  n1--;
	  nb++;
	}
      }         

      /********************************************************** 
              if (fabs(n1-n0)<=diff_n) then, update parameters
      **********************************************************/

      if (abs(n1-n0)<=diff_n){

	diff_n = abs(n1-n0);
	OG_min0 = OG_min;

	nmin0 = nmin;
	nmax0 = nmax;
	n00 = n0;
	nb0 = nb;
	n10 = n1;
      }
      else {
	po = 1;
      }

      if ( Latomnum<=(nmax-nmin+1) ) {
	po = 2; /* partitioning is impossible along the direction. */
      }

      /*
      printf("FFF po=%2d k=%2d OG_min=%2d OG_max=%2d nmin=%2d nmax=%2d n0=%2d nb=%2d n1=%2d\n",
              po,k,OG_min,OG_max,nmin,nmax,n0,nb,n1);
      */


      if (po==0){ 
        if (OG_max<Latomnum) OG_max++;
        else if (1<OG_min)   OG_min--;
      }

    } while (po==0);

    abc_OG_min[k] = OG_min0;
    abc_nmax[k] = nmax0;
    abc_nmin[k] = nmin0;
    abc_n0[k] = n00;
    abc_nb[k] = nb0;
    abc_n1[k] = n10;

    /*
    printf("k=%2d n0=%2d nb=%2d n1=%2d\n",k,abc_n0[k],abc_nb[k],abc_n1[k]);
    */

  } /* k */

  /********************************************************** 
     set up OG2G
  **********************************************************/

  abc_mag[1] = abs(abc_n0[1]-abc_n1[1])+abc_nb[1];
  abc_mag[2] = abs(abc_n0[2]-abc_n1[2])+abc_nb[2];
  abc_mag[3] = abs(abc_n0[3]-abc_n1[3])+abc_nb[3];

  /*
  printf("abc_mag[1]=%2d\n",abc_mag[1]);
  printf("abc_mag[2]=%2d\n",abc_mag[2]);
  printf("abc_mag[3]=%2d\n",abc_mag[3]);
  */

  if (abc_mag[1]<=abc_mag[2])  k0 = 1;  
  else                         k0 = 2;
  if (abc_mag[3]<abc_mag[k0])  k0 = 3;

  /*
  printf("k0=%2d abc_n0[k0]=%2d\n",k0,abc_n0[k0]);
  */

  /* The n0 part */

  n = 1;
  for (AN0=abc_OG_min[k0]; AN0<(abc_OG_min[k0]+abc_n0[k0]); AN0++){

    AN1 = G2OG[k0][AN0]; 

    if (longtail_flag[AN1]!=1){
      G2OG[0][n] = OG2G[k0][AN0];
      OG2G[k0][AN0] = -1;
      n++;
    }
  }

  /* The nb part from the n0 part */

  for (AN0=abc_OG_min[k0]; AN0<(abc_OG_min[k0]+abc_n0[k0]); AN0++){

    AN1 = G2OG[k0][AN0]; 

    if (longtail_flag[AN1]==1){
      G2OG[0][n] = OG2G[k0][AN0];
      OG2G[k0][AN0] = -1;
      n++;
    }
  }

  /* The nb part from the original nb part */

  for (AN0=abc_nmin[k0]; AN0<=abc_nmax[k0]; AN0++){

    if (0<=AN0){
      AN1 = AN0%Latomnum + 1;    
    }
    else {

      AN1 = AN0; 
      do {
        AN1 += Latomnum;
      } while (AN1<0);
      AN1 = AN1 + 1;
    }

    if (OG2G[k0][AN1]!=-1) {
      G2OG[0][n] = OG2G[k0][AN1];
      OG2G[k0][AN1] = -1;
      n++;
    }
  }

  /* The nb part from the n1 part */

  for (AN0=1; AN0<=Latomnum; AN0++){

    AN1 = G2OG[k0][AN0]; 

    if (OG2G[k0][AN0]!=-1 && longtail_flag[AN1]==1) {
      G2OG[0][n] = OG2G[k0][AN0];
      OG2G[k0][AN0] = -1;
      n++;
    }
  }
    
  /* The n1 part */

  for (AN0=1; AN0<=Latomnum; AN0++){

    AN1 = G2OG[k0][AN0]; 

    if (OG2G[k0][AN0]!=-1 && longtail_flag[AN1]!=1) {
      G2OG[0][n] = OG2G[k0][AN0];
      OG2G[k0][AN0] = -1;
      n++;
    }
  }

  if (n-1!=Latomnum) return 0;

  for (n=1; n<=Latomnum; n++){
    OG2G[0][n] = G2OG[0][n];
  }

  *num0 = abc_n0[k0];
  *numb = abc_nb[k0];
  *num1 = abc_n1[k0];
  return 1;
}

/* Keep the original CSC slot with the local block index. This lets the
   inverse scatter directly into the transposed slot, even for images. */
typedef struct { int local, slot; } BlockIndex;
typedef enum { DENSITY_CONTOUR, ENERGY_CONTOUR, RETARDED } PoleMode;
typedef struct {
  MPI_Comm comm;
  int rank, size, first, stride, jobs;
  double beta;
} PoleGroup;

static void OND_Solver(const OpenMXCluster2View *work, const PoleGroup *group,
    const OpenMXScfPole *contour, PoleMode mode, int myid, int spin, int Epoint,
    double Trial_ChemP, double Real_Ene, double complex *Tx)
{
  const int nl=work->depth, mpmax=work->divisions, Nmat=work->shape.order;
  int (*Index_BC)[Nmat] = (int (*)[Nmat])work->permutation;
  int (*SindB)[mpmax] = (int (*)[mpmax])work->first_b;
  int (*EindB)[mpmax] = (int (*)[mpmax])work->last_b;
  int (*SindC)[mpmax] = (int (*)[mpmax])work->first_c;
  int (*EindC)[mpmax] = (int (*)[mpmax])work->last_c;
  const int myid2=group->rank, numprocs2=group->size, TNZE=work->shape.entries;
  MPI_Comm MPI_Comm=group->comm;
  const int *invp=work->inverse, *Ti=work->rows, *Tp=work->column_offsets;
  const double *Hall=work->h+(size_t)spin*TNZE, *Sall=work->s;
  double *DMall=work->dm+(size_t)spin*TNZE;
  double *WRG=work->wrg+(size_t)spin*work->shape.poles;
  int ***Bnum[2],***Cnum,**Anum;
  BlockIndex ****Bi[2],****Ci,***Ai;
  double complex ****Bx[2];
  double complex ****Cx;
  double complex ****IBx[2];
  double complex ****ICx;
  double complex ***Ax;
  double complex ***IAx;
  dcomplex *IA0,***IS;
  double **IA;
  dcomplex ***Lvec[2];
  double complex **Vvec,**Vvec2;
  double complex **Q0,**Q1;
  double *VvecTmp,*ISTmp;
  int i,j,k,j1,k1,l;
  double sum;
  double stime,etime;
  double stime1,etime1;
  double stime2,etime2;
  double complex alpha,weight;
  double av_num;
  int n;
  int m0,m1,m2,m3,m4,m5;
  int n1,n2,mp0,nsr;
  int nb0,nb1,nc,k2,kk;
  int mp,mm,numa;
  int m,i1,i2,j2,i3,j3,nsa,nsc,nsc2,nsb;
  int max_nsc,max_nsb,max_nsa;
  dcomplex dcsum0;
  double time1a,time1b,time1c,time1d;
  double time1,time2,time3,time4,time5,time6,time41,time42;
  double time31,time32,time33,time34;
  double time51,time52,time53,time54,time55;
  double numop1,numop2,numop0;
  /* for OpenMP */
  int OMPID,Nthrds;
  /* for MPI */
  int ID,*is1,*ie1,*Row2ID,tag=999;
  int size0,size1,k0;
  MPI_Status *stat_send;
  MPI_Request *request_send;
  MPI_Request *request_recv;

  stat_send = malloc(sizeof(MPI_Status)*numprocs2);
  request_send = malloc(sizeof(MPI_Request)*numprocs2);
  request_recv = malloc(sizeof(MPI_Request)*numprocs2);

  numop1 = 0.0;
  numop2 = 0.0;

  time1 = 0.0;
  time1a= 0.0;
  time1b= 0.0;
  time1c= 0.0;
  time1d= 0.0;
  time2 = 0.0;
  time3 = 0.0;
  time31= 0.0;
  time32= 0.0;
  time33= 0.0;
  time34= 0.0;
  time4 = 0.0;
  time41= 0.0;
  time42= 0.0;
  time5 = 0.0;
  time51= 0.0;
  time52= 0.0;
  time53= 0.0;
  time54= 0.0;
  time55= 0.0;
  time6 = 0.0;

  dtime(&stime);
  dtime(&stime1);

  /* set alpha and weight */

  if (mode==RETARDED){
    alpha = Real_Ene + 0.01/eV2Hartree*I;
    weight = I;
  }
  else {
    const OpenMXScfPoint point = openmx_scf_point(contour[Epoint],Trial_ChemP,group->beta,
                                                  mode==ENERGY_CONTOUR);
    alpha = point.alpha.r + I*point.alpha.i;
    weight = point.weight.r + I*point.weight.i;
  }

  /* Only the values change between poles and chemical-potential trials. */
  for (i=0; i<Tp[Nmat]; ++i) Tx[i]=0.0;
  for (i=0; i<TNZE; ++i)
    Tx[work->slots[i]] += alpha*Sall[i] - Hall[i];

  dtime(&etime1);
  time1a = etime1 - stime1;

  /***********************************************************
             set up block matrices, B0, B1, and C
  ***********************************************************/

  dtime(&stime1);

  Bnum[0] = (int***)malloc(sizeof(int**)*nl);
  Bnum[1] = (int***)malloc(sizeof(int**)*nl);
  Cnum  = (int***)malloc(sizeof(int**)*nl);
  Bi[0] = (BlockIndex****)malloc(sizeof(BlockIndex***)*nl);
  Bi[1] = (BlockIndex****)malloc(sizeof(BlockIndex***)*nl);
  Ci  = (BlockIndex****)malloc(sizeof(BlockIndex***)*nl);

  Bx[0] = (double complex****)malloc(sizeof(double complex***)*nl);
  Bx[1] = (double complex****)malloc(sizeof(double complex***)*nl);
  Cx  = (double complex****)malloc(sizeof(double complex***)*nl);

  IBx[0] = (double complex****)malloc(sizeof(double complex***)*nl);
  IBx[1] = (double complex****)malloc(sizeof(double complex***)*nl);
  ICx  = (double complex****)malloc(sizeof(double complex***)*nl);

  mp = mpmax/2;

  for (n=0; n<nl; n++){

    Bnum[0][n] = (int**)malloc(sizeof(int*)*mp);
    Bnum[1][n] = (int**)malloc(sizeof(int*)*mp);
    Cnum[n]  = (int**)malloc(sizeof(int*)*mp);

    Bi[0][n] = (BlockIndex***)malloc(sizeof(BlockIndex**)*mp);
    Bi[1][n] = (BlockIndex***)malloc(sizeof(BlockIndex**)*mp);
    Ci[n]  = (BlockIndex***)malloc(sizeof(BlockIndex**)*mp);

    Bx[0][n] = (double complex***)malloc(sizeof(double complex**)*mp);
    Bx[1][n] = (double complex***)malloc(sizeof(double complex**)*mp);
    Cx[n]  = (double complex***)malloc(sizeof(double complex**)*mp);

    IBx[0][n] = (double complex***)malloc(sizeof(double complex**)*mp);
    IBx[1][n] = (double complex***)malloc(sizeof(double complex**)*mp);
    ICx[n]  = (double complex***)malloc(sizeof(double complex**)*mp);

    for (m=0; m<mp; m++){

      Bnum[0][n][m] = (int*)malloc(sizeof(int)*(EindC[n][m]-SindC[n][m]+1));
      Bnum[1][n][m] = (int*)malloc(sizeof(int)*(EindC[n][m]-SindC[n][m]+1));
      Cnum[n][m]  = (int*)malloc(sizeof(int)*(EindC[n][m]-SindC[n][m]+1));

      Bi[0][n][m] = (BlockIndex**)malloc(sizeof(BlockIndex*)*(EindC[n][m]-SindC[n][m]+1));
      Bi[1][n][m] = (BlockIndex**)malloc(sizeof(BlockIndex*)*(EindC[n][m]-SindC[n][m]+1));
      Ci[n][m]  = (BlockIndex**)malloc(sizeof(BlockIndex*)*(EindC[n][m]-SindC[n][m]+1));

      Bx[0][n][m] = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));
      Bx[1][n][m] = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));
      Cx[n][m]  = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));

      IBx[0][n][m] = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));
      IBx[1][n][m] = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));
      ICx[n][m]  = (double complex**)malloc(sizeof(double complex*)*(EindC[n][m]-SindC[n][m]+1));

      for (i=SindC[n][m]; i<=EindC[n][m]; i++){

        i1 = Index_BC[n][i];      

        nb0 = 0;
        nb1 = 0;
        nc  = 0;

        for (j=Tp[i1]; j<Tp[i1+1]; j++){

          j1 = invp[Ti[j]];

          if      ( SindB[n][2*m  ]<=j1 && j1<=EindB[n][2*m  ] ) nb0++;
          else if ( SindB[n][2*m+1]<=j1 && j1<=EindB[n][2*m+1] ) nb1++;
          else if ( SindC[n][m    ]<=j1 && j1<=EindC[n][m    ] ) nc++;
        }

        Bnum[0][n][m][i-SindC[n][m]] = nb0;
        Bnum[1][n][m][i-SindC[n][m]] = nb1;
        Cnum[n][m][i-SindC[n][m]] = nc;

        Bi[0][n][m][i-SindC[n][m]] = (BlockIndex*)malloc(sizeof(BlockIndex)*nb0);
        Bi[1][n][m][i-SindC[n][m]] = (BlockIndex*)malloc(sizeof(BlockIndex)*nb1);
        Ci[n][m][i-SindC[n][m]] = (BlockIndex*)malloc(sizeof(BlockIndex)*nc);

        Bx[0][n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nb0);
        Bx[1][n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nb1);
        Cx[n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nc);

        IBx[0][n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nb0);
        IBx[1][n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nb1);
        ICx[n][m][i-SindC[n][m]] = (double complex*)malloc(sizeof(double complex)*nc);

        for (k=0; k<nb0; k++) IBx[0][n][m][i-SindC[n][m]][k] = 0.0;
        for (k=0; k<nb1; k++) IBx[1][n][m][i-SindC[n][m]][k] = 0.0;
        for (k=0; k<nc; k++)  ICx[n][m][i-SindC[n][m]][k] = 0.0;

        nb0 = 0;
        nb1 = 0;
        nc  = 0;

        for (j=Tp[i1]; j<Tp[i1+1]; j++){

          j1 = invp[Ti[j]];
          i2 = i - SindC[n][m];           

          if      ( SindB[n][2*m]<=j1 && j1<=EindB[n][2*m] ){

            Bi[0][n][m][i2][nb0] = (BlockIndex){j1 - SindB[n][2*m],j};
            Bx[0][n][m][i2][nb0] = Tx[j];

            nb0++;
	  }

          else if ( SindB[n][2*m+1]<=j1 && j1<=EindB[n][2*m+1] ){

            Bi[1][n][m][i2][nb1] = (BlockIndex){j1 - SindB[n][2*m+1],j};
            Bx[1][n][m][i2][nb1] = Tx[j];

            nb1++;
	  }
          else if ( SindC[n][m]<=j1 && j1<=EindC[n][m] ){

            Ci[n][m][i2][nc] = (BlockIndex){j1 - SindC[n][m],j};
            Cx[n][m][i2][nc] = Tx[j];

            nc++;
	  }

        } /* j */
      } /* i */
    } /* m */

    mp /= 2;

  } /* n */

  dtime(&etime1);
  time1b = etime1 - stime1;

  /***********************************************************
             calculate A^-1 for the smallest blocks
  ***********************************************************/

  Anum = (int**)malloc(sizeof(int*)*mpmax);
  Ai = (BlockIndex***)malloc(sizeof(BlockIndex**)*mpmax);
  Ax = (double complex***)malloc(sizeof(double complex**)*mpmax);
  IAx = (double complex***)malloc(sizeof(double complex**)*mpmax);

  for (m=0; m<mpmax; m++){

    nsa = EindB[0][m] - SindB[0][m] + 1;

    Anum[m] = (int*)malloc(sizeof(int)*nsa);
    Ai[m] = (BlockIndex**)malloc(sizeof(BlockIndex*)*nsa);
    Ax[m] = (double complex**)malloc(sizeof(double complex*)*nsa);
    IAx[m] = (double complex**)malloc(sizeof(double complex*)*nsa);

    for (i=SindB[0][m]; i<=EindB[0][m]; i++){

      i1 = Index_BC[0][i];
      i2 = i - SindB[0][m];
      numa = 0;

      for (j=Tp[i1]; j<Tp[i1+1]; j++){
        j1 = invp[Ti[j]];
	if ( SindB[0][m]<=j1 && j1<=EindB[0][m] ) numa++;
      }

      Anum[m][i2] = numa;

      Ai[m][i2] = (BlockIndex*)malloc(sizeof(BlockIndex)*numa);
      Ax[m][i2] = (double complex*)malloc(sizeof(double complex)*numa);
      IAx[m][i2] = (double complex*)malloc(sizeof(double complex)*numa);
      for (k=0; k<numa; k++) IAx[m][i2][k] = 0.0;

      numa = 0;

      for (j=Tp[i1]; j<Tp[i1+1]; j++){

        j1 = invp[Ti[j]];

	if ( SindB[0][m]<=j1 && j1<=EindB[0][m] ){

          Ai[m][i2][numa] = (BlockIndex){j1 - SindB[0][m],j};
          Ax[m][i2][numa] = Tx[j];

          numa++; 
	}
      }
    }
  }

  /* calculate IA */

  mp = mpmax;
  n = 0;

  max_nsa = 0;
  for (m=0; m<mp; m++){
    nsa = EindB[n][m] - SindB[n][m] + 1;
    if (max_nsa<nsa) max_nsa = nsa; 
  }

  IA0 = (dcomplex*)malloc(sizeof(dcomplex)*max_nsa*max_nsa);

  IA = (double**)malloc(sizeof(double*)*mp);
  for (m=0; m<mp; m++){
    nsa = EindB[n][m] - SindB[n][m] + 1;
    IA[m] = (double*)malloc(sizeof(double)*2*nsa*nsa);
    for (i=0; i<2*nsa*nsa; i++) IA[m][i] = 0.0;
  }

  mp = mpmax;
  n = 0;

  for ( m=myid2; m<mp; m+=numprocs2 ){

    nsa = EindB[n][m] - SindB[n][m] + 1;

    for (i=0; i<nsa; i++){
      for (j=0; j<nsa; j++){
        IA0[nsa*j+i].r = 0.0;
        IA0[nsa*j+i].i = 0.0;
      }
    }

    for (i=0; i<nsa; i++){
      for (j=0; j<Anum[m][i]; j++){
        j2 = Ai[m][i][j].local;
        IA0[nsa*j2+i].r = creal(Ax[m][i][j]); 
        IA0[nsa*j2+i].i = cimag(Ax[m][i][j]); 
      }
    }

    dtime(&stime1);

    if (0<nsa) Lapack_LU_Zinverse(nsa,IA0);

    dtime(&etime1);
    time1c += etime1 - stime1;

    for (i=0; i<nsa; i++){
      for (j=0; j<nsa; j++){
        IA[m][2*nsa*j+2*i  ] = IA0[nsa*j+i].r;
        IA[m][2*nsa*j+2*i+1] = IA0[nsa*j+i].i;
      }   
    }   

    /* store IA into IAx */

    for (i=0; i<(EindB[n][m]-SindB[n][m]+1); i++){
      for (j=0; j<Anum[m][i]; j++){
        j2 = Ai[m][i][j].local;
        IAx[m][i][j] = IA0[nsa*j2+i].r + I*IA0[nsa*j2+i].i;
      }
    }

  } /* m */


  dtime(&stime1);

  /* MPI: IA */

  if (1<numprocs2){
    for ( m=0; m<mp; m++ ){
      nsa = EindB[n][m] - SindB[n][m] + 1;
      ID = m % numprocs2;
      MPI_Bcast(&IA[m][0], nsa*nsa*2, MPI_DOUBLE, ID, MPI_Comm);
    }
  }

  /***********************************************************
       allocation of IS, VvecTmp, Vvec, and Lvec
  ***********************************************************/

  mp = mpmax/2;
  IS = (dcomplex***)malloc(sizeof(dcomplex**)*nl);
  for (n=0; n<nl; n++){
    IS[n] = (dcomplex**)malloc(sizeof(dcomplex*)*mp);
    for (m=0; m<mp; m++){
      nsa = EindC[n][m] - SindC[n][m] + 1;

      IS[n][m] = (dcomplex*)malloc(sizeof(dcomplex)*nsa*nsa);
      for (i=0; i<nsa*nsa; i++) IS[n][m][i] = Complex(0.0,0.0);
    }
    mp /= 2;
  }  

  mp = mpmax/2;
  max_nsc = 0;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      nsc = EindC[n][m] - SindC[n][m] + 1;
      if (max_nsc<nsc) max_nsc = nsc;
    }
    mp /= 2;
  }

  mp = mpmax/2;
  max_nsb = 0;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      nsb = EindB[n][2*m]-SindB[n][2*m] + 1;
      if (max_nsb<nsb) max_nsb = nsb;

      nsb = EindB[n][2*m+1]-SindB[n][2*m+1] + 1;
      if (max_nsb<nsb) max_nsb = nsb;
    }
    mp /= 2;
  }

  ISTmp = (double*)malloc(sizeof(double)*max_nsc*max_nsc*2);
  VvecTmp = (double*)malloc(sizeof(double)*max_nsc*Nmat*2);

  Vvec = (double complex**)malloc(sizeof(double complex*)*max_nsc);
  for (i=0; i<max_nsc; i++){
    Vvec[i] = (double complex*)malloc(sizeof(double complex)*Nmat);
  }

  Vvec2 = (double complex**)malloc(sizeof(double complex*)*Nmat);
  for (i=0; i<Nmat; i++){
    Vvec2[i] = (double complex*)malloc(sizeof(double complex)*max_nsc);
  }

  mp = mpmax/2;
  Lvec[0] = (dcomplex***)malloc(sizeof(dcomplex**)*nl);
  for (n=0; n<nl; n++){
    Lvec[0][n] = (dcomplex**)malloc(sizeof(dcomplex*)*mp);
    for (m=0; m<mp; m++){
      kk = (EindB[n][2*m]-SindB[n][2*m]+1)*(EindC[n][m]-SindC[n][m]+1);
      Lvec[0][n][m] = (dcomplex*)malloc(sizeof(dcomplex)*kk);
    }
    mp /= 2;
  }

  mp = mpmax/2;
  Lvec[1] = (dcomplex***)malloc(sizeof(dcomplex**)*nl);
  for (n=0; n<nl; n++){
    Lvec[1][n] = (dcomplex**)malloc(sizeof(dcomplex*)*mp);
    for (m=0; m<mp; m++){
      kk = (EindB[n][2*m+1]-SindB[n][2*m+1]+1)*(EindC[n][m]-SindC[n][m]+1);
      Lvec[1][n][m] = (dcomplex*)malloc(sizeof(dcomplex)*kk);
    }
    mp /= 2;
  }

  Q0 = (double complex**)malloc(sizeof(double complex*)*max_nsc);
  for (i=0; i<max_nsc; i++){
    Q0[i] = (double complex*)malloc(sizeof(double complex)*max_nsc);
  }

  Q1 = (double complex**)malloc(sizeof(double complex*)*max_nsc);
  for (i=0; i<max_nsc; i++){
    Q1[i] = (double complex*)malloc(sizeof(double complex)*max_nsc);
  }

  is1 = (int*)malloc(sizeof(int)*max_nsc);
  ie1 = (int*)malloc(sizeof(int)*max_nsc);

  Row2ID = (int*)malloc(sizeof(int)*Nmat);

  dtime(&etime1);
  time1d = etime1 - stime1;

  dtime(&etime);

  time1 = etime - stime;

  /***********************************************************
         main calculations by the recurrence relations
  ***********************************************************/
 
  mp = mpmax/2;
  m2 = 1;

  for (n1=0; n1<nl; n1++){

    /*******************************
        calculate the initial V0 
    *******************************/

    dtime(&stime);

    for (m=0; m<mpmax/2; m++){
      for (m0=0; m0<2; m0++){

	nsa = EindB[0][2*m+m0] - SindB[0][2*m+m0] + 1;

	m3 = (2*m+m0)/(m2*2);
	m4 = ((2*m+m0)/m2)%2;

        nsc = EindC[n1][m3] - SindC[n1][m3] + 1;

	/***********************************
        division of nsc for 
        MPI parallelization in MPI_Comm
	***********************************/

	if ( numprocs2<=nsc ){

	  av_num = (double)nsc/(double)numprocs2;

	  for (ID=0; ID<numprocs2; ID++){
	    is1[ID] = (int)( (av_num+1.0e-12)*(double)ID);
	    ie1[ID] = (int)( (av_num+1.0e-12)*(double)(ID+1)) - 1; 
	  }

	  is1[0] = 0;
	  ie1[numprocs2-1] = nsc-1; 
	}

	else{

	  for (ID=0; ID<nsc; ID++){
	    is1[ID] = ID; 
	    ie1[ID] = ID;
	  }
	  for (ID=nsc; ID<numprocs2; ID++){
	    is1[ID] =  0;
	    ie1[ID] = -1;
	  }
	}

#pragma omp parallel shared(myid2,is1,ie1,nsc,nsa,m4,n1,m3,Bnum,Bi,SindB,EindB,m,m0,IA,Bx,Vvec) private(OMPID,Nthrds,j,i,k,k1,k2)
	{

	  double complex ctmp1,csum1;

	  /* get info. on OpenMP */ 

	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();


	  for ( j=is1[myid2]+OMPID; j<=ie1[myid2]; j+=Nthrds ){

	    for (i=0; i<nsa; i++){

	      csum1 = 0.0;
            
	      for (k=0; k<Bnum[m4][n1][m3][j]; k++){

		k1 = Bi[m4][n1][m3][j][k].local + SindB[n1][2*m3+m4];
		k2 = k1 - SindB[0][2*m+m0];

		if (SindB[0][2*m+m0]<=k1 && k1<=EindB[0][2*m+m0]){

		  ctmp1 = IA[2*m+m0][2*nsa*k2+2*i] + I*IA[2*m+m0][2*nsa*k2+2*i+1];
		  csum1 += ctmp1*Bx[m4][n1][m3][j][k];
		}
	      }

	      Vvec[j][SindB[0][2*m+m0]+i] = csum1;

	    }
	  } /* j */

	} /* #pragma omp parallel */

      } /* m0 */
    } /* m */

    dtime(&etime);
    time2 += etime - stime;

    /*******************************
          recurrence relations
    *******************************/

    for (m=0; m<mp; m++){

      dtime(&stime);
      dtime(&stime1);

      nsc = EindC[n1][m] - SindC[n1][m] + 1;
      mp0 = m2; 

      /***********************************
        division of nsc for 
        MPI parallelization in MPI_Comm
      ***********************************/

      if ( numprocs2<=nsc ){

	av_num = (double)nsc/(double)numprocs2;

	for (ID=0; ID<numprocs2; ID++){
	  is1[ID] = (int)( (av_num+1.0e-12)*(double)ID);
	  ie1[ID] = (int)( (av_num+1.0e-12)*(double)(ID+1)) - 1; 
	}

	is1[0] = 0;
	ie1[numprocs2-1] = nsc-1; 
      }

      else{

	for (ID=0; ID<nsc; ID++){
	  is1[ID] = ID; 
	  ie1[ID] = ID;
	}
	for (ID=nsc; ID<numprocs2; ID++){
	  is1[ID] =  0;
	  ie1[ID] = -1;
	}
      }

      dtime(&etime1);
      time31 += etime1 - stime1;

      dtime(&stime2);

      /***********************************
       loop for n2: which means 
       climbing the ladder at the level n1
      ***********************************/

      for (n2=0; n2<n1; n2++){
        for (m1=0; m1<mp0; m1++){

          mm = mp0*m + m1;

          dtime(&stime1);

          nsr = EindC[n2][mm] - SindC[n2][mm] + 1;

          /***********************************
                     calculation of Q 
          ***********************************/

#pragma omp parallel shared(is1,ie1,myid2,nsr,Bnum,n1,n2,m1,mm,SindB,Bi,Bx,Vvec,IS,Q1,Q0,SindC,numop1) private(OMPID,Nthrds,j,i,k,k1,m5,l,m3,m4,numop0)

          { 

	    double complex csum1;

            numop0 = 0.0;

    	    /* get info. on OpenMP */ 

  	    OMPID = omp_get_thread_num();
	    Nthrds = omp_get_num_threads();


	    for ( j=is1[myid2]+OMPID; j<=ie1[myid2]; j+=Nthrds ){

	      for (i=0; i<nsr; i++){

		csum1 = 0.0;

		/* B_{even} V_{even} */

		for (k=0; k<Bnum[0][n2][mm][i]; k++){
		  k1 = SindB[n2][2*mm] + Bi[0][n2][mm][i][k].local;
		  csum1 += Bx[0][n2][mm][i][k]*Vvec[j][k1]; 
		}

		numop0 += (double)Bnum[0][n2][mm][i]; 

		/* B_{odd} V_{odd} */

		for (k=0; k<Bnum[1][n2][mm][i]; k++){
		  k1 = SindB[n2][2*mm+1] + Bi[1][n2][mm][i][k].local;
		  csum1 += Bx[1][n2][mm][i][k]*Vvec[j][k1]; 
		}

		numop0 += (double)Bnum[1][n2][mm][i]; 

		/* B[C] */

		m5 = 1;
		for (l=0; l<(n1-n2); l++) m5 *= 2;

		m3 = mm/m5;
		m4 = (mm/(m5/2))%2;

		for (k=0; k<Bnum[m4][n1][m3][j]; k++){
		  k1 = Bi[m4][n1][m3][j][k].local + SindB[n1][2*m3+m4] - SindC[n2][mm];
		  if (k1==i) csum1 -= Bx[m4][n1][m3][j][k]; 
		}

		/* store the temporal result into Q0 */

		Q0[j][i] = csum1;

	      } /* i */

	      /* calculate Q */

	      for (i=0; i<nsr; i++){

		csum1 = 0.0;
		for (k=0; k<nsr; k++){
		  csum1 += (IS[n2][mm][i*nsr+k].r+I*IS[n2][mm][i*nsr+k].i)*Q0[j][k];  
		}           

		Q1[j][i] = csum1;
	      }

	    } /* j */

            numop1 += numop0;

	  } /* #pragma omp parallel */

          dtime(&etime1);
          time32 += etime1 - stime1;

          /**********************************
                        update V 
          **********************************/

          dtime(&stime1);

#pragma omp parallel shared(is1,ie1,myid2,EindB,SindB,n2,mm,nsr,Lvec,Q1,Vvec,SindC,numop1) \
 private(OMPID,Nthrds,j,i,i2,k,i1,numop0)

          { 

	    double complex csum0;

            numop0 = 0.0;

    	    /* get info. on OpenMP */ 

  	    OMPID = omp_get_thread_num();
	    Nthrds = omp_get_num_threads();


	    for ( j=is1[myid2]+OMPID; j<=ie1[myid2]; j+=Nthrds ){

  	      /* V_{even} */

	      for (i=0; i<(EindB[n2][2*mm]-SindB[n2][2*mm]+1); i++){

		i2 = i*nsr; 
		csum0 = 0.0;

		for (k=0; k<nsr; k++){
		  csum0 += (Lvec[0][n2][mm][i2+k].r+I*Lvec[0][n2][mm][i2+k].i)*Q1[j][k];
		}

		Vvec[j][SindB[n2][2*mm]+i] += csum0;
	      }

              numop0 += (double)(EindB[n2][2*mm]-SindB[n2][2*mm]+1)*nsr;

	      /* V_{odd} */

	      for (i=0; i<(EindB[n2][2*mm+1]-SindB[n2][2*mm+1]+1); i++){

		i2 = i*nsr; 
		csum0 = 0.0;

		for (k=0; k<nsr; k++){
		  csum0 += (Lvec[1][n2][mm][i2+k].r+I*Lvec[1][n2][mm][i2+k].i)*Q1[j][k];
		}

		Vvec[j][SindB[n2][2*mm+1]+i] += csum0;
	      }

              numop0 += (double)(EindB[n2][2*mm+1]-SindB[n2][2*mm+1]+1)*nsr;

	      /* add the contribution of -Q */

	      for (i=0; i<nsr; i++){
		i1 = SindC[n2][mm] + i;
		Vvec[j][i1] = -Q1[j][i];
	      }

	    } /* j */   

            numop1 += numop0;

	  } /* #pragma omp parallel */

          dtime(&etime1);
          time33 += etime1 - stime1;

	} /* m1 */

        /* update mp0 */

        mp0 /= 2;

      } /* n2 */

      dtime(&etime2);
      time34 += etime2 - stime2;

      dtime(&etime);
      time3 += etime - stime;

      /*******************************
           calculate the S-matrix
      *******************************/

      dtime(&stime);

      /* initialize IS */

      for (j=0; j<nsc; j++){
        for (i=0; i<nsc; i++){

	  ISTmp[2*j*nsc+2*i  ] = 0.0;
	  ISTmp[2*j*nsc+2*i+1] = 0.0;
	}
      }

      /* put C to IS */

      for (i=0; i<nsc; i++){
	for (j=0; j<Cnum[n1][m][i]; j++){

	  j1 = Ci[n1][m][i][j].local;

          if (is1[myid2]<=j1 && j1<=ie1[myid2]){ 

  	    ISTmp[2*j1*nsc+2*i  ] = creal(Cx[n1][m][i][j]);
	    ISTmp[2*j1*nsc+2*i+1] = cimag(Cx[n1][m][i][j]);
	  }
	}
      }

      /* calculate the inner products */

      dtime(&stime1);

#pragma omp parallel shared(is1,ie1,myid2,nsc,Bnum,n1,m,SindB,Bi,Bx,Vvec,ISTmp) private(OMPID,Nthrds,j,i,k,k1)

      { 

	double complex csum1;

 
	/* get info. on OpenMP */ 

	OMPID = omp_get_thread_num();
	Nthrds = omp_get_num_threads();


	for ( j=is1[myid2]+OMPID; j<=ie1[myid2]; j+=Nthrds ){

	  for (i=0; i<nsc; i++){

	    csum1 = 0.0;

	    /* contribution of even m */

	    for (k=0; k<Bnum[0][n1][m][i]; k++){

	      k1 = SindB[n1][2*m] + Bi[0][n1][m][i][k].local;
	      csum1 += Bx[0][n1][m][i][k]*Vvec[j][k1];
	    }

	    /* contribution of odd m */

	    for (k=0; k<Bnum[1][n1][m][i]; k++){

	      k1 = SindB[n1][2*m+1] + Bi[1][n1][m][i][k].local;
	      csum1 += Bx[1][n1][m][i][k]*Vvec[j][k1];
	    }

	    ISTmp[2*j*nsc+2*i  ] -= creal(csum1);
	    ISTmp[2*j*nsc+2*i+1] -= cimag(csum1);
	  }
	}

      } /* #pragma omp parallel */

      /* MPI: IS */

      if (1<numprocs2){

	/* sending */

	size0 = (ie1[myid2]-is1[myid2]+1)*nsc*2;       
	if (size0<0) size0 = 0; 
	k0 = 2*is1[myid2]*nsc;
	if (k0<0) k0 = 0;

	for (ID=0; ID<numprocs2; ID++){
	  MPI_Isend(&ISTmp[k0], size0, MPI_DOUBLE, ID, tag, MPI_Comm, &request_send[ID]);
	}

	/* receiving */

	for (ID=0; ID<numprocs2; ID++){

	  size1 = (ie1[ID]-is1[ID]+1)*nsc*2;       
	  if (size1<0) size1 = 0; 
	  k1 = 2*is1[ID]*nsc;
	  if (k1<0) k1 = 0;

	  MPI_Irecv(&ISTmp[k1], size1, MPI_DOUBLE, ID, tag, MPI_Comm, &request_recv[ID]);
	}

        /* Waitall */

	MPI_Waitall(numprocs2,request_recv,stat_send);
	MPI_Waitall(numprocs2,request_send,stat_send);
      }      

      /* set up IS */

      for (j=0; j<nsc; j++){
        for (i=0; i<nsc; i++){
	  IS[n1][m][j*nsc+i].r = ISTmp[2*j*nsc+2*i  ];
	  IS[n1][m][j*nsc+i].i = ISTmp[2*j*nsc+2*i+1];
	}
      }
 
      dtime(&etime1);
      time41 += etime1 - stime1;

      /*************************************f******************
       MPI communication of Vvec using VvecTmp:
       In order to hide the communication, the MPI_Waitall are 
       called after the calculation of the inverse of S 
      ********************************************************/

      for (j=is1[myid2]; j<=ie1[myid2]; j++){
        for (i=0; i<Nmat; i++){
          VvecTmp[2*j*Nmat+2*i  ] = creal(Vvec[j][i]);
          VvecTmp[2*j*Nmat+2*i+1] = cimag(Vvec[j][i]);
	}
      }

      if (1<numprocs2){

	/* sending */

	size0 = (ie1[myid2]-is1[myid2]+1)*Nmat*2;       
	if (size0<0) size0 = 0; 
	k0 = 2*is1[myid2]*Nmat;
	if (k0<0) k0 = 0;
    
	for (ID=0; ID<numprocs2; ID++){
	  MPI_Isend(&VvecTmp[k0], size0, MPI_DOUBLE, ID, tag, MPI_Comm, &request_send[ID]);
	}

	/* receiving */

	for (ID=0; ID<numprocs2; ID++){

	  size1 = (ie1[ID]-is1[ID]+1)*Nmat*2;       
	  if (size1<0) size1 = 0; 
	  k1 = 2*is1[ID]*Nmat;
	  if (k1<0) k1 = 0;

	  MPI_Irecv(&VvecTmp[k1], size1, MPI_DOUBLE, ID, tag, MPI_Comm, &request_recv[ID]);
	}
      }

      /*******************************
        call Lapack_LU_Zinverse
        to calculate the inverse of S
      *******************************/

      dtime(&stime1);

      if (0<nsc) Lapack_LU_Zinverse(nsc,IS[n1][m]);

      dtime(&etime1);
      time42 += etime1 - stime1;

      dtime(&etime);
      time4 += etime - stime;

      /****************************************************
       To end MPI communication of VvecTmp, call waitall, 
      ****************************************************/
       
      if (1<numprocs2){
	MPI_Waitall(numprocs2,request_recv,stat_send);
	MPI_Waitall(numprocs2,request_send,stat_send);
      }

      /*******************************
            store Vvec as Lvec
      *******************************/

      for (j=0; j<nsc; j++){
        for (i=SindB[n1][2*m]; i<=EindB[n1][2*m]; i++){
	  Lvec[0][n1][m][ (i-SindB[n1][2*m])*nsc+j ].r = VvecTmp[2*j*Nmat+2*i  ]; 
	  Lvec[0][n1][m][ (i-SindB[n1][2*m])*nsc+j ].i = VvecTmp[2*j*Nmat+2*i+1]; 
	}        
      }    

      for (j=0; j<nsc; j++){
        for (i=SindB[n1][2*m+1]; i<=EindB[n1][2*m+1]; i++){
	  Lvec[1][n1][m][ (i-SindB[n1][2*m+1])*nsc+j ].r = VvecTmp[2*j*Nmat+2*i  ]; 
	  Lvec[1][n1][m][ (i-SindB[n1][2*m+1])*nsc+j ].i = VvecTmp[2*j*Nmat+2*i+1]; 
	}        
      }    

      /*****************************************
                     set up Row2ID
      *****************************************/

      ID = 0;
      for (i=0; i<(EindB[n1][2*m+1]-SindB[n1][2*m]+1); i++){

	i2 = i + SindB[n1][2*m];
        Row2ID[i2] = ID;
        ID++;
        ID = ID % numprocs2;
      }

      /*****************************************
          update entries in the inverse of A
      *****************************************/

      dtime(&stime);

      /*
      printf("n1=%2d m=%2d nsc=%2d\n",n1,m,nsc);
      */

      if (0<nsc){

	/* calculate L_{even}^t S^{-1} */

        dtime(&stime1);

#pragma omp parallel shared(n1,m,EindB,SindB,Row2ID,myid2,nsc,IS,Lvec,Vvec2,numop2) private(OMPID,Nthrds,i,i2,j,j2,k,i3,j3,dcsum0,numop0)
        { 

          numop0 = 0.0;

  	  /* get info. on OpenMP */ 

  	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();


	  for ( i=OMPID; i<(EindB[n1][2*m]-SindB[n1][2*m]+1); i+=Nthrds ){

	    if ( Row2ID[i+SindB[n1][2*m]]==myid2 ){

	      i2 = i*nsc;

	      for (j=0; j<nsc; j++){
             
		j2 = j*nsc;

		dcsum0.r = 0.0; dcsum0.i = 0.0;
    
		for (k=0; k<nsc; k++){

		  i3 = i2 + k;
		  j3 = j2 + k;   

		  dcsum0.r += IS[n1][m][j3].r*Lvec[0][n1][m][i3].r - IS[n1][m][j3].i*Lvec[0][n1][m][i3].i;
		  dcsum0.i += IS[n1][m][j3].i*Lvec[0][n1][m][i3].r + IS[n1][m][j3].r*Lvec[0][n1][m][i3].i;
		}
        
		Vvec2[i+SindB[n1][2*m]][j] = dcsum0.r + I*dcsum0.i;
	      }        

  	      numop0 += (double)nsc*nsc; 
	    }
	  }    

	  /* calculate L_{odd}^t S^{-1} */

	  for ( i=OMPID; i<(EindB[n1][2*m+1]-SindB[n1][2*m+1]+1); i+=Nthrds ){

	    if ( Row2ID[i+SindB[n1][2*m+1]]==myid2 ){

	      i2 = i*nsc;

	      for (j=0; j<nsc; j++){

		j2 = j*nsc;

		dcsum0.r = 0.0; dcsum0.i = 0.0;

		for (k=0; k<nsc; k++){

		  j3 = j2 + k;   
		  i3 = i2 + k;

		  dcsum0.r += IS[n1][m][j3].r*Lvec[1][n1][m][i3].r - IS[n1][m][j3].i*Lvec[1][n1][m][i3].i;
		  dcsum0.i += IS[n1][m][j3].i*Lvec[1][n1][m][i3].r + IS[n1][m][j3].r*Lvec[1][n1][m][i3].i;
		}

		Vvec2[i+SindB[n1][2*m+1]][j] = dcsum0.r + I*dcsum0.i;
	      }        

 	      numop0 += (double)nsc*nsc; 

	    }
	  }    

          numop2 += numop0;

	} /* #pragma omp parallel */

        dtime(&etime1);
        time51 += etime1 - stime1;

	/* update IAx */

        dtime(&stime1);

	n2 = 0;

	for (m1=0; m1<m2; m1++){

	  m3 = m2*m + m1;

#pragma omp parallel shared(m2,m1,SindB,EindB,n2,m3,Row2ID,myid2,Anum,Ai,n1,m,EindC,SindC,Lvec,Vvec2,IAx) private(OMPID,Nthrds,k2,i,i2,j,j2,nsc2,k)
	  { 

	    double complex csum1,ctmp2;
         
  	    /* get info. on OpenMP */ 

  	    OMPID = omp_get_thread_num();
	    Nthrds = omp_get_num_threads();


	    /* for even */  

	    if (m2==1) k2 = 0;
	    else       k2 = ((m2/2)<=m1);

	    for ( i=SindB[n2][2*m3]+OMPID; i<=EindB[n2][2*m3]; i+=Nthrds ){

	      if (Row2ID[i]==myid2){ 

		i2 = i - SindB[n2][2*m3];

		for (j=0; j<Anum[2*m3][i2]; j++){

		  j2 = Ai[2*m3][i2][j].local + SindB[0][2*m3] - SindB[n1][2*m+k2];
		  csum1 = 0.0;

		  nsc2 = EindC[n1][m]-SindC[n1][m]+1;

		  for (k=0; k<nsc2; k++){
		    ctmp2 = Lvec[k2][n1][m][j2*nsc2+k].r + I*Lvec[k2][n1][m][j2*nsc2+k].i;
		    csum1 += Vvec2[i][k]*ctmp2;
		  }

		  IAx[2*m3][i2][j] += csum1; 
		}
	      }      
	    }

	    /* for odd */  

	    if (m2==1) k2 = 1;
	    else       k2 = ((m2/2)<=m1);

	    for ( i=SindB[n2][2*m3+1]+OMPID; i<=EindB[n2][2*m3+1]; i+=Nthrds ){

	      if (Row2ID[i]==myid2){ 

		i2 = i - SindB[n2][2*m3+1];

		for (j=0; j<Anum[2*m3+1][i2]; j++){

		  j2 = Ai[2*m3+1][i2][j].local + SindB[0][2*m3+1] - SindB[n1][2*m+k2];
		  csum1 = 0.0;

		  nsc2 = EindC[n1][m] - SindC[n1][m] + 1;

		  for (k=0; k<nsc2; k++){
		    ctmp2 = Lvec[k2][n1][m][j2*nsc2+k].r + I*Lvec[k2][n1][m][j2*nsc2+k].i;
		    csum1 += Vvec2[i][k]*ctmp2;
		  }

		  IAx[2*m3+1][i2][j] += csum1; 
		}
	      }      
	    }

	  } /* #pragma omp parallel */

	} /* m1 */

        dtime(&etime1);
        time52 += etime1 - stime1;

	/* update the outer IBx */

        dtime(&stime1);

#pragma omp parallel shared(EindC,SindC,n1,m,Bnum,SindB,Bi,Row2ID,myid2,IBx,Vvec2) \
                     private(OMPID,Nthrds,i,j,j2)
	{ 

	  /* get info. on OpenMP */ 

	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();


	  for ( i=OMPID; i<(EindC[n1][m]-SindC[n1][m]+1); i+=Nthrds ){

	    /* for even */  

	    for (j=0; j<Bnum[0][n1][m][i]; j++){
             
	      j2 = SindB[n1][2*m] + Bi[0][n1][m][i][j].local;

	      if (Row2ID[j2]==myid2){ 
		IBx[0][n1][m][i][j] = -Vvec2[j2][i];
	      }
	    }

	    /* for odd */  

	    for (j=0; j<Bnum[1][n1][m][i]; j++){
             
	      j2 = SindB[n1][2*m+1] + Bi[1][n1][m][i][j].local;

	      if (Row2ID[j2]==myid2){ 
		IBx[1][n1][m][i][j] = -Vvec2[j2][i];
	      }
	    }

	  } /* i */             

        } /* #pragma omp parallel */

        dtime(&etime1);
        time53 += etime1 - stime1;

	/* update the inner IBx */

        dtime(&stime1);

#pragma omp parallel shared(m2,n1,m,SindC,EindC,Row2ID,myid2,Bnum,Bi,SindB,Lvec,Vvec2,IBx) \
                     private(OMPID,Nthrds,mp0,n2,m1,m3,k2,i,i2,j,j2,nsc2,k)
	{ 

	  double complex ctmp1,csum1;

	  /* get info. on OpenMP */ 

	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();


	  mp0 = m2;
      
	  for (n2=0; n2<n1; n2++){
	    for (m1=0; m1<mp0; m1++){

	      m3 = mp0*m + m1;
	      k2 = ((mp0/2)<=m1);

	      for ( i=SindC[n2][m3]+OMPID; i<=EindC[n2][m3]; i+=Nthrds ){

		if (Row2ID[i]==myid2){

		  i2 = i - SindC[n2][m3];

		  /* for even */  

		  for (j=0; j<Bnum[0][n2][m3][i2]; j++){

		    j2 = Bi[0][n2][m3][i2][j].local + SindB[n2][2*m3] - SindB[n1][2*m+k2];
		    csum1 = 0.0;

		    nsc2 = EindC[n1][m]-SindC[n1][m]+1;

		    for (k=0; k<nsc2; k++){

		      ctmp1 = Lvec[k2][n1][m][j2*nsc2+k].r + I*Lvec[k2][n1][m][j2*nsc2+k].i;
		      csum1 += Vvec2[i][k]*ctmp1;
		    }

		    IBx[0][n2][m3][i2][j] += csum1;
		  }

		  /* for odd */  

		  for (j=0; j<Bnum[1][n2][m3][i2]; j++){

		    j2 = Bi[1][n2][m3][i2][j].local + SindB[n2][2*m3+1] - SindB[n1][2*m+k2];
		    csum1 = 0.0;

		    nsc2 = EindC[n1][m]-SindC[n1][m]+1;  

		    for (k=0; k<nsc2; k++){
		      ctmp1 = Lvec[k2][n1][m][j2*nsc2+k].r + I*Lvec[k2][n1][m][j2*nsc2+k].i;
		      csum1 += Vvec2[i][k]*ctmp1;
		    }

		    IBx[1][n2][m3][i2][j] += csum1;
		  }

		} /* if (Row2ID[i]==myid2) */
	      }

	    } /* m1 */             

	    mp0 /= 2;

	  } /* n2 */

        } /* #pragma omp parallel */

        dtime(&etime1);
        time54 += etime1 - stime1;

	/* update the inner ICx */

        dtime(&stime1);

#pragma omp parallel shared(m2,n1,m,SindC,EindC,Row2ID,myid2,Cnum,Ci,SindB,Lvec,Vvec2,ICx) \
                     private(OMPID,Nthrds,mp0,n2,m1,m3,k2,i,i2,j,j2,nsc2,k)
	{ 

	  double complex ctmp1,csum1;

	  /* get info. on OpenMP */ 

	  OMPID = omp_get_thread_num();
	  Nthrds = omp_get_num_threads();


	  mp0 = m2;

	  for (n2=0; n2<n1; n2++){
	    for (m1=0; m1<mp0; m1++){

	      m3 = mp0*m + m1;
	      k2 = ((mp0/2)<=m1);

	      for ( i=SindC[n2][m3]+OMPID; i<=EindC[n2][m3]; i+=Nthrds ){

		if (Row2ID[i]==myid2){ 

		  i2 = i - SindC[n2][m3];

		  for (j=0; j<Cnum[n2][m3][i2]; j++){

		    j2 = Ci[n2][m3][i2][j].local + SindC[n2][m3] - SindB[n1][2*m+k2];
		    csum1 = 0.0;

		    nsc2 = EindC[n1][m]-SindC[n1][m]+1;

		    for (k=0; k<nsc2; k++){
		      ctmp1 = Lvec[k2][n1][m][j2*nsc2+k].r + I*Lvec[k2][n1][m][j2*nsc2+k].i;
		      csum1 += Vvec2[i][k]*ctmp1;
		    }

		    ICx[n2][m3][i2][j] += csum1; 

		  } /* j */
		} /* if (Row2ID[i]==myid2) */
	      } /* i */          
	    } /* m1 */

	    mp0 /= 2;

	  } /* n2 */

        } /* #pragma omp parallel */

        dtime(&etime1);
        time55 += etime1 - stime1;

	/* update the outer ICx */

        if (myid2==0){

	  for (i=0; i<nsc; i++){
	    for (j=0; j<Cnum[n1][m][i]; j++){

	      j2 = Ci[n1][m][i][j].local;
	      ICx[n1][m][i][j] = IS[n1][m][j2*nsc+i].r + I*IS[n1][m][j2*nsc+i].i;
	    }
	  }
	}

      } /* if (0<nsc), end of "update entries in the inverse of A" */

      dtime(&etime);
      time5 += etime - stime;

    } /* m */                    
  
    /* update m2 and mp */

    m2 *= 2;
    mp /= 2;

  } /* n1 */

  /***********************************************************
              add the part of inverse to DMall
  ***********************************************************/

  dtime(&stime);

  mp=mpmax/2;
  for (n=0; n<nl; ++n,mp/=2) {
    for (m=0; m<mp; ++m) {
      for (i=SindC[n][m]; i<=EindC[n][m]; ++i) {
        i2=i-SindC[n][m];
        for (int side=0; side<2; ++side) {
          for (j=0; j<Bnum[side][n][m][i2]; ++j) {
            k=Bi[side][n][m][i2][j].slot;
            Tx[k]=Tx[work->transpose[k]]=creal(weight*IBx[side][n][m][i2][j]);
          }
        }
        for (j=0; j<Cnum[n][m][i2]; ++j) {
          k=Ci[n][m][i2][j].slot;
          Tx[work->transpose[k]]=creal(weight*ICx[n][m][i2][j]);
        }
      }
    }
  }
  for (m=0; m<mpmax; ++m) {
    for (i=SindB[0][m]; i<=EindB[0][m]; ++i) {
      i2=i-SindB[0][m];
      for (j=0; j<Anum[m][i2]; ++j) {
        k=Ai[m][i2][j].slot;
        Tx[work->transpose[k]]=creal(weight*IAx[m][i2][j]);
      }
    }
  }

  if (mode==RETARDED) {
    sum=0.0;
    for (i=0; i<TNZE; ++i) sum+=creal(Tx[work->slots[i]])*Sall[i];
    WRG[Epoint]=sum;
  } else {
    for (i=0; i<TNZE; ++i) DMall[i]+=creal(Tx[work->slots[i]]);
  }

  dtime(&etime);
  time6 = etime - stime;

  if (0<measure_time){

    printf("OND myid=%2d numop1=%15.12f\n",myid,numop1); fflush(stdout);
    printf("OND myid=%2d numop2=%15.12f\n",myid,numop2); fflush(stdout);
    printf("OND time1 =%15.12f\n",time1); fflush(stdout);
    printf("OND time1a=%15.12f\n",time1a); fflush(stdout);
    printf("OND time1b=%15.12f\n",time1b); fflush(stdout);
    printf("OND time1c=%15.12f\n",time1c); fflush(stdout);
    printf("OND time1d=%15.12f\n",time1d); fflush(stdout);
    printf("OND time2 =%15.12f\n",time2); fflush(stdout);
    printf("OND time3 =%15.12f\n",time3); fflush(stdout);
    printf("OND time31=%15.12f\n",time31); fflush(stdout);
    printf("OND time32=%15.12f\n",time32); fflush(stdout);
    printf("OND time33=%15.12f\n",time33); fflush(stdout);
    printf("OND time34=%15.12f\n",time34); fflush(stdout);
    printf("OND time4 =%15.12f\n",time4); fflush(stdout);
    printf("OND time41=%15.12f\n",time41); fflush(stdout);
    printf("OND time42=%15.12f\n",time42); fflush(stdout);
    printf("OND time5 =%15.12f\n",time5); fflush(stdout);
    printf("OND time51=%15.12f\n",time51); fflush(stdout);
    printf("OND time52=%15.12f\n",time52); fflush(stdout);
    printf("OND time53=%15.12f\n",time53); fflush(stdout);
    printf("OND time54=%15.12f\n",time54); fflush(stdout);
    printf("OND time55=%15.12f\n",time55); fflush(stdout);
    printf("OND myid=%2d time6 =%15.12f\n",myid,time6); fflush(stdout);
  }

  /* free arrays */

  free(Row2ID);

  free(ie1);
  free(is1);

  for (i=0; i<max_nsc; i++){
    free(Q0[i]);
  }
  free(Q0);

  for (i=0; i<max_nsc; i++){
    free(Q1[i]);
  }
  free(Q1);

  free(VvecTmp);
  free(ISTmp);

  for (i=0; i<max_nsc; i++){
    free(Vvec[i]);
  }
  free(Vvec);

  for (i=0; i<Nmat; i++){
    free(Vvec2[i]);
  }
  free(Vvec2);

  mp = mpmax/2;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      free(Lvec[0][n][m]);
    }
    free(Lvec[0][n]);
    mp /= 2;
  }
  free(Lvec[0]);

  mp = mpmax/2;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      free(Lvec[1][n][m]);
    }
    free(Lvec[1][n]);
    mp /= 2;
  }
  free(Lvec[1]);

  for (m=0; m<mpmax; m++){

    nsa = EindB[0][m] - SindB[0][m] + 1;

    for (i=SindB[0][m]; i<=EindB[0][m]; i++){

      i2 = i - SindB[0][m];

      free(Ai[m][i2]);
      free(Ax[m][i2]);
      free(IAx[m][i2]);
    }

    free(Ai[m]);
    free(Ax[m]);
    free(IAx[m]);
    free(Anum[m]);
  }
  free(Ai);
  free(Ax);
  free(IAx);
  free(Anum);

  for (m=0; m<mpmax; m++){
    free(IA[m]);
  }
  free(IA);

  free(IA0);

  mp = mpmax/2;
  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      free(IS[n][m]);
    }
    free(IS[n]);
    mp /= 2;
  }  
  free(IS);

  mp = mpmax/2;

  for (n=0; n<nl; n++){
    for (m=0; m<mp; m++){
      for (i=SindC[n][m]; i<=EindC[n][m]; i++){

        free(IBx[0][n][m][i-SindC[n][m]]);
        free(IBx[1][n][m][i-SindC[n][m]]);
        free(ICx[n][m][i-SindC[n][m]]);

        free(Bx[0][n][m][i-SindC[n][m]]);
        free(Bx[1][n][m][i-SindC[n][m]]);
        free(Cx[n][m][i-SindC[n][m]]);

        free(Bi[0][n][m][i-SindC[n][m]]);
        free(Bi[1][n][m][i-SindC[n][m]]);
        free(Ci[n][m][i-SindC[n][m]]);

      } /* i */

      free(IBx[0][n][m]);
      free(IBx[1][n][m]);
      free(ICx[n][m]);

      free(Bx[0][n][m]);
      free(Bx[1][n][m]);
      free(Cx[n][m]);

      free(Bi[0][n][m]);
      free(Bi[1][n][m]);
      free(Ci[n][m]);

      free(Bnum[0][n][m]);
      free(Bnum[1][n][m]);
      free(Cnum[n][m]);

    } /* m */

    free(IBx[0][n]);
    free(IBx[1][n]);
    free(ICx[n]);

    free(Bx[0][n]);
    free(Bx[1][n]);
    free(Cx[n]);

    free(Bi[0][n]);
    free(Bi[1][n]);
    free(Ci[n]);

    free(Bnum[0][n]);
    free(Bnum[1][n]);
    free(Cnum[n]);

    mp /= 2;

  } /* n */

  free(IBx[0]);
  free(IBx[1]);
  free(ICx);

  free(Bx[0]);
  free(Bx[1]);
  free(Cx);

  free(Bi[0]);
  free(Bi[1]);
  free(Ci);

  free(Bnum[0]);
  free(Bnum[1]);
  free(Cnum);

  free(request_recv);
  free(request_send);
  free(stat_send);
}


/* Each group owns one pole if there are enough ranks. Otherwise the rank
   visits its cyclic sequence of poles. Keep the legacy floor partition. */
static void integrate(const OpenMXCluster2View *work, const PoleGroup *group,
                      const OpenMXScfPole *poles, PoleMode mode, int rank,
                      double mu, double start, double step, double complex *values)
{
  const int points=work->shape.poles;
  for (long long job=group->first; job<group->jobs; job+=group->stride) {
    const int spin=job/points, point=job%points;
    OND_Solver(work,group,poles,mode,rank,spin,point,mu,start+step*point,values);
  }
}

static int solve_cluster2(OpenMXCluster2View *work, void *args)
{
  Cluster2Calculation *job=args;
  const Cluster2Atoms *atoms=&job->atoms;
  const OpenMXCorePoleView *poles=job->poles;
  OpenMXChemicalPotentials *chemical=job->chemical;
  const OpenMXElectronicViews *electronic=job->electronic;
  const int contracted=job->contracted, SCF_iter=job->iteration;
  const int myid=job->rank, numprocs=work->shape.ranks, TNZE=work->shape.entries;
  const int SpinP_switch=work->shape.spins-1, points=work->shape.poles;
  const double TZ=job->core_charge;
  double *****nh=contracted ? electronic->CntH : electronic->H;
  double ****CntOLP=contracted ? electronic->CntOLP[0] : electronic->OLP[0];
  double *****output=job->force ? electronic->EDM : electronic->DM[0];
  double (*DMall)[TNZE]=(double (*)[TNZE])work->dm;
  double (*WRG)[points]=(double (*)[points])work->wrg;
  double *Sall=work->s;
  int *MP=work->atom_offset, *counts=work->counts, *offsets=work->offsets;
  int spin,i,num_loop=1,end_flag=0;
  double stime,etime,eachsum,totalsum,ChemP_MIN,ChemP_MAX,f0,f1,x,x3,y3;
  double Trial_ChemP=chemical->chemical_potential,dE_step,cTrial_ChemP,ChemP0,startE,Real_Ene;
  int local=0, total=0, orbital=1;

  for (int a=1; a<=work->shape.atoms; ++a) {
    MP[a]=orbital;
    orbital+=atoms->orbitals[atoms->species[a]];
  }
  for (int a=1; a<=atoms->local_count; ++a) {
    const int atom=atoms->global[a], rows=atoms->orbitals[atoms->species[atom]];
    for (int h=0; h<=atoms->neighbor_count[atom]; ++h)
      local+=rows*atoms->orbitals[atoms->species[atoms->neighbors[atom][h]]];
  }
  MPI_Allgather(&local,1,MPI_INT,counts,1,MPI_INT,job->comm);
  for (int rank=0; rank<numprocs; ++rank) {
    if (counts[rank]<0 || counts[rank]>TNZE-total) return 0;
    offsets[rank]=total;
    total+=counts[rank];
  }
  if (total!=TNZE) return 0;

  /* Pack all spin channels and both coordinates in the same traversal.
     Preserve rank, atom, orbital, neighbour, orbital order. */
  int k=offsets[myid];
  for (int a=1; a<=atoms->local_count; ++a) {
    const int atom=atoms->global[a], rows=atoms->orbitals[atoms->species[atom]];
    for (i=0; i<rows; ++i) {
      for (int h=0; h<=atoms->neighbor_count[atom]; ++h) {
        const int other=atoms->neighbors[atom][h], cols=atoms->orbitals[atoms->species[other]];
        for (int j=0; j<cols; ++j,++k) {
          work->row[k]=MP[atom]+i-1;
          work->column[k]=MP[other]+j-1;
          Sall[k]=CntOLP[a][h][i][j];
          for (spin=0; spin<=SpinP_switch; ++spin)
            work->h[(size_t)spin*TNZE+k]=nh[spin][a][h][i][j];
        }
      }
    }
  }
  for (spin=0; spin<=SpinP_switch; ++spin)
    MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DOUBLE,work->h+(size_t)spin*TNZE,counts,offsets,MPI_DOUBLE,job->comm);
  MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DOUBLE,Sall,counts,offsets,MPI_DOUBLE,job->comm);
  MPI_Allgatherv(MPI_IN_PLACE,0,MPI_INT,work->row,counts,offsets,MPI_INT,job->comm);
  MPI_Allgatherv(MPI_IN_PLACE,0,MPI_INT,work->column,counts,offsets,MPI_INT,job->comm);

  int width=1;
  if (work->depth>0) {
    for (int a=1; a<=work->shape.atoms; ++a)
      if (atoms->neighbor_count[a]>=width) width=atoms->neighbor_count[a]+1;
  }
  if (!openmx_core_cluster2_partition(work,width,Nested_Dissection,&job->atoms,job->error,sizeof(job->error))) return 0;
  if (!openmx_core_cluster2_index(work,job->error,sizeof(job->error))) return 0;
  double complex *values=malloc(sizeof(*values)*work->column_offsets[work->shape.order]);
  if (!values) return 0;
  PoleGroup group={MPI_COMM_SELF,0,1,myid,numprocs,(SpinP_switch+1)*points,job->beta};
  if (group.jobs<numprocs) {
    group.first=(int)((((long long)myid+1)*group.jobs-1)/numprocs);
    MPI_Comm_split(job->comm,group.first,myid,&group.comm);
    MPI_Comm_size(group.comm,&group.size);
    MPI_Comm_rank(group.comm,&group.rank);
  }
  if (job->force) {
    integrate(work,&group,poles->tables.energy.data,ENERGY_CONTOUR,myid,Trial_ChemP,0,0,values);
  } else {
    do {
      for (spin=0; spin<=SpinP_switch; ++spin)
        for (i=0; i<TNZE; ++i) DMall[spin][i]=0.0;
      if (0<measure_time) dtime(&stime);
      integrate(work,&group,poles->tables.density.data,DENSITY_CONTOUR,myid,Trial_ChemP,0,0,values);
      if (0<measure_time){
        dtime(&etime);
        printf("myid=%2d OND_Solver time2 =%15.12f\n",myid,etime-stime);fflush(stdout);
      }

      /*******************************************************
       calculate "each" number of electrons on each processor,
       and MPI communicate to get the total sum.
      ********************************************************/

      MPI_Barrier(job->comm);

      if (0<measure_time) dtime(&stime);

      eachsum = 0.0;
      for (spin=0; spin<=SpinP_switch; spin++){
        for (i=0; i<TNZE; i++){
          eachsum += DMall[spin][i]*Sall[i];
        }
      }

      MPI_Allreduce(&eachsum, &totalsum, 1, MPI_DOUBLE, MPI_SUM, job->comm);

      if (SpinP_switch==0){
        eachsum  *= 2.0;
        totalsum *= 2.0;
      }

      if (0<measure_time){
        dtime(&etime);
        printf("myid=%2d OND_Solver time3=%15.12f\n",myid,etime-stime);fflush(stdout);
      }

      /* set x3 and y3 */

      x3 = Trial_ChemP;
      y3 = -TZ + totalsum + job->charge;


      if (0<measure_time){
        printf("myid=%2d eachsum=%15.12f totalsum=%15.12f\n",myid,eachsum,totalsum);
        if (myid==0)
        printf("SSS SCF_iter=%2d num_loop=%2d x3=%18.15f y3=%18.15f\n",SCF_iter,num_loop,x3,y3);
      }

      /*******************************************************
        find the next Trial_ChemP.
        updating Trial_ChemP is performed by two ways:

        (1) Step 1:
        if fabs(y3) is large enough so that finding a proper
        Trial_ChemP can be difficult, then we try to find
        Trial_ChemP using the retarded Green function, G(E+i0^+).

        (2) Step 2:
        if fabs(y3) is small, then a linear interpolation or
        the Muller method is used to estimate Trial_ChemP.
      ********************************************************/

      /**********************************************
        Step 1:
      ***********************************************/

      if (0.01<fabs(y3) && num_loop==1){

        cTrial_ChemP = Trial_ChemP;
        dE_step = 0.02/eV2Hartree;

        if (0.0<y3){
          startE = x3 - dE_step*(double)poles->tables.density.count*0.8;
        }
        else {
          startE = x3 - dE_step*(double)poles->tables.density.count*0.2;
        }

        integrate(work,&group,poles->tables.density.data,RETARDED,myid,Trial_ChemP,startE,dE_step,values);

        /*******************************
          search the next Trial_ChemP
        *******************************/

        if (0.0<y3)
          ChemP0 = x3 - dE_step*(double)poles->tables.density.count*0.8;
        else
          ChemP0 = x3 + dE_step*(double)poles->tables.density.count*0.8;

        eachsum = 0.0;

        for (spin=0; spin<=SpinP_switch; spin++){
          for (i=0; i<poles->tables.density.count; i++){

            Real_Ene = startE + dE_step*(double)i;
            x = (Real_Ene - Trial_ChemP)*job->beta;
            f0 = 1.0/(1.0 + exp(x));
            x = (Real_Ene - ChemP0)*job->beta;
            f1 = 1.0/(1.0 + exp(x));
            eachsum += WRG[spin][i]*(f1-f0);
          }
        }

        eachsum = eachsum/PI*dE_step;
        if (SpinP_switch==0) eachsum *= 2.0;

        MPI_Allreduce(&eachsum, &totalsum, 1, MPI_DOUBLE, MPI_SUM, job->comm);

       if ( 1<measure_time ){
          printf("GGG1 SCF_iter=%2d Trial_ChemP=%15.12f ChemP0=%15.12f y3=%15.12f totalsum=%15.12f\n",
                 SCF_iter,Trial_ChemP,ChemP0,y3,totalsum);
       }

        if ( 0.0<(y3*(y3+totalsum)) ){

          /* just use ChemP0 */

          Trial_ChemP = ChemP0;
        }
        else {

          /* refinement of Tria_ChemP by a bisection method */

          /* set up the range of Trial_ChemP */

          if (0.0<y3){
            ChemP_MAX = Trial_ChemP;
            ChemP_MIN = ChemP0;
          }
          else {
            ChemP_MAX = ChemP0;
            ChemP_MIN = Trial_ChemP;
          }

          /* Stop at stagnation as well as the charge tolerance. */
          for (int bisection=0; bisection<80; ++bisection) {

            ChemP0 = 0.50*(ChemP_MAX + ChemP_MIN);
            if (ChemP0==ChemP_MIN || ChemP0==ChemP_MAX) break;

            eachsum = 0.0;

            for (spin=0; spin<=SpinP_switch; spin++){
              for (i=0; i<poles->tables.density.count; i++){

                Real_Ene = startE + dE_step*(double)i;
                x = (Real_Ene - Trial_ChemP)*job->beta;
                f0 = 1.0/(1.0 + exp(x));
                x = (Real_Ene - ChemP0)*job->beta;
                f1 = 1.0/(1.0 + exp(x));
                eachsum += WRG[spin][i]*(f1-f0);
              }
            }

            eachsum = eachsum/PI*dE_step;
            if (SpinP_switch==0) eachsum *= 2.0;

            MPI_Allreduce(&eachsum, &totalsum, 1, MPI_DOUBLE, MPI_SUM, job->comm);

            if ( 1<measure_time ){
              printf("EEE myid=%2d SCF_iter=%2d ChemP=%15.12f diff=%15.12f\n",myid,SCF_iter,ChemP0,y3+totalsum);
            }

            if ( 0.0<=(y3+totalsum) ){
              ChemP_MAX = ChemP0;
            }
            else {
              ChemP_MIN = ChemP0;
            }

            if (fabs(y3+totalsum)<1.0e-8) break;

          }

          /* update Trial_ChemP */

          Trial_ChemP = cTrial_ChemP + 2.0*(ChemP0-cTrial_ChemP);
        }

        openmx_scf_mu_seed(poles->history,x3,y3,Trial_ChemP-cTrial_ChemP);
      }

      /**********************************************
        Step 2:
      ***********************************************/

      else {

        Trial_ChemP = openmx_scf_mu_next(poles->history,SCF_iter,num_loop,x3,y3);
      }

      /* check its convergence */

      if (     fabs(y3)<1.0e-8
           || (fabs(y3)<1.0e-7 && SCF_iter<5) ){

        end_flag = 1;
      }
      else {
        num_loop++;
      }

    } while (end_flag==0 && num_loop<13);

    /* update the new ChemP */

    chemical->chemical_potential = Trial_ChemP;

    /* show num_loop */

    if (myid==Host_ID){
      printf("<Cluster2>  SCF_iter=%2d ChemP_Iter=%2d\n",SCF_iter,num_loop);
    }
  }
  if (group.jobs<numprocs) MPI_Comm_free(&group.comm);
  free(values);
  for (spin=0; spin<=SpinP_switch; ++spin) {
    MPI_Allreduce(DMall[spin],Sall,TNZE,MPI_DOUBLE,MPI_SUM,job->comm);
    k=offsets[myid];
    for (int a=1; a<=atoms->local_count; ++a) {
      const int atom=atoms->global[a], rows=atoms->orbitals[atoms->species[atom]];
      for (i=0; i<rows; ++i) {
        for (int h=0; h<=atoms->neighbor_count[atom]; ++h) {
          const int other=atoms->neighbors[atom][h], cols=atoms->orbitals[atoms->species[other]];
          for (int j=0; j<cols; ++j) output[spin][a][h][i][j]=Sall[k++];
        }
      }
    }
  }
  return 1;
}
