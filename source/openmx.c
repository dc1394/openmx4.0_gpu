#include "openmx_gpu_backend.h"
/*****************************************************************************

  Ver. 4.0 (26/April/2026)

  OpenMX (Open source package for Material eXplorer) is a program package
  for linear scaling density functional calculations of large-scale materials.
  Almost time-consuming parts can be performed in O(N) operations where N is
  the number of atoms (or basis orbitals). Thus, the program might be useful
  for studies of large-scale materials.
  The distribution of this program package follows the practice of
  the GNU General Public Licence (GPL).

  OpenMX is based on 

   *  Local density and generalized gradient approximation (LDA, LSDA, GGA)
      to the exchange-corellation term
   *  Norm-conserving pseudo potentials
   *  Variationally optimized pseudo atomic basis orbitals
   *  Solution of Poisson's equation using FFT
   *  Evaluation of two-center integrals using Fourier transformation
   *  Evaluation of three-center integrals using fixed real space grids
   *  Simple mixing, direct inversion in the interative subspace (DIIS),
      and Guaranteed-reduction Pulay's methods for SCF calculations.
   *  Solution of the eigenvalue problem using O(N) methods
   *  ...

  See also our website (http://www.openmx-square.org/)
  for recent developments.


    **************************************************************
     Copyright

     Taisuke Ozaki

     Present (15/April/2026) official address

       Institute for Solid State Physics, University of Tokyo,
       Kashiwanoha 5-1-5, Kashiwa, Chiba 277-8581, Japan

       e-mail: t-ozaki@issp.u-tokyo.ac.jp
    **************************************************************
 
*****************************************************************************/

/**********************************************************************
  openmx.c:

     openmx.c is the main routine of OpenMX.

  Log of openmx.c:

     5/Oct/2003  Released by T.Ozaki

***********************************************************************/

#if OPENMX_GPU_HIP
/* readlink, setenv and unsetenv of the GPU heap re-exec under -std=c11 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
/*  stat section */
#include <sys/types.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <unistd.h>
#if OPENMX_GPU_HIP
#include <sys/auxv.h>
#endif
/*  end stat section */
#include "openmx_common.h"
#include "openmx_env.h"
#include "openmx_local_basis.h"
#include "openmx_electronic.h"
#include "openmx_atomic.h"
#include "mpi.h"
#include <omp.h>

#include "tran_prototypes.h"
#include "tran_variables.h"
#include "elpa_cosma_bridge.h"

static void Raise_Stack_Limit(void)
{
#ifdef RLIMIT_STACK
  struct rlimit limit;

  if (getrlimit(RLIMIT_STACK,&limit)!=0) return;
  if (limit.rlim_cur==RLIM_INFINITY) return;
  if (limit.rlim_max==0 || limit.rlim_cur==limit.rlim_max) return;

  limit.rlim_cur = limit.rlim_max;
  setrlimit(RLIMIT_STACK,&limit);
#endif
}

static int run_openmx(int argc, char *argv[], OpenMXCoreContext *core);

int main(int argc, char *argv[])
{
  return openmx_core_run(argc,argv,run_openmx);
}

static int run_openmx(int argc, char *argv[], OpenMXCoreContext *core)
{
  OpenMXLocalBasisViews local_basis_storage;

  OpenMXElectronicViews electronic_storage;

  int numprocs=0,myid=0;
  int MD_iter=0,i=0,j=0,po=0,ip=0;
  char fileMemory[YOUSO10];
  double TStime,TEtime;
  MPI_Comm mpi_comm_parent;
  int env_synchronized = 0;

  /* MPI initialize */
#if OPENMX_GPU_HIP
  if (openmx_env_at(OPENMX_ENV_EXT_LIBOMPTARGET_HEAP_SIZE) == NULL) {
    const char *reexec = openmx_env_at(OPENMX_ENV_GPU_HEAP_REEXEC);

    /* Not when the dynamic loader was started directly (ld.so ./openmx
       ...): /proc/self/exe is then the loader, and AT_BASE is 0 exactly
       then (also for a static build, which only keeps the default heap).
       The binary is executed by its own path, which keeps the process
       name that pgrep, top and amd-smi show (/proc/self/exe would make it
       "exe"); the stack limit is raised in the new image, as before. */
    if ((reexec == NULL || reexec[0] == '\0' || atoi(reexec) != 0) && getauxval(AT_BASE) != 0) {
      char self[4096];
      const char *path = "/proc/self/exe";
      ssize_t len = readlink("/proc/self/exe", self, sizeof(self) - 1);

      if (0 < len && (size_t)len < sizeof(self) - 1) {
        self[len] = '\0';
        if (strstr(self, " (deleted)") == NULL && access(self, X_OK) == 0) path = self;
      }
      if (setenv("LIBOMPTARGET_HEAP_SIZE", "67108864", 1) == 0) {
        execv(path, argv);
        /* not re-executed: run with the default heap */
        unsetenv("LIBOMPTARGET_HEAP_SIZE");
      }
    }
  }

  /* MPI initialize */
#endif

  Raise_Stack_Limit();

  mpi_comm_level1 = MPI_COMM_WORLD; 
  MPI_COMM_WORLD1 = MPI_COMM_WORLD; 

#ifdef nompi
  MPI_Init(&argc,&argv);
#else
  /* ELPA's hybrid CPU kernels require serialized (or multiple) MPI
     thread support, even though application collectives stay outside teams. */
  {
    int provided = MPI_THREAD_SINGLE;
    int status = MPI_Init_thread(&argc,&argv,MPI_THREAD_SERIALIZED,&provided);
    if (status != MPI_SUCCESS) {
      fprintf(stderr,"OpenMX: MPI_Init_thread failed (%d).\n",status);
      return EXIT_FAILURE;
    }
    if (provided < MPI_THREAD_SERIALIZED) {
      fprintf(stderr,"OpenMX: MPI_THREAD_SERIALIZED is required for hybrid ELPA (provided %d).\n",provided);
      MPI_Abort(MPI_COMM_WORLD,EXIT_FAILURE);
      return EXIT_FAILURE;
    }
  }
#endif
  MPI_Comm_size(MPI_COMM_WORLD1,&numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD1,&myid);
  NUMPROCS_MPI_COMM_WORLD = numprocs;
  MYID_MPI_COMM_WORLD = myid;
  Num_Procs = numprocs;

  /* the environment settings of this run, read once (openmx_env.h); a
     misspelt OPENMX_* name is reported by rank 0 instead of being ignored */
  openmx_env_init();
  /* rank 0's values of the global-scope settings reach every rank, so a
     variable the launcher passed to some ranks only (mpirun without -x, a
     per-node job script) cannot make the ranks disagree */
  {
    char *packed = NULL;
    long packed_length = 0;

    if (myid==0) packed_length = (long)openmx_env_pack(&packed);
    MPI_Bcast(&packed_length,1,MPI_LONG,0,MPI_COMM_WORLD1);
    if (0<packed_length){
      if (myid!=0) packed = (char*)malloc((size_t)packed_length);
      if (packed==NULL){
        fprintf(stderr,"<OpenMX> rank %d: could not allocate %ld bytes for the environment settings\n",myid,packed_length);
        MPI_Abort(MPI_COMM_WORLD1,1);
      }
      MPI_Bcast(packed,(int)packed_length,MPI_CHAR,0,MPI_COMM_WORLD1);
      if (myid!=0) env_synchronized = openmx_env_unpack(packed,(size_t)packed_length);
    }
    free(packed);
  }
  if (myid==0) openmx_env_report(stderr,1);
#if OPENMX_GPU_HIP

  {
    extern void openmx_magma_init_environment(void);
    if (openmx_env_flag_at(OPENMX_ENV_GPU, 1)) openmx_magma_init_environment();
  }
#endif

  /* initialize for detecting memory leak */
#ifdef LEAK_DETECT
    leak_detect_init();
#endif

  /* for measuring elapsed time */

  dtime(&TStime);

  /* check argv */

  if (argc==1){

    if (myid==Host_ID) printf("\nCould not find an input file.\n\n");
    openmx_core_finish(core);
    MPI_Finalize(); 
    return 0;
  } 

  /* initialize Runtest_flag */

  Runtest_flag = 0;

  /****************************************************
    ./openmx -nt # 

    specifies the number of threads in parallelization
    by OpenMP
  ****************************************************/
  
  openmp_threads_num = 1; /* default */

  po = 0;
  if (myid==Host_ID){
    for (i=0; i<argc; i++){
      if ( strcmp(argv[i],"-nt")==0 ){
        po = 1;
        ip = i;
      }
    }
  }

  MPI_Bcast(&po, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);
  MPI_Bcast(&ip, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);

  if ( (argc-1)<(ip+1) ){
    if (myid==Host_ID){
      printf("cannot find the number of threads\n");
    }
    openmx_core_finish(core);
    MPI_Finalize();
    return 0;
  }

  if ( po==1 ){
    openmp_threads_num = atoi(argv[ip+1]);

    if (openmp_threads_num<=0){ 
      if (myid==Host_ID){
        printf("check the number of threads\n");
      }
      openmx_core_finish(core);
      MPI_Finalize();
      return 0;
    }
  }

  omp_set_num_threads(openmp_threads_num);  

  if (myid==Host_ID){
    printf("\nThe number of threads in each node for OpenMP parallelization is %d.\n\n",openmp_threads_num);
  }

  /****************************************************
    ./openmx -show directory 

    showing PAOs and VPS used in input files stored in 
    "directory".
  ****************************************************/

  if (strcmp(argv[1],"-show")==0){
    Show_DFT_DATA(argv);
    return 0;
  }

  /****************************************************
    ./openmx -maketest

    making of *.out files in order to check whether 
    OpenMX normally runs on many platforms or not.
  ****************************************************/

  if ( strcmp(argv[1],"-maketest")==0){
    Maketest("S",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtest

   check whether OpenMX normally runs on many platforms
   or not by comparing the stored *.out and generated
   *.out on your machine.
  ****************************************************/

  if ( strcmp(argv[1],"-runtest")==0){

    if (64<numprocs){
      if (myid==Host_ID){
        printf("The number of MPI processes for runtest is limited to upto 64.\n");  
      }
      openmx_core_finish(core);
      MPI_Finalize();
      return 0;
    }
    
    Runtest("S",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -maketestL

    making of *.out files in order to check whether 
    OpenMX normally runs for relatively large systems
    on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestL")==0){
    Maketest("L",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -maketestL2

    making of *.out files in order to check whether 
    OpenMX normally runs for large systems on many 
    platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestL2")==0){
    Maketest("L2",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -maketestL3

    making of *.out files in order to check whether 
    OpenMX normally runs for large systems on many 
    platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestL3")==0){
    Maketest("L3",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestL

   check whether OpenMX normally runs for relatively
   large systems on many platforms or not by comparing
   the stored *.out and generated *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestL")==0){
    Runtest("L",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -runtestL2

   check whether OpenMX normally runs for large systems 
   on many platforms or not by comparing the stored *.out 
   and generated *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestL2")==0){
    Runtest("L2",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -runtestL3

   check whether OpenMX normally runs for small, medium size, 
   and large systems on many platforms or not by comparing 
   the stored *.out and generated *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestL3")==0){
    Runtest("L3",argc,argv,core);
    return 0;
  }

  /*******************************************************
   check memory leak by monitoring actual used memory size
  *******************************************************/

  if ( (argc==2 || argc==3) && strcmp(argv[1],"-mltest")==0){
    Memory_Leak_test(argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -maketestG

    making of *.out files in order to check whether 
    OpenMX normally runs for geometry optimization
    on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestG")==0){
    Maketest("G",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -maketestC

    making of *.out files in order to check whether 
    OpenMX normally runs for geometry optimization
    on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestC")==0){
    Maketest("C",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestG

   check whether OpenMX normally runs for geometry 
   optimization on many platforms or not by comparing
   the stored *.out and generated *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestG")==0){
    Runtest("G",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -runtestC

   check whether OpenMX normally runs for simultaneous 
   optimization for cell and geometry on many platforms 
   or not by comparing the stored *.out and generated
   *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestC")==0){
    Runtest("C",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -maketestCWF

    making of *.out files in order to check whether 
    OpenMX normally runs for generation of closest 
    Wannier Functions (CWFs) on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestCWF")==0){
    Maketest("CWF",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestCWF

   check whether OpenMX normally runs for generating 
   closest Wannier functions on many platforms or not 
   by comparing the stored *.out and generated *.out 
   on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestCWF")==0){
    Runtest("CWF",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -maketestWF

    making of *.out files in order to check whether 
    OpenMX normally runs for generation of Wannier 
    functions on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestWF")==0){
    Maketest("WF",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestWF

   check whether OpenMX normally runs for generating 
   Wannier functions on many platforms or not by comparing
   the stored *.out and generated *.out on your machine.
  ****************************************************/

  if (strcmp(argv[1],"-runtestWF")==0){
    Runtest("WF",argc,argv,core);
    return 0;
  }

  /****************************************************
   ./openmx -maketestNEGF

    making of *.out files in order to check whether 
    OpenMX normally runs for NEGF calculations 
    on many platforms or not
  ****************************************************/

  if ( strcmp(argv[1],"-maketestNEGF")==0){
    Maketest("NEGF",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestNEGF

    check whether OpenMX normally runs for NEGF calculations 
    on many platforms or not
  ****************************************************/

  if (strcmp(argv[1],"-runtestNEGF")==0){
    Runtest("NEGF",argc,argv,core);
    return 0;
  }

  /********************************************************************
   ./openmx -maketestCDDF

    making of *.df_re and *.df_im files in order to check whether
    OpenMX normally runs for CDDF calculations on many platforms or not
  *********************************************************************/

  if ( strcmp(argv[1],"-maketestCDDF")==0){
    Maketest("CDDF",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestCDDF

    check whether OpenMX normally runs for CDDF calculations 
    on many platforms or not
  ****************************************************/

  if (strcmp(argv[1],"-runtestCDDF")==0){
    Runtest("CDDF",argc,argv,core);
    return 0;
  }

  /********************************************************************
   ./openmx -maketestDCLNO

    making of *.out files in order to check whether 
    OpenMX normally runs for DC-LNO calculations
    on many platforms or not
  *********************************************************************/

  if ( strcmp(argv[1],"-maketestDCLNO")==0){
    Maketest("DCLNO",argc,argv);
    return 0;
  }

  /****************************************************
   ./openmx -runtestDCLNO

   check whether OpenMX normally runs for DCLNO calculations 
   on many platforms or not
  ****************************************************/

  if (strcmp(argv[1],"-runtestDCLNO")==0){
    Runtest("DCLNO",argc,argv,core);
    return 0;
  }

  /*******************************************************
   check consistency between analytic and numerical forces
  *******************************************************/

  if ( (argc==3 || argc==4) && strcmp(argv[1],"-forcetest")==0){

    if      (strcmp(argv[2],"0")==0) force_flag = 0; 
    else if (strcmp(argv[2],"1")==0) force_flag = 1; 
    else if (strcmp(argv[2],"2")==0) force_flag = 2; 
    else if (strcmp(argv[2],"3")==0) force_flag = 3; 
    else if (strcmp(argv[2],"4")==0) force_flag = 4; 
    else if (strcmp(argv[2],"5")==0) force_flag = 5; 
    else if (strcmp(argv[2],"6")==0) force_flag = 6; 
    else if (strcmp(argv[2],"7")==0) force_flag = 7;
    else if (strcmp(argv[2],"8")==0) force_flag = 8;
    else {
      printf("unsupported flag for -forcetest\n");
      return 0;
    }

    Force_test(argc,argv);
    return 0;
  }

  /*********************************************************
   check consistency between analytic and numerical stress
  *********************************************************/

  if ( (argc==3 || argc==4) && strcmp(argv[1],"-stresstest")==0){

    if      (strcmp(argv[2],"0")==0) stress_flag = 0; 
    else if (strcmp(argv[2],"1")==0) stress_flag = 1; 
    else if (strcmp(argv[2],"2")==0) stress_flag = 2; 
    else if (strcmp(argv[2],"3")==0) stress_flag = 3; 
    else if (strcmp(argv[2],"4")==0) stress_flag = 4; 
    else if (strcmp(argv[2],"5")==0) stress_flag = 5; 
    else if (strcmp(argv[2],"6")==0) stress_flag = 6; 
    else if (strcmp(argv[2],"7")==0) stress_flag = 7;
    else if (strcmp(argv[2],"8")==0) stress_flag = 8;
    else {
      printf("unsupported flag for -stresstest\n");
      return 0;
    }

    Stress_test(argc,argv);
    openmx_core_finish(core);
    MPI_Finalize();
    return 0;
  }

  /*******************************************************
    check the NEB calculation or not, and if yes, go to 
    the NEB calculation.
  *******************************************************/

  if (neb_check(argv)) { neb(argc,argv,core); return 0; }

  /*******************************************************
   allocation of CompTime and show the greeting message 
  *******************************************************/

  CompTime = (double**)malloc(sizeof(double*)*numprocs); 
  for (i=0; i<numprocs; i++){
    CompTime[i] = (double*)malloc(sizeof(double)*30); 
    for (j=0; j<30; j++) CompTime[i][j] = 0.0;
  }

  if (myid==Host_ID){  
    printf("\n*******************************************************\n"); 
    printf("*******************************************************\n"); 
    printf(" Welcome to OpenMX   Ver. %s                           \n",openmx_core_version());
    printf(" Copyright (C), 2002-2026, T. Ozaki                    \n"); 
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

  CompTime[myid][1] = readfile(argv,core);
  if (myid==Host_ID && 2<=level_stdout) openmx_env_report(stdout,0);
  if (3<=level_stdout && 0<env_synchronized){
    printf("<OpenMX> rank %d: %d environment setting(s) taken from rank 0\n",myid,env_synchronized);
    fflush(stdout);
  }
  const OpenMXAtomicViews atomic_views=OpenMX_AtomicTables(core);
  const OpenMXAtomicViews *atomic=&atomic_views;
  MPI_Barrier(MPI_COMM_WORLD1);

  /* initialize PrintMemory routine */

  sprintf(fileMemory,"%s%s.memory%i",filepath,filename,myid);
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


  /* check "-mltest2" mode */

  po = 0;
  if (myid==Host_ID){
    for (i=0; i<argc; i++){
      if ( strcmp(argv[i],"-mltest2")==0 ){
        po = 1;
        ip = i;
      }
    }
  }

  MPI_Bcast(&po, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);
  MPI_Bcast(&ip, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);

  if ( po==1 ) ML_flag = 1;
  else         ML_flag = 0;

  /* check "-forcetest2" mode */

  po = 0;
  if (myid==Host_ID){
    for (i=0; i<argc; i++){
      if ( strcmp(argv[i],"-forcetest2")==0 ){
        po = 1;
        ip = i;
      }
    }
  }

  MPI_Bcast(&po, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);
  MPI_Bcast(&ip, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);

  if ( po==1 ){
    force_flag = atoi(argv[ip+1]);
    ForceConsistency_flag = 1;
  }

  /* check force consistency 
     the number of processes 
     should be less than 2.
  */

  if (ForceConsistency_flag==1){

    Check_Force(argv,core);
    CompTime[myid][20] = OutData(chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));
    Merge_LogFile(argv[1]);
    Free_Arrays_with_context(0,core);
    openmx_core_finish(core);
    MPI_Finalize();
    return 0;
  }

  /* check "-stresstest2" mode */

  po = 0;
  if (myid==Host_ID){


    for (i=0; i<argc; i++){
      if ( strcmp(argv[i],"-stresstest2")==0 ){

        po = 1;
        ip = i;
      }
    }
  }

  MPI_Bcast(&po, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);
  MPI_Bcast(&ip, 1, MPI_INT, Host_ID, MPI_COMM_WORLD1);

  if ( po==1 ){
    stress_flag = atoi(argv[ip+1]);
    StressConsistency_flag = 1;
  }

  /* check stress consistency 
     the number of processes 
     should be less than 2.
  */

  if (StressConsistency_flag==1){
    Check_Stress(argv,core);
    CompTime[myid][20] = OutData(chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));
    Merge_LogFile(argv[1]);
    Free_Arrays_with_context(0,core);
    openmx_core_finish(core);
    MPI_Finalize();
    return 0;
  }

  /****************************************************
      SCF-DFT calculations, MD and geometrical
      optimization.
  ****************************************************/

  MD_iter = 1;

  do {
#if defined(_WIN32) && defined(OPENMX_WINDOWS_SCALAPACK)
    /* Keep the starting state of the terminal ionic step. Several native
       integrators suppress the final drift when they reach MD.maxIter. */
    if (myid==Host_ID && MD_switch!=0 && MD_iter+MD_Current_Iter==MD_IterNumber &&
        (getenv("OMX_DESKTOP_CHECKPOINT") || getenv("OPENMX_DESKTOP_CHECKPOINT")))
      openmx_windows_save_boundary(MD_iter==1 ? "input.dat" : "input.dat#",filename);
#endif

    /* for DFT-D2 by okuno and DFT-D3 by Ellner, and modified by Ozaki */
    if (dftD_switch==1 && version_dftD==2) DFTDvdW_init(MD_iter);   /* DFT-D2 */
    if (dftD_switch==1 && version_dftD==3) DFTD3vdW_init(MD_iter);  /* DFT-D3 */

    if (MD_switch==12)
      CompTime[myid][2] += truncation(1,1,core);  /* EvsLC */
    else if (MD_cellopt_flag==1)
      CompTime[myid][2] += truncation(1,1,core);  /* cell optimization */
    else{ 
      CompTime[myid][2] += truncation(MD_iter,1,core);
    }

    if (ML_flag==1 && myid==Host_ID) Get_VSZ(MD_iter);

    if (Solver==4) {
      TRAN_Calc_GridBound( mpi_comm_level1, atomnum, WhatSpecies, atomic->species.cutoff,
                           Ngrid1, Grid_Origin, Gxyz, tv, gtv, rgtv, Left_tv, Right_tv );

      /* output: TRAN_region[], TRAN_grid_bound */
    }

    if (Solver!=4 || TRAN_SCF_skip==0){

#if OPENMX_GPU_HIP
      {
        extern void openmx_gpu_zheevd_selftest(const char *label);
        if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && myid == 0 && MD_iter == 1) {
          openmx_gpu_zheevd_selftest("pre_DFT");
        }
      }

#endif
      CompTime[myid][3] += DFT(MD_iter,(MD_iter-1)%orbitalOpt_per_MDIter+1,core);
      iterout(dynamics, thermo, MD_iter+MD_Current_Iter,MD_TimeStep*(MD_iter+MD_Current_Iter-1),filepath,filename);

      /* MD or geometry optimization */

      if (ML_flag==0) CompTime[myid][4] += MD_pac(core, MD_iter,argv[1]);
    }
    else{
      MD_Opt_OK = 1;
    }

    MD_iter++;

  } while(MD_Opt_OK==0 && (MD_iter+MD_Current_Iter)<=MD_IterNumber);

  if ( TRAN_output_hks ) {
     /* left is dummy */
     TRAN_RestartFile(chemical, mpi_comm_level1, "write","left",filepath,TRAN_hksoutfilename, OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));
  }

  /****************************************************
               calculate Voronoi charge
  ****************************************************/
 
  if (Voronoi_Charge_flag==1) Voronoi_Charge();

  /****************************************************
        calculate Voronoi orbital magnetic moment
  ****************************************************/
 
  if (Voronoi_OrbM_flag==1) Voronoi_Orbital_Moment(atomic, OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));

  /****************************************************
        output analysis of decomposed energies
  ****************************************************/

  if (Energy_Decomposition_flag==1) Output_Energy_Decomposition();

  /****************************************************
  making of a file *.frac for the fractional coordinates
  ****************************************************/

  Make_FracCoord(argv[1]);

  /****************************************************
   generate Wannier functions added by Hongming Weng
  ****************************************************/

  /* hmweng */
  if(Wannier_Func_Calc){
    if (myid==Host_ID) printf("Calling Generate_Wannier...\n");fflush(0);

    Generate_Wannier(argv[1],core);
  }

  /****************************************************
      population analysis based on atomic orbitals 
              resembling Wannier functions
  ****************************************************/

  if(pop_anal_aow_flag){
    if (myid==Host_ID) printf("Population analysis based on atomic orbitals resembling Wannier functions\n");fflush(0);

    Population_Analysis_Wannier2(argv, OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));
  }

  /*********************************************************
     Electronic transport calculations based on NEGF:
     transmission, current, eigen channel analysis, and
     real space analysis of current
  *********************************************************/

  if (Solver==4 && TRAN_analysis==1) {

    /* if SCF is skipped, calculate values of basis functions on each grid */ 
    if (1<=TRAN_SCF_skip) i = Set_Orbitals_Grid(Set_Hamiltonian_GPU_Bind_Resources(core), Set_Orbitals_Grid_GPU_Bind_Resources(core), Set_Density_Grid_GPU_Bind_Resources(core), atomic, 0, OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

    if (SpinP_switch==3) {
      TRAN_Main_Analysis_NC(atomic,  mpi_comm_level1, argc, argv, Matomnum, M2G,
                             GridN_Atom, GridListAtom, CellListAtom, 
                             Orbs_Grid, TNumGrid );
    }
    else {
      TRAN_Main_Analysis(atomic,  mpi_comm_level1, argc, argv, Matomnum, M2G,
                          GridN_Atom, GridListAtom, CellListAtom, 
                          Orbs_Grid, TNumGrid );
    }
  }

  /****************************************************
                  Making of output files
  ****************************************************/

  CompTime[myid][20] = OutData(chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

  /****************************************************
    write connectivity, Hamiltonian, overlap, density
    matrices, and etc. to a file, filename.scfout 
  ****************************************************/

  if (HS_fileout==1) SCF2File(chemical, atomic, "write",argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));

  /* elapsed time */

  dtime(&TEtime);
  CompTime[myid][0] = TEtime - TStime;
  Output_CompTime();
  for (i=0; i<numprocs; i++){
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

  /* detect memory leak */

#ifdef LEAK_DETECT
    leak_detect_check();
    leak_detect_finalize();
#endif

  /* print memory */

  PrintMemory("total",0,"sum");

  MPI_Barrier(MPI_COMM_WORLD1);
  if (myid==Host_ID){
    printf("\nThe calculation was normally finished.\n");fflush(stdout);
  }

  /* shut down the ELPA library of gpusolver2 (no-op otherwise) */
  openmx_gs2_finalize();

  openmx_core_finish(core);

  MPI_Finalize();
  return 0;
}
