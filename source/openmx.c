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
#include <sys/resource.h>
#include <unistd.h>
#if OPENMX_GPU_HIP
#include <sys/auxv.h>
#endif
/*  end stat section */
#include "openmx_common.h"
#include "openmx_io.h"
#include "openmx_nc_stage.h"
#include "openmx_adaptive_scf.h"
#if !OPENMX_GPU_HOST
#include "openmx_gpu_runtime.h"
#endif
#include "openmx_core_wannier.h"
#include "openmx_env.h"
#include "openmx_local_basis.h"
#include "openmx_electronic.h"
#include "openmx_atomic.h"
#include "mpi.h"
#include <omp.h>

#include "tran_prototypes.h"
#include "tran_variables.h"
#include "elpa_cosma_bridge.h"

#include "openmx_startup.h"

static int run_openmx(int argc, char *argv[], OpenMXCoreContext *core);
int main(int argc, char *argv[])
{
  return openmx_core_run(argc,argv,run_openmx);
}

static int run_openmx(int argc, char *argv[], OpenMXCoreContext *core)
{
  int numprocs=0,myid=0,i=0,po=0,ip=0;
  double TStime;
  int env_synchronized = 0;
#ifdef OPENMX_TEST_NC_CHAIN
  /* Test executable only. Run a second, independent input in the same
     process after an ordinary D or a two-stage F/M calculation. */
  if (argc<3) return EXIT_FAILURE;
  char *followup=argv[2];
  memmove(argv+2,argv+3,(size_t)(argc-2)*sizeof *argv);
  --argc;
#endif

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

  env_synchronized = openmx_start_environment(MPI_COMM_WORLD1,myid);
  if (env_synchronized<0) {
    if (!myid) fprintf(stderr,"OpenMX: cannot synchronize environment settings.\n");
    openmx_core_finish(core);
    MPI_Finalize();
    return EXIT_FAILURE;
  }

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

  if (openmx_io_is_example_command(argv[1])) {
    int result;
    if (strcmp(argv[1],"-runtest") == 0 && numprocs > 64) {
      if (myid == Host_ID) fprintf(stderr,"The number of MPI processes for runtest is limited to 64.\n");
      result = EXIT_FAILURE;
    } else {
      result = Runtest(argc,argv,core,mpi_comm_level1,myid);
    }
    openmx_core_finish(core);
    MPI_Finalize();
    return result;
  }

  /*******************************************************
   check memory leak by monitoring actual used memory size
  *******************************************************/

  if ( (argc==2 || argc==3) && strcmp(argv[1],"-mltest")==0){
    Memory_Leak_test(argc,argv);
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

  const int is_neb=neb_check(argv);
  if (is_neb!=0) {
    const int status=is_neb<0 ? EXIT_FAILURE : neb(argc,argv,core);
    openmx_gs2_finalize();
    openmx_core_finish(core);
    MPI_Finalize();
    return status;
  }

  OpenMXNCStage sequence={0};
  char *original=argv[1];
  int mode=0;
  if (myid==Host_ID) {
    int special=0;
    for (i=2;i<argc;i++)
      if (!strcmp(argv[i],"-forcetest2") || !strcmp(argv[i],"-stresstest2") ||
          !strcmp(argv[i],"-mltest2")) special=1;
    if (!special) mode=openmx_io_nc_prepare(original,&sequence.plan);
    if (sequence.plan.message[0])
      fprintf(stderr,"<nc_stage> %s: %s\n",mode<0?"error":"direct",sequence.plan.message);
  }
  MPI_Bcast(&mode,1,MPI_INT,Host_ID,MPI_COMM_WORLD1);
  int status=mode<0 ? EXIT_FAILURE : EXIT_SUCCESS;
  const int phases=mode==1 ? 2 : 1;
  int runs=phases;
  if (mode==1) {
    MPI_Bcast(&sequence.plan,sizeof(sequence.plan),MPI_BYTE,Host_ID,MPI_COMM_WORLD1);
    if (myid==Host_ID)
      printf("<nc_stage> generation=%llu transfer=%s density_only=%d pre=%s nc=%s\n",
             sequence.plan.generation,sequence.plan.memory?"memory":"file",
             sequence.plan.density_only,sequence.plan.collinear,sequence.plan.noncollinear);
  }
  if (mode==2) sequence.projected=1;
#ifdef OPENMX_TEST_NC_CHAIN
  /* Matrix capture is a single disposable solve. All other chain tests
     append one independent input after the last full calculation. */
  if (mode==2 && !strcmp(followup,"--capture-nc")) sequence.projected=2;
  else ++runs;
#endif

  for (int phase=0;phase<runs && status==EXIT_SUCCESS;++phase) {
    OpenMXNCStage *nc=mode==1 && phase<phases ? &sequence : NULL;
    if (nc) {
      nc->final=phase;
      argv[1]=phase ? nc->plan.noncollinear : nc->plan.collinear;
    }
#ifdef OPENMX_TEST_NC_CHAIN
    if (phase==phases) {
      argv[1]=followup;
      if (myid==Host_ID) {
        printf("<nc_followup> begin=1\n");
        fflush(stdout);
      }
    }
#endif
    /* Match a separate launch, including the tiny random spin rotations
       that Input_std makes before init() seeds the PRNG. */
    if (phase) srand(1);
    if (nc || phase) {
      MPI_Barrier(MPI_COMM_WORLD1);
      dtime(&TStime);
    }
    OpenMXLocalBasisViews local_basis_storage;
    OpenMXElectronicViews electronic_storage;
    int MD_iter=0;
    i=po=ip=0;
    int memory_fileout=0;
    double TEtime;
    OpenMXTimings timings = {{0}};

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

    OpenMXNCInput *nc_input=openmx_core_nc_input(core);
    nc_input->stage=nc;
    timings.seconds[OPENMX_TIME_READ] = readfile(argv,core,&memory_fileout);
    if (timings.seconds[OPENMX_TIME_READ]<0) {
      if (myid==Host_ID) fprintf(stderr,"Failed to read input file %s.\n",argv[1]);
      status=EXIT_FAILURE;
      goto finish_phase;
    }
    if (mode==2 && phase==0)
      openmx_core_adaptive_scf(core)->experiment.nc_projected=sequence.projected;
#if !OPENMX_GPU_HOST
    const int use_gpu=nc_input->gpu;
#endif
    if (nc) {
      int valid=SpinP_switch==(nc->final?3:1) && Solver==3 && MD_switch==0 &&
                nc_input->stage_compatible && (!nc->final || nc_input->restart_spin==1);
      MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD1);
      if (!valid) {
        if (myid==Host_ID) fprintf(stderr,"<nc_stage> expanded stage has incompatible settings\n");
        status=EXIT_FAILURE;
        goto finish_phase;
      }
    }
    if (myid==Host_ID && 2<=level_stdout) openmx_env_report(stdout,0);
    if (3<=level_stdout && 0<env_synchronized){
      printf("<OpenMX> rank %d: %d environment setting(s) taken from rank 0\n",myid,env_synchronized);
      fflush(stdout);
    }
    const OpenMXAtomicViews atomic_views=OpenMX_AtomicTables(core);
    const OpenMXAtomicViews *atomic=&atomic_views;
    MPI_Barrier(MPI_COMM_WORLD1);

    OpenMXMemoryLog *memory_log = PrintMemory_Begin(core,memory_fileout,filepath,filename,myid);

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
      OutData(memory_log, chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));
      status = Merge_LogFile(argv[1],NULL,memory_log);
      Free_Arrays_with_context(0,core);
      goto finish_phase;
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
      OutData(memory_log, chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));
      status = Merge_LogFile(argv[1],NULL,memory_log);
      Free_Arrays_with_context(0,core);
      goto finish_phase;
    }

    /****************************************************
        SCF-DFT calculations, MD and geometrical
        optimization.
    ****************************************************/

    MD_iter = 1;

    do {

      /* for DFT-D2 by okuno and DFT-D3 by Ellner, and modified by Ozaki */
      DFTD_init(core,MD_iter);

      if (MD_switch==12)
        timings.seconds[OPENMX_TIME_TRUNCATION] += truncation(1,1,core);  /* EvsLC */
      else if (MD_cellopt_flag==1)
        timings.seconds[OPENMX_TIME_TRUNCATION] += truncation(1,1,core);  /* cell optimization */
      else{
        timings.seconds[OPENMX_TIME_TRUNCATION] += truncation(MD_iter,1,core);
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
        timings.seconds[OPENMX_TIME_DFT] += DFT(MD_iter,(MD_iter-1)%orbitalOpt_per_MDIter+1,core,&timings);
        if (nc && (nc->failed || (!nc->final && nc->plan.density_only))) {
          const int ok=PrintMemory_Finish(memory_log);
#if !OPENMX_GPU_HOST
          if (use_gpu && OpenMXGpuDeviceSynchronize()!=OPENMX_GPU_SUCCESS)
            nc->failed=1;
#endif
          Free_Arrays_with_context(0,core);
          status=ok && !nc->failed ? EXIT_SUCCESS : EXIT_FAILURE;
          goto finish_phase;
        }
        const int step=MD_iter+dynamics->previous_steps;
        iterout(dynamics,thermo,step,dynamics->time_step_fs*(step-1),filepath,filename);

        /* MD or geometry optimization */

        if (ML_flag==0) timings.seconds[OPENMX_TIME_MD] += MD_pac(core, MD_iter,argv[1]);
      }
      else{
        dynamics->converged = 1;
      }

    } while (openmx_core_next_iteration(&MD_iter,dynamics->previous_steps,
                                         &dynamics->optimization,dynamics->converged));

    int output_status=EXIT_SUCCESS;
    if ( TRAN_output_hks ) {
       /* left is dummy */
       if (TRAN_RestartFile(chemical, mpi_comm_level1, "write","left",filepath,TRAN_hksoutfilename, OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage)))
         output_status=EXIT_FAILURE;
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
    if(openmx_core_wannier_settings(core)->enabled){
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

    timings.seconds[OPENMX_TIME_OUTPUT] = OutData(memory_log, chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

    /****************************************************
      write connectivity, Hamiltonian, overlap, density
      matrices, and etc. to a file, filename.scfout
    ****************************************************/

    if (HS_fileout==1) SCF2File(chemical, atomic, "write",argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));

    /* elapsed time */

    dtime(&TEtime);
    timings.seconds[OPENMX_TIME_TOTAL] = TEtime - TStime;
    const int log_status = Merge_LogFile(argv[1],&timings,memory_log);

    /* free arrays for NEGF */

    if (Solver==4){

      TRAN_Deallocate_Atoms();
      TRAN_Deallocate_RestartFile("left");
      TRAN_Deallocate_RestartFile("right");
    }

    /* Free_Arrays also drains the native solver states, clears the mixing
       history and chemical potentials, and leaves the MPI/Kokkos runtime up. */
#if !OPENMX_GPU_HOST
    if (nc && use_gpu && OpenMXGpuDeviceSynchronize()!=OPENMX_GPU_SUCCESS)
      nc->failed=1;
#endif
    Free_Arrays_with_context(0,core);

#if defined(OPENMX_TEST_NC_CHAIN) && !OPENMX_GPU_HOST
    if (use_gpu) {
      size_t available=0,total=0;
      char record[128];
      MPI_Barrier(MPI_COMM_WORLD1);
      const int ok=OPENMX_GPU_SDK_MEM_INFO(&available,&total)==OPENMX_GPU_SUCCESS;
      snprintf(record,sizeof record,"<nc_after_free> owner=%d free=%zu total=%zu valid=%d",
               myid,available,total,ok);
      OpenMX_NC_Trace_Line(MPI_COMM_WORLD1,record);
    }
#endif

    /* detect memory leak */

#ifdef LEAK_DETECT
      leak_detect_check();
      leak_detect_finalize();
#endif

    MPI_Barrier(MPI_COMM_WORLD1);
    if (myid==Host_ID){
      if (output_status!=EXIT_SUCCESS) printf("\nHKS output failed.\n");
      else if ((!nc || nc->final) && log_status==EXIT_SUCCESS) printf("\nThe calculation was normally finished.\n");
      fflush(stdout);
    }
    status=output_status==EXIT_SUCCESS ? log_status : output_status;

  finish_phase:
    nc_input->stage=NULL;
    if (nc) {
      int ok=status==EXIT_SUCCESS && !nc->failed && nc->converged &&
             (nc->final ? nc->read : nc->saved);
      MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD1);
      double end;
      dtime(&end);
      if (myid==Host_ID) {
        printf("<nc_stage> phase=%s finished=%d elapsed=%.9f\n",
               nc->final?"nc":"collinear",ok,end-TStime);
        fflush(stdout);
      }
      if (!ok) status=EXIT_FAILURE;
    }
  }
  argv[1]=original;
  openmx_scf_nc_free(sequence.density);
  openmx_gs2_finalize();
  openmx_core_finish(core);
  MPI_Finalize();
  return status;
}
