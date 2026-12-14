/**********************************************************************
  openmx_api.c:

    openmx_api.c is an API routine which is called from an external program.

 Log of openmx_api.c:

    15/April/2026  Released by T. Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "openmx_common.h"
#include "openmx_core_wannier.h"
#include "openmx_atomic.h"
#include "openmx_electronic.h"
#include "openmx_local_basis.h"
#include "mpi.h"
#include "openmx_api.h"
#include "openmx_startup.h"
#include <pthread.h>
#include <omp.h>
#include "tran_prototypes.h"
#include "tran_variables.h"


/* The legacy driver and its calculation tables are process-wide. */
static pthread_mutex_t api_mutex=PTHREAD_MUTEX_INITIALIZER;

static int run_api(MPI_Comm mpi_commWD, const char *omp_input_file, int OMP_threadN,
                   OpenMXCoreContext *core)
{
  int i,j,k,MD_iter,argc;
  int numprocs,myid;
  char *argv[3]={NULL,NULL,NULL};
  OpenMXElectronicViews electronic_storage;
  OpenMXLocalBasisViews local_basis_storage;
  double TStime,TEtime;
  char fileMemory[2*YOUSO10+32];
  char input_file_buf[YOUSO10];
  /* MPI set-up */

  mpi_comm_level1 = mpi_commWD;
  MPI_COMM_WORLD1 = mpi_commWD;
  MPI_Comm_size(MPI_COMM_WORLD1,&numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD1,&myid);
  NUMPROCS_MPI_COMM_WORLD = numprocs;
  MYID_MPI_COMM_WORLD = myid;
  Num_Procs = numprocs;

  if (openmx_start_environment(mpi_commWD,myid)<0) return EXIT_FAILURE;

  /* OMP set-up */

  openmp_threads_num = OMP_threadN;
  omp_set_num_threads(openmp_threads_num);  

  /* set argc and argv */

  argc = 2;
  memcpy(input_file_buf,omp_input_file,strlen(omp_input_file)+1);
  argv[0] = "openmx_api";
  argv[1] = input_file_buf;

  /* for measuring elapsed time */

  dtime(&TStime);

  /*******************************************************
    check the NEB calculation or not, and if yes, go to 
    the NEB calculation.
  *******************************************************/

  const int is_neb=neb_check(argv);
  if (is_neb!=0) return is_neb<0 ? EXIT_FAILURE : neb(argc,argv,core);

  /*******************************************************
   allocation of CompTime and show the greeting message 
  *******************************************************/

  CompTime = (double**)calloc((size_t)numprocs,sizeof(*CompTime));
  i=0;
  if (CompTime) for (;i<numprocs;i++) {
    CompTime[i]=(double*)calloc(30,sizeof(double));
    if (!CompTime[i]) break;
  }
  if (!openmx_all_ok(mpi_commWD,i==numprocs)) goto failed;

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

  /* Preserve the stateless radial path for callers invoking this API more
     than once: a transient owner must not initialize/finalize Kokkos between
     inputs. This context owns PAO/VPS, reciprocal tables and VNA matrices;
     its host radial mode never owns a Kokkos runtime. It survives matrix
     topology rebuilds and is destroyed after calculation array teardown. */
  CompTime[myid][1] = readfile(argv,core);
  if (CompTime[myid][1]<0) {
    if (myid==Host_ID) fprintf(stderr,"Failed to read input file %s.\n",argv[1]);
    for (i=0; i<numprocs; ++i) free(CompTime[i]);
    free(CompTime);
    CompTime=NULL;
    return EXIT_FAILURE;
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
  OpenMXDynamicsState *dynamics=NULL;
  OpenMXThermodynamicEnergies *thermo=NULL;
  char error[256];
  const int ready=openmx_core_chemical_potentials(core,&chemical,error,sizeof(error))
               && openmx_core_dynamics(core,&dynamics,error,sizeof(error))
               && openmx_core_thermodynamic_energies(core,&thermo,error,sizeof(error));
  if (!ready) fprintf(stderr,"OpenMX API: %s\n",error);
  if (!openmx_all_ok(mpi_commWD,ready)) {
    Free_Arrays_with_context(0,core);
    goto failed;
  }

  /****************************************************
      SCF-DFT calculations, MD and geometrical
      optimization.
  ****************************************************/

  MD_iter = 1;

  do {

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

      CompTime[myid][3] += DFT(MD_iter,(MD_iter-1)%orbitalOpt_per_MDIter+1,core);
      const int step=MD_iter+dynamics->previous_steps;
      iterout(dynamics,thermo,step,dynamics->time_step_fs*(step-1),filepath,filename);

      /* MD or geometry optimization */

      if (ML_flag==0) CompTime[myid][4] += MD_pac(core, MD_iter,argv[1]);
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
  CompTime=NULL;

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

  /* print memory */

  PrintMemory("total",0,"sum");

  MPI_Barrier(MPI_COMM_WORLD1);
  if (myid==Host_ID){
    printf("%s",output_status==EXIT_SUCCESS ? "\nThe calculation was normally finished.\n" : "\nHKS output failed.\n");fflush(stdout);
  }

  return output_status;

failed:
  if (CompTime) for (i=0;i<numprocs;i++) free(CompTime[i]);
  free(CompTime);
  CompTime=NULL;
  return EXIT_FAILURE;
}

static int mpi_running(void)
{
  int initialized=0,finalized=0;
  return MPI_Initialized(&initialized)==MPI_SUCCESS && initialized &&
         MPI_Finalized(&finalized)==MPI_SUCCESS && !finalized;
}

int openmx_api(MPI_Comm comm, const char *input, int threads)
{
  int status=EXIT_FAILURE, support=MPI_THREAD_SINGLE, inter=0;
  if (pthread_mutex_trylock(&api_mutex)) return EXIT_FAILURE;
  if (!mpi_running() || comm==MPI_COMM_NULL ||
      MPI_Comm_test_inter(comm,&inter)!=MPI_SUCCESS || inter) goto done;
  const int valid=MPI_Query_thread(&support)==MPI_SUCCESS && support>=MPI_THREAD_SERIALIZED &&
                  threads>0 && input && *input && strlen(input)<YOUSO10;
  if (!openmx_all_ok(comm,valid)) {
    fprintf(stderr,"OpenMX API requires MPI_THREAD_SERIALIZED, a valid input path and a positive thread count.\n");
    goto done;
  }
  Raise_Stack_Limit();
  char error[256];
  OpenMXCoreContext *core=openmx_core_create_host(error,sizeof(error));
  if (!core) fprintf(stderr,"OpenMX core: %s\n",error);
  if (openmx_all_ok(comm,core!=NULL)) {
    const int saved_threads=omp_get_max_threads();
    const MPI_Comm saved_level=mpi_comm_level1, saved_world=MPI_COMM_WORLD1;
    status=run_api(comm,input,threads,core);
    openmx_gs2_finalize();
    omp_set_num_threads(saved_threads);
    mpi_comm_level1=saved_level;
    MPI_COMM_WORLD1=saved_world;
  }
  if (core) openmx_core_destroy(core);
done:
  pthread_mutex_unlock(&api_mutex);
  return status;
}

int openmx_api_f(MPI_Fint fcomm, const char *omp_input_file, int OMP_threadN)
{
  MPI_Comm ccomm;
  if (!mpi_running()) return EXIT_FAILURE;
  ccomm = MPI_Comm_f2c(fcomm);
  return openmx_api(ccomm, omp_input_file, OMP_threadN);
}
