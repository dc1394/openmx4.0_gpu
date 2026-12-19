/**********************************************************************
  Runtest.c:

     Runtest.c is a subroutine to check whether OpenMX runs normally 
     on many platforms or not by comparing the stored *.out and generated
     *.out on your machine.

  Log of Runtest.c:

     25/Oct/2004  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "openmx_common.h"
#include "openmx_core_wannier.h"
#include "openmx_local_basis.h"
#include "openmx_electronic.h"
#include "openmx_atomic.h"
#include "openmx_io.h"
#include "mpi.h"
#include "tran_prototypes.h"
#include "tran_variables.h"


typedef struct {
  OpenMXCoreContext *core;
  MPI_Comm comm;
  int rank, ranks, argc;
  char **argv;
} ExampleDriver;

static int run_main_with_context(int argc, char *argv[], int numprocs0, int myid0,
                                 OpenMXCoreContext *core, int generate);

/* The host issues one [path length, generate] command for each calculation.
   A zero length carries the final exit status, including any I/O failure
   before the first calculation or after the last one. */
static int calculate(ExampleDriver *driver, char path[YOUSO10], const int command[2])
{
  MPI_Bcast(path,command[0],MPI_CHAR,Host_ID,driver->comm);
  char *option = driver->argv[1];
  driver->argv[1] = path;
  int ok = run_main_with_context(driver->argc,driver->argv,driver->ranks,driver->rank,
                                 driver->core,command[1]) == EXIT_SUCCESS;
  driver->argv[1] = option;
  MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,driver->comm);
  return ok;
}

static int run_example(void *user, const char *input, int generate)
{
  ExampleDriver *driver = user;
  char path[YOUSO10];
  const size_t bytes = strlen(input)+1;
  if (bytes > sizeof(path)) return 0;
  memcpy(path,input,bytes);
  int command[2] = {(int)bytes,generate};
  MPI_Bcast(command,2,MPI_INT,Host_ID,driver->comm);
  return calculate(driver,path,command);
}

int Runtest(int argc, char *argv[], OpenMXCoreContext *core, MPI_Comm comm, int rank, int ranks)
{
  ExampleDriver driver = {core,comm,rank,ranks,argc,argv};
  int command[2];
  if (rank == Host_ID) {
    char error[1024];
    const int ok = openmx_io_run_examples(argv[1],run_example,&driver,stdout,error,sizeof(error));
    if (!ok) fprintf(stderr,"OpenMX %s: %s\n",argv[1],error);
    command[0] = 0;
    command[1] = ok ? EXIT_SUCCESS : EXIT_FAILURE;
    MPI_Bcast(command,2,MPI_INT,Host_ID,comm);
  } else {
    char path[YOUSO10];
    for (;;) {
      MPI_Bcast(command,2,MPI_INT,Host_ID,comm);
      if (!command[0]) break;
      calculate(&driver,path,command);
    }
  }
#ifdef LEAK_DETECT
  leak_detect_check();
#endif
  return command[1];
}

static int run_main_with_context(int argc, char *argv[], int numprocs0, int myid0,
                                 OpenMXCoreContext *core, int generate)
{
  OpenMXLocalBasisViews local_basis_storage;

  OpenMXElectronicViews electronic_storage;

  int MD_iter,i;
  char fileMemory[2*YOUSO10+32];
  double TStime,TEtime;

#ifdef LEAK_DETECT
  leak_detect_init();
#endif

  /* for measuring elapsed time */

  dtime(&TStime);

  /* allocation of CompTime */
  CompTime = calloc((size_t)numprocs0,sizeof(*CompTime));
  int allocated = CompTime != NULL;
  for (i=0; allocated && i<numprocs0; ++i) {
    CompTime[i] = calloc(30,sizeof(**CompTime));
    allocated = CompTime[i] != NULL;
  }
  MPI_Allreduce(MPI_IN_PLACE,&allocated,1,MPI_INT,MPI_MIN,mpi_comm_level1);
  if (!allocated) {
    if (CompTime) for (i=0; i<numprocs0; ++i) free(CompTime[i]);
    free(CompTime);
    CompTime = NULL;
    if (myid0 == Host_ID) fprintf(stderr,"Cannot allocate example timers.\n");
    return EXIT_FAILURE;
  }

  if (myid0==Host_ID){  
    printf("\n*******************************************************\n"); 
    printf("*******************************************************\n"); 
    printf(" Welcome to OpenMX   Ver. %s                           \n",openmx_core_version());
    printf(" Copyright (C), 2002-2026, T.Ozaki                     \n"); 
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
  CompTime[myid0][1] = readfile(argv,core);
  if (CompTime[myid0][1]<0) {
    if (myid0==Host_ID) fprintf(stderr,"Failed to read input file %s.\n",argv[1]);
    for (i=0; i<numprocs0; ++i) free(CompTime[i]);
    free(CompTime);
    CompTime = NULL;
    return EXIT_FAILURE;
  }
  const OpenMXAtomicViews atomic_views=OpenMX_AtomicTables(core);
  const OpenMXAtomicViews *atomic=&atomic_views;
  MPI_Barrier(mpi_comm_level1);

  /* initialize PrintMemory routine */

  snprintf(fileMemory,sizeof(fileMemory),"%s%s.memory%i",filepath,filename,myid0);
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

  /****************************************************
      SCF-DFT calculations and MD and geometrical
      optimization.
  ****************************************************/

  MD_iter = 1;

  do {

    /* Match normal main: prepare coefficients and periodic-image extents
       before truncation/DFT, including every system in the test suite. */
    DFTD_init(core,MD_iter);

    CompTime[myid0][2] += truncation(MD_iter,1,core);

    if (ML_flag==1 && myid0==Host_ID) Get_VSZ(MD_iter);  

    if (Solver==4) {
      TRAN_Calc_GridBound( mpi_comm_level1, atomnum, WhatSpecies, atomic->species.cutoff,
                           Ngrid1, Grid_Origin, Gxyz, tv, gtv, rgtv, Left_tv, Right_tv );

      /* output: TRAN_region[], TRAN_grid_bound */
    }

    CompTime[myid0][3] += DFT(MD_iter,(MD_iter-1)%orbitalOpt_per_MDIter+1,core);
    if (myid0==Host_ID) {
      const int step=MD_iter+dynamics->previous_steps;
      iterout(dynamics,thermo,step,dynamics->time_step_fs*step,filepath,filename);
    }

    if (ML_flag==0) CompTime[myid0][4] += MD_pac(core,MD_iter,generate ? argv[1] : NULL);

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
  making of a file *.frac for the fractional coordinates
  ****************************************************/

  Make_FracCoord(argv[1]);

  /****************************************************
   generate Wannier functions added by Hongming Weng
  ****************************************************/

  /* hmweng */
  if(openmx_core_wannier_settings(core)->enabled){
    if (myid0==Host_ID) printf("Calling Generate_Wannier...\n");fflush(0);

    Generate_Wannier(argv[1],core);
  }

  /*S MitsuakiKAWAMURA*/
  /*********************************************************
  Electronic transport calculations based on NEGF:
  transmission, current, eigen channel analysis, and
  real space analysis of current
  *********************************************************/

  if (Solver == 4 && TRAN_analysis == 1) {

    /* if SCF is skipped, calculate values of basis functions on each grid */
    if (TRAN_SCF_skip == 1) i = Set_Orbitals_Grid(Set_Hamiltonian_GPU_Bind_Resources(core), Set_Orbitals_Grid_GPU_Bind_Resources(core), Set_Density_Grid_GPU_Bind_Resources(core), atomic, 0, OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

    if (SpinP_switch == 3) {
      TRAN_Main_Analysis_NC(atomic, mpi_comm_level1, argc, argv, Matomnum, M2G,
        GridN_Atom, GridListAtom, CellListAtom,
        Orbs_Grid, TNumGrid);
    }
    else {
      TRAN_Main_Analysis(atomic, mpi_comm_level1, argc, argv, Matomnum, M2G,
        GridN_Atom, GridListAtom, CellListAtom,
        Orbs_Grid, TNumGrid);
    }
  }
  /*E MitsuakiKAWAMURA*/

  /****************************************************
                  Making of output files
  ****************************************************/

  CompTime[myid0][20] = OutData(chemical, atomic, argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage), OpenMX_LocalBasisAt(core,mpi_comm_level1,&local_basis_storage));

  /****************************************************
    write connectivity, Hamiltonian, overlap, density
    matrices, and etc. to a file, filename.scfout 
  ****************************************************/

  if (HS_fileout==1) SCF2File(chemical, atomic, "write",argv[1], OpenMX_ElectronicMatricesAt(core,mpi_comm_level1,&electronic_storage));

  /* elapsed time */

  dtime(&TEtime);
  CompTime[myid0][0] = TEtime - TStime;
  Output_CompTime();
  for (i=0; i<numprocs0; i++){
    free(CompTime[i]);
  }
  free(CompTime);
  CompTime = NULL;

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

  MPI_Barrier(mpi_comm_level1);
  if (myid0==Host_ID){
    printf("%s",output_status==EXIT_SUCCESS ? "\nThe calculation was normally finished.\n" : "\nHKS output failed.\n");
  }

#ifdef LEAK_DETECT
  leak_detect_check();
#endif

  return output_status;
}


