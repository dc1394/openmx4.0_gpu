/**********************************************************************
  readfile.c:

     readfile.c is a subrutine to read an input file or restart file.

  Log of readfile.c:

     22/Nov/2001  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "openmx_common.h"
#include "mpi.h"
#include "tran_prototypes.h"
#include "openmx_restart_layout.h"
#include "openmx_nc_stage.h"


double readfile(char *argv[], OpenMXCoreContext *core, int *memory_fileout)
{ 
  double time0;
  double TStime,TEtime;
  dtime(&TStime);

  /* Input_std opens the file through the keyword reader. Do not open a
     second unused stream or reserve a full I/O buffer on the stack. */
  if (!Input_std(argv[1],core,memory_fileout)) return -1.0;

  if (Scf_RestartFromFile==1) {
    int rank,ranks,state[2]={0,0};
    MPI_Comm_rank(mpi_comm_level1,&rank);
    MPI_Comm_size(mpi_comm_level1,&ranks);
    if (rank==Host_ID) {
      char prefix[YOUSO10];
      int len=snprintf(prefix,sizeof(prefix),"%s%s_rst/%s",filepath,restart_filename,restart_filename);
      state[0]=(len<0 || (size_t)len>=sizeof(prefix)) ? -1 :
          openmx_restart_layout(prefix,ranks,openmx_core_coordinate_history(core).charge.count,&state[1],Use_of_Collinear_Restart);
      if (state[0]<0 || (!state[0] && Use_of_Collinear_Restart))
        fprintf(stderr,"Could not validate or repartition restart %s.\n",prefix);
    }
    MPI_Bcast(state,2,MPI_INT,Host_ID,mpi_comm_level1);
    if (state[0]<0 || (!state[0] && Use_of_Collinear_Restart)) return -1.0;
    if (state[0]) SpinP_switch_RestartFiles=state[1];
  }

  Allocate_Arrays_with_context(2,core);
  SetPara_DFT(core);

  if ( TRAN_Check_Region_Lead(atomnum, WhatSpecies, Spe_Atom_Cut1, Gxyz, tv)==0 ) {
    printf("\n\nERROR: PAOs of lead atoms can overlap only to the next nearest region.\n\n");
    return -1.0;
  }

  if ( Solver==4 ) {
    if ( TRAN_Check_Region(atomnum, WhatSpecies, Spe_Atom_Cut1, Gxyz)==0 ) {
      printf("\n\nERROR: PAOs of atoms of L|C|R can overlap only to the next nearest region.\n\n");
      return -1.0;
    }
  }

  /*****************************
    last input
    0: atomnum, 
    1: elapsed time 
  *****************************/    

  Set_Allocate_Atom2CPU(core,1,0);

  /***************************************************************
   NEGF:
   check the consistency between the current and previous inputs 
  ***************************************************************/

  TRAN_Check_Input(MPI_COMM_WORLD1, Solver);

  /* A memory handoff is permitted only by the caller that owns the
     preceding stage. No files are inspected on this path. */
  OpenMXNCInput *input=openmx_core_nc_input(core);
  input->positions=Gxyz;
  if (input->stage && input->stage->final && input->stage->plan.memory) {
    Scf_RestartFromFile=1;
    Use_of_Collinear_Restart=1;
    SpinP_switch_RestartFiles=1;
  }
  input->restart_spin=Use_of_Collinear_Restart ? SpinP_switch_RestartFiles : 0;

  dtime(&TEtime);
  time0 = TEtime - TStime;

  return time0;
}




