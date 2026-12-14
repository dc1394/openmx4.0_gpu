/**********************************************************************
  init.c:

     init.c is a subroutine to initialize several parameters at
     the starting point of calculations.

  Log of init.c:

     22/Nov/2001  Released by T.Ozaki

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include "openmx_common.h"
#include "openmx_core_poles.h"
#include "mpi.h"


static void InitV(OpenMXDynamicsState *dynamics, OpenMXThermodynamicEnergies *thermo);
void init(OpenMXCoreContext *core)
{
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

  int i,wsp,wan;
  int myid,numprocs;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  /****************************************************
         rediagonalize_flag_overlap_matrix
         rediagonalize_flag_overlap_matrix_ELPA1
  ****************************************************/

  rediagonalize_flag_overlap_matrix = 0;
  rediagonalize_flag_overlap_matrix_ELPA1 = 0;

  /****************************************************
                 Correct_Position_flag
  ****************************************************/

  Correct_Position_flag = 0;

  /****************************************************
                      force flag
  ****************************************************/

  F_Kin_flag    = 1;
  F_NL_flag     = 1;
  F_CH_flag     = 1;
  F_VNA_flag    = 1;
  F_VEF_flag    = 1;
  F_dVHart_flag = 1;
  F_Vxc_flag    = 1;
  F_U_flag      = 1;
  F_dftD_flag   = 1; /* okuno */

  /****************************************************
     Initialization of the pV term in the enthalpy
  ****************************************************/

  thermo->pressure_volume = 0.0;

  /****************************************************
                Setting of atomic weight
  ****************************************************/

  for (i=1; i<=atomnum; i++){
    wsp = WhatSpecies[i];

    if (0.0<Spe_AtomicMass[wsp]){
     Gxyz[i][20] = Spe_AtomicMass[wsp];
    }
    else{
      wan = Spe_WhatAtom[wsp];
      Gxyz[i][20] = Atom_Weight[wan];
    }
  }

  InitV(dynamics, thermo);

  /* set Beta */

  Beta = 1.0/kB/E_Temp;

  if (Solver==9 || Solver==10) {
    char message[192];
    if (!openmx_core_poles_prepare(core,Solver==10,Beta,atomnum,
                                   numprocs,myid,OpenMX_PoleEigenSolve,NULL,message,sizeof(message))) {
      fprintf(stderr,"SCF pole preparation: %s\n",message);
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }
  }
}

void InitV(OpenMXDynamicsState *dynamics, OpenMXThermodynamicEnergies *thermo)
{
  /******************************************************* 
   1 a.u.=2.4189*10^-2 fs, 1fs=41.341105 a.u. 
  ********************************************************/

  double ax,ay,az,tmp,Wscale,sum,v,sumPx,sumPy,sumPz,scale;
  int j,Gc_AN,myid,numprocs;

  const double initial_temperature=dynamics->temperature_control.count
    ? dynamics->temperature_control.points[0].value : 0.0;
  srand(1);

  Wscale = unified_atomic_mass_unit/electron_mass;

  /* MPI */
  MPI_Comm_size(mpi_comm_level1,&numprocs);
  MPI_Comm_rank(mpi_comm_level1,&myid);

  if ( ( MD_switch==2  || // NVT_VS
         MD_switch==9  || // NVT_NH
         MD_switch==11 || // NVT_VS2 
         MD_switch==14 || // NVT_VS4
         MD_switch==15 || // NVT_Langevin
         MD_switch==27 || // NPT_VS_PR
         MD_switch==28 || // NPT_VS_WV
         MD_switch==29 || // NPT_NH_PR
         MD_switch==30 )  // NPT_NH_WV
       && dynamics->initial_velocity_given==0 ){

    if (myid==Host_ID){

      sumPx = 0.0;
      sumPy = 0.0;
      sumPz = 0.0;

      for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){

        v = sqrt(3.0*kB*initial_temperature/(Gxyz[Gc_AN][20]*Wscale*eV2Hartree));

	ax = rnd(1.0);
	ay = rnd(1.0);
	az = rnd(1.0);

        tmp = 1.0/sqrt(ax*ax+ay*ay+az*az);

        ax *= tmp; 
        ay *= tmp; 
        az *= tmp; 
        
	Gxyz[Gc_AN][24] = v*ax;
	Gxyz[Gc_AN][25] = v*ay;
	Gxyz[Gc_AN][26] = v*az;

        sumPx += Gxyz[Gc_AN][24]*Gxyz[Gc_AN][20];
        sumPy += Gxyz[Gc_AN][25]*Gxyz[Gc_AN][20];
        sumPz += Gxyz[Gc_AN][26]*Gxyz[Gc_AN][20];
      }

      /* correction so that the sum of momenta can be zero.  */

      sumPx /= (double)atomnum; 
      sumPy /= (double)atomnum; 
      sumPz /= (double)atomnum; 

      for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
	Gxyz[Gc_AN][24] -= sumPx/Gxyz[Gc_AN][20];
	Gxyz[Gc_AN][25] -= sumPy/Gxyz[Gc_AN][20];
	Gxyz[Gc_AN][26] -= sumPz/Gxyz[Gc_AN][20];

	Gxyz[Gc_AN][27] = Gxyz[Gc_AN][24];
	Gxyz[Gc_AN][28] = Gxyz[Gc_AN][25];
	Gxyz[Gc_AN][29] = Gxyz[Gc_AN][26];
      }

    } /* end of if (myid==Host_ID) */

    /****************
    MPI:  Gxyz
    *****************/

    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
      MPI_Bcast(&Gxyz[Gc_AN][24], 6, MPI_DOUBLE, Host_ID, mpi_comm_level1);
    }
  }

  else if (dynamics->initial_velocity_given==0) {

    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
      Gxyz[Gc_AN][24] = 0.0;
      Gxyz[Gc_AN][25] = 0.0;
      Gxyz[Gc_AN][26] = 0.0;
      Gxyz[Gc_AN][27] = 0.0;
      Gxyz[Gc_AN][28] = 0.0;
      Gxyz[Gc_AN][29] = 0.0;
    }
  }

  /*********************************************************** 
   calculate the initial Ukc:

   1 a.u.=2.4189*10^-2 fs, 1fs=41.341105 a.u. 
  ***********************************************************/

  thermo->ionic_kinetic = 0.0;
  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
    sum = 0.0;
    for (j=1; j<=3; j++){
      if (atom_Fixed_XYZ[Gc_AN][j]==0){
	sum += Gxyz[Gc_AN][j+23]*Gxyz[Gc_AN][j+23];
      }
    }
    thermo->ionic_kinetic += 0.5*Gxyz[Gc_AN][20]*Wscale*sum;
  }

  /* calculation of temperature (K) and rescale v */
  dynamics->temperature = thermo->ionic_kinetic/(1.5*kB*(double)atomnum)*eV2Hartree;
  scale = sqrt(initial_temperature/(dynamics->temperature+1.0e-13));

  if (dynamics->initial_velocity_given==0){

    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
      Gxyz[Gc_AN][24] *= scale;
      Gxyz[Gc_AN][25] *= scale;
      Gxyz[Gc_AN][26] *= scale;
    }
  }

  /* recalculate Ukc */
  thermo->ionic_kinetic = 0.0;
  for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){
    sum = 0.0;
    for (j=1; j<=3; j++){
      if (atom_Fixed_XYZ[Gc_AN][j]==0){
	sum += Gxyz[Gc_AN][j+23]*Gxyz[Gc_AN][j+23];
      }
    }
    thermo->ionic_kinetic += 0.5*Gxyz[Gc_AN][20]*Wscale*sum;
  }

}




