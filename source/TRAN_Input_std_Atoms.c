/**********************************************************************
  TRAN_Input_std_Atoms.c:

  TRAN_Input_std_Atoms.c is a subroutine to read the input data.

  Log of TRAN_Input_std_Atoms.c:

     24/July/2008  Released by H.Kino and T.Ozaki

***********************************************************************/
/* revised by Y. Xiao for Noncollinear NEGF calculations */

#include <stdio.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "Inputtools.h"
#include "openmx_io.h"
#include "openmx_common.h"
#include <mpi.h>
#include "tran_prototypes.h"
#include "tran_variables.h"

int OrbPol2int(char OrbPol[YOUSO10]);


int TRAN_Input_std_Atoms(  MPI_Comm comm1, int Solver )
{
  int idim=1;
  int myid;

  char *s_vec[20];
  int i_vec[20];

  int i,j;
  char Species[YOUSO10];
  double GO_XR,GO_YR,GO_ZR;
  double GO_XL,GO_YL,GO_ZL;
  char OrbPol[YOUSO10];
/* revised by Y. Xiao for Noncollinear NEGF calculations */
  double mx,my,mz,tmp,S_coordinate[3];
/*until here by Y. Xiao for Noncollinear NEGF calculations */

  if (Solver!=4) return 1;

  MPI_Comm_rank(comm1,&myid);

  /* center */
  input_int("Atoms.Number",&Catomnum,0);
  if (Catomnum<=0 || Catomnum==INT_MAX){

    if (myid==Host_ID){
      printf("Atoms.Number may be wrong.\n");
    }
    return 0;
  }

  if (TRAN_SCF_skip==2){

    Latomnum = 0;
    Ratomnum = 0;

    atomnum = Catomnum;
    List_YOUSO[1] = atomnum + 1;
  }
  else {

    /* left */
    input_int("LeftLeadAtoms.Number",&Latomnum,0);
    if (Latomnum<=0){

      if (myid==Host_ID){
	printf("LeftLeadAtoms.Number may be wrong.\n");
      }
      return 0;
    }

    /* right */
    input_int("RightLeadAtoms.Number",&Ratomnum,0);
    if (Ratomnum<=0){

      if (myid==Host_ID){
	printf("RightLeadAtoms.Number may be wrong.\n");
      }
      return 0;
    }

    if (Latomnum>atomnum_e[0] || Ratomnum>atomnum_e[1] ||
        Latomnum>=INT_MAX-Catomnum || Ratomnum>=INT_MAX-Catomnum-Latomnum) return 0;
    atomnum = Catomnum + Latomnum + Ratomnum;
    List_YOUSO[1] = atomnum + 1;
  }

  /* memory allocation */

  Allocate_Arrays(1);

  /* memory allocation for TRAN_* */
  TRAN_Allocate_Atoms(atomnum);

  s_vec[0]="Ang";  s_vec[1]="AU";
  i_vec[0]= 0;     i_vec[1]=1;
  input_string2int("Atoms.SpeciesAndCoordinates.Unit",
		   &coordinates_unit,2,s_vec,i_vec);

  /* The input numbers each region from one. The combined atom arrays
     are ordered left, center, right. Keep the original input order for
     the small random perturbations of zero noncollinear angles. */
  const char *blocks[3] = {"Atoms.SpeciesAndCoordinates",
                           "LeftLeadAtoms.SpeciesAndCoordinates",
                           "RightLeadAtoms.SpeciesAndCoordinates"};
  const int counts[3] = {Catomnum, Latomnum, Ratomnum};
  const int offsets[3] = {Latomnum, 0, Latomnum+Catomnum};
  const int nc = SpinP_switch==3;
  const int required = (nc ? 12 : 7) + (Hub_U_switch==1);
  char message[200];
  for (int region=0; region<(TRAN_SCF_skip==2 ? 1 : 3); ++region) {
    OpenMXAtomDefinition *atoms = calloc((size_t)counts[region], sizeof *atoms);
    if (!atoms) return 0;
    if (openmx_io_read_atom_block(input_keyword_files(), blocks[region], counts[region],
                                  nc, atoms, message, sizeof message)!=1) {
      if (myid==Host_ID) {
        if (*message) fprintf(stderr,"%s",message);
        else fprintf(stderr,"Missing or unreadable <%s block.\n",blocks[region]);
      }
      free(atoms);
      return 0;
    }
    for (i=1; i<=counts[region]; ++i) {
      const int a = offsets[region]+i;
      const OpenMXAtomDefinition *record = &atoms[i-1];
      if (record->index!=i || record->fields<required) {
        if (myid==Host_ID) fprintf(stderr,"Invalid row %d in <%s.\n",i,blocks[region]);
        free(atoms);
        return 0;
      }
      snprintf(Species,sizeof Species,"%s",record->species);
      snprintf(OrbPol,sizeof OrbPol,"%s",record->orbital_polarization);
      WhatSpecies[a] = Species2int(Species);
      if (WhatSpecies[a]<0 || (Hub_U_switch==1 && (OrbPol_flag[a]=OrbPol2int(OrbPol))<0)) {
        free(atoms);
        return 0;
      }
      TRAN_region[a] = region+1;
      TRAN_Original_Id[a] = i;
      for (j=1; j<=3; ++j) Gxyz[a][j] = record->position[j-1];
      InitN_USpin[a] = record->spin[0];
      InitN_DSpin[a] = record->spin[1];
      if (nc) {
        Angle0_Spin[a] = record->spin_angle[0];
        Angle1_Spin[a] = record->spin_angle[1];
        Angle0_Orbital[a] = record->orbital_angle[0];
        Angle1_Orbital[a] = record->orbital_angle[1];
        Constraint_SpinAngle[a] = record->constraint;
        if (fabs(Angle0_Spin[a])<1.0e-10){
          Angle0_Spin[a] = Angle0_Spin[a] + rnd(1.0e-5);
        }

        Angle0_Spin[a] = PI*Angle0_Spin[a]/180.0;
        Angle1_Spin[a] = PI*Angle1_Spin[a]/180.0;
        InitAngle0_Spin[a] = Angle0_Spin[a];
        InitAngle1_Spin[a] = Angle1_Spin[a];

        if (fabs(Angle0_Orbital[a])<1.0e-10){
          Angle0_Orbital[a] = Angle0_Orbital[a] + rnd(1.0e-5);
        }

        Angle0_Orbital[a] = PI*Angle0_Orbital[a]/180.0;
        Angle1_Orbital[a] = PI*Angle1_Orbital[a]/180.0;
        InitAngle0_Orbital[a] = Angle0_Orbital[a];
        InitAngle1_Orbital[a] = Angle1_Orbital[a];

        /* Use the majority-spin direction as the reference. */
        if ( (InitN_USpin[a]-InitN_DSpin[a]) < 0.0){

          mx = -sin(InitAngle0_Spin[a])*cos(InitAngle1_Spin[a]);
          my = -sin(InitAngle0_Spin[a])*sin(InitAngle1_Spin[a]);
          mz = -cos(InitAngle0_Spin[a]);

          xyz2spherical(mx,my,mz,0.0,0.0,0.0,S_coordinate);

          Angle0_Spin[a] = S_coordinate[1];
          Angle1_Spin[a] = S_coordinate[2];
          InitAngle0_Spin[a] = Angle0_Spin[a];
          InitAngle1_Spin[a] = Angle1_Spin[a];

          tmp = InitN_USpin[a];
          InitN_USpin[a] = InitN_DSpin[a];
          InitN_DSpin[a] = tmp;

          mx = -sin(InitAngle0_Orbital[a])*cos(InitAngle1_Orbital[a]);
          my = -sin(InitAngle0_Orbital[a])*sin(InitAngle1_Orbital[a]);
          mz = -cos(InitAngle0_Orbital[a]);

          xyz2spherical(mx,my,mz,0.0,0.0,0.0,S_coordinate);

          Angle0_Orbital[a] = S_coordinate[1];
          Angle1_Orbital[a] = S_coordinate[2];
          InitAngle0_Orbital[a] = Angle0_Orbital[a];
          InitAngle1_Orbital[a] = Angle1_Orbital[a];
        }
      }
      if (2<=level_stdout && myid==Host_ID) {
        if (region==0) printf("<Input_std>  ct_AN=%2d ",a);
        else printf("<Input_std> %c_AN=%2d T_AN=%2d ",region==1 ? 'L':'R',i,a);
        printf("WhatSpecies=%2d USpin=%7.4f DSpin=%7.4f\n",WhatSpecies[a],InitN_USpin[a],InitN_DSpin[a]);
      }
    }
    free(atoms);
  }

  if (TRAN_SCF_skip==2){
    double cell[3][3];
    scf_fixed_origin[0] = 1.0e+9;
    scf_fixed_origin[1] = 1.0e+9;
    scf_fixed_origin[2] = 1.0e+9;

    s_vec[0]="Ang"; s_vec[1]="AU";
    i_vec[0]=0;  i_vec[1]=1;
    input_string2int("Atoms.UnitVectors.Unit",&unitvector_unit,2,s_vec,i_vec);
    if (openmx_io_read_unit_vectors(input_keyword_files(), cell, message, sizeof message)!=1) {
      if (myid==Host_ID) fprintf(stderr,"%s",*message ? message : "Missing Atoms.UnitVectors for periodic NEGF.\n");
      return 0;
    }
    for (i=1; i<=3; ++i)
      for (j=1; j<=3; ++j)
        tv[i][j] = unitvector_unit==0 ? cell[i-1][j-1]/BohrR : cell[i-1][j-1];
  }
  else {

    /* unit conversion for atomic coordinates */

    if (coordinates_unit==0){
      for (i=1; i<=atomnum; i++){
	Gxyz[i][1] = Gxyz[i][1]/BohrR;
	Gxyz[i][2] = Gxyz[i][2]/BohrR;
	Gxyz[i][3] = Gxyz[i][3]/BohrR;
      }
    }

    /* compare the coordinates with those used for the band calculation of the left lead */

    for (i=1; i<=Latomnum; i++){

      if (     1.0e-12<fabs(Gxyz_e[0][i][1]-Gxyz[i][1]+Gxyz[1][1]-Gxyz_e[0][1][1])
	    || 1.0e-12<fabs(Gxyz_e[0][i][2]-Gxyz[i][2]+Gxyz[1][2]-Gxyz_e[0][1][2])
	    || 1.0e-12<fabs(Gxyz_e[0][i][3]-Gxyz[i][3]+Gxyz[1][3]-Gxyz_e[0][1][3]) ){  

	if (myid==Host_ID){
	  printf("\n\n");
	  printf("The LEFT lead cannot be superposed on the original cell even after the translation.\n");
	  printf("Check your atomic coordinates of the LEFT lead.\n\n");
	}

	return 0;
      }
    }

    /* compare the coordinates with those used for the band calculation of the right lead */

    for (i=1; i<=Ratomnum; i++){

      if (    1.0e-12<fabs((Gxyz_e[1][i][1]+(Gxyz[Catomnum+Latomnum+1][1]-Gxyz_e[1][1][1]))-Gxyz[Catomnum+Latomnum+i][1])
	      || 1.0e-12<fabs((Gxyz_e[1][i][2]+(Gxyz[Catomnum+Latomnum+1][2]-Gxyz_e[1][1][2]))-Gxyz[Catomnum+Latomnum+i][2])
	      || 1.0e-12<fabs((Gxyz_e[1][i][3]+(Gxyz[Catomnum+Latomnum+1][3]-Gxyz_e[1][1][3]))-Gxyz[Catomnum+Latomnum+i][3]) ){  

	if (myid==Host_ID){
	  printf("\n\n");
	  printf("The RIGHT lead cannot be superposed on the original cell even after the translation.\n");
	  printf("Check your atomic coordinates of the RIGHT lead.\n\n");
	}

	return 0;
      }
    }

    /****************************************************
                          Unit cell
    ****************************************************/

    for (i=1; i<=3; i++){

      Left_tv[i][1]  = tv_e[0][i][1];
      Left_tv[i][2]  = tv_e[0][i][2];
      Left_tv[i][3]  = tv_e[0][i][3];

      Right_tv[i][1] = tv_e[1][i][1];
      Right_tv[i][2] = tv_e[1][i][2];
      Right_tv[i][3] = tv_e[1][i][3];
    }

    for (i=2; i<=3; i++){
      tv[i][1]  = tv_e[0][i][1];
      tv[i][2]  = tv_e[0][i][2];
      tv[i][3]  = tv_e[0][i][3];
    }

    /*********************************************************
      set the grid origin and the unit vectors for the NEGF
      calculations so that the boundaries between leads and 
      the extended central region match with those in the 
      band calculations for the leads. 
    *********************************************************/

    GO_XL = Gxyz[1][1] - Gxyz_e[0][1][1] + Grid_Origin_e[0][1];
    GO_YL = Gxyz[1][2] - Gxyz_e[0][1][2] + Grid_Origin_e[0][2];
    GO_ZL = Gxyz[1][3] - Gxyz_e[0][1][3] + Grid_Origin_e[0][3];

    GO_XR = Gxyz[Catomnum+Latomnum+1][1] - Gxyz_e[1][1][1] + Grid_Origin_e[1][1];
    GO_YR = Gxyz[Catomnum+Latomnum+1][2] - Gxyz_e[1][1][2] + Grid_Origin_e[1][2];
    GO_ZR = Gxyz[Catomnum+Latomnum+1][3] - Gxyz_e[1][1][3] + Grid_Origin_e[1][3];

    /* large cell = left lead + central region + right lead */    

    tv[idim][1] = GO_XR + Right_tv[idim][1] - GO_XL;
    tv[idim][2] = GO_YR + Right_tv[idim][2] - GO_YL;
    tv[idim][3] = GO_ZR + Right_tv[idim][3] - GO_ZL;

    scf_fixed_origin[0] = GO_XL;
    scf_fixed_origin[1] = GO_YL;
    scf_fixed_origin[2] = GO_ZL;
  }

  if (TRAN_SCF_skip==2){
    if (coordinates_unit==0){
      for (i=1; i<=atomnum; i++){
	Gxyz[i][1] = Gxyz[i][1]/BohrR;
	Gxyz[i][2] = Gxyz[i][2]/BohrR;
	Gxyz[i][3] = Gxyz[i][3]/BohrR;
      }
    }
  }
  return 1;
}
