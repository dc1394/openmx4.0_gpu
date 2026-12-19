/**********************************************************************
  Calc_optical.c:

     Calc_optical.c is a subroutine to calculate electric conductivity
     and dielectric function, and related optical properties.

  Log of Calc_optical.c:

     3/September/2018  Released by YT Lee 
    16/December /2019  Updated  by YT Lee
    30/July     /2021  Updated  by YT Lee
      (1) Update the code of optical calculations in collinear case. [1,2]
      (2) Add a function to calculate optical properties of a material
      in the non-collinear case by [2].
      (3) Remove a redundant option of matieral's type (metal/insulator).

  References:
  [1] PRB 102 (7), 143251 (2020) for collinear case (numerical approach).
  [2] PRB 98 (11), 115115 (2018) for collinear and non-collinear cases.

***********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "openmx_common.h"
#include "openmx_optical.h"
#include "mpi.h"

void Initialize_optical(OpenMXSolverInvocation *owner, int spin_mode, const OpenMXAtomicViews *atomic,
    const OpenMXLocalBasisViews *local_basis, OpenMXOpticalCalculation *calc)
{
  char error[256];
  calc->owner = owner;
  calc->spin_mode = spin_mode;
  calc->approach = spin_mode == 3 ? 1 : CDDF_approach;
  calc->beta = Beta;
  calc->hartree_ev = eV2Hartree;
  const double range = (CDDF_max_eV-CDDF_min_eV)/calc->hartree_ev;
  calc->window = range+CDDF_AddMaxE/calc->hartree_ev;
  calc->shift = CDDF_Shift_ChemP;
  if (calc->approach != 0 && calc->approach != 1)
    OpenMX_Solver_Failure("CDDF.approach must be 0 or 1");
  if (!openmx_optical_response_init(owner,spin_mode,CDDF_freq_grid_number,
      range,CDDF_FWHM/calc->hartree_ev,
      &calc->response,error,sizeof(error))) OpenMX_Solver_Failure(error);

  if (atomnum < 1 || atomnum > INT_MAX-2) OpenMX_Solver_Failure("invalid optical atom count");
  int *offset = OpenMX_Solver_Int(owner,"opt:offset",(size_t)atomnum+2);
  offset[1] = 0;
  const int limit = (INT_MAX-2)/(spin_mode == 3 ? 2 : 1);
  for (int a=1; a<=atomnum; ++a) {
    const int count = atomic->species.contracted_orbitals[WhatSpecies[a]];
    if (count < 0 || count > limit-offset[a]) OpenMX_Solver_Failure("invalid optical basis size");
    offset[a+1] = offset[a]+count;
  }
  calc->offset = offset;
  if (!calc->approach) Calc_NabraMatrixElements(atomic,local_basis);
}

static void Free_optical_1(const int *offset)
{
  for (int a=1; a<=atomnum; ++a) {
    for (int h=0; h<=FNAN[a]; ++h) {
      const int b = natn[a][h];
      for (int k=0; k<offset[a+1]-offset[a]; ++k) {
        for (int l=0; l<offset[b+1]-offset[b]; ++l) free(MME_allorb[a][h][k][l]);
        free(MME_allorb[a][h][k]);
      }
      free(MME_allorb[a][h]);
    }
    free(MME_allorb[a]);
  }
  free(MME_allorb);
  MME_allorb = NULL;
}

static void Print_optical(const OpenMXOpticalCalculation *calc, int doesPrintCD,
                          int doesPrintDF, int doesPrintOP)
{
  const OpenMXOpticalResponse *response = &calc->response;
  const int d = 3;
  const double step = response->step;
  int i,j,k,l;
  const dcomplex *cd_tensor[2][3][3], *df_tensor[2][3][3];
  dcomplex cd_tensor_omega0[2][3][3], df_tensor_omega0[2][3][3];
  for (int s=0; s<response->channels; ++s) {
    for (i=0; i<3; ++i) {
      for (j=0; j<3; ++j) {
        const dcomplex *cd = response->values+(9*s+3*i+j)*response->stride;
        const dcomplex *df = cd+response->size/2;
        cd_tensor_omega0[s][i][j] = cd[0];
        df_tensor_omega0[s][i][j] = df[0];
        cd_tensor[s][i][j] = cd+1;
        df_tensor[s][i][j] = df+1;
      }
    }
  }
  /* doesPrintCD = does it print out conductivity? */
  /* doesPrintDF = does it print out dielectric function? */
  /* doesPrintOP = does it print out optical properties? */

  /* start to save conductivity tensor, dielectric function, and other optical properties */
  double k1,k2,k3,omega;

  char fname1[sizeof(filepath)+sizeof(filename)+sizeof(".refractive_index")];
  FILE *fp;

  /* print conductivity and dielectric function */
  if (calc->spin_mode==0){

    if (doesPrintCD==1){

      sprintf(fname1,"%s%s.cd_re",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# conductivity tensor (real part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)\n");
      fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          cd_tensor_omega0[0][0][0].r, cd_tensor_omega0[0][0][1].r, cd_tensor_omega0[0][0][2].r,
          cd_tensor_omega0[0][1][0].r, cd_tensor_omega0[0][1][1].r, cd_tensor_omega0[0][1][2].r,
          cd_tensor_omega0[0][2][0].r, cd_tensor_omega0[0][2][1].r, cd_tensor_omega0[0][2][2].r,
          (cd_tensor_omega0[0][0][0].r + cd_tensor_omega0[0][1][1].r + cd_tensor_omega0[0][2][2].r )/3.0 );
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
            cd_tensor[0][0][0][k].r, cd_tensor[0][0][1][k].r, cd_tensor[0][0][2][k].r,
            cd_tensor[0][1][0][k].r, cd_tensor[0][1][1][k].r, cd_tensor[0][1][2][k].r,
            cd_tensor[0][2][0][k].r, cd_tensor[0][2][1][k].r, cd_tensor[0][2][2][k].r,
            (cd_tensor[0][0][0][k].r + cd_tensor[0][1][1][k].r + cd_tensor[0][2][2][k].r )/3.0 );
      }
      fclose(fp);

      sprintf(fname1,"%s%s.cd_im",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# conductivity tensor (imaginery part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)\n");
      fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          cd_tensor_omega0[0][0][0].i, cd_tensor_omega0[0][0][1].i, cd_tensor_omega0[0][0][2].i,
          cd_tensor_omega0[0][1][0].i, cd_tensor_omega0[0][1][1].i, cd_tensor_omega0[0][1][2].i,
          cd_tensor_omega0[0][2][0].i, cd_tensor_omega0[0][2][1].i, cd_tensor_omega0[0][2][2].i,
          (cd_tensor_omega0[0][0][0].i + cd_tensor_omega0[0][1][1].i + cd_tensor_omega0[0][2][2].i )/3.0 );
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
            cd_tensor[0][0][0][k].i, cd_tensor[0][0][1][k].i, cd_tensor[0][0][2][k].i,
            cd_tensor[0][1][0][k].i, cd_tensor[0][1][1][k].i, cd_tensor[0][1][2][k].i,
            cd_tensor[0][2][0][k].i, cd_tensor[0][2][1][k].i, cd_tensor[0][2][2][k].i,
            (cd_tensor[0][0][0][k].i + cd_tensor[0][1][1][k].i + cd_tensor[0][2][2][k].i )/3.0 );
      }
      fclose(fp);

    }

    if (doesPrintDF==1){

      sprintf(fname1,"%s%s.df_re",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# dielectric function (real part)\n");
      fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          df_tensor_omega0[0][0][0].r+1, df_tensor_omega0[0][0][1].r, df_tensor_omega0[0][0][2].r,
          df_tensor_omega0[0][1][0].r, df_tensor_omega0[0][1][1].r+1, df_tensor_omega0[0][1][2].r,
          df_tensor_omega0[0][2][0].r, df_tensor_omega0[0][2][1].r, df_tensor_omega0[0][2][2].r+1,
          (df_tensor_omega0[0][0][0].r + df_tensor_omega0[0][1][1].r + df_tensor_omega0[0][2][2].r +3)/3.0 );
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          df_tensor[0][0][0][k].r+1, df_tensor[0][0][1][k].r, df_tensor[0][0][2][k].r,
          df_tensor[0][1][0][k].r, df_tensor[0][1][1][k].r+1, df_tensor[0][1][2][k].r,
          df_tensor[0][2][0][k].r, df_tensor[0][2][1][k].r, df_tensor[0][2][2][k].r+1,
          (df_tensor[0][0][0][k].r + df_tensor[0][1][1][k].r + df_tensor[0][2][2][k].r +3)/3.0 );
      }
      fclose(fp);

      sprintf(fname1,"%s%s.df_im",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# dielectric function (imaginery part)\n");
      fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          df_tensor_omega0[0][0][0].i, df_tensor_omega0[0][0][1].i, df_tensor_omega0[0][0][2].i,
          df_tensor_omega0[0][1][0].i, df_tensor_omega0[0][1][1].i, df_tensor_omega0[0][1][2].i,
          df_tensor_omega0[0][2][0].i, df_tensor_omega0[0][2][1].i, df_tensor_omega0[0][2][2].i,
          (df_tensor_omega0[0][0][0].i + df_tensor_omega0[0][1][1].i + df_tensor_omega0[0][2][2].i )/3.0 );
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          df_tensor[0][0][0][k].i, df_tensor[0][0][1][k].i, df_tensor[0][0][2][k].i,
          df_tensor[0][1][0][k].i, df_tensor[0][1][1][k].i, df_tensor[0][1][2][k].i,
          df_tensor[0][2][0][k].i, df_tensor[0][2][1][k].i, df_tensor[0][2][2][k].i,
          (df_tensor[0][0][0][k].i + df_tensor[0][1][1][k].i + df_tensor[0][2][2][k].i )/3.0  );
      }
      fclose(fp);

    }
  }else if (calc->spin_mode==1 || calc->spin_mode==3){

    if (doesPrintCD==1){

      sprintf(fname1,"%s%s.cd_re",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# conductivity tensor (real part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)\n");
      fprintf(fp,"# index: energy-grid=1, xx~zz=2~10, trace=11, up-xx ~ up-zz=12~20, down-xx ~ down-zz=21~29\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3");
      fprintf(fp,"        up-xx         up-xy         up-xz         up-yx         up-yy         up-yz         up-zx         up-zy         up-zz");
      fprintf(fp,"       down-xx       down-xy       down-xz       down-yx       down-yy       down-yz       down-zx       down-zy       down-zz\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          cd_tensor_omega0[0][0][0].r+cd_tensor_omega0[1][0][0].r, cd_tensor_omega0[0][0][1].r+cd_tensor_omega0[1][0][1].r, cd_tensor_omega0[0][0][2].r+cd_tensor_omega0[1][0][2].r,
          cd_tensor_omega0[0][1][0].r+cd_tensor_omega0[1][1][0].r, cd_tensor_omega0[0][1][1].r+cd_tensor_omega0[1][1][1].r, cd_tensor_omega0[0][1][2].r+cd_tensor_omega0[1][1][2].r,
          cd_tensor_omega0[0][2][0].r+cd_tensor_omega0[1][2][0].r, cd_tensor_omega0[0][2][1].r+cd_tensor_omega0[1][2][1].r, cd_tensor_omega0[0][2][2].r+cd_tensor_omega0[1][2][2].r,
          (cd_tensor_omega0[0][0][0].r + cd_tensor_omega0[0][1][1].r + cd_tensor_omega0[0][2][2].r + cd_tensor_omega0[1][0][0].r + cd_tensor_omega0[1][1][1].r + cd_tensor_omega0[1][2][2].r)/3.0,
          cd_tensor_omega0[0][0][0].r, cd_tensor_omega0[0][0][1].r, cd_tensor_omega0[0][0][2].r, /* for up-spin tensor */
          cd_tensor_omega0[0][1][0].r, cd_tensor_omega0[0][1][1].r, cd_tensor_omega0[0][1][2].r,
          cd_tensor_omega0[0][2][0].r, cd_tensor_omega0[0][2][1].r, cd_tensor_omega0[0][2][2].r,
          cd_tensor_omega0[1][0][0].r, cd_tensor_omega0[1][0][1].r, cd_tensor_omega0[1][0][2].r, /* for down-spin tensor */
          cd_tensor_omega0[1][1][0].r, cd_tensor_omega0[1][1][1].r, cd_tensor_omega0[1][1][2].r,
          cd_tensor_omega0[1][2][0].r, cd_tensor_omega0[1][2][1].r, cd_tensor_omega0[1][2][2].r);
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          cd_tensor[0][0][0][k].r+cd_tensor[1][0][0][k].r, cd_tensor[0][0][1][k].r+cd_tensor[1][0][1][k].r, cd_tensor[0][0][2][k].r+cd_tensor[1][0][2][k].r,
          cd_tensor[0][1][0][k].r+cd_tensor[1][1][0][k].r, cd_tensor[0][1][1][k].r+cd_tensor[1][1][1][k].r, cd_tensor[0][1][2][k].r+cd_tensor[1][1][2][k].r,
          cd_tensor[0][2][0][k].r+cd_tensor[1][2][0][k].r, cd_tensor[0][2][1][k].r+cd_tensor[1][2][1][k].r, cd_tensor[0][2][2][k].r+cd_tensor[1][2][2][k].r,
          (cd_tensor[0][0][0][k].r + cd_tensor[0][1][1][k].r + cd_tensor[0][2][2][k].r + cd_tensor[1][0][0][k].r + cd_tensor[1][1][1][k].r + cd_tensor[1][2][2][k].r)/3.0,
          cd_tensor[0][0][0][k].r, cd_tensor[0][0][1][k].r, cd_tensor[0][0][2][k].r, /* for up-spin tensor */
          cd_tensor[0][1][0][k].r, cd_tensor[0][1][1][k].r, cd_tensor[0][1][2][k].r,
          cd_tensor[0][2][0][k].r, cd_tensor[0][2][1][k].r, cd_tensor[0][2][2][k].r,
          cd_tensor[1][0][0][k].r, cd_tensor[1][0][1][k].r, cd_tensor[1][0][2][k].r, /* for down-spin tensor */
          cd_tensor[1][1][0][k].r, cd_tensor[1][1][1][k].r, cd_tensor[1][1][2][k].r,
          cd_tensor[1][2][0][k].r, cd_tensor[1][2][1][k].r, cd_tensor[1][2][2][k].r);
      }
      fclose(fp);

      sprintf(fname1,"%s%s.cd_im",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# conductivity tensor (imaginery part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)\n");
      fprintf(fp,"# index: energy-grid=1, xx~zz=2~10, trace=11, up-xx ~ up-zz=12~20, down-xx ~ down-zz=21~29\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3");
      fprintf(fp,"        up-xx         up-xy         up-xz         up-yx         up-yy         up-yz         up-zx         up-zy         up-zz");
      fprintf(fp,"       down-xx       down-xy       down-xz       down-yx       down-yy       down-yz       down-zx       down-zy       down-zz\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          cd_tensor_omega0[0][0][0].i+cd_tensor_omega0[1][0][0].i, cd_tensor_omega0[0][0][1].i+cd_tensor_omega0[1][0][1].i, cd_tensor_omega0[0][0][2].i+cd_tensor_omega0[1][0][2].i,
          cd_tensor_omega0[0][1][0].i+cd_tensor_omega0[1][1][0].i, cd_tensor_omega0[0][1][1].i+cd_tensor_omega0[1][1][1].i, cd_tensor_omega0[0][1][2].i+cd_tensor_omega0[1][1][2].i,
          cd_tensor_omega0[0][2][0].i+cd_tensor_omega0[1][2][0].i, cd_tensor_omega0[0][2][1].i+cd_tensor_omega0[1][2][1].i, cd_tensor_omega0[0][2][2].i+cd_tensor_omega0[1][2][2].i,
          (cd_tensor_omega0[0][0][0].i + cd_tensor_omega0[0][1][1].i + cd_tensor_omega0[0][2][2].i + cd_tensor_omega0[1][0][0].i + cd_tensor_omega0[1][1][1].i + cd_tensor_omega0[1][2][2].i)/3.0,
          cd_tensor_omega0[0][0][0].i, cd_tensor_omega0[0][0][1].i, cd_tensor_omega0[0][0][2].i, /* for up-spin tensor */
          cd_tensor_omega0[0][1][0].i, cd_tensor_omega0[0][1][1].i, cd_tensor_omega0[0][1][2].i,
          cd_tensor_omega0[0][2][0].i, cd_tensor_omega0[0][2][1].i, cd_tensor_omega0[0][2][2].i,
          cd_tensor_omega0[1][0][0].i, cd_tensor_omega0[1][0][1].i, cd_tensor_omega0[1][0][2].i, /* for down-spin tensor */
          cd_tensor_omega0[1][1][0].i, cd_tensor_omega0[1][1][1].i, cd_tensor_omega0[1][1][2].i,
          cd_tensor_omega0[1][2][0].i, cd_tensor_omega0[1][2][1].i, cd_tensor_omega0[1][2][2].i);
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          cd_tensor[0][0][0][k].i+cd_tensor[1][0][0][k].i, cd_tensor[0][0][1][k].i+cd_tensor[1][0][1][k].i, cd_tensor[0][0][2][k].i+cd_tensor[1][0][2][k].i,
          cd_tensor[0][1][0][k].i+cd_tensor[1][1][0][k].i, cd_tensor[0][1][1][k].i+cd_tensor[1][1][1][k].i, cd_tensor[0][1][2][k].i+cd_tensor[1][1][2][k].i,
          cd_tensor[0][2][0][k].i+cd_tensor[1][2][0][k].i, cd_tensor[0][2][1][k].i+cd_tensor[1][2][1][k].i, cd_tensor[0][2][2][k].i+cd_tensor[1][2][2][k].i,
          (cd_tensor[0][0][0][k].i + cd_tensor[0][1][1][k].i + cd_tensor[0][2][2][k].i + cd_tensor[1][0][0][k].i + cd_tensor[1][1][1][k].i + cd_tensor[1][2][2][k].i )/3.0,
          cd_tensor[0][0][0][k].i, cd_tensor[0][0][1][k].i, cd_tensor[0][0][2][k].i, /* for up-spin tensor */
          cd_tensor[0][1][0][k].i, cd_tensor[0][1][1][k].i, cd_tensor[0][1][2][k].i,
          cd_tensor[0][2][0][k].i, cd_tensor[0][2][1][k].i, cd_tensor[0][2][2][k].i,
          cd_tensor[1][0][0][k].i, cd_tensor[1][0][1][k].i, cd_tensor[1][0][2][k].i, /* for down-spin tensor */
          cd_tensor[1][1][0][k].i, cd_tensor[1][1][1][k].i, cd_tensor[1][1][2][k].i,
          cd_tensor[1][2][0][k].i, cd_tensor[1][2][1][k].i, cd_tensor[1][2][2][k].i);
      }
      fclose(fp);

    }

    if (doesPrintDF==1){

      sprintf(fname1,"%s%s.df_re",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# dielectric function (real part)\n");
      fprintf(fp,"# index: energy-grid=1, xx~zz=2~10, trace=11, up-xx ~ up-zz=12~20, down-xx ~ down-zz=21~29\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3");
      fprintf(fp,"        up-xx         up-xy         up-xz         up-yx         up-yy         up-yz         up-zx         up-zy         up-zz");
      fprintf(fp,"       down-xx       down-xy       down-xz       down-yx       down-yy       down-yz       down-zx       down-zy       down-zz\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          df_tensor_omega0[0][0][0].r+df_tensor_omega0[1][0][0].r+1, df_tensor_omega0[0][0][1].r+df_tensor_omega0[1][0][1].r, df_tensor_omega0[0][0][2].r+df_tensor_omega0[1][0][2].r,
          df_tensor_omega0[0][1][0].r+df_tensor_omega0[1][1][0].r, df_tensor_omega0[0][1][1].r+df_tensor_omega0[1][1][1].r+1, df_tensor_omega0[0][1][2].r+df_tensor_omega0[1][1][2].r,
          df_tensor_omega0[0][2][0].r+df_tensor_omega0[1][2][0].r, df_tensor_omega0[0][2][1].r+df_tensor_omega0[1][2][1].r, df_tensor_omega0[0][2][2].r+df_tensor_omega0[1][2][2].r+1,
          (3+df_tensor_omega0[0][0][0].r + df_tensor_omega0[0][1][1].r + df_tensor_omega0[0][2][2].r + df_tensor_omega0[1][0][0].r + df_tensor_omega0[1][1][1].r + df_tensor_omega0[1][2][2].r)/3.0,
          df_tensor_omega0[0][0][0].r+1, df_tensor_omega0[0][0][1].r, df_tensor_omega0[0][0][2].r, /* for up-spin tensor */
          df_tensor_omega0[0][1][0].r, df_tensor_omega0[0][1][1].r+1, df_tensor_omega0[0][1][2].r,
          df_tensor_omega0[0][2][0].r, df_tensor_omega0[0][2][1].r, df_tensor_omega0[0][2][2].r+1,
          df_tensor_omega0[1][0][0].r+1, df_tensor_omega0[1][0][1].r, df_tensor_omega0[1][0][2].r, /* for down-spin tensor */
          df_tensor_omega0[1][1][0].r, df_tensor_omega0[1][1][1].r+1, df_tensor_omega0[1][1][2].r,
          df_tensor_omega0[1][2][0].r, df_tensor_omega0[1][2][1].r, df_tensor_omega0[1][2][2].r+1);
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          df_tensor[0][0][0][k].r+df_tensor[1][0][0][k].r+1, df_tensor[0][0][1][k].r+df_tensor[1][0][1][k].r, df_tensor[0][0][2][k].r+df_tensor[1][0][2][k].r,
          df_tensor[0][1][0][k].r+df_tensor[1][1][0][k].r, df_tensor[0][1][1][k].r+df_tensor[1][1][1][k].r+1, df_tensor[0][1][2][k].r+df_tensor[1][1][2][k].r,
          df_tensor[0][2][0][k].r+df_tensor[1][2][0][k].r, df_tensor[0][2][1][k].r+df_tensor[1][2][1][k].r, df_tensor[0][2][2][k].r+df_tensor[1][2][2][k].r+1,
          (df_tensor[0][0][0][k].r+df_tensor[0][1][1][k].r+df_tensor[0][2][2][k].r+df_tensor[1][0][0][k].r+df_tensor[1][1][1][k].r+df_tensor[1][2][2][k].r+3)/3.0,
          df_tensor[0][0][0][k].r, df_tensor[0][0][1][k].r, df_tensor[0][0][2][k].r, /* for up-spin tensor */
          df_tensor[0][1][0][k].r, df_tensor[0][1][1][k].r, df_tensor[0][1][2][k].r,
          df_tensor[0][2][0][k].r, df_tensor[0][2][1][k].r, df_tensor[0][2][2][k].r,
          df_tensor[1][0][0][k].r, df_tensor[1][0][1][k].r, df_tensor[1][0][2][k].r, /* for down-spin tensor */
          df_tensor[1][1][0][k].r, df_tensor[1][1][1][k].r, df_tensor[1][1][2][k].r,
          df_tensor[1][2][0][k].r, df_tensor[1][2][1][k].r, df_tensor[1][2][2][k].r);
      }
      fclose(fp);

      sprintf(fname1,"%s%s.df_im",filepath,filename);
      fp = fopen(fname1,"w");
      fprintf(fp,"# dielectric function (imaginery part)\n");
      fprintf(fp,"# index: energy-grid=1, xx~zz=2~10, trace=11, up-xx ~ up-zz=12~20, down-xx ~ down-zz=21~29\n");
      fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz   (xx+yy+zz)/3");
      fprintf(fp,"        up-xx         up-xy         up-xz         up-yx         up-yy         up-yz         up-zx         up-zy         up-zz");
      fprintf(fp,"       down-xx       down-xy       down-xz       down-yx       down-yy       down-yz       down-zx       down-zy       down-zz\n");
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", 0.0,
          df_tensor_omega0[0][0][0].i+df_tensor_omega0[1][0][0].i, df_tensor_omega0[0][0][1].i+df_tensor_omega0[1][0][1].i, df_tensor_omega0[0][0][2].i+df_tensor_omega0[1][0][2].i,
          df_tensor_omega0[0][1][0].i+df_tensor_omega0[1][1][0].i, df_tensor_omega0[0][1][1].i+df_tensor_omega0[1][1][1].i, df_tensor_omega0[0][1][2].i+df_tensor_omega0[1][1][2].i,
          df_tensor_omega0[0][2][0].i+df_tensor_omega0[1][2][0].i, df_tensor_omega0[0][2][1].i+df_tensor_omega0[1][2][1].i, df_tensor_omega0[0][2][2].i+df_tensor_omega0[1][2][2].i,
          (df_tensor_omega0[0][0][0].i + df_tensor_omega0[0][1][1].i + df_tensor_omega0[0][2][2].i + df_tensor_omega0[1][0][0].i + df_tensor_omega0[1][1][1].i + df_tensor_omega0[1][2][2].i)/3.0,
          df_tensor_omega0[0][0][0].i, df_tensor_omega0[0][0][1].i, df_tensor_omega0[0][0][2].i, /* for up-spin tensor */
          df_tensor_omega0[0][1][0].i, df_tensor_omega0[0][1][1].i, df_tensor_omega0[0][1][2].i,
          df_tensor_omega0[0][2][0].i, df_tensor_omega0[0][2][1].i, df_tensor_omega0[0][2][2].i,
          df_tensor_omega0[1][0][0].i, df_tensor_omega0[1][0][1].i, df_tensor_omega0[1][0][2].i, /* for down-spin tensor */
          df_tensor_omega0[1][1][0].i, df_tensor_omega0[1][1][1].i, df_tensor_omega0[1][1][2].i,
          df_tensor_omega0[1][2][0].i, df_tensor_omega0[1][2][1].i, df_tensor_omega0[1][2][2].i);
      for (k=0;k<response->points;k++){
        omega=(k+1)*step*calc->hartree_ev;
        fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n", omega,
          df_tensor[0][0][0][k].i+df_tensor[1][0][0][k].i, df_tensor[0][0][1][k].i+df_tensor[1][0][1][k].i, df_tensor[0][0][2][k].i+df_tensor[1][0][2][k].i,
          df_tensor[0][1][0][k].i+df_tensor[1][1][0][k].i, df_tensor[0][1][1][k].i+df_tensor[1][1][1][k].i, df_tensor[0][1][2][k].i+df_tensor[1][1][2][k].i,
          df_tensor[0][2][0][k].i+df_tensor[1][2][0][k].i, df_tensor[0][2][1][k].i+df_tensor[1][2][1][k].i, df_tensor[0][2][2][k].i+df_tensor[1][2][2][k].i,
          (df_tensor[0][0][0][k].i+df_tensor[0][1][1][k].i+df_tensor[0][2][2][k].i+df_tensor[1][0][0][k].i+df_tensor[1][1][1][k].i+df_tensor[1][2][2][k].i)/3.0,
          df_tensor[0][0][0][k].i, df_tensor[0][0][1][k].i, df_tensor[0][0][2][k].i, /* for up-spin tensor */
          df_tensor[0][1][0][k].i, df_tensor[0][1][1][k].i, df_tensor[0][1][2][k].i,
          df_tensor[0][2][0][k].i, df_tensor[0][2][1][k].i, df_tensor[0][2][2][k].i,
          df_tensor[1][0][0][k].i, df_tensor[1][0][1][k].i, df_tensor[1][0][2][k].i, /* for down-spin tensor */
          df_tensor[1][1][0][k].i, df_tensor[1][1][1][k].i, df_tensor[1][1][2][k].i,
          df_tensor[1][2][0][k].i, df_tensor[1][2][1][k].i, df_tensor[1][2][2][k].i);
      }
      fclose(fp);

    }

  }


  if (doesPrintOP==1){

    /* start to write refractive index, extinction_coefficient, absorption coefficient, reflection coefficient , and transmission coefficient. */
    sprintf(fname1,"%s%s.refractive_index",filepath,filename); /* rft = refractive */
    fp = fopen(fname1,"w");
    fprintf(fp,"# refractive index\n");
    fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
    fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz\n");

    double refractive_index[9],extinction_coefficient[9],absorption_coefficient[9],reflection_coefficient[9],transmission_coefficient[9];
    /* at omega = 0 */
    for (i=0;i<d;i++){
      for (j=0;j<d;j++){
        l=i*d+j;
        if (calc->spin_mode==0){
          k2 = df_tensor_omega0[0][i][j].r;
          if (i==j) k2+=1;
          k1 = sqrt ( k2*k2 + df_tensor_omega0[0][i][j].i*df_tensor_omega0[0][i][j].i ) ;
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
        }else if (calc->spin_mode==1 || calc->spin_mode==3){
          k2 = df_tensor_omega0[0][i][j].r+df_tensor_omega0[1][i][j].r;
          k3 = df_tensor_omega0[0][i][j].i+df_tensor_omega0[1][i][j].i;
          if (i==j) k2+=1;
          k1 = sqrt ( k2*k2 + k3*k3 ) ;
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
        }
      }
    }
    fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",0.0,refractive_index[0],refractive_index[1],refractive_index[2],refractive_index[3],refractive_index[4],refractive_index[5],refractive_index[6],refractive_index[7],refractive_index[8]);
    for (k=0;k<response->points;k++){
      omega=(k+1)*step*calc->hartree_ev;
      for (i=0;i<d;i++){
        for (j=0;j<d;j++){ 
          l=i*d+j;
          if (calc->spin_mode==0){
            k2 = df_tensor[0][i][j][k].r;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + df_tensor[0][i][j][k].i*df_tensor[0][i][j][k].i ) ;
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          }else if (calc->spin_mode==1 || calc->spin_mode==3){
            k2 = df_tensor[0][i][j][k].r+df_tensor[1][i][j][k].r;
            k3 = df_tensor[0][i][j][k].i+df_tensor[1][i][j][k].i;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + k3*k3 ) ;
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          }
        }
      }
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",omega,refractive_index[0],refractive_index[1],refractive_index[2],refractive_index[3],refractive_index[4],refractive_index[5],refractive_index[6],refractive_index[7],refractive_index[8]);
    }
    fclose(fp);

    sprintf(fname1,"%s%s.extinction",filepath,filename);
    fp = fopen(fname1,"w");
    fprintf(fp,"# extinction coefficient\n");
    fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
    fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz\n");
    /* at omega = 0 */
    for (i=0;i<d;i++){
      for (j=0;j<d;j++){ 
        l=i*d+j;
        if (calc->spin_mode==0){
          k2 = df_tensor_omega0[0][i][j].r;
          if (i==j) k2+=1;
          k1 = sqrt ( k2*k2 + df_tensor_omega0[0][i][j].i*df_tensor_omega0[0][i][j].i ) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }else if (calc->spin_mode==1 || calc->spin_mode==3){
          k2 = df_tensor_omega0[0][i][j].r + df_tensor_omega0[1][i][j].r;
          k3 = df_tensor_omega0[0][i][j].i + df_tensor_omega0[1][i][j].i;
          if (i==j) k2+=1;
          k1 = sqrt ( k2*k2 + k3*k3 ) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }
      }
    }
    fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",0.0,extinction_coefficient[0],extinction_coefficient[1],extinction_coefficient[2],extinction_coefficient[3],extinction_coefficient[4],extinction_coefficient[5],extinction_coefficient[6],extinction_coefficient[7],extinction_coefficient[8]);
    for (k=0;k<response->points;k++){
      omega=(k+1)*step*calc->hartree_ev;
      for (i=0;i<d;i++){
        for (j=0;j<d;j++){ 
          l=i*d+j;
          if (calc->spin_mode==0){
            k2 = df_tensor[0][i][j][k].r;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + df_tensor[0][i][j][k].i*df_tensor[0][i][j][k].i ) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }else if (calc->spin_mode==1 || calc->spin_mode==3){
            k2 = df_tensor[0][i][j][k].r + df_tensor[1][i][j][k].r;
            k3 = df_tensor[0][i][j][k].i + df_tensor[1][i][j][k].i;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + k3*k3 ) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }
        }
      }
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",omega,extinction_coefficient[0],extinction_coefficient[1],extinction_coefficient[2],extinction_coefficient[3],extinction_coefficient[4],extinction_coefficient[5],extinction_coefficient[6],extinction_coefficient[7],extinction_coefficient[8]);
    }
    fclose(fp);

    sprintf(fname1,"%s%s.absorption",filepath,filename);
    fp = fopen(fname1,"w");
    fprintf(fp,"# absorption coefficient (unit = 10^6 1/m)\n");
    fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
    fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz\n");
    double hbar_ineV = pow(10,9)/0.65821195144 ; /* absorption coefficient (10^6 1/m) */
    double speed_of_light = 299792458 ;
    /* at omega = 0 */
    fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
    for (k=0;k<response->points;k++){
      omega=(k+1)*step*calc->hartree_ev;
      for (i=0;i<d;i++){
        for (j=0;j<d;j++){ 
          l=i*d+j;
          if (calc->spin_mode==0){
            k2 = df_tensor[0][i][j][k].r;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + df_tensor[0][i][j][k].i*df_tensor[0][i][j][k].i ) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }else if (calc->spin_mode==1 || calc->spin_mode==3){
            k2 = df_tensor[0][i][j][k].r+df_tensor[1][i][j][k].r;
            k3 = df_tensor[0][i][j][k].i+df_tensor[1][i][j][k].i;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + k3*k3 ) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }
          absorption_coefficient[l] = 2 * omega * extinction_coefficient[l] * hbar_ineV / speed_of_light ; 
        }
      }
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",omega,absorption_coefficient[0],absorption_coefficient[1],absorption_coefficient[2],absorption_coefficient[3],absorption_coefficient[4],absorption_coefficient[5],absorption_coefficient[6],absorption_coefficient[7],absorption_coefficient[8]);
    }
    fclose(fp);

    sprintf(fname1,"%s%s.reflection",filepath,filename);
    fp = fopen(fname1,"w");
    fprintf(fp,"# reflection coefficient (%%)\n");
    fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
    fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz\n");
    /* at omega = 0 */
    for (i=0;i<d;i++){
      for (j=0;j<d;j++){ 
        l=i*d+j;
        if (calc->spin_mode==0){
          k2 = df_tensor_omega0[0][i][j].r;
          if (i==j) k2+=1;
          k1 = sqrt ( k2*k2 + df_tensor_omega0[0][i][j].i*df_tensor_omega0[0][i][j].i ) ;
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }else if (calc->spin_mode==1 || calc->spin_mode==3){
          k2 = df_tensor_omega0[0][i][j].r+df_tensor_omega0[1][i][j].r;
          if (i==j) k2+=1;
          k3 = df_tensor_omega0[0][i][j].i+df_tensor_omega0[1][i][j].i;
          k1 = sqrt ( k2*k2 + k3*k3 ) ; //// check
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }
        k1 = (refractive_index[l]-1)*(refractive_index[l]-1);
        k2 = (refractive_index[l]+1)*(refractive_index[l]+1);
        k3 = extinction_coefficient[l]*extinction_coefficient[l];
        reflection_coefficient[l] = 100 * ( k1 + k3 ) / ( k2 + k3 ) ; 
      }
    }
    fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",0.0,reflection_coefficient[0],reflection_coefficient[1],reflection_coefficient[2],reflection_coefficient[3],reflection_coefficient[4],reflection_coefficient[5],reflection_coefficient[6],reflection_coefficient[7],reflection_coefficient[8]);
    for (k=0;k<response->points;k++){
      omega=(k+1)*step*calc->hartree_ev;
      for (i=0;i<d;i++){
        for (j=0;j<d;j++){ 
          l=i*d+j;
          if (calc->spin_mode==0){
            k2 = df_tensor[0][i][j][k].r;
            if (i==j) k2+=1;
            k1 = sqrt ( k2*k2 + df_tensor[0][i][j][k].i*df_tensor[0][i][j][k].i ) ;
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }else if (calc->spin_mode==1 || calc->spin_mode==3){
            k2 = df_tensor[0][i][j][k].r+df_tensor[1][i][j][k].r;
            if (i==j) k2+=1;
            k3 = df_tensor[0][i][j][k].i+df_tensor[1][i][j][k].i;
            k1 = sqrt ( k2*k2 + k3*k3 ) ; //// check
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }
          k1 = (refractive_index[l]-1)*(refractive_index[l]-1);
          k2 = (refractive_index[l]+1)*(refractive_index[l]+1);
          k3 = extinction_coefficient[l]*extinction_coefficient[l];
          reflection_coefficient[l] = 100 * ( k1 + k3 ) / ( k2 + k3 ) ; 
        }
      }
      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",omega,reflection_coefficient[0],reflection_coefficient[1],reflection_coefficient[2],reflection_coefficient[3],reflection_coefficient[4],reflection_coefficient[5],reflection_coefficient[6],reflection_coefficient[7],reflection_coefficient[8]);
    }
    fclose(fp);

    sprintf(fname1,"%s%s.transmission",filepath,filename);
    fp = fopen(fname1,"w");
    fprintf(fp,"# transmission coefficient (%%)\n");
    fprintf(fp,"# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10, trace=11\n");
    fprintf(fp,"#energy-grid(eV)     xx            xy            xz            yx            yy            yz            zx            zy            zz\n");
    /* at omega = 0 */
    for (i=0;i<d;i++){
      for (j=0;j<d;j++){ 
        l=i*d+j;
        if (calc->spin_mode==0){
          k2 = df_tensor_omega0[0][i][j].r;
          if (i==j) k2++;
          k1 = sqrt ( k2*k2 + df_tensor_omega0[0][i][j].i*df_tensor_omega0[0][i][j].i ) ;
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }else if (calc->spin_mode==1 || calc->spin_mode==3){
          k2 = df_tensor_omega0[0][i][j].r+df_tensor_omega0[1][i][j].r;
          k3 = df_tensor_omega0[0][i][j].i+df_tensor_omega0[1][i][j].i;
          if (i==j) k2++;
          k1 = sqrt ( k2*k2 + k3*k3 ) ;
          refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
          extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
        }
        k1 = (refractive_index[l]-1)*(refractive_index[l]-1);
        k2 = (refractive_index[l]+1)*(refractive_index[l]+1);
        k3 = extinction_coefficient[l]*extinction_coefficient[l];
        transmission_coefficient[l] = 100.0 - 100 * ( k1 + k3 ) / ( k2 + k3 ) ; 
      }
    }
    fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",0.0,transmission_coefficient[0],transmission_coefficient[1],transmission_coefficient[2],transmission_coefficient[3],transmission_coefficient[4],transmission_coefficient[5],transmission_coefficient[6],transmission_coefficient[7],transmission_coefficient[8]);
    for (k=0;k<response->points;k++){
      omega=(k+1)*step*calc->hartree_ev;
      for (i=0;i<d;i++){
        for (j=0;j<d;j++){ 
          l=i*d+j;
          if (calc->spin_mode==0){
            k2 = df_tensor[0][i][j][k].r;
            if (i==j) k2++;
            k1 = sqrt ( k2*k2 + df_tensor[0][i][j][k].i*df_tensor[0][i][j][k].i ) ;
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }else if (calc->spin_mode==1 || calc->spin_mode==3){
            k2 = df_tensor[0][i][j][k].r+df_tensor[1][i][j][k].r;
            k3 = df_tensor[0][i][j][k].i+df_tensor[1][i][j][k].i;
            if (i==j) k2++;
            k1 = sqrt ( k2*k2 + k3*k3 ) ;
            refractive_index[l] = sqrt( ( k1 + k2 ) * 0.5) ;
            extinction_coefficient[l] = sqrt( ( k1 - k2 ) * 0.5) ;
          }
          k1 = (refractive_index[l]-1)*(refractive_index[l]-1);
          k2 = (refractive_index[l]+1)*(refractive_index[l]+1);
          k3 = extinction_coefficient[l]*extinction_coefficient[l];
          transmission_coefficient[l] = 100.0 - 100 * ( k1 + k3 ) / ( k2 + k3 ) ; 
        }
      }

      fprintf(fp," %8.5lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf  %12.7lf\n",omega,transmission_coefficient[0],transmission_coefficient[1],transmission_coefficient[2],transmission_coefficient[3],transmission_coefficient[4],transmission_coefficient[5],transmission_coefficient[6],transmission_coefficient[7],transmission_coefficient[8]);
    }
    fclose(fp);
  }
}

void Calc_band_optical_col_1(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs, double kx,double ky,double kz,int spin_index,int n,
                              double* EIGEN, dcomplex** coeff, double* fd_dist,double ChemP)
{
  double kRn, dEuv;
  int Gc_AN,h_AN,Gh_AN,Rn,l1,l2,l3,k,o,state_m,state_n,tno0,tno1;
  const int *offset = calc->offset;
  if (n != offset[atomnum+1]) OpenMX_Solver_Failure("inconsistent collinear optical basis");

  int numm=3;
  if (calc->approach==1) numm=9;

  for (uint64_t ul=pairs.first; ul<pairs.end; ++ul){

    state_m = (int)(ul/pairs.states); /* occupied state */
    state_n = (int)(ul%pairs.states); /* unoccupied state */

    double dfd_x_kw = fd_dist[state_n] - fd_dist[state_m];
    if (dfd_x_kw==0.0) continue; /* check */

    int m1=state_m+1,n1=state_n+1;

    /* initialize */
    double MME[6]={0.0,0.0,0.0,0.0,0.0,0.0}; /* for saving momentum matrix elements, i.e. (x_re,y_re,z_re,x_im,y_im,z_im) */
    double tMME[18]={0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0};

    for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){ /* the third loop  - index of the first atoms within primitive cell */
      tno0  = (offset[Gc_AN+1]-offset[Gc_AN]);
      int o1=offset[Gc_AN]+1;

      for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){ /* the fourth loop - index of the second atoms within primtive cell */
        Gh_AN = natn[Gc_AN][h_AN];
        tno1  = (offset[Gh_AN+1]-offset[Gh_AN]);
        int o2=offset[Gh_AN]+1;

        Rn=ncn[Gc_AN][h_AN]; l1 = atv_ijk[Rn][1]; l2 = atv_ijk[Rn][2]; l3 = atv_ijk[Rn][3];

        kRn = ( kx*(double)l1 + ky*(double)l2 + kz*(double)l3 )*PIx2;

        /* phase factor */
        //phase_factor = Complex( cos(PIx2*kRn) , sin(PIx2*kRn) );
        /* phase factor * i = ( cos(a) + i sin(a) ) * i = -sin(a) + i cos(a) */
        dcomplex phase_factor = Complex( -sin(kRn) , cos(kRn) );

        dcomplex phase_factorR[3];
        if (calc->approach==1){
          phase_factorR[0] = RCmul( l1*tv[1][1] + l2*tv[2][1] + l3*tv[3][1] , phase_factor );
          phase_factorR[1] = RCmul( l1*tv[1][2] + l2*tv[2][2] + l3*tv[3][2] , phase_factor );
          phase_factorR[2] = RCmul( l1*tv[1][3] + l2*tv[2][3] + l3*tv[3][3] , phase_factor );
        }

        dcomplex MME_x_cui_x_cuj_x_pf[numm];
        for (k=0; k<numm; k++) MME_x_cui_x_cuj_x_pf[k]=Complex(0.0,0.0);

        for (k=0; k< tno0 ; k++){ /* the fifth loop  - orbital index k within atom i */

          dcomplex MME_x_cuj_x_pf[numm];
          for (o=0; o<numm; o++) MME_x_cuj_x_pf[o]=Complex(0.0,0.0); 

          dcomplex cuj_x_pf = Complex(0.0,0.0),cuj_x_pfR[3];
          if (calc->approach==1){
            cuj_x_pfR[0] = Complex(0.0,0.0);
            cuj_x_pfR[1] = Complex(0.0,0.0);
            cuj_x_pfR[2] = Complex(0.0,0.0);
          }

          for (o=0; o< tno1 ; o++){ /* the fixth loop  - orbital index o within atom j */
            /* step (1) */
            dcomplex coefficient = coeff[o2+o][n1] ;
            cuj_x_pf = Cmul( coefficient, phase_factor ) ; /* LCAO[ atomic orbitals ][ states ] */
            if (calc->approach==1){
              cuj_x_pfR[0] = Cmul( coefficient , phase_factorR[0] ) ;
              cuj_x_pfR[1] = Cmul( coefficient , phase_factorR[1] ) ;
              cuj_x_pfR[2] = Cmul( coefficient , phase_factorR[2] ) ;
            }

            /* step (2) */
            if (calc->approach==0){
              MME_x_cuj_x_pf[0] = Cadd( MME_x_cuj_x_pf[0], RCmul( MME_allorb[Gc_AN][h_AN][k][o][0], cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[1] = Cadd( MME_x_cuj_x_pf[1], RCmul( MME_allorb[Gc_AN][h_AN][k][o][1], cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[2] = Cadd( MME_x_cuj_x_pf[2], RCmul( MME_allorb[Gc_AN][h_AN][k][o][2], cuj_x_pf ) ) ;
            }else if (calc->approach==1){
              double H_matrix_element =   H_all[spin_index][Gc_AN][h_AN][k][o];
              double S_matrix_element = OLP_all[Gc_AN][h_AN][k][o];
              MME_x_cuj_x_pf[0] = Cadd( MME_x_cuj_x_pf[0], RCmul( H_matrix_element, cuj_x_pfR[0]) ) ;
              MME_x_cuj_x_pf[1] = Cadd( MME_x_cuj_x_pf[1], RCmul( H_matrix_element, cuj_x_pfR[1]) ) ;
              MME_x_cuj_x_pf[2] = Cadd( MME_x_cuj_x_pf[2], RCmul( H_matrix_element, cuj_x_pfR[2]) ) ;
              MME_x_cuj_x_pf[3] = Cadd( MME_x_cuj_x_pf[3], RCmul( S_matrix_element, cuj_x_pfR[0]) ) ;
              MME_x_cuj_x_pf[4] = Cadd( MME_x_cuj_x_pf[4], RCmul( S_matrix_element, cuj_x_pfR[1]) ) ;
              MME_x_cuj_x_pf[5] = Cadd( MME_x_cuj_x_pf[5], RCmul( S_matrix_element, cuj_x_pfR[2]) ) ;
              MME_x_cuj_x_pf[6] = Cadd( MME_x_cuj_x_pf[6], RCmul( OLPpox_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][1]*S_matrix_element, cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[7] = Cadd( MME_x_cuj_x_pf[7], RCmul( OLPpoy_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][2]*S_matrix_element, cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[8] = Cadd( MME_x_cuj_x_pf[8], RCmul( OLPpoz_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][3]*S_matrix_element, cuj_x_pf ) ) ;
            }
          } /* 8th loop for orbital index o of atom j */

          /* step (3) */
          dcomplex conjg_lcao_coef = Conjg( coeff[o1+k][m1] ); /* LCAO[ atomic orbitals ][ states ] */

          if (calc->approach==0){
            MME_x_cui_x_cuj_x_pf[0] = Cadd( MME_x_cui_x_cuj_x_pf[0], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[0] ) );
            MME_x_cui_x_cuj_x_pf[1] = Cadd( MME_x_cui_x_cuj_x_pf[1], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[1] ) );
            MME_x_cui_x_cuj_x_pf[2] = Cadd( MME_x_cui_x_cuj_x_pf[2], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[2] ) );
          }else if (calc->approach==1){
            MME_x_cui_x_cuj_x_pf[0] = Cadd( MME_x_cui_x_cuj_x_pf[0], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[0] ) );
            MME_x_cui_x_cuj_x_pf[1] = Cadd( MME_x_cui_x_cuj_x_pf[1], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[1] ) );
            MME_x_cui_x_cuj_x_pf[2] = Cadd( MME_x_cui_x_cuj_x_pf[2], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[2] ) );
            MME_x_cui_x_cuj_x_pf[3] = Cadd( MME_x_cui_x_cuj_x_pf[3], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[3] ) );
            MME_x_cui_x_cuj_x_pf[4] = Cadd( MME_x_cui_x_cuj_x_pf[4], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[4] ) );
            MME_x_cui_x_cuj_x_pf[5] = Cadd( MME_x_cui_x_cuj_x_pf[5], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[5] ) );
            MME_x_cui_x_cuj_x_pf[6] = Cadd( MME_x_cui_x_cuj_x_pf[6], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[6] ) );
            MME_x_cui_x_cuj_x_pf[7] = Cadd( MME_x_cui_x_cuj_x_pf[7], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[7] ) );
            MME_x_cui_x_cuj_x_pf[8] = Cadd( MME_x_cui_x_cuj_x_pf[8], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[8] ) );
          }
        } /* 7th loop for orbital index k of atom i */

        /* step (4) : momentum matrix elements - MME[ state_m ][ state_n ][ i ] */
        if (calc->approach==0){
          MME[0] += MME_x_cui_x_cuj_x_pf[0].i ;
          MME[1] += MME_x_cui_x_cuj_x_pf[1].i ;
          MME[2] += MME_x_cui_x_cuj_x_pf[2].i ;
          MME[3] -= MME_x_cui_x_cuj_x_pf[0].r ;
          MME[4] -= MME_x_cui_x_cuj_x_pf[1].r ;
          MME[5] -= MME_x_cui_x_cuj_x_pf[2].r ; 
        }else if (calc->approach==1){
          tMME[ 0] += MME_x_cui_x_cuj_x_pf[0].r ; // Hx.r
          tMME[ 1] += MME_x_cui_x_cuj_x_pf[1].r ; // Hy.r
          tMME[ 2] += MME_x_cui_x_cuj_x_pf[2].r ; // Hz.r
          tMME[ 3] += MME_x_cui_x_cuj_x_pf[3].r ; // Sx.r
          tMME[ 4] += MME_x_cui_x_cuj_x_pf[4].r ; // Sy.r
          tMME[ 5] += MME_x_cui_x_cuj_x_pf[5].r ; // Sz.r
          tMME[ 6] += MME_x_cui_x_cuj_x_pf[6].r ; // x.r
          tMME[ 7] += MME_x_cui_x_cuj_x_pf[7].r ; // y.r
          tMME[ 8] += MME_x_cui_x_cuj_x_pf[8].r ; // z.r
          tMME[ 9] += MME_x_cui_x_cuj_x_pf[0].i ; // Hx.i
          tMME[10] += MME_x_cui_x_cuj_x_pf[1].i ; // Hy.i
          tMME[11] += MME_x_cui_x_cuj_x_pf[2].i ; // Hz.i
          tMME[12] += MME_x_cui_x_cuj_x_pf[3].i ; // Sx.i
          tMME[13] += MME_x_cui_x_cuj_x_pf[4].i ; // Sy.i
          tMME[14] += MME_x_cui_x_cuj_x_pf[5].i ; // Sz.i
          tMME[15] += MME_x_cui_x_cuj_x_pf[6].i ; // x.i
          tMME[16] += MME_x_cui_x_cuj_x_pf[7].i ; // y.i
          tMME[17] += MME_x_cui_x_cuj_x_pf[8].i ; // z.i
        }
      } /* 6th loop for atomic index j */
    } /* 5th loop for atomic index i */
    /* ### end of MME from state m to state n ### */

    dEuv  = EIGEN[m1] - EIGEN[n1] ;

    if (calc->approach==1){
      MME[0]=tMME[ 0]-(EIGEN[m1]*tMME[ 3])+(dEuv*tMME[ 6]); // momentum x.r
      MME[1]=tMME[ 1]-(EIGEN[m1]*tMME[ 4])+(dEuv*tMME[ 7]); // momentum y.r
      MME[2]=tMME[ 2]-(EIGEN[m1]*tMME[ 5])+(dEuv*tMME[ 8]); // momentum z.r
      MME[3]=tMME[ 9]-(EIGEN[m1]*tMME[12])+(dEuv*tMME[15]); // momentum x.i
      MME[4]=tMME[10]-(EIGEN[m1]*tMME[13])+(dEuv*tMME[16]); // momentum y.i
      MME[5]=tMME[11]-(EIGEN[m1]*tMME[14])+(dEuv*tMME[17]); // momentum z.i
    }

    if (!openmx_optical_add(&calc->response,spin_index,MME,dEuv,dfd_x_kw,
                            EIGEN[m1]-ChemP,calc->beta,state_m==state_n))
      OpenMX_Solver_Failure("invalid collinear optical contribution");
  } /* ul: state_m and state_n */

}

void Calc_band_optical_noncol_1(const OpenMXOpticalCalculation *calc, OpenMXOpticalPairs pairs, double kx,double ky,double kz,int n,double* EIGEN, dcomplex** LCAO, double* fd_dist,double ChemP){
  double kRn, dEuv;
  int Gc_AN,h_AN,Gh_AN,Rn,l1,l2,l3,k,o,sp,state_m,state_n;
  const int *offset = calc->offset;
  if (n != 2*offset[atomnum+1]) OpenMX_Solver_Failure("inconsistent spinor optical basis");

  dcomplex MME_x_cuj_x_pf[9],MME_x_cui_x_cuj_x_pf[9],cuj_x_pf,cuj_x_pfR[3],conjg_lcao_coef,phase_factor,phase_factorR[3];

  /* The exported non-collinear spectrum uses the up-up and down-down
     blocks. The two off-diagonal blocks never enter an output channel. */
  for (sp=0; sp<calc->response.channels; ++sp) {
    const int first = sp*offset[atomnum+1];
    for (uint64_t ul=pairs.first; ul<pairs.end; ++ul){ /* occupied state u */
      state_m = (int)(ul/pairs.states); /* occupied state */
      state_n = (int)(ul%pairs.states); /* unoccupied state */

      double dfd_x_kw = fd_dist[state_n] - fd_dist[state_m];

      int m1=state_m+1;

      /* initialize */
      double MME[6]={0.0,0.0,0.0,0.0,0.0,0.0}; // for saving momentum matrix elements, i.e. (x_re,y_re,z_re,x_im,y_im,z_im) */
      double tMME[18]={0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0};

      for (Gc_AN=1; Gc_AN<=atomnum; Gc_AN++){ // the third loop  - index of the first atoms within primitive cell */
        int o1=first+offset[Gc_AN];

        for (h_AN=0; h_AN<=FNAN[Gc_AN]; h_AN++){ /* the fourth loop - index of the second atoms within primtive cell */
          Gh_AN = natn[Gc_AN][h_AN];
          int o2=first+offset[Gh_AN];

          Rn=ncn[Gc_AN][h_AN]; l1 = atv_ijk[Rn][1]; l2 = atv_ijk[Rn][2]; l3 = atv_ijk[Rn][3];
          kRn = kx*(double)l1 + ky*(double)l2 + kz*(double)l3;

          /* phase factor */
          /* double si = sin(PIx2*kRn),co = cos(PIx2*kRn); */ /* for cluster si = 0 , phase_factor = Complex (1,0) */
          phase_factor = Complex( cos(PIx2*kRn) , sin(PIx2*kRn) );
          phase_factorR[0] = RCmul( l1*tv[1][1] + l2*tv[2][1] + l3*tv[3][1] , phase_factor );
          phase_factorR[1] = RCmul( l1*tv[1][2] + l2*tv[2][2] + l3*tv[3][2] , phase_factor );
          phase_factorR[2] = RCmul( l1*tv[1][3] + l2*tv[2][3] + l3*tv[3][3] , phase_factor );

          for (k=0; k<9; k++) MME_x_cui_x_cuj_x_pf[k] = Complex(0.0,0.0);

          for (k=0; k< (offset[Gc_AN+1]-offset[Gc_AN]) ; k++){ /* the fifth loop  - orbital index k within atom i */

            for (o=0; o<9; o++) MME_x_cuj_x_pf[o] = Complex(0.0,0.0);

            cuj_x_pf = Complex(0.0,0.0);
            for (o=0; o<3; o++) cuj_x_pfR[o] = Complex(0.0,0.0);

            /* step (3) */
            conjg_lcao_coef = Conjg( LCAO[state_m][o1+k] ); /* LCAO[ states ][ atomic orbitals ] */

            for (o=0; o< (offset[Gh_AN+1]-offset[Gh_AN]) ; o++){ /* the fixth loop  - orbital index o within atom j */
              /* step (1) */
              dcomplex coeff=LCAO[state_n][o2+o];
              cuj_x_pf = Cmul( coeff, phase_factor ) ; /* LCAO[ states ][ atomic orbitals ] */
              cuj_x_pfR[0] = Cmul( coeff, phase_factorR[0] ) ;
              cuj_x_pfR[1] = Cmul( coeff, phase_factorR[1] ) ;
              cuj_x_pfR[2] = Cmul( coeff, phase_factorR[2] ) ;

              /* step (2) */
              /* for n cpus after broadcasting H/S/position matrix elements */
              const dcomplex H_matrix_element = Complex(H_all[sp][Gc_AN][h_AN][k][o],
                                                         iH_all[sp][Gc_AN][h_AN][k][o]);
              double S_matrix_element = OLP_all[Gc_AN][h_AN][k][o];
              MME_x_cuj_x_pf[0] = Cadd( MME_x_cuj_x_pf[0],  Cmul( H_matrix_element, cuj_x_pfR[0]) ) ;
              MME_x_cuj_x_pf[1] = Cadd( MME_x_cuj_x_pf[1],  Cmul( H_matrix_element, cuj_x_pfR[1]) ) ;
              MME_x_cuj_x_pf[2] = Cadd( MME_x_cuj_x_pf[2],  Cmul( H_matrix_element, cuj_x_pfR[2]) ) ;
              MME_x_cuj_x_pf[3] = Cadd( MME_x_cuj_x_pf[3], RCmul( S_matrix_element, cuj_x_pfR[0]) ) ;
              MME_x_cuj_x_pf[4] = Cadd( MME_x_cuj_x_pf[4], RCmul( S_matrix_element, cuj_x_pfR[1]) ) ;
              MME_x_cuj_x_pf[5] = Cadd( MME_x_cuj_x_pf[5], RCmul( S_matrix_element, cuj_x_pfR[2]) ) ;
              MME_x_cuj_x_pf[6] = Cadd( MME_x_cuj_x_pf[6], RCmul( OLPpox_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][1]*S_matrix_element, cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[7] = Cadd( MME_x_cuj_x_pf[7], RCmul( OLPpoy_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][2]*S_matrix_element, cuj_x_pf ) ) ;
              MME_x_cuj_x_pf[8] = Cadd( MME_x_cuj_x_pf[8], RCmul( OLPpoz_all[Gc_AN][h_AN][k][o]+Gxyz[Gc_AN][3]*S_matrix_element, cuj_x_pf ) ) ;
            } /* 8th loop for orbital index o of atom j */

            MME_x_cui_x_cuj_x_pf[0] = Cadd( MME_x_cui_x_cuj_x_pf[0], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[0] ) );
            MME_x_cui_x_cuj_x_pf[1] = Cadd( MME_x_cui_x_cuj_x_pf[1], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[1] ) );
            MME_x_cui_x_cuj_x_pf[2] = Cadd( MME_x_cui_x_cuj_x_pf[2], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[2] ) );
            MME_x_cui_x_cuj_x_pf[3] = Cadd( MME_x_cui_x_cuj_x_pf[3], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[3] ) );
            MME_x_cui_x_cuj_x_pf[4] = Cadd( MME_x_cui_x_cuj_x_pf[4], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[4] ) );
            MME_x_cui_x_cuj_x_pf[5] = Cadd( MME_x_cui_x_cuj_x_pf[5], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[5] ) );
            MME_x_cui_x_cuj_x_pf[6] = Cadd( MME_x_cui_x_cuj_x_pf[6], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[6] ) );
            MME_x_cui_x_cuj_x_pf[7] = Cadd( MME_x_cui_x_cuj_x_pf[7], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[7] ) );
            MME_x_cui_x_cuj_x_pf[8] = Cadd( MME_x_cui_x_cuj_x_pf[8], Cmul( conjg_lcao_coef, MME_x_cuj_x_pf[8] ) );
          } /* 7th loop for orbital index k of atom i */

          /* step (4) : momentum matrix elements - MME[ state_m ][ state_n ][ i ] */
          tMME[ 0] += MME_x_cui_x_cuj_x_pf[0].i ; // Hx.r
          tMME[ 1] += MME_x_cui_x_cuj_x_pf[1].i ; // Hy.r
          tMME[ 2] += MME_x_cui_x_cuj_x_pf[2].i ; // Hz.r
          tMME[ 3] += MME_x_cui_x_cuj_x_pf[3].i ; // Sx.r
          tMME[ 4] += MME_x_cui_x_cuj_x_pf[4].i ; // Sy.r
          tMME[ 5] += MME_x_cui_x_cuj_x_pf[5].i ; // Sz.r
          tMME[ 6] += MME_x_cui_x_cuj_x_pf[6].i ; // x.r
          tMME[ 7] += MME_x_cui_x_cuj_x_pf[7].i ; // y.r
          tMME[ 8] += MME_x_cui_x_cuj_x_pf[8].i ; // z.r
          tMME[ 9] -= MME_x_cui_x_cuj_x_pf[0].r ; // Hx.i
          tMME[10] -= MME_x_cui_x_cuj_x_pf[1].r ; // Hy.i
          tMME[11] -= MME_x_cui_x_cuj_x_pf[2].r ; // Hz.i
          tMME[12] -= MME_x_cui_x_cuj_x_pf[3].r ; // Sx.i
          tMME[13] -= MME_x_cui_x_cuj_x_pf[4].r ; // Sy.i
          tMME[14] -= MME_x_cui_x_cuj_x_pf[5].r ; // Sz.i
          tMME[15] -= MME_x_cui_x_cuj_x_pf[6].r ; // x.i
          tMME[16] -= MME_x_cui_x_cuj_x_pf[7].r ; // y.i
          tMME[17] -= MME_x_cui_x_cuj_x_pf[8].r ; // z.i
        } /* 6th loop for atomic index j */
      } /* 5th loop for atomic index i */
      /* ### end of MME from state m to state n ### */

      dEuv = EIGEN[m1] - EIGEN[state_n+1] ;

      MME[0]=tMME[ 0]-(EIGEN[m1]*tMME[ 3])+(dEuv*tMME[ 6]); // momentum x.r
      MME[1]=tMME[ 1]-(EIGEN[m1]*tMME[ 4])+(dEuv*tMME[ 7]); // momentum y.r
      MME[2]=tMME[ 2]-(EIGEN[m1]*tMME[ 5])+(dEuv*tMME[ 8]); // momentum z.r
      MME[3]=tMME[ 9]-(EIGEN[m1]*tMME[12])+(dEuv*tMME[15]); // momentum x.i
      MME[4]=tMME[10]-(EIGEN[m1]*tMME[13])+(dEuv*tMME[16]); // momentum y.i
      MME[5]=tMME[11]-(EIGEN[m1]*tMME[14])+(dEuv*tMME[17]); // momentum z.i


      if (!openmx_optical_add(&calc->response,sp,MME,dEuv,dfd_x_kw,
                              EIGEN[m1]-ChemP,calc->beta,state_m==state_n))
        OpenMX_Solver_Failure("invalid spinor optical contribution");
    } /* state_m and state_n */
  } /* spin */
}

void Calc_optical_2(const OpenMXOpticalCalculation *calc, double sum_weights)
{
  const OpenMXOpticalResponse *r = &calc->response;
  if (!calc->approach) Free_optical_1(calc->offset);
  if (!openmx_optical_scale(r,Cell_Volume,sum_weights))
    OpenMX_Solver_Failure("invalid optical cell volume or k-point weight");

  int rank;
  MPI_Comm_rank(mpi_comm_level1,&rank);
  /* An integral number of complex pairs per chunk, even with int counts. */
  for (size_t i=0; i<r->size; ) {
    const size_t count = r->size-i > INT_MAX/2 ? INT_MAX/2 : r->size-i;
    dcomplex *chunk = r->values+i;
    if (MPI_Reduce(rank == Host_ID ? MPI_IN_PLACE : chunk,rank == Host_ID ? chunk : NULL,
                   (int)(2*count),MPI_DOUBLE,MPI_SUM,Host_ID,mpi_comm_level1) != MPI_SUCCESS)
      OpenMX_Solver_Failure("optical reduction failed");
    i += count;
  }
  if (rank == Host_ID) {
    if (!openmx_optical_extrapolate(r)) OpenMX_Solver_Failure("invalid optical grid");
    Print_optical(calc,1,1,1);
  }
}
