#ifndef OPENMX_TRAN_VARIABLES_H
#define OPENMX_TRAN_VARIABLES_H

/* Only openmx_common.c owns these objects. */
#ifdef OPENMX_DEFINE_TRAN_VARIABLES
#define OPENMX_TRAN_STORAGE
#else
#define OPENMX_TRAN_STORAGE extern
#endif

#ifndef ___dcomplex_definition___
typedef struct { double r,i; } dcomplex;
#define ___dcomplex_definition___
#endif


#ifndef YOUSO10
#define YOUSO10 500
#endif

#ifndef PI
#define PI    3.1415926535897932384626
#endif


OPENMX_TRAN_STORAGE int  TRAN_output_hks;
OPENMX_TRAN_STORAGE int  TRAN_output_TranMain;
OPENMX_TRAN_STORAGE char TRAN_hksoutfilename[YOUSO10];
OPENMX_TRAN_STORAGE char TRAN_hksfilename[2][YOUSO10];


OPENMX_TRAN_STORAGE int *TRAN_region;
OPENMX_TRAN_STORAGE int *TRAN_Original_Id;



/* [0] for L,  [1] for R  */

OPENMX_TRAN_STORAGE int Order_Lead_Side[2];
OPENMX_TRAN_STORAGE int TRAN_grid_bound[2];

OPENMX_TRAN_STORAGE int TRAN_grid_bound_e[2];       /* not used */
OPENMX_TRAN_STORAGE double TRAN_grid_bound_diff[2]; /* not used */
OPENMX_TRAN_STORAGE int TRAN_Kspace_grid2;
OPENMX_TRAN_STORAGE int TRAN_Kspace_grid3;
OPENMX_TRAN_STORAGE int TRAN_TKspace_grid2;
OPENMX_TRAN_STORAGE int TRAN_TKspace_grid3;
OPENMX_TRAN_STORAGE int TRAN_integration;
OPENMX_TRAN_STORAGE int TRAN_Poisson_flag;
OPENMX_TRAN_STORAGE int TRAN_FFTE_CpyNum;
OPENMX_TRAN_STORAGE int TRAN_SCF_Iter_Band;
OPENMX_TRAN_STORAGE int TRAN_SCF_iter;
OPENMX_TRAN_STORAGE int TRAN_analysis,TRAN_SCF_skip;
OPENMX_TRAN_STORAGE double TRAN_Poisson_Gpara_Scaling;
OPENMX_TRAN_STORAGE double TRAN_mixweight_H_at_boundary;
OPENMX_TRAN_STORAGE int tran_NonSCF_bias;
OPENMX_TRAN_STORAGE int TRAN_ChemP_Band;
OPENMX_TRAN_STORAGE int TRAN_Band2NEGF_Hartree;

OPENMX_TRAN_STORAGE double ScaleSize_e[2];
OPENMX_TRAN_STORAGE int SpinP_switch_e[2], atomnum_e[2], SpeciesNum_e[2], Max_FSNAN_e[2];
OPENMX_TRAN_STORAGE int TCpyCell_e[2], Matomnum_e[2], MatomnumF_e[2], MatomnumS_e[2];
OPENMX_TRAN_STORAGE int Latomnum,Ratomnum,Catomnum;
OPENMX_TRAN_STORAGE int *WhatSpecies_e[2];
OPENMX_TRAN_STORAGE int *Spe_Total_CNO_e[2];
OPENMX_TRAN_STORAGE int *Spe_Total_NO_e[2];
OPENMX_TRAN_STORAGE int *FNAN_e[2];
OPENMX_TRAN_STORAGE int **natn_e[2];
OPENMX_TRAN_STORAGE int **ncn_e[2];
OPENMX_TRAN_STORAGE int **atv_ijk_e[2];
OPENMX_TRAN_STORAGE double Grid_Origin_e[2][4];
OPENMX_TRAN_STORAGE double **Gxyz_e[2];

OPENMX_TRAN_STORAGE double *****OLP_e[2];
OPENMX_TRAN_STORAGE double *****H_e[2];
OPENMX_TRAN_STORAGE double ******DM_e[2];

OPENMX_TRAN_STORAGE double *dDen_Grid_e[2];
OPENMX_TRAN_STORAGE double *dVHart_Grid_e[2];

OPENMX_TRAN_STORAGE int IntNgrid1_e[2];
OPENMX_TRAN_STORAGE int Ngrid1_e[2], Ngrid2_e[2], Ngrid3_e[2];
OPENMX_TRAN_STORAGE int Num_Cells0_e[2];

OPENMX_TRAN_STORAGE double tv_e[2][4][4]; /* = Left_tv and Right_tv, merge them ! */
OPENMX_TRAN_STORAGE double gtv_e[2][4][4];

OPENMX_TRAN_STORAGE double ChemP_e[2];


OPENMX_TRAN_STORAGE double ***ElectrodeDensity_Grid;
OPENMX_TRAN_STORAGE double **ElectrodeADensity_Grid;
OPENMX_TRAN_STORAGE double **ElectrodedVHart_Grid;
OPENMX_TRAN_STORAGE dcomplex ****VHart_Boundary;
OPENMX_TRAN_STORAGE dcomplex ****dDen_IntBoundary;
/* added by mari 09.12.2014 */
OPENMX_TRAN_STORAGE dcomplex *VHart_Boundary_G[2];

OPENMX_TRAN_STORAGE dcomplex **S00_e;
OPENMX_TRAN_STORAGE dcomplex **S01_e;
OPENMX_TRAN_STORAGE dcomplex ***H00_e;
OPENMX_TRAN_STORAGE dcomplex ***H01_e;

OPENMX_TRAN_STORAGE int NUM_e[2];


OPENMX_TRAN_STORAGE int **iLB_AN_e;  /* not used ? */



OPENMX_TRAN_STORAGE dcomplex *SCC;
OPENMX_TRAN_STORAGE dcomplex *SCL;
OPENMX_TRAN_STORAGE dcomplex *SCR;

OPENMX_TRAN_STORAGE dcomplex **HCC;
OPENMX_TRAN_STORAGE dcomplex **HCL;
OPENMX_TRAN_STORAGE dcomplex **HCR;

OPENMX_TRAN_STORAGE int NUM_c;



OPENMX_TRAN_STORAGE int tran_omega_n_scf; /* # of freq. to calculate density */
OPENMX_TRAN_STORAGE dcomplex *tran_omega_scf;
OPENMX_TRAN_STORAGE dcomplex *tran_omega_weight_scf;
OPENMX_TRAN_STORAGE int *tran_integ_method_scf;

OPENMX_TRAN_STORAGE int tran_surfgreen_iteration_max;
OPENMX_TRAN_STORAGE double tran_surfgreen_eps;

OPENMX_TRAN_STORAGE int tran_num_poles;


/* square path */
OPENMX_TRAN_STORAGE double tran_square_path_ene[4];
OPENMX_TRAN_STORAGE int tran_square_path_ene_fix[4];
OPENMX_TRAN_STORAGE int tran_square_path_div[4];
OPENMX_TRAN_STORAGE double tran_square_path_bias_expandenergy; /* for NEGF */
OPENMX_TRAN_STORAGE int tran_square_path_bias_div;    /* for NEGF */

OPENMX_TRAN_STORAGE double tran_thermalarc_path_ene[5];
OPENMX_TRAN_STORAGE int tran_thermalarc_path_ene_fix[5];
OPENMX_TRAN_STORAGE int tran_thermalarc_path_div[3];
OPENMX_TRAN_STORAGE double tran_thermalarc_path_bias_expandenergy; /* for NEGF */
OPENMX_TRAN_STORAGE int tran_thermalarc_path_bias_div;    /* for NEGF */



OPENMX_TRAN_STORAGE int tran_line_path_div;
OPENMX_TRAN_STORAGE char **tran_line_path_string;

OPENMX_TRAN_STORAGE int    tran_transmission_on;
OPENMX_TRAN_STORAGE double tran_transmission_energyrange[3];
OPENMX_TRAN_STORAGE int    tran_transmission_energydiv;

OPENMX_TRAN_STORAGE int    tran_transmission_iv_on;
OPENMX_TRAN_STORAGE double tran_transmission_iv_energyrange[3];
OPENMX_TRAN_STORAGE int tran_transmission_iv_energydiv;

OPENMX_TRAN_STORAGE double tran_dos_energyrange[3];
OPENMX_TRAN_STORAGE int    tran_dos_energydiv;
OPENMX_TRAN_STORAGE int    TRAN_dos_Kspace_grid2,TRAN_dos_Kspace_grid3;




OPENMX_TRAN_STORAGE dcomplex **tran_transmission;
OPENMX_TRAN_STORAGE dcomplex **tran_transmission_iv;


OPENMX_TRAN_STORAGE int tran_bias_apply;      /* =1:NEGF  =0:no bias voltage */
OPENMX_TRAN_STORAGE double tran_biasvoltage_e[2];   /* bias voltage 0:left and 1:right */
/* modified by mari 12.22.2014 */
OPENMX_TRAN_STORAGE double tran_gate_voltage[2];
OPENMX_TRAN_STORAGE double Tran_bias_neq_im_energy;
OPENMX_TRAN_STORAGE double Tran_bias_neq_energy_step;
OPENMX_TRAN_STORAGE double Tran_bias_neq_cutoff;
OPENMX_TRAN_STORAGE double Tran_bias_neq_lower_bound;
OPENMX_TRAN_STORAGE double Tran_bias_neq_upper_bound;
OPENMX_TRAN_STORAGE int Tran_bias_neq_num_energy_step;


/* for the contour integrals */
OPENMX_TRAN_STORAGE double *TRAN_GL_Abs,*TRAN_GL_Wgt;

/* revised by Y. Xiao for Noncollinear NEGF calculations */
OPENMX_TRAN_STORAGE double *****iHNL_e[2];

OPENMX_TRAN_STORAGE dcomplex **S00_nc_e;
OPENMX_TRAN_STORAGE dcomplex **S01_nc_e;
OPENMX_TRAN_STORAGE dcomplex **H00_nc_e;
OPENMX_TRAN_STORAGE dcomplex **H01_nc_e;

OPENMX_TRAN_STORAGE dcomplex *SCC_nc;
OPENMX_TRAN_STORAGE dcomplex *SCL_nc;
OPENMX_TRAN_STORAGE dcomplex *SCR_nc;
OPENMX_TRAN_STORAGE dcomplex *HCC_nc;
OPENMX_TRAN_STORAGE dcomplex *HCL_nc;
OPENMX_TRAN_STORAGE dcomplex *HCR_nc;
/* until here by Y. Xiao for Noncollinear NEGF calculations */

#undef OPENMX_TRAN_STORAGE
#endif
