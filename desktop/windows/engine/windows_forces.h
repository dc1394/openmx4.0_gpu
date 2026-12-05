// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "windows_matrix.h"
#include "../cuda/force_task.h"
#include "openmx_core_force_simd.h"
#include "openmx_core_force.h"
#ifdef __cplusplus
extern "C" {
#endif
int openmx_windows_forces_requested(void);
int openmx_windows_force_items(enum OpenMXWindowsStage,const OpenMXForceTask*,int,
                              const double*,size_t,double*,size_t);
void openmx_windows_force_reduce(enum OpenMXWindowsStage,int,const size_t*,const double*,
                                 const double*,const double*,const double*,double*,double*,double*);
int openmx_windows_force_grid(const OpenMXForceGridPair*,double sums[3]);
int openmx_windows_force_vna(const OpenMXForceVnaBlock*);
int openmx_windows_force_spin(const OpenMXForceSpinTrace*,double sums[3]);
int openmx_windows_force_ions(int count,int atom,const int *neighbors,const int *cells,const int *species,
                              const double *charge,const double *dist,double *const *positions,double *const *images,double sums[4]);
int openmx_windows_force_neutral(int count,int mesh,int derivative,double separation,double charge,
    double origin_a,double origin_b,const double *xv,const double *rv,const double *vh,const double *const grid[5],double sums[2]);
#ifdef __cplusplus
}
#endif
