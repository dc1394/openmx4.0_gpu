// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef OPENMX_WINDOWS_MATRIX_H
#define OPENMX_WINDOWS_MATRIX_H
#include "openmx_core_vna_simd.h"
#ifdef __cplusplus
extern "C" {
#endif
enum OpenMXWindowsStage { OMX_STAGE_NONE, OMX_OVERLAP, OMX_NONLOCAL, OMX_VNA, OMX_EIGEN, OMX_F1, OMX_F2, OMX_F3, OMX_F4, OMX_F4_GRID, OMX_F5, OMX_F6, OMX_F7, OMX_FHNL };
int openmx_windows_stage_enabled(enum OpenMXWindowsStage stage);
void openmx_windows_stage_used(enum OpenMXWindowsStage stage);
enum OpenMXWindowsStage openmx_windows_active_stage(void);
int openmx_windows_overlap(const OpenMXVnaOverlapRadial *q);
int openmx_windows_nonlocal(const OpenMXVnaNonlocalRadial *q);
int openmx_windows_vna(const OpenMXVnaContract *q);
/* Column-major C = A B. Leading dimensions are in doubles. A success
   means the synchronized result is back in the caller's output buffer. */
int openmx_windows_product(enum OpenMXWindowsStage stage, int m, int n, int k,
                           const double *a, int lda, const double *b, int ldb, double *c, int ldc);
#ifdef __cplusplus
}
#endif
#endif
