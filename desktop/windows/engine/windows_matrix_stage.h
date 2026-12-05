// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "windows_matrix.h"
#include <mpi.h>
#ifdef __cplusplus
extern "C" {
#endif
void openmx_windows_stage_begin(enum OpenMXWindowsStage stage, MPI_Comm comm, int host,
                                int md, int verbosity, int enabled, const char *label);
void openmx_windows_stage_end(void);
#ifdef __cplusplus
}
#endif
