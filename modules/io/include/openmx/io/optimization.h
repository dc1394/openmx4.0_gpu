#ifndef OPENMX_IO_OPTIMIZATION_H
#define OPENMX_IO_OPTIMIZATION_H
#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int max_iterations;
  int diis_start, diis_period, diis_history;
  double force_tolerance;    /* Hartree / Bohr */
  int initial_hessian;       /* 0 identity, 1 Schlegel, 2 force field */
  int output_abc, restart;
} OpenMXIoOptimization;

/* Read the common MD/NEB iteration options from the active input. NEB
   defaults to three history entries, ordinary MD to two. Return 1 for
   valid settings (including defaults), 0 on error without changing out. */
int openmx_io_read_optimization(OpenMXKeywordFiles *files, int neb,
    OpenMXIoOptimization *out, char *message, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
