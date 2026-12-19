#ifndef OPENMX_IO_RUN_LOG_H
#define OPENMX_IO_RUN_LOG_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The DFT components form a contiguous range in the historical summation
   order. Others is a rank-local residual computed only for the report. */
typedef enum {
  OPENMX_TIME_TOTAL,
  OPENMX_TIME_READ,
  OPENMX_TIME_TRUNCATION,
  OPENMX_TIME_DFT,
  OPENMX_TIME_MD,
  OPENMX_TIME_OLP_KIN,
  OPENMX_TIME_NONLOCAL,
  OPENMX_TIME_HAMILTONIAN,
  OPENMX_TIME_POISSON,
  OPENMX_TIME_DIAGONALIZATION,
  OPENMX_TIME_MIXING,
  OPENMX_TIME_FORCE,
  OPENMX_TIME_ENERGY,
  OPENMX_TIME_ADEN,
  OPENMX_TIME_ORBITALS,
  OPENMX_TIME_DENSITY,
  OPENMX_TIME_VNA,
  OPENMX_TIME_RESTART,
  OPENMX_TIME_MULLIKEN,
  OPENMX_TIME_FFT,
  OPENMX_TIME_OUTPUT,
  OPENMX_TIME_HWF,
  OPENMX_TIME_OTHERS,
  OPENMX_TIME_COUNT
} OpenMXTimeSlot;

typedef struct {
  double seconds[OPENMX_TIME_OTHERS];
} OpenMXTimings;

/* Matches the C MPI_DOUBLE_INT pair. The I/O module has no MPI dependency. */
typedef struct {
  double seconds;
  int rank;
} OpenMXTimeLocation;

typedef struct {
  OpenMXTimeLocation minimum[OPENMX_TIME_COUNT];
  OpenMXTimeLocation maximum[OPENMX_TIME_COUNT];
} OpenMXTimeReport;

typedef struct {
  const char *directory, *name, *input, *version;
  int ranks, threads, contracted_atoms;
  const OpenMXTimeReport *times;  /* NULL for force and stress checks */
} OpenMXIoRunLog;

/* Merge the input and optional log fragments into <directory><name>.out.
   The directory includes its trailing separator. Return 1 after publishing,
   0 on failure. A failed merge preserves the fragments and previous output.
   messages, if non-null, receives the console version of the timing table. */
int openmx_io_write_run_log(const OpenMXIoRunLog *log, FILE *messages,
                            char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
