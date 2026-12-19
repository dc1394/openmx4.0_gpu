#ifndef OPENMX_IO_UNFOLDING_OUTPUT_H
#define OPENMX_IO_UNFOLDING_OUTPUT_H
#include "unfolding.h"

/* Geometry supplied by the solver. Each segment includes both endpoints
   except for a lone k point, whose sole segment has count 1. */
typedef struct {
  double reference[3], supercell[3], cartesian[3], distance;
} OpenMXIoUnfoldingSample;

typedef struct {
  int count;
  double start, end;
  char first[OPENMX_IO_UNFOLDING_LABEL_CAPACITY], last[OPENMX_IO_UNFOLDING_LABEL_CAPACITY];
} OpenMXIoUnfoldingInterval;

/* Atom numbers are one-based. Basis indices and components start at zero.
   The species label is borrowed only for the duration of publication. */
typedef struct {
  const char *species;
  int atom, angular, radial, component;
} OpenMXIoUnfoldingOrbital;
#endif
