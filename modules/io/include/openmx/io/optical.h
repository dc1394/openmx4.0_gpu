#ifndef OPENMX_IO_OPTICAL_H
#define OPENMX_IO_OPTICAL_H

#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

/* CDDF settings in input units. The SCF grid supplies the default k mesh,
   but optical spectra can use a different sampling of the same system. */
typedef struct {
  int enabled;
  int grid[3];
  int points;
  int approach; /* 0: numerical gradient, 1: position operator (always for spinors) */
  double fwhm_ev, minimum_ev, maximum_ev, additional_ev, shift_ev;
} OpenMXIoOptical;

/* Returns 1 on success. On error, keeps the previous settings intact and
   writes a diagnostic if the caller provided space. */
int openmx_io_read_optical(OpenMXKeywordFiles *files, const int scf_grid[3], int spin_mode,
    OpenMXIoOptical *out, char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
