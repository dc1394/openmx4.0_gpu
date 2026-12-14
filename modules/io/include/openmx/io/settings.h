#ifndef OPENMX_IO_SETTINGS_H
#define OPENMX_IO_SETTINGS_H

/* C interface of the unit-cell block reader (see settings.hpp).  Fills
   vectors[3][3] (rows a1, a2, a3).  Returns 1 on success, 0 when the block
   is absent (nothing is written), -1 on a format error with the original
   reader's message in `message`. */

#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

int openmx_io_read_unit_vectors(OpenMXKeywordFiles* files, double vectors[3][3], char* message, size_t message_capacity);

/* Live overrides for the running SCF loop. Pass the current values as
   defaults. An absent keyword keeps its value. A malformed file leaves
   the entire previous set intact. Returns 1 on success, 0 if the file
   cannot be opened, and -1 for invalid input or a read failure. */
typedef struct {
  int max_iterations, pulay_start;
  double minimum_weight, maximum_weight, kerker_factor, criterion;
} OpenMXScfOverrides;
int openmx_io_read_scf_overrides(const char *path, OpenMXScfOverrides *values, FILE *diagnostics);

#ifdef __cplusplus
}
#endif

#endif
