#ifndef OPENMX_SCF_NC_PREDICTION_H
#define OPENMX_SCF_NC_PREDICTION_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The caller supplies the unique B slab, before any diagonalization or
   mixing, and sums these three integrals independently over ranks. */
typedef struct {
  double transverse, magnitude, z;
} OpenMXNCIntegral;

int openmx_scf_nc_integrate(size_t points, double volume_per_point,
                            const double *up, const double *down,
                            const double *re12, const double *im12,
                            OpenMXNCIntegral *out);

enum OpenMXNCPredictionReason {
  OPENMX_NC_PREDICT = 0,
  OPENMX_NC_UNSUPPORTED,
  OPENMX_NC_INVALID,
  OPENMX_NC_REVERSED,
  OPENMX_NC_ZERO_SPIN,
  OPENMX_NC_TRANSVERSE,
  OPENMX_NC_OCCUPIED_TAIL,
  OPENMX_NC_STATE_COUNT,
  OPENMX_NC_ITERATION_LIMIT,
  OPENMX_NC_GROWTH,
  OPENMX_NC_READY
};

const char *openmx_scf_nc_reason(int reason);
int openmx_scf_nc_gate(const OpenMXNCIntegral *global, int supported, int reversed,
                       double *eta);

/* Eigenvalues for each spin must be ascending. The column index is zero
   based in its own n-by-n eigenvector block. Degenerate groups may extend
   past requested, but never past capacity. A nonpositive return means
   that no column of the predictor may be used. */
typedef struct {
  double value;
  int spin, column;
} OpenMXNCColumn;

int openmx_scf_nc_merge(int n, int requested, int capacity,
                        const double *up, const double *down,
                        double degeneracy, OpenMXNCColumn *out);

/* One owner, one k point. Trial data contain no borrowed device addresses. */
typedef struct {
  int monitor, predict, root, overlap_ok, solved, step, capture;
  int counts[2], kpoint, dimension, kept;
  double edge[2][2], top, mu;
} OpenMXNCBandTrial;
int openmx_scf_nc_edges(OpenMXNCBandTrial *trial, int kept, const OpenMXNCColumn *columns);

/* Unmixed four-component B slab of the first real NC solution. */
typedef struct OpenMXNCBackup OpenMXNCBackup;
OpenMXNCBackup *openmx_scf_nc_backup(size_t n, double *const *values);
int openmx_scf_nc_rewind(const OpenMXNCBackup *saved, size_t n, double *const *dest);
void openmx_scf_nc_discard(OpenMXNCBackup *saved);

typedef struct {
  int steps, small, growing;
  double previous;
} OpenMXNCProgress;

/* Called only inside the predictor. Inputs are global and refer to the
   same step. 'remaining' counts full NC steps still available afterwards.
   A nonzero reason ends prediction. Invalid predictors must be discarded. */
int openmx_scf_nc_advance(OpenMXNCProgress *state, double residual,
                         double max_occupation, int enough_states, int remaining);

#ifdef __cplusplus
}
#endif
#endif
