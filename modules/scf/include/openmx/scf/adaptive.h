#ifndef OPENMX_SCF_ADAPTIVE_H
#define OPENMX_SCF_ADAPTIVE_H

#include <stddef.h>
#include "accuracy.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A cycle belongs to one calculation. No pointers to FFT or eigensolver
   buffers survive a call. Off is the all-zero state. */
enum {
  OPENMX_ADAPTIVE_OFF, OPENMX_ADAPTIVE_DIAGNOSTIC, OPENMX_ADAPTIVE_MIXING,
  OPENMX_ADAPTIVE_OA, OPENMX_ADAPTIVE_SEQUENTIAL
};
enum { OPENMX_RESPONSE_ROWS=6, OPENMX_RESPONSE_HISTORY=64,
       OPENMX_RESPONSE_ERRORS=OPENMX_RESPONSE_HISTORY+1 };
enum { OPENMX_R2, OPENMX_U2, OPENMX_UV, OPENMX_V2, OPENMX_BAD_RESPONSE,
       OPENMX_SHIFT_XX, OPENMX_SHIFT_XR, OPENMX_SHIFT_RR, OPENMX_RESPONSE_SUMS };

typedef struct {
  int solve, corrections, fp64, warm;
  double tolerance, predicted, alpha;
} OpenMXScfPlan;

typedef struct {
  double alpha, candidate, prediction, nominal_prediction, residual;
  double previous_prediction, amplification, uncertainty, sensitivity, eta;
  int depth, fallback, released;
} OpenMXScfPrediction;

/* One small MPI_SUM after all local spins and k-points, never in an
   owner's device callback. Two moment vectors and accounting scalars. */
enum { OPENMX_OA_FIRST=0, OPENMX_OA_LAST=OPENMX_OA_MOMENTS,
       OPENMX_OA_CALLS=2*OPENMX_OA_MOMENTS, OPENMX_OA_ONCE, OPENMX_OA_TWICE,
       OPENMX_OA_ADDED, OPENMX_OA_FAILED, OPENMX_OA_DENSE_FAILED,
       OPENMX_OA_WARM, OPENMX_OA_TIME, OPENMX_OA_WEIGHT, OPENMX_OA_MU, OPENMX_OA_SUMS };

typedef struct {
  int retry;
  double delta_mu, thermal_shift, error, first_error, charge_error;
} OpenMXScfInspection;

typedef struct OpenMXAdaptiveScf {
  int requested, mode, verbose, mixing_only, method, step, last_mix, last_history, depth;
  int rejected, predictions, poor_predictions, force_fp64;
  double kernel, local[OPENMX_OA_SUMS];
  double criterion, beta, mu, derivative, electron_error, tail;
  double release_ratio, initial, previous, previous_prediction;
  OpenMXScfPlan plan;
  /* Errors are indexed by the absolute diagonalization number, including
     steps at which the mixer did not perform a Pulay extrapolation. */
  double errors[OPENMX_RESPONSE_ERRORS];
  double bound[2];
  int samples[2], last_warm;
} OpenMXAdaptiveScf;

/* Each history is ordered newest first. Residuals include the stored
   Kerker weight. Slot zero of the native input already holds xbar. */
typedef struct {
  const double *real, *imag;
} OpenMXScfComplexRow;
typedef struct {
  OpenMXScfComplexRow x[OPENMX_RESPONSE_HISTORY], r[OPENMX_RESPONSE_HISTORY];
  OpenMXScfComplexRow xbar, rbar;
} OpenMXScfChannel;
typedef struct {
  OpenMXScfChannel channel[3];
  const double *g2, *weight;
  size_t points;
  int channels, rows, potential, precondition;
  double grid_size, volume, minimum_g2;
  int perturbed;
  double delta[OPENMX_RESPONSE_HISTORY];
} OpenMXScfResponseGrid;

void openmx_scf_adaptive_begin(OpenMXAdaptiveScf*, int method, int eligible, double criterion);
void openmx_scf_adaptive_step(OpenMXAdaptiveScf*, int step, int method, double criterion, double beta);
void openmx_scf_adaptive_spectrum(OpenMXAdaptiveScf*, double derivative,
                                  double electron_error, double tail, double mu);
int openmx_scf_adaptive_depth(const OpenMXAdaptiveScf*, int history, int rows);
/* Perturb the weighted Gram matrix with an unresolved long-wave residual
   and re-solve the equality-constrained DIIS system using its inverse. */
void openmx_scf_perturb_history(const OpenMXAdaptiveScf*, OpenMXScfResponseGrid*,
    int rows, const double *coefficients, const double *inverse, size_t stride, double kerker);
void openmx_scf_response_sums(const OpenMXAdaptiveScf*, const OpenMXScfResponseGrid*,
                              size_t first, size_t end, double sums[OPENMX_RESPONSE_SUMS]);
/* keep_nominal permits calibration without changing the applied step. */
OpenMXScfPrediction openmx_scf_predict(OpenMXAdaptiveScf*, int history, int rows,
    const double *coefficients, double nominal, int keep_nominal, const double sums[OPENMX_RESPONSE_SUMS]);
void openmx_scf_observe_error(OpenMXAdaptiveScf*, int corrections, double error);
double openmx_scf_cell_kernel(const double *v1, const double *v2, const double *v3);
int openmx_scf_controls_oa(const OpenMXAdaptiveScf*);
int openmx_scf_audits_oa(const OpenMXAdaptiveScf*);
int openmx_scf_trial_start(const OpenMXAdaptiveScf*, OpenMXScfTrial*, double weight,
    int n, double beta, double mu, int warm, int two_pass);
void openmx_scf_trial_record(OpenMXAdaptiveScf*, const OpenMXScfTrial*, int success);
OpenMXScfInspection openmx_scf_inspect(OpenMXAdaptiveScf*, const double sums[OPENMX_OA_SUMS]);

#ifdef __cplusplus
}
#endif
#endif
