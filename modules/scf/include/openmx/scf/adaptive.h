#ifndef OPENMX_SCF_ADAPTIVE_H
#define OPENMX_SCF_ADAPTIVE_H

#include <stddef.h>
#include "accuracy.h"
#include "autopath.h"
#include "scf_policy.h"
#include "nc_prediction.h"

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
       OPENMX_SHIFT_XX, OPENMX_SHIFT_XR, OPENMX_SHIFT_RR, OPENMX_RESPONSE_BLOCK,
       OPENMX_MAGNETIC=OPENMX_RESPONSE_BLOCK, OPENMX_SPLIT=2*OPENMX_RESPONSE_BLOCK,
       OPENMX_RESPONSE_MODEL=OPENMX_SPLIT+1,
       OPENMX_LOW_N=OPENMX_RESPONSE_MODEL, OPENMX_LOW_M, OPENMX_M_ZERO,
       OPENMX_PLANE_R2, OPENMX_PLANE_DR2, OPENMX_NORMAL_R2, OPENMX_NORMAL_DR2,
       OPENMX_DIRECTION_R2, OPENMX_SUPPRESSED_R2, OPENMX_SECANT_BEGIN };
/* Trace-only normal equations for three |G| ranges and two directions.
   XX, -XR and prior*XX share the same accepted differences and weights. */
enum { OPENMX_SECANT_XX, OPENMX_SECANT_MINUS_XR, OPENMX_SECANT_PRIOR_XX,
       OPENMX_SECANT_RESIDUAL, OPENMX_SECANT_STRIDE };
enum { OPENMX_SECANT_LONG, OPENMX_SECANT_MIDDLE, OPENMX_SECANT_SHORT,
       OPENMX_SECANT_PLANE, OPENMX_SECANT_AXIS, OPENMX_SECANT_BINS,
       OPENMX_RESPONSE_SUMS=OPENMX_SECANT_BEGIN+OPENMX_SECANT_BINS*OPENMX_SECANT_STRIDE };
enum { OPENMX_SPIN_SHARED, OPENMX_SPIN_SPLIT, OPENMX_SPIN_EXTENDED };

/* Count actual successful finishes, including each pass of a two-pass
   eigensolve. Width-only experiments do not request an OA trial. */
enum { OPENMX_SCF_REFINE_FOUR, OPENMX_SCF_REFINE_FIVE, OPENMX_SCF_REFINE_SEVEN,
       OPENMX_SCF_REFINE_CORRECTIONS, OPENMX_SCF_REFINE_WARM, OPENMX_SCF_REFINE_COLD_RETRY,
       OPENMX_SCF_REFINE_FAILED, OPENMX_SCF_REFINE_COUNTS };

typedef struct {
  int solve, corrections, fp64, warm;
  double tolerance, predicted, alpha;
} OpenMXScfPlan;

typedef struct {
  double alpha, candidate, prediction, nominal_prediction, residual;
  double alpha_m, candidate_m, residual_m;
  double previous_prediction, amplification, uncertainty, sensitivity, eta;
  double trial, trial_m, trial_prediction;
  int depth, fallback, released, natural, forced, reasons;
} OpenMXScfPrediction;

enum { OPENMX_REJECT_INVALID=1, OPENMX_REJECT_POOR=2, OPENMX_REJECT_NOISE=4,
       OPENMX_REJECT_AMPLIFICATION=8, OPENMX_REJECT_RESIDUAL=16, OPENMX_REJECT_GAIN=32 };

/* One small MPI_SUM after all local spins and k-points, never in an
   owner's device callback. Two moment vectors and accounting scalars. */
enum { OPENMX_OA_FIRST=0, OPENMX_OA_LAST=OPENMX_OA_MOMENTS,
       OPENMX_OA_CALLS=2*OPENMX_OA_MOMENTS, OPENMX_OA_ONCE, OPENMX_OA_TWICE,
       OPENMX_OA_ADDED, OPENMX_OA_FAILED, OPENMX_OA_DENSE_FAILED,
       OPENMX_OA_WARM, OPENMX_OA_TIME, OPENMX_OA_WEIGHT, OPENMX_OA_MU,
       OPENMX_OA_PROJECTED_COUNT, OPENMX_OA_PROJECTION_TIME, OPENMX_OA_ATTEMPTS,
       OPENMX_OA_IN_DOMAIN, OPENMX_OA_SUMS };

typedef struct {
  int retry;
  double delta_mu, thermal_shift, error, first_error, charge_error;
} OpenMXScfInspection;

/* All strengths refer to kappa squared in bohr^-2. Zero-initialized C
   clients retain unit scaling. The input reader requires a positive scale. */
enum { OPENMX_SCOPE_LEGACY, OPENMX_SCOPE_BULK_METAL, OPENMX_SCOPE_VACUUM,
       OPENMX_SCOPE_NONMETAL, OPENMX_SCOPE_UNKNOWN };
typedef struct {
  double fixed, scale, cap, electrons;
  int free_electron, rule, scope;
  double floor; /* lower bound on the nonzero-G charge filter, not on kappa^2 */
} OpenMXScfScreeningOptions;

typedef struct {
  int decided, selected, evaluations, updates, applied;
  double electrons, thermal, free_k2, suppression, first_k2, last_k2;
  long long limited_components;
} OpenMXScfScreeningState;

/* Optional interventions in an otherwise unmodified SCF cycle. keep is
   encoded as 1 + the number of older rows, so zero preserves all rows. */
typedef struct {
  int trace, confirm, keep, trim_at, selection, horizon, nc_trace, nc_projected;
  int spin_mix, fixed_range, constant_metric, orbital_interval, charge_screening;
  int non_fermi; /* user-imposed occupations invalidate thermal diagnostics */
  OpenMXAutoPathOptions autopath;
  OpenMXScfScreeningOptions screening;
  int confirm_residual;
  int profile, extra_bands, verify_update, count_products;
  int grid_policy, warm_policy, grid_replay, warm_replay;
  double magnetic_prior;
  double fixed_width[2]; /* charge and spin after extrapolation, both zero disables */
  double model[2][OPENMX_MODEL_SIZE];
} OpenMXScfExperiment;

typedef struct {
  int last, horizon, count, previous;
  double criterion, beta, series[2][4];
} OpenMXScfTrend;

int openmx_scf_confirm_forecast(OpenMXScfTrend*, int horizon, int step, double abs_delta,
    double norm, double criterion, double beta, int interrupted);

typedef struct OpenMXAdaptiveScf {
  OpenMXScfExperiment experiment;
  OpenMXNCBandTrial nc_trial;
  OpenMXAutoPathState autopath;
  OpenMXScfScreeningState screening;
  OpenMXScfThermal thermal;
  int spectrum_step;
  int reference_from, trim_from;
  double prior_r2; /* unrounded residual squared of the last committed step, -1 if unavailable */
  int requested, mode, verbose, mixing_only, method, step, last_mix, last_history, depth;
  int rejected, predictions, poor_predictions, force_fp64;
  int refine_counts[OPENMX_SCF_REFINE_COUNTS];
  double kernel, local[OPENMX_OA_SUMS];
  double criterion, beta, mu, derivative, electron_error, tail;
  /* Sum over the published spectrum, including locally replaced solves,
     evaluated at the same linearization point as the OA moments. */
  double projection_mu, projection_derivative, projection_l2;
  double release_ratio, initial, previous, previous_prediction;
  OpenMXScfPlan plan;
  /* Errors are indexed by the absolute diagonalization number, including
     steps at which the mixer did not perform a Pulay extrapolation. */
  double errors[OPENMX_RESPONSE_ERRORS];
  double bound[2];
  int samples[2], last_warm;
} OpenMXAdaptiveScf;

/* These use the current solve, independently of the previous OA plan. */
OpenMXAutoPathSignal openmx_scf_autopath_signal(const OpenMXAdaptiveScf*, double volume, double minimum_g2);
void openmx_scf_reset_response(OpenMXAdaptiveScf*);

/* DIISK uses a shifted iteration index. The cut and the provenance of
   older rows are relative to the absolute solve, not that index. */
static inline int openmx_scf_history_rows(const OpenMXAdaptiveScf *a, int rows)
{
  if (!a->trim_from || !a->experiment.keep || a->step < a->trim_from) return rows;
  const int age=a->step-a->trim_from;
  if (age>=rows || a->experiment.keep >= rows-age) return rows;
  return age+a->experiment.keep;
}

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
  int channels, rows, potential, precondition, disable_screening;
  double grid_size, volume, minimum_g2;
  /* Optional slab diagnostics in the native CB FFT ordering. */
  size_t offset, plane_size;
  double plane_g2, normal_g2;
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
/* In the diagonal charge/magnetization model the update directions
   are orthogonal. Only collinear DIISK needs two quadratic blocks. */
static inline int openmx_scf_split_spin(const OpenMXAdaptiveScf *a, const OpenMXScfResponseGrid *h)
{
  return a->experiment.spin_mix && h->channels==2 && !h->potential;
}
/* Optional charge-only preconditioner for the nonmagnetic/collinear K mixer.
   A zero return leaves the native Pulay step intact. */
int openmx_scf_screening_valid(const OpenMXScfScreeningOptions*);
int openmx_scf_scope_permits(const OpenMXScfScreeningOptions*, int spin);
double openmx_scf_free_k2(double electrons, double volume);
int openmx_scf_screen_only(const OpenMXAdaptiveScf*);
int openmx_scf_needs_spectrum(const OpenMXAdaptiveScf*);
void openmx_scf_select_screening(OpenMXAdaptiveScf*, double volume, double minimum_g2);
double openmx_scf_screening_squared(const OpenMXAdaptiveScf*, const OpenMXScfResponseGrid*);
static inline double openmx_scf_charge_divisor(double g2, double screening_squared)
{
  return g2>0.0 && screening_squared>0.0 ? 1.0+screening_squared/g2 : 1.0;
}
static inline double openmx_scf_bounded_divisor(double g2, double screening_squared, double floor)
{
  const double divisor=openmx_scf_charge_divisor(g2,screening_squared);
  return floor>0.0 && divisor>1.0/floor ? 1.0/floor : divisor;
}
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
