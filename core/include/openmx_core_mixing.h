#ifndef OPENMX_CORE_MIXING_H
#define OPENMX_CORE_MIXING_H
#include "openmx_core.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One live convergence policy per calculation. Solvers borrow this
   descriptor so a keyword reload also changes the last-step FP64 gate. */
typedef struct {
  int max_iterations;
  double criterion;
} OpenMXScfControl;
OpenMXScfControl *openmx_core_scf_control(OpenMXCoreContext*);
struct OpenMXAdaptiveScf;
struct OpenMXAdaptiveScf *openmx_core_adaptive_scf(OpenMXCoreContext*);

/* Input and grid owners publish these borrowed views once per calculation.
   No address here may survive the release of the native resources. In
   particular, the inter-stage checkpoint is owned by the caller of DFT. */
struct OpenMXNCStage;
typedef struct {
  struct OpenMXNCStage *stage;
  const double *up, *down, *theta, *phi;
  char *const *names, *const *basis, *const *potentials;
  double *const *positions;
  const char *data_path;
  double restart_theta, restart_phi, electrons, grid_volume;
  int restart_spin, gpu, distributed, stage_compatible;
} OpenMXNCInput;
OpenMXNCInput *openmx_core_nc_input(OpenMXCoreContext*);

/* Settings shared across the C, GPU and SCF mixing implementations.
   Only the active start is changed by restart acceleration and live
   keyword updates. The configured start is restored after the cycle. */
typedef struct {
  double minimum_weight, maximum_weight, kerker_factor;
  int history_length, pulay_start, configured_start, pulay_interval, control_temperature;
  int method; /* validated scf.Mixing.Type, published with the slot counts */
} OpenMXMixingSettings;

/* Mixing values and histories shared by the methods of one calculation. The
   C++ calculation context owns this fixed-size POD by value; callers borrow it.
   Fresh values match the original process-start zero initialization; clear
   starts a new calculation. Input sets weight, and DFT starts each SCF cycle
   with norm[0]=100 and consecutive=-1. */
typedef struct {
  double adaptive_max_weight;
  double energy[5];
  int consecutive;
  double weight;
  double norm[5];
  OpenMXMixingSettings settings;
  int density_slots, reciprocal_slots, hamiltonian_slots;
} OpenMXMixingHistory;

/* Validate the input and set the mixing method and three history sizes as one
   operation. On failure leave the history and configured start unchanged. */
int openmx_core_mixing_prepare(OpenMXMixingHistory*, int method, char *error, size_t capacity);
void openmx_core_mixing_restart(OpenMXMixingHistory*, int iteration, int limit);

/* Binding never allocates; failure preserves *out. Repeated binding keeps
   the address and values. Bind/clear/finish require
   quiescent users. Clear/finish/destroy invalidates every borrowed pointer;
   the different mixing methods of a calculation share this exact history.
   Neither an implicit calculation nor a process/thread-local owner is used. */
int openmx_core_mixing_history(OpenMXCoreContext*, OpenMXMixingHistory **out,
    char *error, size_t error_capacity);

/* Reciprocal-space mixing uses padded FFT rows [slot][spin][pitch] and
   tightly packed BLAS columns [spin][slot][points]. Only the FFT slots
   rotate. These views borrow one calculation's storage. */
typedef struct {
  double *values, *residuals;
  size_t slots, spins, pitch, points, first;
} OpenMXReciprocalPlane;
typedef struct OpenMXResidualGram OpenMXResidualGram;
typedef struct {
  OpenMXReciprocalPlane real, imag;
  OpenMXResidualGram *gram; /* borrowed until this grid is released or replaced */
} OpenMXReciprocalHistory;

/* Product adds either X^T X or X^T x_1 to the destination. X is column-major
   with points rows. Sum returns 1 on success. Both calls are synchronous. */
typedef struct {
  void *context;
  void (*product)(void *context, int row, int points, int columns,
                  const double *x, double *destination);
  int (*sum)(void *context, const double *local, double *global, int count);
} OpenMXGramOperations;

/* Fill the active leading square of a [slots][slots] row-major matrix.
   Success returns 1. Failure returns 0 without changing the output. */
int openmx_core_reciprocal_gram(const OpenMXReciprocalHistory*, int iteration,
    int active, int fast, double *matrix, size_t slots, const OpenMXGramOperations*,
    char *error, size_t error_capacity);

/* Inner-loop accessors. A row pointer is valid until the next shift,
   prepare, release, clear, finish or destruction of the calculation. */
static inline double *openmx_mix_row(const OpenMXReciprocalPlane *plane, size_t slot, size_t spin)
{
  size_t physical=plane->first+slot;
  if (physical>=plane->slots) physical-=plane->slots;
  return plane->values+(physical*plane->spins+spin)*plane->pitch;
}
static inline double *openmx_mix_residual(const OpenMXReciprocalPlane *plane, size_t slot, size_t spin)
{
  return plane->residuals+(spin*plane->slots+slot)*plane->points;
}

/* Prepare a zeroed RMM-DIISV history for spin modes 0, 1 or 3. The
   descriptor address is stable across grid changes. A failed prepare
   preserves the current layout and data. Mutations require exclusive use. */
int openmx_core_prepare_potential_history(OpenMXCoreContext*, int slots, int spin_mode,
    int pitch, int points, char *error, size_t error_capacity);
OpenMXReciprocalHistory *openmx_core_potential_history(OpenMXCoreContext*);
void openmx_core_release_potential_history(OpenMXCoreContext*);
void openmx_core_shift_reciprocal_history(OpenMXReciprocalHistory*, int rotate);

/* Per-DFT-call FFT buffers. The Poisson pair is always present. A positive
   slot count also requests the atomic density and mixing history. The
   caller borrows the descriptor until release, replacement or clear. */
typedef struct {
  double *potential_real, *potential_imag;
  double *atomic_real, *atomic_imag;
  OpenMXReciprocalHistory density;
  int first_use;
} OpenMXDFTGrid;
OpenMXDFTGrid *openmx_core_prepare_dft_grid(OpenMXCoreContext*, int slots, int spin_mode,
    int pitch, int points, char *error, size_t error_capacity);
void openmx_core_release_dft_grid(OpenMXCoreContext*);

typedef enum {
  OPENMX_MIXING_DENSITY_RATIO = 0,
  OPENMX_MIXING_KERKER_POTENTIAL_GAIN = 1
} OpenMXMixingPolicy;

/* Native scalar primitives are borrowed for this synchronous call only. They
   must not modify history. In particular maximum preserves the native
   largest(a,b) comparison, whose NaN behavior differs from std::max. No global
   provider, native SDK, or hidden calculation context is required. */
typedef struct {
  void *context;
  double (*sign)(void *context, double value);
  double (*maximum)(void *context, double a, double b);
  /* Sets upper_hit to 1 exactly when the native upper-bound branch is taken,
     otherwise 0. Keeping the comparison native preserves optimized NaN/zero
     behavior as well as the counter's branch decision. */
  double (*clamp)(void *context, double candidate, double minimum, double maximum,
                  int *upper_hit);
} OpenMXMixingScalarOperations;

/* Shift slots 0..3 into 1..4, leaving slot zero untouched. The native caller
   retains its original reduction, normalization and current-value stores. */
int openmx_core_mixing_shift(OpenMXMixingHistory*, char *error, size_t error_capacity);

/* Update weight/consecutive using already stored residual/energy histories.
   Bounds and method/iteration gating remain explicit at the call site. No
   allocation is needed. Invalid arguments or a throwing native operation
   preserve the history; different calculations need no shared mutable state.
   Both functions require exclusive access to this history during the call. */
int openmx_core_mixing_adapt(OpenMXMixingHistory*, int policy,
    double minimum, double maximum, const OpenMXMixingScalarOperations*,
    char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
