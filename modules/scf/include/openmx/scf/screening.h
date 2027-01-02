#ifndef OPENMX_SCF_SCREENING_H
#define OPENMX_SCF_SCREENING_H

#include "mixing.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One calculation owns the policy, one SCF cycle owns the counters. A
   response belongs to a single accepted Band spectrum, never a DIIS row. */
typedef enum {
  OPENMX_SCREEN_APPLIED,
  OPENMX_SCREEN_NON_FERMI,
  OPENMX_SCREEN_STALE,
  OPENMX_SCREEN_DUPLICATE,
  OPENMX_SCREEN_LARGE_RESIDUAL,
  OPENMX_SCREEN_INVALID_SPECTRUM,
  OPENMX_SCREEN_ELECTRON_ERROR,
  OPENMX_SCREEN_PARTIAL_TAIL,
  OPENMX_SCREEN_INVALID_VOLUME,
  OPENMX_SCREEN_NO_RESPONSE,
  OPENMX_SCREEN_RESULT_COUNT
} OpenMXScreenResult;

typedef struct {
  int step;
  double derivative, electron_error, tail, mu;
} OpenMXThermalResponse;

/* Both nonzero requests use the same filter. Only an explicit request
   warrants a diagnostic when the calculation is outside its domain. */
enum {
  OPENMX_SCREEN_OFF = 0,
  OPENMX_SCREEN_EXPLICIT = 1,
  OPENMX_SCREEN_DEFAULT = 2
};

typedef struct OpenMXScfScreening {
  int requested, trace, non_fermi;
  int active, step, last_update;
  OpenMXThermalResponse response;
  unsigned long long counts[OPENMX_SCREEN_RESULT_COUNT];
} OpenMXScfScreening;

typedef struct {
  double kappa2;
  OpenMXScreenResult reason;
} OpenMXScreenDecision;

void openmx_scf_screening_begin(OpenMXScfScreening*, int periodic_band, int spin, int method);
void openmx_scf_screening_step(OpenMXScfScreening*, int step);
/* The caller accumulates sum(w f), sum(w f (1-f)) and the maximum
   occupation of a truncated upper endpoint during the band energy sum.
   Normalization includes the spin degeneracy and the k-point weight sum. */
void openmx_scf_screening_spectrum(OpenMXScfScreening*, int step, double beta, double mu,
    double normalization, double electrons, double count, double slope, double tail);
/* Vectors have three Cartesian components and include 2 pi. */
double openmx_scf_volume_from_reciprocal(const double *a, const double *b, const double *c);
OpenMXScreenDecision openmx_scf_screening_update(OpenMXScfScreening*, int channels,
    double norm, double volume);
const char *openmx_scf_screening_reason(OpenMXScreenResult);

/* Transform only the extrapolated residual, before the native component
   limiter. In the two-spin basis screen up+down and keep up-down. Both
   residuals are read from the unchanged optimized residual, never rho. */
static inline double openmx_scf_screened_correction(double g2, double kappa2,
    double width, double residual, double opposite, int channels, double weight)
{
  if (!(g2>0.0 && kappa2>0.0)) return width*residual*weight;
  const double charge=width/(1.0+kappa2/g2);
  if (channels==1 || charge==width) return charge*residual*weight;
  const double same=0.5*(charge+width), cross=0.5*(charge-width);
  return weight*(same*residual+cross*opposite);
}

#ifdef __cplusplus
}
#endif
#endif
