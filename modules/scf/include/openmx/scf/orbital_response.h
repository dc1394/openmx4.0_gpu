#ifndef OPENMX_SCF_ORBITAL_RESPONSE_H
#define OPENMX_SCF_ORBITAL_RESPONSE_H
#include "adaptive.h"

#ifdef __cplusplus
extern "C" {
#endif

/* AO columns are borrowed for one local row. The projection basis is
   [R_k, xbar-x_k, Rbar, dx_1, dR_1, ..., dx_p, dR_p]. */
enum { OPENMX_ORBITAL_TERMS=3+2*(OPENMX_RESPONSE_ROWS-1),
       OPENMX_ORBITAL_TRIANGLE=OPENMX_ORBITAL_TERMS*(OPENMX_ORBITAL_TERMS+1)/2,
       OPENMX_ORBITAL_ALL=0, OPENMX_ORBITAL_SITE, OPENMX_ORBITAL_MAGNETIC,
       OPENMX_ORBITAL_IMAGINARY, OPENMX_ORBITAL_GROUPS,
       OPENMX_ORBITAL_SUMS=OPENMX_ORBITAL_TRIANGLE*OPENMX_ORBITAL_GROUPS };

typedef struct {
  const double *x[OPENMX_RESPONSE_HISTORY], *r[OPENMX_RESPONSE_HISTORY];
} OpenMXScfOrbitalRow;

typedef struct {
  OpenMXScfPrediction prediction;
  double residual[OPENMX_ORBITAL_GROUPS];
  double lower;
  int pairs, veto;
} OpenMXScfOrbitalPrediction;

/* Pass the two diagonal spin rows together. Transverse components are
   magnetic on their own. metric includes the per-atom normalization. */
void openmx_scf_orbital_row(const OpenMXScfOrbitalRow *up, const OpenMXScfOrbitalRow *down,
    int columns, int rows, int depth, const double *coefficients, double metric,
    int site, int transverse, int imaginary, double sums[OPENMX_ORBITAL_SUMS]);
OpenMXScfOrbitalPrediction openmx_scf_orbital_predict(OpenMXAdaptiveScf*, int history,
    int rows, const double *coefficients, double nominal, int spinor,
    const double sums[OPENMX_ORBITAL_SUMS]);

#ifdef __cplusplus
}
#endif
#endif
