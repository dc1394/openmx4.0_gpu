#ifndef OPENMX_SCF_AUTOPATH_H
#define OPENMX_SCF_AUTOPATH_H

#ifdef __cplusplus
extern "C" {
#endif

/* All-zero configuration is the existing fixed mixer. Thresholds have
   no universal defaults. They must be supplied for an actual decision. */
enum { OPENMX_AUTOPATH_OFF, OPENMX_AUTOPATH_SHADOW, OPENMX_AUTOPATH_ON };
enum { OPENMX_PATH_A, OPENMX_PATH_K0, OPENMX_PATH_K0S };
enum { OPENMX_WIDTH_ALL, OPENMX_WIDTH_NONE, OPENMX_WIDTH_FIRST, OPENMX_WIDTH_LATER };
enum { OPENMX_PATH_FIXED, OPENMX_PATH_WAIT, OPENMX_PATH_FIRST, OPENMX_PATH_INVALID,
       OPENMX_PATH_TEMPERATURE, OPENMX_PATH_RATIO, OPENMX_PATH_PENDING, OPENMX_PATH_CHOSEN,
       OPENMX_PATH_TIMEOUT, OPENMX_PATH_HOLD, OPENMX_PATH_RETIRED, OPENMX_PATH_DISAGREE,
       OPENMX_PATH_GAP, OPENMX_PATH_RESIDUAL };
enum { OPENMX_AUTOPATH_OCCUPATIONS, OPENMX_AUTOPATH_DERIVATIVE, OPENMX_AUTOPATH_THERMAL, OPENMX_AUTOPATH_ALLOC,
       OPENMX_AUTOPATH_KERKER, OPENMX_AUTOPATH_GRID, OPENMX_AUTOPATH_VOTE, OPENMX_AUTOPATH_SCAN,
       OPENMX_AUTOPATH_SUM, OPENMX_AUTOPATH_PREDICT, OPENMX_AUTOPATH_TIMES };

typedef struct {
  int mode, width, single;
  double s1, s2, gain;
} OpenMXAutoPathOptions;

typedef struct {
  int bands, basis, invalid;
  double dt, d2t, omitted, scale;
} OpenMXScfThermal;

typedef struct {
  int step, history, opportunities, previous_candidate, streak, locked, path;
  double derivative;
} OpenMXAutoPathWindow;

typedef struct {
  int mode, enabled, iteration, pulay_start;
  OpenMXAutoPathWindow window;
  int grid[3], cached;
  double reciprocal[9], minimum_g2;
  int reductions, grid_reductions, decisions, skipped, selected_step, retired_step;
  int votes;
  double seconds[OPENMX_AUTOPATH_TIMES];
} OpenMXAutoPathState;

typedef struct {
  int valid;
  double raw_k2, suppression, rho;
} OpenMXAutoPathSignal;

typedef struct {
  int candidate, reason, valid, reset;
  double ratio;
} OpenMXAutoPathDecision;

int openmx_scf_autopath_valid(const OpenMXAutoPathOptions*);
/* One contiguous block of raw eigenvalues, without a Fortran sentinel.
   Weight includes k-point normalization and spin degeneracy. */
void openmx_scf_thermal_add(OpenMXScfThermal*, const double* energies, int bands, int basis,
                            double mu, double beta, double weight);
double openmx_scf_thermal_ratio(const OpenMXScfThermal*);
OpenMXAutoPathDecision openmx_scf_autopath_observe(OpenMXAutoPathWindow*, const OpenMXAutoPathOptions*,
    OpenMXAutoPathSignal signal, int screening, int step, int history, int rows, double norm,
    double derivative);
const char* openmx_scf_autopath_reason(int reason);

#ifdef __cplusplus
}
#endif
#endif
