#ifndef OPENMX_SCF_CHEMICAL_H
#define OPENMX_SCF_CHEMICAL_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { double mu, residual; } OpenMXScfSample;
typedef struct { double before, step, after; } OpenMXScfResponse;

/* Zero initialize once per calculation. Carry across SCF iterations, never
   share between simultaneous searches. The last three first-step responses
   predict a step starting with SCF iteration 4. No heap storage is used. */
typedef struct {
  OpenMXScfSample samples[3];
  OpenMXScfResponse responses[3];
  double first_step;
} OpenMXScfMuHistory;

/* mu is in Hartree. residual is the signed electron excess, N - target.
   Both iteration counters start at 1. Call in trial order and stop according
   to the caller's convergence test. Returns the next mu in Hartree. */
double openmx_scf_mu_next(OpenMXScfMuHistory *history, int scf_iteration,
                          int trial, double mu, double residual);

/* For a first step computed externally (Cluster2 retarded Green function),
   call seed instead of next for trial 1, then continue with trial 2. */
void openmx_scf_mu_seed(OpenMXScfMuHistory *history, double mu, double residual, double step);

#ifdef __cplusplus
}
#endif
#endif
