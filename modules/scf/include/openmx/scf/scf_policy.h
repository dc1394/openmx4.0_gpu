#ifndef OPENMX_SCF_POLICY_H
#define OPENMX_SCF_POLICY_H

#ifdef __cplusplus
extern "C" {
#endif

/* Independent of the precision of orbitals, eigensolves and confirmation.
   The switch is monotone within one SCF cycle. Defaulting to zero disables it. */
enum { OPENMX_SCF_GRID_DEFAULT, OPENMX_SCF_GRID_H, OPENMX_SCF_GRID_DENSITY,
       OPENMX_SCF_GRID_BOTH, OPENMX_SCF_GRID_ALWAYS };
typedef struct {
    int consecutive;
    int first;       /* first step with a requested FP64 integral */
    int observed;
} OpenMXScfGridHistory;

/* sample() returns -1 for a break, 0 for above threshold, 1 for below.
   Reduce the sample with MPI_MIN before advance(), never the raw residual. */
int openmx_scf_grid_sample(double residual_squared, int valid);
int openmx_scf_grid_advance(OpenMXScfGridHistory*, int mode, int step, int consensus);
int openmx_scf_grid_mask(const OpenMXScfGridHistory*, int mode, int step);

/* First-pass selection only. Each basis slot has its own generation and key.
   Invalid, unavailable or rejected bases are never used without the ordinary
   numerical acceptance check. W1 must be the zero-initialized value. */
enum { OPENMX_WARM_CURRENT, OPENMX_WARM_COLD, OPENMX_WARM_SELECT };
enum { OPENMX_BASIS_COLD, OPENMX_BASIS_TEST, OPENMX_BASIS_SKIP };
typedef struct {
    int owner, kpoint, spin, n, generation;
    int rejected;
} OpenMXScfBasisHistory;

int openmx_scf_basis_select(const OpenMXScfBasisHistory*, int mode, int available,
    int owner, int kpoint, int spin, int n, int step, double previous_squared);
/* This is committed after a first pass, never by the second pass. */
void openmx_scf_basis_record(OpenMXScfBasisHistory*, int owner, int kpoint, int spin,
    int n, int step, int action, int rejected);

#ifdef __cplusplus
}
#endif
#endif
