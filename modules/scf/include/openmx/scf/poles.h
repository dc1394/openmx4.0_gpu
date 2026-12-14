#ifndef OPENMX_SCF_POLES_H
#define OPENMX_SCF_POLES_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Supply the host eigensolver, e.g. LAPACK DSYGV(1,'V','U'). The two
   symmetric matrices are n by n, column major with leading dimension n.
   Write ascending eigenvalues to w[n] and B-normalized eigenvectors into
   the columns of a. b and work[3*n] may be overwritten. Return zero on
   success or the solver's info. No borrowed pointer survives this call. */
typedef int (*OpenMXScfEigenSolve)(int n, double *a, double *b, double *w,
                                  double *work, void *user);

typedef enum {
  OPENMX_SCF_FERMI,        /* unscaled continued fraction (also for NEGF) */
  OPENMX_SCF_CLUSTER2,     /* density and energy density, including moments */
  OPENMX_SCF_EGAC,
  OPENMX_SCF_EGAC_AC       /* replace the nearest pole by six AC poles */
} OpenMXScfContour;

enum { OPENMX_SCF_THERMAL = 1, OPENMX_SCF_MOMENT = 2 };
typedef struct { double r, i; } OpenMXScfComplex;
typedef struct {
  OpenMXScfComplex z, residue;
  int method;
} OpenMXScfPole;
typedef struct {
  const OpenMXScfPole *data;
  int count;
} OpenMXScfTable;
typedef struct { OpenMXScfTable density, energy; } OpenMXScfView;
typedef struct OpenMXScfPoles OpenMXScfPoles;

/* count > 0 is the number of original poles. beta (inverse Hartree) is
   needed only for Cluster2 energy moments. For thermal poles z and the
   residue are dimensionless, in order of increasing imaginary part for
   the unmodified fraction. For moments they are the absolute position
   (Hartree) and weight (Hartree or Hartree^2), already scaled.
   On failure return NULL and, if supplied, fill error[capacity]. Distinct
   owners may be constructed concurrently if the supplied solver allows.
   Views are read-only, zero based and valid until destroy. A NULL owner
   gives empty views. No allocation during lookup or evaluation. */
OpenMXScfPoles *openmx_scf_poles_create(OpenMXScfContour contour, int count, double beta,
    OpenMXScfEigenSolve solve, void *user, char *error, size_t capacity);
OpenMXScfView openmx_scf_poles_view(const OpenMXScfPoles *owner);
void openmx_scf_poles_destroy(OpenMXScfPoles *owner);

/* Convert one pole at the current chemical potential (Hartree) and beta
   (inverse Hartree). For the energy-density contour set energy_density=1.
   Moment weights already include the relevant factors. */
typedef struct { OpenMXScfComplex alpha, weight; } OpenMXScfPoint;
OpenMXScfPoint openmx_scf_point(OpenMXScfPole pole, double mu, double beta, int energy_density);

/* Contiguous EGAC job distribution. All indices except atom are zero
   based. Pole varies fastest, then spin, then atom (1..atoms). Empty
   ranks have first=total and count=0. Init returns 1 on success, 0 for
   invalid or overflowing dimensions, preserving *out on failure. */
typedef struct {
  int spins, poles, total, first, count, base, extra;
} OpenMXScfJobs;
int openmx_scf_jobs_init(OpenMXScfJobs *out, int atoms, int spins, int poles, int ranks, int rank);

/* Hot path: pass a validated layout and in-range indices/jobs. */
static inline int openmx_scf_job_id(OpenMXScfJobs jobs, int atom, int spin, int pole)
{
  return ((atom - 1) * jobs.spins + spin) * jobs.poles + pole;
}

static inline void openmx_scf_job_indices(OpenMXScfJobs jobs, int id, int indices[4])
{
  int pair = id / jobs.poles;
  indices[1] = pair / jobs.spins + 1;
  indices[2] = pair % jobs.spins;
  indices[3] = id % jobs.poles;
}

static inline int openmx_scf_job_owner(OpenMXScfJobs jobs, int id)
{
  /* The first extra ranks each own one additional job. If base == 0,
     all valid jobs are in this first group. */
  int split = jobs.extra * jobs.base + jobs.extra;
  return id < split ? id / (jobs.base + 1) : jobs.extra + (id - split) / jobs.base;
}

#ifdef __cplusplus
}
#endif
#endif
