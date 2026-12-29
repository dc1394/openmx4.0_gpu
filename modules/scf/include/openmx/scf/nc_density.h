#ifndef OPENMX_SCF_NC_DENSITY_H
#define OPENMX_SCF_NC_DENSITY_H

#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpenMXNCDensity OpenMXNCDensity;
/* Borrowed, read-only views. Atom and coordinate indices start at one, species at zero. */
typedef struct {
  unsigned long long generation;
  int rank, ranks, grid[3], elements, atoms, species;
  const double (*cell)[4];
  const double *origin;
  const int *which;
  double *const *positions;
  char *const *names;
  char *const *basis;
  char *const *potentials;
  const char *data_path;
} OpenMXNCLayout;

/* A file handoff keeps only the layout and the checksums. A memory handoff
   additionally owns two differences on the original B slab. */
OpenMXNCDensity *openmx_scf_nc_capture(const OpenMXNCLayout *layout, int converged,
                                      int memory, const double *atomic, const double *up,
                                      const double *down);
void openmx_scf_nc_free(OpenMXNCDensity *density);
int openmx_scf_nc_matches(const OpenMXNCDensity *density, const OpenMXNCLayout *layout);
int openmx_scf_nc_verify(const OpenMXNCDensity *density, int spin,
                         const double *difference, size_t count);
/* Ordered checksums for regression diagnostics, canonicalizing signed zero. */
int openmx_scf_nc_signature(size_t count, const double *values, unsigned long long *out);
/* Validate independently on every rank. The application must agree on global
   success before calling restore, which has no allocation or communication. */
int openmx_scf_nc_ready(const OpenMXNCDensity *density, const OpenMXNCLayout *layout,
                        const double *atomic, double theta_deg, double phi_deg);
void openmx_scf_nc_restore(const OpenMXNCDensity *density, const double *atomic,
                           double theta_deg, double phi_deg, double *const *output);

#ifdef __cplusplus
}
#endif
#endif
