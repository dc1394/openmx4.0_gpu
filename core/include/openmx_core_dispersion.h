#ifndef OPENMX_CORE_DISPERSION_H
#define OPENMX_CORE_DISPERSION_H
#include "openmx_core.h"
#include "openmx_core_solver_workspace.h"
#include "../../modules/io/include/openmx/io/dispersion.h"
#ifdef __cplusplus
extern "C" {
#endif

/* DFT-D settings of this calculation, zero until the input is read. The
   pointer stays valid for the lifetime of the context. */
OpenMXIoDispersion *openmx_core_dispersion_settings(OpenMXCoreContext *context);

/* Reference coordination numbers per element pair in the DFT-D3 tables. */
#define OPENMX_DFTD3_REFERENCES 5

/* Coefficients of one calculation: the species-pair parameters of DFT-D2 or
   DFT-D3 and the periodic images inside the cutoffs. Pointer members borrow
   contiguous storage of the context; never free or rebind them. The tables
   of the other version stay NULL. */
typedef struct {
  int version;      /* 2 or 3 once allocated, 0 before */
  int species;
  /* DFT-D2 */
  double **c6ij;    /* [species][species] C6 of the pair, Hartree Bohr^6 */
  double **rsum;    /* [species][species] sum of the van der Waals radii, Bohr */
  /* DFT-D3 */
  int *maxcn;       /* [species] reference coordination numbers of the element */
  double **r0ab;    /* [species][species] cutoff radius of the zero damping, Bohr */
  double **r2r4ab;  /* [species][species] product of the <r^4>/<r^2> ratios; C8 = 3 C6 r2r4ab */
  double **rcovab;  /* [species][species] sum of the scaled covalent radii, Bohr */
  double *****c6ab; /* [species][species][5][5][3] reference C6 and the CN of both atoms */
  double k1, k2, k3;      /* coordination-number and C6 interpolation constants */
  double sr8, alp6, alp8; /* zero-damping constants */
  /* Periodic images visited along each cell vector, both versions. */
  int images[3];          /* within DFTD.rcut_dftD */
  int cn_images[3];       /* within DFTD.cncut_dftD, DFT-D3 only */
} OpenMXDispersionTables;

/* Tables of the context, zero until allocated. The pointer stays valid for
   the lifetime of the context. */
OpenMXDispersionTables *openmx_core_dispersion_tables(OpenMXCoreContext *context);

/* Replace the tables by zeroed tables of DFT-D`version` (2 or 3) for
   `species` species, resetting every scalar. Requires an unfinished context.
   On failure the previous tables keep their storage and values. Release
   returns the context to the unallocated state. */
int openmx_core_dispersion_tables_allocate(OpenMXCoreContext *context, int version, int species,
    char *error, size_t error_capacity);
void openmx_core_dispersion_tables_release(OpenMXCoreContext *context);

typedef struct {
  int atoms; /* Physical atoms; storage includes the legacy atom-zero padding. */
  int image_radius[3];
} OpenMXDispersionShape;
typedef struct {
  size_t atoms, images[3];
  double *coordination, *c6_derivative, *energy_derivative;
  double *coordination_derivative; /* layout_right [atom,atom,image1,image2,image3] */
} OpenMXDispersionView;

/* Bind before worker regions. The invocation owns all numeric storage; no
   pointer tables, MPI/device runtime or process cache participate. Each prepare
   zeros every element, including padding. Equal shapes reuse addresses without
   allocation. A changed shape invalidates the previous view only on success;
   failure preserves both that view's values and the output descriptor. */
int openmx_core_dispersion_prepare(OpenMXSolverInvocation*,const OpenMXDispersionShape*,
    OpenMXDispersionView*,char *error,size_t capacity);

/* Unchecked borrowed element adapters. Atom indices include padding zero;
   image indices are storage indices (signed image + full configured radius),
   even when one atom's periodicity reduces its loop to the central image. */
static inline double *openmx_dispersion_c6(const OpenMXDispersionView *v,size_t a,size_t b)
{ return v->c6_derivative+a*v->atoms+b; }
static inline double *openmx_dispersion_energy(const OpenMXDispersionView *v,size_t a,size_t b)
{ return v->energy_derivative+a*v->atoms+b; }
static inline double *openmx_dispersion_coordination(const OpenMXDispersionView *v,
    size_t a,size_t b,size_t i,size_t j,size_t k)
{ return v->coordination_derivative+((((a*v->atoms+b)*v->images[0]+i)*v->images[1]+j)*v->images[2]+k); }

#ifdef __cplusplus
}
#endif
#endif
