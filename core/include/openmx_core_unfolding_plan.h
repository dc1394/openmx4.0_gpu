#ifndef OPENMX_CORE_UNFOLDING_PLAN_H
#define OPENMX_CORE_UNFOLDING_PLAN_H
#include "openmx_core_solver_workspace.h"
#include "openmx_core_unfolding.h"
#include "../../modules/io/include/openmx/io/unfolding_output.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Zero-based snapshots of the supercell. Cell 0 is the central cell. */
typedef struct { double position[3]; int orbitals; } OpenMXUnfoldingSite;
typedef struct { int index[3]; } OpenMXUnfoldingCell;
typedef struct {
  int atom_count;
  size_t cell_count;
  const OpenMXUnfoldingSite *sites;
  const OpenMXUnfoldingCell *cells;
  double lattice[3][3], reciprocal[3][3], volume;
} OpenMXUnfoldingCrystal;

typedef struct { double v[3]; } OpenMXUnfoldingVector;
typedef OpenMXIoUnfoldingSample OpenMXUnfoldingPoint;
typedef OpenMXIoUnfoldingInterval OpenMXUnfoldingSegment;

/* All arrays are owned by the solver invocation, including the labels.
   The view expires on the next successful prepare or return from the solver.
   Images of atom a are images[offsets[g]..offsets[g+1]) for g = groups[a].
   translation_ids[a * cell_count + cell] indexes translations. */
typedef struct {
  int atom_count, reference_count, orbital_count, near_boundary;
  double volume_ratio, origin[3];
  const int *orbitals, *groups, *offsets, *images;
  size_t cell_count, translation_count;
  const size_t *translation_ids;
  const OpenMXUnfoldingVector *translations;
  int point_count, segment_count;
  const OpenMXUnfoldingPoint *points;
  const OpenMXUnfoldingSegment *segments;
} OpenMXUnfoldingPlanView;

/* Returns 1 on success. On failure returns 0 with an optional diagnostic
   and leaves both the previous plan and the output untouched. */
int openmx_core_unfolding_prepare(OpenMXSolverInvocation *scope,
    const OpenMXUnfoldingInput *input, const OpenMXUnfoldingCrystal *crystal,
    OpenMXUnfoldingPlanView *output, char *error, size_t capacity);

/* One row per atom in packed overlap order. Atom and neighbor numbers are
   one-based. Cell indices are zero-based. The lists are copied on prepare.
   The flat overlap buffer stays valid until the solver returns. */
typedef struct {
  int atom, count;
  const int *neighbors, *cells;
} OpenMXUnfoldingRow;

/* The contiguous square eigenvector matrix includes row and column zero.
   first..last is the entire degenerate group, including any states assigned
   to another rank. A spinor row contains two consecutive orbital blocks. */
typedef struct {
  const dcomplex *vectors;
  size_t elements;
  int first, last, spinor;
} OpenMXUnfoldingGroup;

int openmx_core_unfolding_projector_prepare(OpenMXSolverInvocation *scope,
    const OpenMXUnfoldingRow *rows, int count, const double *overlap, size_t elements,
    char *error, size_t capacity);
/* Select a zero-based k point before the parallel region. All groups and
   spin channels share its phases. Each worker adds to its own signed sums.
   row is a zero-based index in the packed order. Return 1 on success. */
int openmx_core_unfolding_select_point(OpenMXSolverInvocation *scope, int point);
int openmx_core_unfolding_project_atom(const OpenMXSolverInvocation *scope, int row,
    const OpenMXUnfoldingGroup *group, double *weights, size_t capacity);

/* Form one atom's rows after selecting a k point. Distinct row indices
   can be processed in parallel. Matrices include index zero on both axes.
   All sizes and counts are numbers of elements, not bytes. */
int openmx_core_unfolding_scalar_row(const OpenMXSolverInvocation *scope, int row,
    const double *packed, size_t count, dcomplex *result, size_t capacity);

/* Four consecutive blocks hold up, down, and the real and imaginary parts
   of the off-diagonal Hamiltonian. Three optionally appended blocks hold
   imaginary corrections to up, down and the off-diagonal channel. */
typedef struct {
  const double *channels;
  size_t count;
  dcomplex *overlap;
  size_t overlap_size;
  dcomplex *hamiltonian;
  size_t hamiltonian_size;
} OpenMXUnfoldingSpinor;
int openmx_core_unfolding_spinor_row(const OpenMXSolverInvocation *scope, int row,
    const OpenMXUnfoldingSpinor *matrices);

/* Begin after prepare. Output fragments belong to the invocation. All ranks
   close their files before the host publishes, and remain in the solver until
   publication has finished. Rows consume one group of eigenvalues in Hartree.
   Write errors are deferred to close to keep the MPI loop collective. */
int openmx_core_unfolding_output_begin(OpenMXSolverInvocation *scope, const char *directory,
    const char *name, int spin, int rank, int ranks, char *error, size_t capacity);
void openmx_core_unfolding_output_rows(OpenMXSolverInvocation *scope, int channel, double distance,
    const double *energies, size_t count, double mu, double total, const double *weights);
int openmx_core_unfolding_output_close(OpenMXSolverInvocation *scope, char *error, size_t capacity);
int openmx_core_unfolding_output_publish(OpenMXSolverInvocation *scope, const OpenMXIoUnfolding *settings,
    const OpenMXIoUnfoldingOrbital *orbitals, int count, char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
