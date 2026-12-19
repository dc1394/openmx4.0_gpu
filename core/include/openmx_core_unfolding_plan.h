#ifndef OPENMX_CORE_UNFOLDING_PLAN_H
#define OPENMX_CORE_UNFOLDING_PLAN_H
#include "openmx_core_solver_workspace.h"
#include "openmx_core_unfolding.h"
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
typedef struct {
  double reference[3], supercell[3], cartesian[3], distance;
} OpenMXUnfoldingPoint;
typedef struct {
  int count;
  double start, end;
  char first[OPENMX_IO_UNFOLDING_LABEL_CAPACITY], last[OPENMX_IO_UNFOLDING_LABEL_CAPACITY];
} OpenMXUnfoldingSegment;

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

#ifdef __cplusplus
}
#endif
#endif
