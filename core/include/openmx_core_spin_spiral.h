#ifndef OPENMX_CORE_SPIN_SPIRAL_H
#define OPENMX_CORE_SPIN_SPIRAL_H
#include "openmx_core.h"
#include "openmx_complex.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A rank owns a contiguous range of k points, or shares one point with
   other ranks. roots[k] is the rank that broadcasts the eigenvalues.
   A zero count indicates invalid arguments and leaves roots untouched. */
typedef struct {
  int first, count, distributed, refresh_overlap;
} OpenMXSpinSpiralPlan;
OpenMXSpinSpiralPlan openmx_spin_spiral_plan(int points, int ranks, int rank,
    int iteration, int force_refresh, int *roots, size_t capacity);
/* One rank per k point for a density reduction. The target rank comes
   first and the remaining ranks follow cyclic k-point order. */
int openmx_spin_spiral_group(int points, int ranks, int target,
    int *members, size_t capacity);

/* Modes follow scf.Generation.Kpoint. Mode 2 uses the already reduced
   special points and integer weights instead of a tensor product. */
typedef struct {
  int mode, dimensions[3];
  double shift;
  int special_count;
  const double *special[3];
  const int *weights;
} OpenMXSpinSpiralMeshInput;

typedef struct {
  int count, dimensions[3];
  double total_weight;
  const double *axes[3]; /* null for a reduced mesh */
  const double *coordinates[3];
  const int *weights;
} OpenMXSpinSpiralMesh;

/* Optical calculations use the same mesh without allocating either spin
   channel's overlap matrices. The returned owner keeps the view alive until
   destroy. Failure leaves the caller's view unchanged. */
typedef struct OpenMXNoncollinearMesh OpenMXNoncollinearMesh;
OpenMXNoncollinearMesh *openmx_noncollinear_mesh_create(const OpenMXSpinSpiralMeshInput *input,
    OpenMXSpinSpiralMesh *view, char *error, size_t capacity);
void openmx_noncollinear_mesh_destroy(OpenMXNoncollinearMesh *mesh);

/* Number of physical spinor eigenstates. Zero denotes an invalid input. */
int openmx_spin_spiral_states(int orbitals, double electrons);

/* The two spin channels retain their overlap eigensystems between SCF
   iterations at fixed geometry. Each matrix is row-major with pitch n+1.
   The row tables alias the same data for legacy eigensolver calls only. */
typedef struct {
  int orbitals, report_memory;
  double *ko_upper, *ko_lower;
  dcomplex *upper, *lower;
  dcomplex **upper_rows, **lower_rows;
  OpenMXSpinSpiralMesh mesh;
} OpenMXSpinSpiralOverlap;

/* Borrowed until the next successful prepare, release or calculation clear.
   The mesh is copied and the first SCF iteration writes the overlap data.
   Failure preserves the previous view and its data. */
OpenMXSpinSpiralOverlap *openmx_core_prepare_spin_spiral(OpenMXCoreContext *context,
    int orbitals, const OpenMXSpinSpiralMeshInput *mesh, char *error, size_t capacity);
void openmx_core_release_spin_spiral(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
