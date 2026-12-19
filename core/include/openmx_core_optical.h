#ifndef OPENMX_CORE_OPTICAL_H
#define OPENMX_CORE_OPTICAL_H
#include "openmx_complex.h"
#include "openmx_core_spin_spiral.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* energies points to the first physical eigenvalue, in Hartree. Return the
   length of the smallest prefix containing every transition with different
   occupations and a separation <= window. Zero means no such transition.
   Invalid input returns -1. */
int openmx_optical_active_states(const double *energies, int states, double chemical_potential,
                                 double beta, double window);

/* Distribute the square of the active prefix in row-major order. The first
   ranks receive any remainder. The returned interval is half-open. */
typedef struct { uint64_t first, end; int states; } OpenMXOpticalPairs;
int openmx_optical_pairs(int states, int rank, int ranks, OpenMXOpticalPairs *range);

/* A single invocation owns both response tensors. Values are laid out as
   [conductivity/dielectric][spin][xx..zz][frequency], including slot zero
   and at least two positive frequencies for the dc extrapolation. Only the
   two spin-diagonal channels are exported in non-collinear calculations.
   points counts requested positive frequencies, stride includes padding.
   step and width are in Hartree. */
struct OpenMXSolverInvocation;
typedef struct {
  dcomplex *values;
  size_t size, stride;
  int channels, points;
  double step, width;
} OpenMXOpticalResponse;

/* Collinear optics uses the inversion-reduced shifted mesh. Spinors
   retain the full input mesh. The view remains valid until replacement
   or the end of this solver invocation. A failure preserves the view. */
int openmx_optical_mesh(struct OpenMXSolverInvocation *owner, int spin_mode,
    const OpenMXSpinSpiralMeshInput *input, OpenMXSpinSpiralMesh *out, char *error, size_t capacity);

/* Split ranks by spin then by point. group is the color for one
   MPI_Comm_split. A single rank solves both collinear spins in turn.
   single_pass means every rank can retain its eigenvectors. Invalid
   layout returns count=0 or root=-1. */
typedef struct {
  int spin, first, count, group, single_pass;
} OpenMXOpticalBandPlan;
OpenMXOpticalBandPlan openmx_optical_band_plan(int points, int spin_mode, int ranks, int rank);
int openmx_optical_band_root(int points, int spin_mode, int ranks, int spin, int point);

/* Set up one zeroed response per invocation. Reinitializing replaces the
   previous view. All functions return 1 on success and 0 on invalid input. */
int openmx_optical_response_init(struct OpenMXSolverInvocation *owner, int spin_mode,
    int points, double range, double width, OpenMXOpticalResponse *response,
    char *error, size_t capacity);

/* Momentum contains x,y,z real, then x,y,z imaginary. gap is E_m - E_n.
   occupation_difference is f_n - f_m including any k-point weight. As in
   the legacy sum the derivative at m replaces it for degenerate levels.
   Calls on distinct spin channels are independent. */
int openmx_optical_add(const OpenMXOpticalResponse *response, int channel,
    const double momentum[6], double gap, double occupation_difference,
    double energy_minus_mu, double beta, int same_state);

/* Neighbors follow atom order. Offsets are zero-based and count orbital
   pairs, independent of their order in the MPI gather. The first three
   fields are [row][axis][column]. For position operators append S, each
   spin-diagonal real H, then (spinors only) each imaginary H, row-major. */
typedef struct {
  int left, right, rows, columns;
  int cell[3];
  double translation[3];
  size_t pair_offset;
} OpenMXOpticalNeighbor;

/* Band solvers share S and H with the response. Gradient calculations
   also append S and H when a band solve is requested. Spinor band blocks
   append the two real-space spin-mixing fields and, if enabled, the
   imaginary nonlocal correction to the second field. */
typedef enum {
  OPENMX_OPTICAL_CLUSTER,
  OPENMX_OPTICAL_BAND,
  OPENMX_OPTICAL_BAND_COMPLEX
} OpenMXOpticalPacking;

int openmx_optical_fields(int spin_mode, int approach, OpenMXOpticalPacking packing);

typedef struct {
  int orbitals, spin_mode, approach;
  const OpenMXOpticalNeighbor *neighbors;
  size_t blocks;
  const double *data;
  size_t elements;
  OpenMXOpticalPacking packing;
} OpenMXOpticalOperators;

/* Point at the first physical entry, excluding any leading padding.
   One of the two strides must be one. All lengths count elements. */
typedef struct {
  const dcomplex *values;
  size_t size, orbital_stride, state_stride;
} OpenMXOpticalCoefficients;

typedef struct {
  OpenMXOpticalPairs pairs;
  int spin;
  double k[3], beta, mu;
  const double *energy, *occupation;
  size_t levels;
  OpenMXOpticalCoefficients coeff;
} OpenMXOpticalTransitions;

/* Synchronously process each task in [0,tasks) once, in any order. NULL
   selects serial execution. The caller owns the threading runtime. */
typedef void (*OpenMXOpticalDispatch)(int tasks, void (*work)(void *,int), void *context);

/* Blocks in [start[a],start[a+1]) must cover the same orbital rows.
   Starts have atoms+1 entries, beginning at 0. Output lengths count
   complex elements. A separate dispatcher call owns each atom's rows. */
typedef struct {
  int atoms;
  const int *start;
  double k[3];
  int spin;
  dcomplex *overlap, *hamiltonian;
  size_t overlap_size, hamiltonian_size;
} OpenMXOpticalBandPoint;

/* Equal square ScaLAPACK blocks distributed from process (0,0). */
typedef struct {
  int block, process_rows, process_columns, row, column, local_rows, local_columns;
} OpenMXOpticalDistribution;

/* Collinear matrices use zero-based, column-major local ScaLAPACK
   storage. Spinors use a NULL distribution and one-based row-major
   matrices with strides n+1 for S and 2*n+2 for H. Both destinations
   are overwritten. All validation precedes writing either matrix. */
int openmx_optical_bloch(struct OpenMXSolverInvocation *owner, const OpenMXOpticalOperators *ops,
    const OpenMXOpticalBandPoint *point, const OpenMXOpticalDistribution *distribution,
    OpenMXOpticalDispatch dispatch, char *error, size_t capacity);

/* Distributed collinear eigensolver. Local matrices are column-major.
   The logical size excludes dummy storage for empty process rows.
   Eigenvalues and diagonal entries are zero-based arrays of orbitals
   doubles. The overlap transform is scaled in place. */
typedef struct {
  int orbitals;
  OpenMXOpticalDistribution grid;
  size_t elements;
} OpenMXOpticalTile;

int openmx_optical_collinear_states(int orbitals, double electrons);
int openmx_optical_scale_overlap(const OpenMXOpticalTile *tile, double *overlap_eigenvalues,
                                 dcomplex *transform);
/* Apply the overlap penalty, returning only the locally owned diagonal.
   Sum this vector over the process grid before decoupling high levels. */
int openmx_optical_shift_diagonal(const OpenMXOpticalTile *tile, const double *overlap_eigenvalues,
    double cutoff, dcomplex *hamiltonian, double *diagonal);
int openmx_optical_decouple(const OpenMXOpticalTile *tile, const double *diagonal,
                            dcomplex *hamiltonian);

/* Synchronous all-gather on the row-major BLACS process grid. Counts and
   offsets are in doubles (real/imaginary pairs). Return 1 on success.
   The coefficient view borrows local on a singleton grid. Otherwise it
   belongs to owner until the next gather in that invocation. */
typedef int (*OpenMXOpticalGather)(void *context, const dcomplex *send, int count,
    dcomplex *receive, const int *counts, const int *offsets);
int openmx_optical_gather_coefficients(struct OpenMXSolverInvocation *owner,
    const OpenMXOpticalTile *tile, int states, const dcomplex *local, OpenMXOpticalGather gather,
    void *context, OpenMXOpticalCoefficients *out, char *error, size_t capacity);

/* Accumulate one rank's pair interval at one k point. For spinors pass
   spin=0 and both diagonal channels are evaluated. Scratch belongs to
   owner and is reused across points. No concurrent calls on one owner. */
int openmx_optical_accumulate(struct OpenMXSolverInvocation *owner, const OpenMXOpticalOperators *ops,
    const OpenMXOpticalTransitions *transitions, const OpenMXOpticalResponse *response,
    OpenMXOpticalDispatch dispatch, char *error, size_t capacity);

/* Scale each rank's contribution before reduction. Extrapolate only on
   the rank holding the summed spectrum, before adding the dielectric I. */
int openmx_optical_scale(const OpenMXOpticalResponse *response, double volume,
                         double sum_weights);
int openmx_optical_extrapolate(const OpenMXOpticalResponse *response);

/* Call on the writer rank after reduction and dc extrapolation. The
   borrowed spectrum is unchanged. Return 0 with a diagnostic on failure. */
int openmx_optical_write(const OpenMXOpticalResponse *response, double hartree_ev,
    const char *directory, const char *name, char *error, size_t capacity);

/* Atom and block indices here are zero-based. Each atom's blocks form
   [block_start[a],block_start[a+1]). Convert the number of orbital pairs
   per block in place to offsets, sorted by rank then atom. Return the
   total or -1 on invalid topology/overflow. first/last are one-based
   inclusive pair ranges for MPI, both scratch on failure. */
int openmx_optical_block_offsets(int ranks, int atoms, int blocks,
    const int *atom_rank, const int *block_start, int *pairs, int *first, int *last);

/* Integrate a single neighbor block. Gradient and orbital grids use the
   same float rounding as Orbs_Grid. The sum and output are double.
   gradient[point][axis][row], orbitals[point][stride], result[row][axis][column].
   right_index is NULL for halo values already in overlap order. */
typedef struct {
  int rows, columns, samples, left_points, right_points, stride;
  const int *left_index, *right_index;
  const float *gradient, *orbitals;
  double *result;
  size_t result_size;
  double volume;
} OpenMXOpticalGridBlock;
typedef OpenMXOpticalGridBlock OpenMXOpticalGradientBlock;

/* Independent blocks may run concurrently. Return 0 before modifying the
   result on invalid input, 1 on success (including an empty overlap). */
int openmx_optical_gradient_block(const OpenMXOpticalGradientBlock *block);

/* For a position integral, leave block.gradient null. Displacements
   relative to the central atom are [left_point][x,y,z] in Bohr. The
   product of each displacement and the left orbital is formed in double,
   without materializing a three-component grid for every orbital. */
typedef struct {
  const double *displacements;
  size_t displacement_size;
  const float *orbitals;
  int stride;
} OpenMXOpticalPositionGrid;
int openmx_optical_position_block(const OpenMXOpticalGridBlock *block,
                                  const OpenMXOpticalPositionGrid *position);

/* Contiguous row-major views with one unused leading row and column.
   The real transform X is (n+1)^2. The two disjoint complex arrays are
   (2n+1)^2 each. Lengths include padding and count elements, not bytes.
   All calls return 1 on success, 0 before writing on invalid input. */
typedef struct {
  int orbitals;
  const double *transform;
  size_t transform_size;
  dcomplex *matrix;
  size_t matrix_size;
  dcomplex *work;
  size_t work_size;
} OpenMXOpticalSpinor;

/* The caller supplies X^T for the first two steps. For orbital j, first
   form columns (2j-1,2j) of H X in transposed work. After every worker
   finishes reading H, overwrite the corresponding rows of matrix with
   (X^T H X)^T. H has blocked spin indices. X maps interleaved spins to
   blocked spins. Calls for different j in the same step are independent. */
int openmx_optical_spinor_right(const OpenMXOpticalSpinor *buffers, int j);
int openmx_optical_spinor_left(const OpenMXOpticalSpinor *buffers, int j);

/* With X in its original orientation, transform one interleaved eigenvector
   (row of matrix) to a spin-blocked vector in the same row of work. */
int openmx_optical_spinor_back(const OpenMXOpticalSpinor *buffers, int state);

#ifdef __cplusplus
}
#endif
#endif
